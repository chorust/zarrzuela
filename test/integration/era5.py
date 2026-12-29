#!/usr/bin/env python3
"""ERA5 offline controlled tests and online SC-003 pinned-object gate (T029/T034).

Covers:
  - Final vs provisional (ERA5T) dates and beyond-era5t rejection.
  - Exact pressure-level selection vs surface-field validation.
  - Descending latitude lowest-index ties and longitude seam-crossing boxes.
  - Exact pinned ARCO ERA5 objects from `docs/design.md#direct-byte-range-probe`:
      * `2m_temperature/600000.0.0` (gen `1695299076472937`, 2,318,672 B)
      * `temperature/600000.0.0.0` (gen `1695299351258481`, 85,420,576 B)
  - SC-003 byte ceilings under `objective := 'bandwidth'` (point <= 20%, field <= 110%)
    using fresh-process cold runs (`cache_protocol.assert_cold_run`), with separate
    cold `objective := 'auto'` timing/byte/strategy comparison.
  - Warm-cache rejection check and quickstart fixed-latency contrast math.

Usage:
    .venv/bin/python test/integration/era5.py --self-test
    .venv/bin/python test/integration/era5.py --duckdb-version 2.0.0 --mode offline
    .venv/bin/python test/integration/era5.py --duckdb-version 2.0.0 --mode online
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

import numcodecs
import numpy as np
import zarr

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_protocol as cp  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SUPPORTED_VERSIONS = ("2.0.0", "2.0.1")
ARCO_ERA5_URI = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_ERA5_HTTP_BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

SC003_POINT_MAX_RATIO = 0.20
SC003_FIELD_MAX_RATIO = 1.10


@dataclass(frozen=True)
class PinnedEra5Object:
    array_path: str
    chunk_key: str
    generation: str
    whole_bytes: int
    time_idx: int
    lat_idx: int
    lon_idx: int
    level_idx: int | None
    expected_probe_prefix_plus_block_bytes: int


PINNED_OBJECTS: tuple[PinnedEra5Object, ...] = (
    PinnedEra5Object(
        array_path="2m_temperature",
        chunk_key="600000.0.0",
        generation="1695299076472937",
        whole_bytes=2_318_672,
        time_idx=600_000,
        lat_idx=360,
        lon_idx=720,
        level_idx=None,
        expected_probe_prefix_plus_block_bytes=298_352,
    ),
    PinnedEra5Object(
        array_path="temperature",
        chunk_key="600000.0.0.0",
        generation="1695299351258481",
        whole_bytes=85_420_576,
        time_idx=600_000,
        lat_idx=360,
        lon_idx=720,
        level_idx=0,
        expected_probe_prefix_plus_block_bytes=297_670,
    ),
)

TWO_LOCATIONS = [[108.9, 34.3], [116.4, 39.9]]
FINAL_DAY_RANGE = ["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"]
PROVISIONAL_DAY_RANGE = ["2025-01-02T00:00:00Z", "2025-01-03T00:00:00Z"]
BEYOND_ERA5T_RANGE = ["2025-01-03T00:00:00Z", "2025-01-04T00:00:00Z"]
SEAM_BBOX = [350.0, -10.0, 10.0, 10.0]
MISSING = -9999.0


@dataclass
class CheckResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str = ""
    metrics: dict[str, Any] | None = None


def verify_cli_version(cli: pathlib.Path, expected_version: str) -> str:
    if expected_version not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported DuckDB version {expected_version!r}")
    if not cli.is_file():
        raise FileNotFoundError(f"DuckDB CLI not found: {cli}")
    proc = subprocess.run(
        [str(cli), "-dark-mode", "--version"],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    output = (proc.stdout or proc.stderr).strip()
    m = re.search(r"\bv?(\d+\.\d+\.\d+)\b", output)
    if not m or m.group(1) != expected_version:
        raise ValueError(f"DuckDB CLI version mismatch: expected {expected_version}, got {output!r}")
    return output


def evaluate_fixed_latency_contrast() -> dict[str, Any]:
    """Quickstart fixed-latency contrast: 1 x 2 MiB vs 2 x 128 KiB at 100 MiB/s."""
    mib = 1024 * 1024
    whole_bytes = 2 * mib
    partial_bytes = 256 * 1024
    bw_bps = 100.0 * mib

    def cost_ms(requests: int, wire_bytes: int, latency_ms: float) -> float:
        return requests * latency_ms + (wire_bytes / bw_bps) * 1000.0

    r50_whole = cost_ms(1, whole_bytes, 50.0)
    r50_partial = cost_ms(2, partial_bytes, 50.0)
    r1_whole = cost_ms(1, whole_bytes, 1.0)
    r1_partial = cost_ms(2, partial_bytes, 1.0)

    assert r50_whole < r50_partial  # auto favors whole at 50 ms
    assert r1_partial < r1_whole    # auto favors partial at 1 ms
    assert partial_bytes < whole_bytes  # bandwidth favors partial in both

    return {
        "at_50ms": {
            "whole_ms": r50_whole,
            "partial_ms": r50_partial,
            "auto_winner": "whole",
            "bandwidth_winner": "partial",
        },
        "at_1ms": {
            "whole_ms": r1_whole,
            "partial_ms": r1_partial,
            "auto_winner": "partial",
            "bandwidth_winner": "partial",
        },
    }


def _nearest_index_lowest_tie(axis: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(axis - target)))


def _periodic_nearest_lon(axis: np.ndarray, lon: float) -> int:
    norm = lon % 360.0
    diff = np.abs(((axis - norm + 180.0) % 360.0) - 180.0)
    return int(np.argmin(diff))


def build_synthetic_era5_fixture(output_dir: pathlib.Path) -> dict[str, Any]:
    """Create deterministic local ERA5-layout Zarr v2 Blosc-LZ4 store + independent truth."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(store=output_dir, mode="w", zarr_format=2)
    root.attrs["valid_time_stop"] = "2025-01-01T23:00:00Z"
    root.attrs["valid_time_stop_era5t"] = "2025-01-02T23:00:00Z"

    hours = np.arange(72, dtype=np.int64)
    lats = np.arange(45.0, -46.0, -1.0, dtype=np.float64)   # 91 descending
    lons = np.arange(0.0, 360.0, 1.0, dtype=np.float64)     # 360 ascending [0, 360)
    levels = np.array([1000.0, 850.0, 500.0], dtype=np.float64)

    for name, arr, dims, attrs in (
        ("time", hours, ["time"], {"units": "hours since 2025-01-01 00:00:00", "calendar": "proleptic_gregorian"}),
        ("latitude", lats, ["latitude"], {"units": "degrees_north"}),
        ("longitude", lons, ["longitude"], {"units": "degrees_east"}),
        ("level", levels, ["level"], {"units": "hPa"}),
    ):
        a = root.create_array(
            name,
            shape=arr.shape,
            chunks=arr.shape,
            dtype=arr.dtype,
            compressors=None,
            attributes={**attrs, "_ARRAY_DIMENSIONS": dims},
        )
        a[:] = arr

    comp = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)

    # Surface 3D 2m_temperature
    t_idx = np.arange(len(hours), dtype=np.float32)[:, None, None]
    lat_idx = np.arange(len(lats), dtype=np.float32)[None, :, None]
    lon_idx = np.arange(len(lons), dtype=np.float32)[None, None, :]
    surf_vals = (np.float32(260.0) + t_idx * np.float32(0.25) + lat_idx * np.float32(0.5) + lon_idx * np.float32(0.0625)).astype(np.float32)

    surf_vals[7, 11, 109] = MISSING
    surf_vals[41, 5, 116] = MISSING
    a_surf = root.create_array(
        "2m_temperature",
        shape=surf_vals.shape,
        chunks=(1, len(lats), len(lons)),
        dtype=np.float32,
        compressors=comp,
        fill_value=np.float32(np.nan),
        attributes={"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"], "units": "K", "missing_value": MISSING},
    )
    a_surf[:] = surf_vals

    # Pressure-level 4D temperature
    lvl_idx = np.arange(len(levels), dtype=np.float32)[None, :, None, None]
    pres_vals = (
        np.float32(240.0)
        + np.arange(len(hours), dtype=np.float32)[:, None, None, None] * np.float32(0.25)
        - lvl_idx * np.float32(10.0)
        + np.arange(len(lats), dtype=np.float32)[None, None, :, None] * np.float32(0.5)
        + np.arange(len(lons), dtype=np.float32)[None, None, None, :] * np.float32(0.0625)
    ).astype(np.float32)

    pres_vals[12, 2, 5, 116] = MISSING
    a_pres = root.create_array(
        "temperature",
        shape=pres_vals.shape,
        chunks=(1, len(levels), len(lats), len(lons)),
        dtype=np.float32,
        compressors=comp,
        fill_value=np.float32(np.nan),
        attributes={"_ARRAY_DIMENSIONS": ["time", "level", "latitude", "longitude"], "units": "K", "missing_value": MISSING},
    )
    a_pres[:] = pres_vals

    # Recompute independent truth via zarr-python readback
    grp = zarr.open_group(output_dir, mode="r")
    s_rb = np.asarray(grp["2m_temperature"][:])
    p_rb = np.asarray(grp["temperature"][:])
    lat_rb = np.asarray(grp["latitude"][:])
    lon_rb = np.asarray(grp["longitude"][:])

    loc_indices = [(_nearest_index_lowest_tie(lat_rb, lat), _periodic_nearest_lon(lon_rb, lon)) for lon, lat in TWO_LOCATIONS]
    time_rb = np.asarray(grp["time"][:])
    epoch = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)

    def day(values: np.ndarray, start: int, pressure: bool = False) -> list[dict[str, Any]]:
        rows = []
        for h in range(start, start + 24):
            valid = epoch + dt.timedelta(hours=int(time_rb[h]))
            for point, (la, lo) in enumerate(loc_indices):
                value = float(values[h, la, lo])
                row = dict(point_id=point, time_idx=h, latitude_idx=la, longitude_idx=lo,
                           latitude=float(lat_rb[la]), longitude=float(lon_rb[lo]),
                           valid_us=int(valid.timestamp()) * 1_000_000, preliminary=h >= 24,
                           units="K", value=None if value == MISSING else value)
                if pressure:
                    row.update(level_idx=2, level=float(levels[2]))
                rows.append(row)
        return rows

    west, south, east, north = SEAM_BBOX
    lat_mask = (lat_rb >= south) & (lat_rb <= north)
    lon_mask = (lon_rb >= west) | (lon_rb <= east)
    seam_slice = s_rb[0][np.ix_(lat_mask, lon_mask)]

    # Lowest-index tie check on descending lat [45, 44, ...]: target 34.5 lies exactly between idx 10 (35.0) and idx 11 (34.0) -> idx 10!
    tie_lat_idx = _nearest_index_lowest_tie(lat_rb, 34.5)
    assert tie_lat_idx == 10

    truth = {
        "final_day_48": day(s_rb, 0),
        "provisional_day_48": day(s_rb, 24),
        "pressure_500_48": day(p_rb[:, 2], 0, pressure=True),
        "seam_bbox_h0": {"bbox": SEAM_BBOX, "cell_count": int(seam_slice.size), "sum_value": float(np.sum(seam_slice, dtype=np.float64))},
        "descending_lat_tie": {"target": 34.5, "expected_idx": tie_lat_idx, "expected_lat": float(lat_rb[tie_lat_idx])},
    }
    (output_dir / "era5_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def _fetch_pinned_truth_scalar(obj: PinnedEra5Object) -> dict[str, Any]:
    """Independently decode a pinned ERA5 GCS object strictly outside the DuckDB scan."""
    url = f"{ARCO_ERA5_HTTP_BASE}/{obj.array_path}/{obj.chunk_key}?generation={obj.generation}"
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            assert resp.headers.get("x-goog-generation") == obj.generation, "Wrong GCS truth generation"
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 403, 404, 410, 429) and exc.code < 500:
            raise
        raise SourceUnavailable(f"Pinned {obj.array_path} truth unavailable (HTTP {exc.code})") from exc
    except OSError as exc:
        raise SourceUnavailable(f"Cannot read pinned {obj.array_path} truth ({type(exc).__name__})") from exc
    assert len(raw) == obj.whole_bytes, f"Unexpected size for {url}: {len(raw)} != {obj.whole_bytes}"
    decoded = numcodecs.blosc.decompress(raw)
    arr = np.frombuffer(decoded, dtype="<f4")
    if obj.level_idx is None:
        grid = arr.reshape(1, 721, 1440)
        val = float(grid[0, obj.lat_idx, obj.lon_idx])
        field_sum = float(np.sum(grid, dtype=np.float64))
        field_count = int(grid.size)
    else:
        grid = arr.reshape(1, 37, 721, 1440)
        val = float(grid[0, obj.level_idx, obj.lat_idx, obj.lon_idx])
        field_sum = float(np.sum(grid[0, obj.level_idx], dtype=np.float64))
        field_count = int(grid[0, obj.level_idx].size)
    return {"point_value": val, "field_sum": field_sum, "field_count": field_count}


def _parse_all_json_arrays(stdout: str) -> list[list[dict[str, Any]]]:
    dec = json.JSONDecoder()
    raw = stdout.strip()
    arrays: list[list[dict[str, Any]]] = []
    pos = 0
    while pos < len(raw):
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        if pos >= len(raw):
            break
        val, pos = dec.raw_decode(raw, pos)
        if isinstance(val, list):
            arrays.append(val)
    return arrays


def _parse_last_json_array(stdout: str) -> list[dict[str, Any]]:
    arrays = _parse_all_json_arrays(stdout)
    return arrays[-1] if arrays else []


def run_offline_suite(cli: pathlib.Path, extension: pathlib.Path, fixtures_dir: pathlib.Path) -> list[CheckResult]:
    store_dir = fixtures_dir / "era5_synthetic.zarr"
    truth = build_synthetic_era5_fixture(store_dir)
    results: list[CheckResult] = []

    def check_day(case: str, interval: list[str], *, pressure: bool = False, provisional: bool = False) -> None:
        array = "temperature" if pressure else "2m_temperature"
        sql = f"""
SELECT point_id, time_idx, latitude_idx, longitude_idx, latitude, longitude,
       epoch_us(valid_time) AS valid_us, preliminary, units, value{', level_idx, level' if pressure else ''}
FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '{array}',
    time_range := {interval!r}, locations := {TWO_LOCATIONS!r}
    {', level := 500.0' if pressure else ''}{', allow_preliminary := true' if provisional else ''})
ORDER BY time_idx, point_id;
"""
        proc = cp.run_isolated_duckdb(cli, extension, sql, json_output=True)
        assert proc.returncode == 0, proc.stderr
        rows = _parse_last_json_array(proc.stdout)
        assert len(rows) == len(truth[case]) == 48, (case, len(rows))
        for actual, expected in zip(rows, truth[case]):
            assert actual == expected, (case, actual, expected)

    check_day("final_day_48", FINAL_DAY_RANGE)
    results.append(CheckResult("era5_final_day_48", "passed", "48 matched positions including one SQL NULL"))

    # 2. Provisional day rejected by default, allowed with allow_preliminary := true
    sql_prov_deny = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature',
    time_range := {PROVISIONAL_DAY_RANGE!r},
    locations := {TWO_LOCATIONS!r});
"""
    proc_deny = cp.run_isolated_duckdb(cli, extension, sql_prov_deny)
    if proc_deny.returncode == 0 or "unavailable" not in proc_deny.stderr.lower():
        raise AssertionError(f"Expected unavailable for provisional day, got rc={proc_deny.returncode}: {proc_deny.stderr}")

    check_day("provisional_day_48", PROVISIONAL_DAY_RANGE, provisional=True)
    results.append(CheckResult("era5_provisional_gating", "passed", "rejected by default; 48 preliminary=true when opted in"))

    # 3. Beyond valid_time_stop_era5t always rejected
    sql_beyond = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature',
    time_range := {BEYOND_ERA5T_RANGE!r},
    locations := {TWO_LOCATIONS!r},
    allow_preliminary := true);
"""
    proc_b = cp.run_isolated_duckdb(cli, extension, sql_beyond)
    if proc_b.returncode == 0 or "unavailable" not in proc_b.stderr.lower():
        raise AssertionError(f"Expected unavailable beyond era5t, got rc={proc_b.returncode}: {proc_b.stderr}")
    results.append(CheckResult("era5_beyond_era5t_rejected", "passed", "rejected even with allow_preliminary=true"))

    # 4. Pressure-level selection & surface validation
    check_day("pressure_500_48", FINAL_DAY_RANGE, pressure=True)

    for label, bad_sql in (
        ("missing_level", f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(store_dir)}, 'temperature', time_range := {FINAL_DAY_RANGE!r}, locations := {TWO_LOCATIONS!r});"),
        ("unknown_level", f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(store_dir)}, 'temperature', time_range := {FINAL_DAY_RANGE!r}, locations := {TWO_LOCATIONS!r}, level := 777.0);"),
        ("level_on_surface", f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature', time_range := {FINAL_DAY_RANGE!r}, locations := {TWO_LOCATIONS!r}, level := 500.0);"),
    ):
        p = cp.run_isolated_duckdb(cli, extension, bad_sql)
        if p.returncode == 0 or "invalid_selection" not in p.stderr.lower():
            raise AssertionError(f"{label} expected invalid_selection, got rc={p.returncode}: {p.stderr}")
    results.append(CheckResult("era5_pressure_and_surface_validation", "passed", "level=500 ok; 3 invalid cases rejected"))

    # 5. Descending latitude lowest-index tie check (34.5 -> idx 10, lat 35.0)
    sql_tie = f"""
SELECT latitude_idx, latitude, longitude_idx, longitude
FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature',
    time_range := ['2025-01-01T00:00:00Z', '2025-01-01T01:00:00Z'],
    locations := [[108.9, 34.5]]);
"""
    proc_tie = cp.run_isolated_duckdb(cli, extension, sql_tie, json_output=True)
    assert proc_tie.returncode == 0, proc_tie.stderr
    tie_row = _parse_last_json_array(proc_tie.stdout)[0]
    exp_tie = truth["descending_lat_tie"]
    assert tie_row["latitude_idx"] == exp_tie["expected_idx"], (tie_row, exp_tie)
    assert math.isclose(float(tie_row["latitude"]), exp_tie["expected_lat"], rel_tol=0.0, abs_tol=1e-9), (
        tie_row,
        exp_tie,
    )
    results.append(
        CheckResult(
            "era5_descending_lat_tie",
            "passed",
            f"34.5 resolved to lowest idx={tie_row['latitude_idx']} (lat={tie_row['latitude']})",
        )
    )

    # 6. Seam-crossing bbox
    sql_seam = f"""
SELECT count(*) AS n, sum(value) AS total
FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature',
    time_range := ['2025-01-01T00:00:00Z', '2025-01-01T01:00:00Z'],
    bbox := {SEAM_BBOX!r});
"""
    proc_s = cp.run_isolated_duckdb(cli, extension, sql_seam, json_output=True)
    assert proc_s.returncode == 0, proc_s.stderr
    row = _parse_last_json_array(proc_s.stdout)[0]
    assert row["n"] == truth["seam_bbox_h0"]["cell_count"], row
    assert math.isclose(float(row["total"]), truth["seam_bbox_h0"]["sum_value"], rel_tol=1e-5, abs_tol=1e-4), row
    results.append(CheckResult("era5_seam_crossing_bbox", "passed", f"{row['n']} cells, no duplicates"))

    # Change only the raw, uncompressed coordinate chunk between executions in one connection.
    chunk = (store_dir / "latitude" / "0").resolve()
    original = chunk.read_bytes()
    shifted = (np.frombuffer(original, dtype="<f8") - 0.5).tobytes()
    sql = f"""
PREPARE station AS
SELECT latitude_idx, latitude, value
FROM zarrzuela_scan({cp.sql_quote(store_dir)}, '2m_temperature',
    time_range := ['2025-01-01T00:00:00Z', '2025-01-01T01:00:00Z'],
    locations := [[108.9, 34.3]]);
EXECUTE station;
.shell cp "$SHIFTED_AXIS" "$LATITUDE_CHUNK"
EXECUTE station;
"""
    with tempfile.TemporaryDirectory() as tmp:
        replacement = pathlib.Path(tmp) / "shifted"
        replacement.write_bytes(shifted)
        try:
            proc = cp.run_isolated_duckdb(cli, extension, sql, json_output=True, env={
                "SHIFTED_AXIS": str(replacement), "LATITUDE_CHUNK": str(chunk),
            })
            assert chunk.read_bytes() == shifted, proc.stderr
        finally:
            chunk.write_bytes(original)
    batches = _parse_all_json_arrays(proc.stdout)
    assert batches and batches[0] == [{"latitude_idx": 11, "latitude": 34.0, "value": 272.3125}], proc
    if proc.returncode:
        assert len(batches) == 1 and "source_changed" in proc.stderr.lower(), proc
    else:
        assert batches[1:] == [[{"latitude_idx": 10, "latitude": 34.5, "value": 271.8125}]], batches
    results.append(CheckResult("era5_prepared_coordinate_change", "passed", "No stale coordinate reuse"))

    return results


class SourceUnavailable(Exception):
    """The pinned public source could not be accessed for this attempt."""


def run_online_suite(
    cli: pathlib.Path,
    extension: pathlib.Path,
    *,
    iterations: int = 1,
) -> list[CheckResult]:
    """Execute live SC-003 pinned-object gate against public ARCO ERA5 on GCS."""
    results: list[CheckResult] = []
    for obj in PINNED_OBJECTS:
        truth = _fetch_pinned_truth_scalar(obj)
        pt_slices = (
            f"MAP {{'time': [{obj.time_idx}, {obj.time_idx + 1}], 'latitude': [{obj.lat_idx}, {obj.lat_idx + 1}], 'longitude': [{obj.lon_idx}, {obj.lon_idx + 1}]}}"
            if obj.level_idx is None
            else f"MAP {{'time': [{obj.time_idx}, {obj.time_idx + 1}], 'level': [{obj.level_idx}, {obj.level_idx + 1}], 'latitude': [{obj.lat_idx}, {obj.lat_idx + 1}], 'longitude': [{obj.lon_idx}, {obj.lon_idx + 1}]}}"
        )
        field_slices = (
            f"MAP {{'time': [{obj.time_idx}, {obj.time_idx + 1}], 'latitude': [0, 721], 'longitude': [0, 1440]}}"
            if obj.level_idx is None
            else f"MAP {{'time': [{obj.time_idx}, {obj.time_idx + 1}], 'level': [{obj.level_idx}, {obj.level_idx + 1}], 'latitude': [0, 721], 'longitude': [0, 1440]}}"
        )

        for mode_label, slices_sql, is_point in (
            ("point", pt_slices, True),
            ("field", field_slices, False),
        ):
            for objective in ("bandwidth", "auto"):
                for it in range(iterations):
                    sql = (
                        f"SELECT count(*) AS n, count(value) AS present_n, sum(value::DOUBLE) AS total "
                        f"FROM zarrzuela_scan({cp.sql_quote(ARCO_ERA5_URI)}, {cp.sql_quote(obj.array_path)}, "
                        f"slices := {slices_sql}, objective := {cp.sql_quote(objective)});\n"
                        "SELECT * FROM zarrzuela_reports() LIMIT 1;"
                    )
                    proc = cp.run_isolated_duckdb(cli, extension, sql, json_output=True, timeout=180)
                    if proc.returncode != 0:
                        raise AssertionError(
                            f"Online ERA5 {obj.array_path}/{mode_label}/{objective} iter={it} failed: {proc.stderr}"
                        )
                    arrays = _parse_all_json_arrays(proc.stdout)
                    assert len(arrays) >= 2 and arrays[0] and arrays[-1], (
                        f"Missing scan/report output: {proc.stdout[:300]!r}"
                    )
                    scan_row = arrays[0][0]
                    rep_row = arrays[-1][-1]
                    ev = cp.CacheEvidence.from_report_row(rep_row, source_kind="public_reports")
                    cp.assert_cold_run(ev)

                    assert ev.status == "complete" and ev.objective == objective, ev
                    assert ev.measurement_wire_bytes > 0 and rep_row["strategy"], ev
                    assert math.isfinite(float(rep_row["elapsed_ms"])) and float(rep_row["elapsed_ms"]) >= 0, ev
                    versions = json.loads(rep_row["versions_json"])
                    key = f"{obj.array_path}/{obj.chunk_key}"
                    assert versions.get(key) == obj.generation, (key, obj.generation, versions.get(key))
                    assert scan_row["present_n"] == scan_row["n"], scan_row

                    if is_point:
                        assert scan_row["n"] == 1, scan_row
                        assert float(scan_row["total"]) == truth["point_value"], (
                            scan_row,
                            truth["point_value"],
                        )
                    else:
                        assert scan_row["n"] == truth["field_count"], (scan_row, truth["field_count"])
                        assert math.isclose(float(scan_row["total"]), truth["field_sum"], rel_tol=1e-5, abs_tol=1.0), (
                            scan_row,
                            truth["field_sum"],
                        )

                    ratio = ev.measurement_wire_bytes / obj.whole_bytes
                    if objective == "bandwidth":
                        limit = SC003_POINT_MAX_RATIO if is_point else SC003_FIELD_MAX_RATIO
                        assert ratio <= limit, (
                            f"SC-003 exceeded for {obj.array_path}/{mode_label}: "
                            f"{ev.measurement_wire_bytes}/{obj.whole_bytes} ({ratio:.2%} > {limit:.0%})"
                        )
                    iter_suffix = f"_iter{it}" if iterations > 1 else ""
                    results.append(
                        CheckResult(
                            f"era5_online_{obj.array_path}_{mode_label}_{objective}{iter_suffix}",
                            "passed",
                            f"bytes={ev.measurement_wire_bytes}/{obj.whole_bytes} ({ratio:.2%}), strategy={rep_row.get('strategy')}, elapsed_ms={rep_row.get('elapsed_ms')}",
                            metrics={
                                "iteration": it,
                                "requests": rep_row["requests"],
                                "retries": rep_row["retries"],
                                "truth_bytes": obj.whole_bytes if is_point and objective == "bandwidth" and it == 0 else 0,
                                "measurement_wire_bytes": ev.measurement_wire_bytes,
                                "metadata_bytes": rep_row.get("metadata_bytes"),
                                "index_bytes": rep_row.get("index_bytes"),
                                "payload_bytes": rep_row.get("payload_bytes"),
                                "extra_bytes": rep_row.get("extra_bytes"),
                                "failed_bytes": rep_row.get("failed_bytes"),
                                "whole_bytes": obj.whole_bytes,
                                "ratio": round(ratio, 6),
                                "objective": objective,
                                "strategy": rep_row.get("strategy"),
                                "elapsed_ms": rep_row.get("elapsed_ms"),
                                "first_batch_ms": rep_row.get("first_batch_ms"),
                                "execution_id": ev.execution_id,
                                "decision_reason": ev.decision_reason,
                                "pinned_generation": obj.generation,
                            },
                        )
                    )
    return results


def run_self_test() -> None:
    # 1. Fixed latency contrast math matches quickstart.md
    lat = evaluate_fixed_latency_contrast()
    assert lat["at_50ms"]["whole_ms"] == 70.0 and lat["at_50ms"]["partial_ms"] == 102.5
    assert lat["at_1ms"]["whole_ms"] == 21.0 and lat["at_1ms"]["partial_ms"] == 4.5

    # 2. Warm-cache rejection by cold-run harness
    warm = cp.CacheEvidence.from_report_row(
        cp._make_synthetic_row(metadata_resident_before=1, metadata_hits=1)
    )
    rejected = False
    try:
        cp.assert_cold_run(warm)
    except cp.CacheProtocolViolation:
        rejected = True
    assert rejected, "Expected cold-run harness to reject warm-cache evidence"

    # 3. Synthetic ERA5 fixture generation & independent truth
    with tempfile.TemporaryDirectory(prefix="zarrzuela-era5-test-") as tmp:
        truth = build_synthetic_era5_fixture(pathlib.Path(tmp) / "era5.zarr")
        for case in ("final_day_48", "provisional_day_48", "pressure_500_48"):
            assert len(truth[case]) == 48
            assert sum(row["value"] is None for row in truth[case]) == 1
        assert truth["pressure_500_48"][0]["level"] == 500.0
        assert truth["seam_bbox_h0"]["cell_count"] == 21 * 21  # lat [-10..10] (21) x lon [350..359,0..10] (21)
        assert truth["descending_lat_tie"]["expected_idx"] == 10

    print("era5.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ERA5 offline/online validation suite (T029/T034).")
    parser.add_argument("--duckdb-version", choices=SUPPORTED_VERSIONS, default=None)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=REPO_ROOT / "build" / "fixtures")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--verify-cli-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.duckdb_version:
        parser.error("--duckdb-version is required unless --self-test is passed")
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")

    cli_path = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    ext_path = args.extension or (REPO_ROOT / "build" / args.duckdb_version / "zarrzuela.duckdb_extension")

    banner = None
    gate_status = "passed"
    exit_code = 0
    try:
        banner = verify_cli_version(cli_path, args.duckdb_version)
        if args.verify_cli_only:
            print(f"CLI version verified: {banner}")
            return 0
        if not ext_path.is_file():
            raise FileNotFoundError(f"Staged extension not found: {ext_path}")
        results = (
            run_offline_suite(cli_path, ext_path, args.fixtures_dir)
            if args.mode == "offline"
            else run_online_suite(cli_path, ext_path, iterations=args.iterations)
        )
    except SourceUnavailable as exc:
        gate_status = "outstanding_source"
        exit_code = 2
        results = [CheckResult("era5_online", "skipped", str(exc))]
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        gate_status = "failed"
        exit_code = 1
        results = [CheckResult(f"era5_{args.mode}", "failed", type(exc).__name__)]

    report = {
        "duckdb_version": args.duckdb_version,
        "cli_version_banner": banner,
        "mode": args.mode,
        "gate_status": gate_status,
        "pinned_objects": [asdict(o) for o in PINNED_OBJECTS],
        "results": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.status == "passed"),
        "failed": sum(1 for r in results if r.status == "failed"),
    }
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in results:
        print(f"[{r.status.upper()}] {r.name}: {r.detail}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
