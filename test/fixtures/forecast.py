#!/usr/bin/env python3
"""Deterministic Zarr v3 WeatherNext 3-style forecast & shard edge fixtures (T035).

Generates real Zarr v3 `sharding_indexed` arrays with Zstd + CRC32C using
`zarr-python` + `numpy` independently of Zarrzuela, plus `forecast_truth.json`.

Usage:
    .venv/bin/python test/fixtures/forecast.py --output-dir build/fixtures/wn3 --verify
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import shutil
import struct
import sys
from typing import Any

import numpy as np
import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, ZstdCodec

UINT64_MAX = (1 << 64) - 1

INIT_FULL_ISO = "2026-12-22T00:00:00Z"
INIT_INTERIM_ISO = "2026-12-22T06:00:00Z"
EPOCH_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)

NUM_LEADS_FULL = 360
NUM_LEADS_INTERIM = 96
MAX_LEAD_FULL = 360
MAX_LEAD_INTERIM = 48

# Exact dyadic coordinate axes covering [31.5, 39.5) x [105.5, 111.5) and box [105, 31, 112, 40]
LATS = np.linspace(39.5, 31.0, 18, dtype=np.float64)  # descending, step -0.5
LONS = np.linspace(104.5, 113.0, 18, dtype=np.float64)  # ascending, step +0.5

SHARD_4D = (1, 48, 12, 12)
INNER_4D = (1, 48, 6, 6)

MAP_BOX = (105.0, 31.0, 112.0, 40.0)  # west, south, east, north
MAP_LEAD_HOURS = 24


def _iso_to_epoch_hours(iso: str) -> int:
    parsed = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    delta = parsed - EPOCH_UTC
    assert delta.seconds % 3600 == 0 and delta.microseconds == 0
    return int(delta.total_seconds() // 3600)


def _shard_codec(inner_shape: tuple[int, ...], *, index_location: str = "end") -> ShardingCodec:
    return ShardingCodec(
        chunk_shape=inner_shape,
        codecs=[BytesCodec(endian="little"), ZstdCodec(level=3)],
        index_codecs=[BytesCodec(endian="little"), Crc32cCodec()],
        index_location=index_location,
    )


def _parse_shard_index_entries(
    shard_path: pathlib.Path,
    inner_grid: tuple[int, ...],
    *,
    index_location: str,
) -> tuple[list[tuple[int, int]], int]:
    """Read raw (offset, nbytes) uint64 pairs and trailing CRC32C from a shard file."""
    count = math.prod(inner_grid)
    index_bytes = count * 16 + 4
    raw = shard_path.read_bytes()
    assert len(raw) >= index_bytes, f"Shard too small: {shard_path} ({len(raw)} < {index_bytes})"
    idx_slice = raw[:index_bytes] if index_location == "start" else raw[-index_bytes:]
    pairs = list(struct.iter_unpack("<QQ", idx_slice[:-4]))
    crc_val = struct.unpack("<I", idx_slice[-4:])[0]
    assert len(pairs) == count
    return pairs, crc_val


def _make_mean_values(init_idx: int, num_leads: int) -> np.ndarray:
    """Exact dyadic float32 values: 250 + init*10 + lead*0.25 + lat*0.5 + lon*0.125."""
    leads = np.arange(1, num_leads + 1, dtype=np.float32)[:, None, None]
    lat_i = np.arange(len(LATS), dtype=np.float32)[None, :, None]
    lon_i = np.arange(len(LONS), dtype=np.float32)[None, None, :]
    return (
        np.float32(250.0)
        + np.float32(init_idx * 10.0)
        + leads * np.float32(0.25)
        + lat_i * np.float32(0.5)
        + lon_i * np.float32(0.125)
    ).astype(np.float32)


def _make_std_values(num_leads: int) -> np.ndarray:
    leads = np.arange(1, num_leads + 1, dtype=np.float32)[:, None, None]
    lat_i = np.arange(len(LATS), dtype=np.float32)[None, :, None]
    lon_i = np.arange(len(LONS), dtype=np.float32)[None, None, :]
    return (
        np.float32(1.0)
        + leads * np.float32(0.0625)
        + lat_i * np.float32(0.125)
        + lon_i * np.float32(0.03125)
    ).astype(np.float32)


def _write_coords(
    grp: zarr.Group,
    init_isos: list[str],
    num_leads: int,
    *,
    is_processed: list[bool],
    max_lead_hours: list[int],
) -> None:
    init_hours = np.array([_iso_to_epoch_hours(s) for s in init_isos], dtype=np.int64)
    arr_init = grp.create_array(
        "init_time",
        shape=init_hours.shape,
        chunks=init_hours.shape,
        dtype=np.int64,
        dimension_names=("init_time",),
        attributes={
            "units": "hours since 1970-01-01T00:00:00Z",
            "calendar": "proleptic_gregorian",
            "iso_values": init_isos,
        },
        compressors=None,
    )
    arr_init[:] = init_hours

    leads = np.arange(1, num_leads + 1, dtype=np.int64)
    arr_lead = grp.create_array(
        "prediction_timedelta",
        shape=leads.shape,
        chunks=leads.shape,
        dtype=np.int64,
        dimension_names=("prediction_timedelta",),
        attributes={"units": "hours"},
        compressors=None,
    )
    arr_lead[:] = leads

    arr_lat = grp.create_array(
        "lat",
        shape=LATS.shape,
        chunks=LATS.shape,
        dtype=np.float64,
        dimension_names=("lat",),
        attributes={"units": "degrees_north"},
        compressors=None,
    )
    arr_lat[:] = LATS

    arr_lon = grp.create_array(
        "lon",
        shape=LONS.shape,
        chunks=LONS.shape,
        dtype=np.float64,
        dimension_names=("lon",),
        attributes={"units": "degrees_east"},
        compressors=None,
    )
    arr_lon[:] = LONS

    arr_proc = grp.create_array(
        "is_processed",
        shape=(len(is_processed),),
        chunks=(len(is_processed),),
        dtype=np.bool_,
        dimension_names=("init_time",),
        compressors=None,
    )
    arr_proc[:] = np.array(is_processed, dtype=np.bool_)

    arr_max_lead = grp.create_array(
        "max_lead_hours",
        shape=(len(max_lead_hours),),
        chunks=(len(max_lead_hours),),
        dtype=np.int64,
        dimension_names=("init_time",),
        attributes={"units": "hours"},
        compressors=None,
    )
    arr_max_lead[:] = np.array(max_lead_hours, dtype=np.int64)


def _nearest_index_lowest_tie(axis: np.ndarray, target: float) -> int:
    """Nearest coordinate index resolving exact ties to the lowest source index."""
    diffs = np.abs(axis - target)
    return int(np.argmin(diffs))


def _draw_seed42_stations() -> list[dict[str, Any]]:
    """Reproduce OmO/quickstart seed-42 station draw: 50 lats then 50 lons, lon-first."""
    rng = np.random.default_rng(42)
    lats = rng.uniform(31.5, 39.5, size=50)
    lons = rng.uniform(105.5, 111.5, size=50)
    stations: list[dict[str, Any]] = []
    for pid, (lat, lon) in enumerate(zip(lats, lons)):
        lat_f = float(lat)
        lon_f = float(lon)
        lat_i = _nearest_index_lowest_tie(LATS, lat_f)
        lon_i = _nearest_index_lowest_tie(LONS, lon_f)
        stations.append(
            {
                "point_id": pid,
                "longitude": lon_f,
                "latitude": lat_f,
                "lat_idx": lat_i,
                "lon_idx": lon_i,
                "matched_lat": float(LATS[lat_i]),
                "matched_lon": float(LONS[lon_i]),
            }
        )
    return stations


def generate_all(output_dir: pathlib.Path) -> dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(store=output_dir, mode="w", zarr_format=3)
    root.attrs["product"] = "synthetic-weathernext3-canonical-statistics"

    # ------------------------------------------------------------------
    # 1. Published full group: res_0p1
    #    init 0: 2026-12-22T00:00:00Z (processed, max_lead_hours=360)
    #    init 1: 2026-12-22T06:00:00Z (processed, max_lead_hours=48)
    # ------------------------------------------------------------------
    g_full = root.create_group(
        "res_0p1",
        attributes={
            "is_processed": True,
            "resolution_deg": 0.1,
            "max_lead_hours": MAX_LEAD_FULL,
            "source": "synthetic-wn3",
        },
    )
    _write_coords(
        g_full,
        [INIT_FULL_ISO, INIT_INTERIM_ISO],
        NUM_LEADS_FULL,
        is_processed=[True, True],
        max_lead_hours=[MAX_LEAD_FULL, MAX_LEAD_INTERIM],
    )

    arr_mean = g_full.create_array(
        "temperature_2m_mean",
        shape=(2, NUM_LEADS_FULL, len(LATS), len(LONS)),
        chunks=SHARD_4D,
        dtype=np.float32,
        serializer=_shard_codec(INNER_4D, index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("init_time", "prediction_timedelta", "lat", "lon"),
        attributes={"units": "K", "statistic": "mean", "long_name": "2m temperature mean"},
    )
    full_vals = _make_mean_values(0, NUM_LEADS_FULL)
    # Leave inner tile (lat 6..12, lon 6..12) inside shard (0, 7, 0, 0) all-NaN
    # so the shard index contains a real empty inner slot pair (UINT64_MAX, UINT64_MAX).
    full_vals[336:, 6:12, 6:12] = np.float32(np.nan)
    arr_mean[0, :, :, :] = full_vals

    # Interim run inside res_0p1: only leads 1..=48 populated
    interim_vals = _make_mean_values(1, MAX_LEAD_INTERIM)
    arr_mean[1, :MAX_LEAD_INTERIM, :, :] = interim_vals

    # Second statistic array to verify statistic retention
    arr_std = g_full.create_array(
        "temperature_2m_std",
        shape=(2, NUM_LEADS_FULL, len(LATS), len(LONS)),
        chunks=SHARD_4D,
        dtype=np.float32,
        serializer=_shard_codec(INNER_4D, index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("init_time", "prediction_timedelta", "lat", "lon"),
        attributes={"units": "K", "statistic": "std", "long_name": "2m temperature std"},
    )
    arr_std[0, :96, :, :] = _make_std_values(96)

    # ------------------------------------------------------------------
    # 2. Interim 48-hour group: res_0p1_interim
    #    Array length 96 with max_lead_hours=48 so lead 49 triggers 'unavailable'
    # ------------------------------------------------------------------
    g_interim = root.create_group(
        "res_0p1_interim",
        attributes={
            "is_processed": True,
            "resolution_deg": 0.1,
            "max_lead_hours": MAX_LEAD_INTERIM,
            "source": "synthetic-wn3",
        },
    )
    _write_coords(
        g_interim,
        [INIT_INTERIM_ISO],
        NUM_LEADS_INTERIM,
        is_processed=[True],
        max_lead_hours=[MAX_LEAD_INTERIM],
    )
    arr_int_mean = g_interim.create_array(
        "temperature_2m_mean",
        shape=(1, NUM_LEADS_INTERIM, len(LATS), len(LONS)),
        chunks=SHARD_4D,
        dtype=np.float32,
        serializer=_shard_codec(INNER_4D, index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("init_time", "prediction_timedelta", "lat", "lon"),
        attributes={"units": "K", "statistic": "mean", "long_name": "2m temperature mean (interim 48h)"},
    )
    arr_int_mean[0, :MAX_LEAD_INTERIM, :, :] = interim_vals

    # ------------------------------------------------------------------
    # 3. Unpublished sibling group: res_0p05
    # ------------------------------------------------------------------
    g_unpub = root.create_group(
        "res_0p05",
        attributes={
            "is_processed": False,
            "resolution_deg": 0.05,
            "max_lead_hours": 0,
            "source": "synthetic-wn3",
        },
    )
    _write_coords(
        g_unpub,
        [INIT_FULL_ISO],
        48,
        is_processed=[False],
        max_lead_hours=[0],
    )
    arr_unpub = g_unpub.create_array(
        "temperature_2m_mean",
        shape=(1, 48, 6, 6),
        chunks=(1, 48, 6, 6),
        dtype=np.float32,
        serializer=_shard_codec((1, 48, 3, 3), index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("init_time", "prediction_timedelta", "lat", "lon"),
        attributes={"units": "K", "statistic": "mean", "long_name": "unpublished 0.05 deg forecast"},
    )
    # Write a real shard so only publication metadata blocks access
    arr_unpub[0, :, :, :] = np.float32(999.0)

    # ------------------------------------------------------------------
    # 4. Dedicated shard codec edge-case group: shard_edges
    # ------------------------------------------------------------------
    g_edges = root.create_group("shard_edges", attributes={"purpose": "codec-edge-cases"})

    base_10 = np.arange(100, dtype=np.float32).reshape(10, 10)
    base_10[3:6, 3:6] = np.float32(np.nan)  # inner tile (1, 1) of shard (0, 0) is empty fill

    for name, loc in (("index_at_start", "start"), ("index_at_end_empty_slot", "end")):
        arr = g_edges.create_array(
            name,
            shape=(10, 10),
            chunks=(6, 6),  # padded non-divisible edge (10 vs 6)
            dtype=np.float32,
            serializer=_shard_codec((3, 3), index_location=loc),
            compressors=None,
            fill_value=np.float32(np.nan),
            dimension_names=("lat", "lon"),
            attributes={"units": "K", "index_location": loc},
        )
        arr[:] = base_10

    # Corrupt CRC32C shard fixture: flip 1 bit in the trailing CRC32C bytes
    arr_corrupt = g_edges.create_array(
        "corrupt_crc_shard",
        shape=(6, 6),
        chunks=(6, 6),
        dtype=np.float32,
        serializer=_shard_codec((3, 3), index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("lat", "lon"),
        attributes={"units": "K"},
    )
    arr_corrupt[:] = np.arange(36, dtype=np.float32).reshape(6, 6)
    corrupt_shard_file = output_dir / "shard_edges" / "corrupt_crc_shard" / "c" / "0" / "0"
    buf = bytearray(corrupt_shard_file.read_bytes())
    buf[-1] ^= 0x01
    corrupt_shard_file.write_bytes(bytes(buf))

    # Absent expected shard fixture: shard c/0/0/0 present, shard c/1/0/0 deleted
    arr_absent = g_edges.create_array(
        "absent_target_shard",
        shape=(2, 6, 6),
        chunks=(1, 6, 6),
        dtype=np.float32,
        serializer=_shard_codec((1, 3, 3), index_location="end"),
        compressors=None,
        fill_value=np.float32(np.nan),
        dimension_names=("init_time", "lat", "lon"),
        attributes={"is_processed": True, "max_lead_hours": 48, "units": "K"},
    )
    arr_absent[:] = np.arange(72, dtype=np.float32).reshape(2, 6, 6)
    absent_shard_file = output_dir / "shard_edges" / "absent_target_shard" / "c" / "1" / "0" / "0"
    assert absent_shard_file.is_file()
    absent_shard_file.unlink()

    truth = compute_truth(output_dir)
    (output_dir / "forecast_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def compute_truth(output_dir: pathlib.Path) -> dict[str, Any]:
    root = zarr.open_group(output_dir, mode="r")
    g_full = root["res_0p1"]
    mean_arr = np.asarray(g_full["temperature_2m_mean"][0, :, :, :])
    std_arr = np.asarray(g_full["temperature_2m_std"][0, :96, :, :])
    lats = np.asarray(g_full["lat"][:])
    lons = np.asarray(g_full["lon"][:])

    stations = _draw_seed42_stations()
    s0 = stations[0]

    # Lead 48 (index 47, shard 0) and lead 49 (index 48, shard 1)
    lead48_49 = [
        {
            "lead_hours": lh,
            "lead_idx": lh - 1,
            "lead_shard": (lh - 1) // 48,
            "station_point_id": s0["point_id"],
            "lat_idx": s0["lat_idx"],
            "lon_idx": s0["lon_idx"],
            "temperature_2m_mean": float(mean_arr[lh - 1, s0["lat_idx"], s0["lon_idx"]]),
            "temperature_2m_std": float(std_arr[lh - 1, s0["lat_idx"], s0["lon_idx"]]),
        }
        for lh in (48, 49)
    ]

    # Full 50 x 360 station series checksum (skip NaN in empty inner tile if any station hits it)
    series_vals = np.array(
        [mean_arr[:, st["lat_idx"], st["lon_idx"]] for st in stations],
        dtype=np.float64,
    )
    valid_mask = ~np.isnan(series_vals)

    # Box [105, 31, 112, 40] at lead 24 (index 23)
    west, south, east, north = MAP_BOX
    lat_mask = (lats >= south) & (lats <= north)
    lon_mask = (lons >= west) & (lons <= east)
    box_slice = mean_arr[MAP_LEAD_HOURS - 1][np.ix_(lat_mask, lon_mask)]

    # Shard edge arrays (corrupt_crc_shard intentionally excluded from successful read)
    edge_start = np.asarray(root["shard_edges"]["index_at_start"][:])
    edge_end = np.asarray(root["shard_edges"]["index_at_end_empty_slot"][:])
    assert np.array_equal(np.nan_to_num(edge_start, nan=-1.0), np.nan_to_num(edge_end, nan=-1.0))

    start_pairs, _ = _parse_shard_index_entries(
        output_dir / "shard_edges" / "index_at_start" / "c" / "0" / "0",
        (2, 2),
        index_location="start",
    )
    end_pairs, _ = _parse_shard_index_entries(
        output_dir / "shard_edges" / "index_at_end_empty_slot" / "c" / "0" / "0",
        (2, 2),
        index_location="end",
    )
    full_tail_pairs, _ = _parse_shard_index_entries(
        output_dir / "res_0p1" / "temperature_2m_mean" / "c" / "0" / "7" / "0" / "0",
        (1, 1, 2, 2),
        index_location="end",
    )

    return {
        "schema_version": 1,
        "groups": {
            "published_full": "res_0p1",
            "interim_48h": "res_0p1_interim",
            "unpublished": "res_0p05",
            "shard_edges": "shard_edges",
        },
        "init_times": {
            "full": INIT_FULL_ISO,
            "interim": INIT_INTERIM_ISO,
            "full_epoch_hours": _iso_to_epoch_hours(INIT_FULL_ISO),
            "interim_epoch_hours": _iso_to_epoch_hours(INIT_INTERIM_ISO),
        },
        "axes": {
            "lat_len": len(lats),
            "lon_len": len(lons),
            "lat_descending": bool(np.all(np.diff(lats) < 0)),
            "lon_ascending": bool(np.all(np.diff(lons) > 0)),
            "leads_full": NUM_LEADS_FULL,
            "leads_interim_array": NUM_LEADS_INTERIM,
            "max_lead_full": MAX_LEAD_FULL,
            "max_lead_interim": MAX_LEAD_INTERIM,
            "shard_shape_4d": list(SHARD_4D),
            "inner_shape_4d": list(INNER_4D),
        },
        "stations_seed42": stations,
        "station_series_50x360": {
            "positions": int(series_vals.size),
            "non_null_positions": int(valid_mask.sum()),
            "null_positions": int((~valid_mask).sum()),
            "sum_non_null": float(series_vals[valid_mask].sum()),
        },
        "lead_48_49_boundary": lead48_49,
        "map_lead24_box": {
            "bbox": list(MAP_BOX),
            "lead_hours": MAP_LEAD_HOURS,
            "cell_count": int(box_slice.size),
            "non_null_count": int((~np.isnan(box_slice)).sum()),
            "sum_value": float(np.nansum(box_slice, dtype=np.float64)),
        },
        "shard_edges": {
            "index_at_start_empty_slots": [i for i, p in enumerate(start_pairs) if p == (UINT64_MAX, UINT64_MAX)],
            "index_at_end_empty_slots": [i for i, p in enumerate(end_pairs) if p == (UINT64_MAX, UINT64_MAX)],
            "res_0p1_tail_empty_slots": [i for i, p in enumerate(full_tail_pairs) if p == (UINT64_MAX, UINT64_MAX)],
            "edge_valid_sum": float(np.nansum(edge_start, dtype=np.float64)),
            "edge_nan_count": int(np.isnan(edge_start).sum()),
            "corrupt_crc_path": "shard_edges/corrupt_crc_shard/c/0/0",
            "absent_shard_path": "shard_edges/absent_target_shard/c/1/0/0",
        },
    }


def verify_fixtures(output_dir: pathlib.Path) -> None:
    truth = json.loads((output_dir / "forecast_truth.json").read_text(encoding="utf-8"))
    recomputed = compute_truth(output_dir)
    assert recomputed == truth, "forecast_truth.json does not match recomputed truth"

    root = zarr.open_group(output_dir, mode="r")

    # 1. Verify publication flags & horizons
    assert dict(root["res_0p1"].attrs)["is_processed"] is True
    assert list(np.asarray(root["res_0p1"]["is_processed"][:])) == [True, True]
    assert list(np.asarray(root["res_0p1"]["max_lead_hours"][:])) == [360, 48]
    assert dict(root["res_0p1_interim"].attrs)["max_lead_hours"] == 48
    assert dict(root["res_0p05"].attrs)["is_processed"] is False
    assert list(np.asarray(root["res_0p05"]["is_processed"][:])) == [False]

    # 2. Verify shard index locations in zarr.json metadata
    start_meta = json.loads((output_dir / "shard_edges" / "index_at_start" / "zarr.json").read_text())
    end_meta = json.loads((output_dir / "shard_edges" / "index_at_end_empty_slot" / "zarr.json").read_text())
    assert start_meta["codecs"][0]["configuration"]["index_location"] == "start"
    assert end_meta["codecs"][0]["configuration"]["index_location"] == "end"

    # 3. Verify real empty inner slots (UINT64_MAX, UINT64_MAX) exist in shard binary indices
    assert truth["shard_edges"]["index_at_start_empty_slots"], "Missing empty inner slot in index_at_start"
    assert truth["shard_edges"]["index_at_end_empty_slots"], "Missing empty inner slot in index_at_end_empty_slot"
    assert truth["shard_edges"]["res_0p1_tail_empty_slots"], "Missing empty inner slot in res_0p1 tail shard"

    # 4. Verify corrupt CRC32C shard actually fails open/read
    failed_crc = False
    try:
        _ = np.asarray(root["shard_edges"]["corrupt_crc_shard"][:])
    except Exception:
        failed_crc = True
    assert failed_crc, "Expected corrupt_crc_shard read to fail CRC32C check"

    # 5. Verify absent shard is missing on disk while sibling shard is present
    assert (output_dir / "shard_edges" / "absent_target_shard" / "c" / "0" / "0" / "0").is_file()
    assert not (output_dir / "shard_edges" / "absent_target_shard" / "c" / "1" / "0" / "0").exists()

    # 6. Verify lead 48 and 49 cross shard boundary 0 -> 1
    b = truth["lead_48_49_boundary"]
    assert b[0]["lead_hours"] == 48 and b[0]["lead_shard"] == 0
    assert b[1]["lead_hours"] == 49 and b[1]["lead_shard"] == 1
    assert b[0]["temperature_2m_mean"] != b[1]["temperature_2m_mean"]

    # 7. Verify station series has exactly 50 * 360 = 18000 positions
    assert truth["station_series_50x360"]["positions"] == 18000
    assert truth["axes"]["lat_descending"] is True
    assert truth["axes"]["lon_ascending"] is True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate WeatherNext 3-style Zarr v3 shard fixtures.")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("build/fixtures/wn3"),
        help="Destination directory (default: build/fixtures/wn3)",
    )
    parser.add_argument("--verify", action="store_true", help="Verify generated fixtures and truth JSON.")
    args = parser.parse_args(argv)

    truth = generate_all(args.output_dir)
    if args.verify:
        verify_fixtures(args.output_dir)

    print(
        f"Generated WN3 fixtures in {args.output_dir}: "
        f"groups={list(truth['groups'].values())}, "
        f"stations={truth['station_series_50x360']['positions']}, "
        f"box_cells={truth['map_lead24_box']['cell_count']}, "
        f"empty_slots(start={truth['shard_edges']['index_at_start_empty_slots']}, "
        f"end={truth['shard_edges']['index_at_end_empty_slots']}, "
        f"tail={truth['shard_edges']['res_0p1_tail_empty_slots']})"
    )
    if args.verify:
        print("Verification PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
