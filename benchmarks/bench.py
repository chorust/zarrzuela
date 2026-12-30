#!/usr/bin/env python3
"""Reproducible matched-selection benchmark suite for Zarrzuela.

Compares up to four backends on identical selections with numeric correctness
verification against independent NumPy ground truth:
  - zarrzuela      : DuckDB 2.0 + zarrzuela.duckdb_extension
  - community_zarr : DuckDB 2.0 + DuckDB Community `zarr` extension
  - xarray_zarr    : Python xarray + zarr (eager, chunks=None)
  - xarray_dask    : Python xarray + dask (chunked, chunks={})

Covers five workload families:
  1. single_station_timeseries : 1 station across the time axis
  2. paired_100_stations       : 100 discrete stations across multiple steps
  3. regional_box              : spatial bounding box across multiple steps
  4. global_single_field       : 1 full global spatial field
  5. wn3_forecast              : sharded forecast points (cold vs warm cache)

Profiles:
  - local       : fast, deterministic local Zarr v2/v3 fixtures (no network)
  - online-era5 : public ARCO ERA5 on GCS (no credentials; bounded default hours)
  - online-wn3  : WeatherNext 3 on GCS (requires approved user ADC)
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNTIME_MANIFEST = REPO_ROOT / "scripts" / "duckdb-runtimes.json"

ARCO_ERA5_URI = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WN3_URI = "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr"
WN3_ARRAY = "res_0p1/temperature_2m_mean"
WN3_INIT_DEFAULT = "2026-12-22T00:00:00Z"

ALL_BACKENDS = ("zarrzuela", "community_zarr", "xarray_zarr", "xarray_dask")
ALL_WORKLOADS = (
    "single_station_timeseries",
    "paired_100_stations",
    "regional_box",
    "global_single_field",
    "wn3_forecast",
)


def sql_quote(value: str | pathlib.Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def nearest_rank_percentile(samples: list[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    rank = max(1, min(len(ordered), math.ceil((pct / 100.0) * len(ordered))))
    val = ordered[rank - 1]
    return None if math.isinf(val) else round(val, 3)


def summarize_latency(samples_ms: list[float]) -> dict[str, float | None]:
    finite = [s for s in samples_ms if not math.isinf(s)]
    if not finite:
        return {"min": None, "p50": None, "p95": None, "max": None}
    return {
        "min": round(min(finite), 3),
        "p50": nearest_rank_percentile(samples_ms, 50.0),
        "p95": nearest_rank_percentile(samples_ms, 95.0),
        "max": round(max(finite), 3),
    }


def detect_duckdb_platform() -> str:
    os_name = platform.system().lower()
    mach = platform.machine().lower()
    os_prefix = {"linux": "linux", "darwin": "osx"}.get(os_name, os_name)
    arch = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "amd64", "amd64": "amd64"}.get(mach, mach)
    return f"{os_prefix}_{arch}"


def collect_host_info() -> dict[str, Any]:
    mem_bytes = None
    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "duckdb_platform": detect_duckdb_platform(),
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem_bytes,
        "python": platform.python_version(),
    }


def collect_package_versions(python_exe: pathlib.Path) -> dict[str, str | None]:
    code = (
        "import importlib.metadata as m, json\n"
        "out = {}\n"
        "for p in ('numpy','zarr','xarray','dask','gcsfs','fsspec','numcodecs'):\n"
        "    try: out[p] = m.version(p)\n"
        "    except m.PackageNotFoundError: out[p] = None\n"
        "print(json.dumps(out))\n"
    )
    try:
        raw = subprocess.check_output([str(python_exe), "-c", code], text=True, timeout=30)
        return json.loads(raw)
    except Exception:
        return {}


def _adc_configured() -> bool:
    env_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env_path and pathlib.Path(env_path).is_file():
        return True
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg and (pathlib.Path(xdg) / "gcloud" / "application_default_credentials.json").is_file():
        return True
    home = os.environ.get("HOME")
    if home and (pathlib.Path(home) / ".config" / "gcloud" / "application_default_credentials.json").is_file():
        return True
    return False


def _run_with_peak_rss(
    cmd: list[str],
    *,
    stdin_text: str | None = None,
    timeout: int = 300,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, int | None]:
    """Run a child process and measure wall time + exact per-process peak RSS."""
    time_bin = pathlib.Path("/usr/bin/time")
    use_gnu = False
    use_bsd = False
    if time_bin.is_file():
        if platform.system() == "Linux":
            use_gnu = True
        elif platform.system() == "Darwin":
            use_bsd = True

    run_cmd = cmd
    rss_file: pathlib.Path | None = None
    if use_gnu:
        fd, tmp = tempfile.mkstemp(prefix="zz-rss-", suffix=".txt")
        os.close(fd)
        rss_file = pathlib.Path(tmp)
        run_cmd = [str(time_bin), "-v", "-o", str(rss_file)] + cmd
    elif use_bsd:
        run_cmd = [str(time_bin), "-l"] + cmd

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            run_cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rss_file is not None:
            rss_file.unlink(missing_ok=True)
        return 124, "", f"timed out after {timeout}s", elapsed_ms, None

    peak_rss: int | None = None
    stderr = proc.stderr or ""
    if use_gnu and rss_file is not None:
        try:
            txt = rss_file.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
            if m:
                peak_rss = int(m.group(1)) * 1024
        finally:
            rss_file.unlink(missing_ok=True)
    elif use_bsd:
        m = re.search(r"(\d+)\s+maximum resident set size", stderr)
        if m:
            peak_rss = int(m.group(1))

    return proc.returncode, proc.stdout or "", stderr, elapsed_ms, peak_rss


def _parse_json_arrays(stdout: str) -> list[list[dict[str, Any]]]:
    dec = json.JSONDecoder()
    arrays: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(stdout)
    while idx < n:
        while idx < n and stdout[idx] != "[":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(stdout, idx)
            if isinstance(obj, list):
                arrays.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx += 1
    return arrays


def probe_community_zarr(cli: pathlib.Path) -> dict[str, Any]:
    sql = (
        "SELECT installed, extension_version FROM duckdb_extensions() "
        "WHERE extension_name = 'zarr';\n"
    )
    rc, out, err, _, _ = _run_with_peak_rss(
        [str(cli), "-init", "/dev/null", "-batch", "-bail", "-json"],
        stdin_text=sql,
        timeout=30,
    )
    if rc != 0:
        return {"available": False, "version": None, "reason": err.strip() or f"exit {rc}"}
    arrays = _parse_json_arrays(out)
    if arrays and arrays[0] and arrays[0][0].get("installed"):
        return {
            "available": True,
            "version": arrays[0][0].get("extension_version") or "installed",
            "reason": "installed",
        }
    return {"available": False, "version": None, "reason": "community zarr extension not installed"}


@dataclasses.dataclass
class BenchResult:
    workload: str
    profile: str
    cache_state: str
    backend: str
    status: str  # passed | failed | unsupported | unavailable
    iterations: int = 0
    succeeded: int = 0
    row_count: int | None = None
    correctness_ok: bool | None = None
    latency_ms: dict[str, float | None] = dataclasses.field(
        default_factory=lambda: {"min": None, "p50": None, "p95": None, "max": None}
    )
    engine_latency_ms: dict[str, float | None] = dataclasses.field(
        default_factory=lambda: {"min": None, "p50": None, "p95": None, "max": None}
    )
    peak_rss_bytes: int | None = None
    engine_peak_bytes: int | None = None
    requests: int | None = None
    wire_bytes: int | None = None
    measurement_wire_bytes: int | None = None
    unique_decodes: int | None = None
    strategy: str | None = None
    cache_evidence: dict[str, Any] | None = None
    throughput_cells_per_s: float | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Local fixture generation (deterministic, Zarr v2 + sharded Zarr v3)
# ---------------------------------------------------------------------------

def ensure_local_fixtures(fixture_dir: pathlib.Path) -> dict[str, Any]:
    """Create deterministic local fixtures mimicking ERA5 (v2) and WN3 (sharded v3)."""
    import numcodecs
    import numpy as np
    import zarr

    fixture_dir.mkdir(parents=True, exist_ok=True)
    meta_path = fixture_dir / "manifest.json"
    era5_dir = fixture_dir / "era5_mini.zarr"
    wn3_dir = fixture_dir / "wn3_mini.zarr"

    if meta_path.is_file() and era5_dir.is_dir() and wn3_dir.is_dir():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("schema_version") == 2:
            return existing

    # 1. ERA5-like Zarr v2 store: (time=180, lat=90, lon=180), chunks=(1, 90, 180), Blosc LZ4
    # 180 chunks x ~64 KB uncompressed = ~11.6 MB raw; fast to build & scan, realistic chunk layout.
    if era5_dir.exists():
        shutil.rmtree(era5_dir)
    nt, nlat, nlon = 180, 90, 180
    rng = np.random.default_rng(20250101)
    base_lat = np.linspace(89.0, -89.0, nlat, dtype=np.float32)
    base_lon = np.linspace(0.0, 358.0, nlon, dtype=np.float32)
    # Smooth deterministic synthetic 2m temperature field (Kelvin) + small noise
    lat_rad = np.deg2rad(base_lat)[:, None]
    lon_rad = np.deg2rad(base_lon)[None, :]
    spatial = (288.0 - 25.0 * np.abs(np.sin(lat_rad)) + 4.0 * np.cos(lon_rad)).astype(np.float32)
    t_wave = (5.0 * np.sin(np.linspace(0.0, 12.0 * np.pi, nt, dtype=np.float32)))[:, None, None]
    temp = (spatial[None, :, :] + t_wave + rng.normal(0.0, 0.25, size=(nt, nlat, nlon)).astype(np.float32)).astype(np.float32)

    root_v2 = zarr.open_group(str(era5_dir), mode="w", zarr_format=2)
    blosc_lz4 = numcodecs.Blosc(cname="lz4", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    arr_temp = root_v2.create_array(
        "temperature",
        data=temp,
        chunks=(1, nlat, nlon),
        compressors=blosc_lz4,
        fill_value=np.float32(np.nan),
    )
    arr_temp.attrs["_ARRAY_DIMENSIONS"] = ["time", "lat", "lon"]
    arr_temp.attrs["units"] = "K"

    arr_t = root_v2.create_array("time", data=np.arange(nt, dtype=np.int64), chunks=(nt,))
    arr_t.attrs["_ARRAY_DIMENSIONS"] = ["time"]
    arr_la = root_v2.create_array("lat", data=base_lat, chunks=(nlat,))
    arr_la.attrs["_ARRAY_DIMENSIONS"] = ["lat"]
    arr_lo = root_v2.create_array("lon", data=base_lon, chunks=(nlon,))
    arr_lo.attrs["_ARRAY_DIMENSIONS"] = ["lon"]
    zarr.consolidate_metadata(str(era5_dir))

    # 2. WN3-like sharded Zarr v3 store: (lead_hours=48, lat=60, lon=80),
    #    shard=(24, 30, 40), inner_chunk=(12, 15, 20)
    if wn3_dir.exists():
        shutil.rmtree(wn3_dir)
    nlead, wlat, wlon = 48, 60, 80
    rng_w = np.random.default_rng(42)
    wn3_data = (275.0 + rng_w.normal(0.0, 6.0, size=(nlead, wlat, wlon))).astype(np.float32)
    root_v3 = zarr.open_group(str(wn3_dir), mode="w", zarr_format=3)
    arr_w = root_v3.create_array(
        "temperature_2m_mean",
        data=wn3_data,
        shards=(24, 30, 40),
        chunks=(12, 15, 20),
        dimension_names=["lead_hours", "lat", "lon"],
        fill_value=np.float32(np.nan),
    )
    arr_w.attrs["units"] = "K"
    root_v3.create_array(
        "lead_hours",
        data=np.arange(1, nlead + 1, dtype=np.int64),
        chunks=(nlead,),
        dimension_names=["lead_hours"],
    )
    # Use exact binary float32 steps (0.125 deg) so SQL coordinate equality has zero rounding error.
    wn3_lat = (31.0 + 0.125 * np.arange(wlat, dtype=np.float32)).astype(np.float32)
    wn3_lon = (105.0 + 0.125 * np.arange(wlon, dtype=np.float32)).astype(np.float32)
    root_v3.create_array(
        "lat",
        data=wn3_lat,
        chunks=(wlat,),
        dimension_names=["lat"],
    )
    root_v3.create_array(
        "lon",
        data=wn3_lon,
        chunks=(wlon,),
        dimension_names=["lon"],
    )

    # Deterministic 100 station indices for paired_100_stations (includes duplicates)
    rng_st = np.random.default_rng(100)
    st_lats = rng_st.integers(0, nlat, size=100).tolist()
    st_lons = rng_st.integers(0, nlon, size=100).tolist()
    # Deterministic 50 station indices for wn3_forecast
    rng_ws = np.random.default_rng(42)
    ws_lats = rng_ws.integers(0, wlat, size=50).tolist()
    ws_lons = rng_ws.integers(0, wlon, size=50).tolist()

    manifest = {
        "schema_version": 2,
        "era5_mini": {
            "path": str(era5_dir),
            "shape": [nt, nlat, nlon],
            "chunks": [1, nlat, nlon],
            "lat_coords": [float(v) for v in base_lat],
            "lon_coords": [float(v) for v in base_lon],
            "single_station": [28, 54],
            "stations_100": [[int(la), int(lo)] for la, lo in zip(st_lats, st_lons)],
            "stations_100_time_stop": 24,
            "regional_box": {"time": [0, 24], "lat": [20, 40], "lon": [45, 75]},
            "global_time_idx": 90,
        },
        "wn3_mini": {
            "path": str(wn3_dir),
            "shape": [nlead, wlat, wlon],
            "shards": [24, 30, 40],
            "chunks": [12, 15, 20],
            "lat_coords": [float(v) for v in wn3_lat],
            "lon_coords": [float(v) for v in wn3_lon],
            "stations_50": [[int(la), int(lo)] for la, lo in zip(ws_lats, ws_lons)],
        },
    }
    meta_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _compute_local_truth(manifest: dict[str, Any], workload: str) -> dict[str, Any]:
    """Compute exact NumPy ground truth (count + checksum + min/max) for a local workload."""
    import numpy as np
    import zarr

    if workload in (
        "single_station_timeseries",
        "paired_100_stations",
        "regional_box",
        "global_single_field",
    ):
        cfg = manifest["era5_mini"]
        arr = zarr.open_array(str(pathlib.Path(cfg["path"]) / "temperature"), mode="r")
        if workload == "single_station_timeseries":
            la, lo = cfg["single_station"]
            vals = np.asarray(arr[:, la, lo], dtype=np.float64)
        elif workload == "paired_100_stations":
            t_stop = cfg["stations_100_time_stop"]
            pts = cfg["stations_100"]
            slab = np.asarray(arr[:t_stop, :, :], dtype=np.float64)
            lats = np.array([p[0] for p in pts])
            lons = np.array([p[1] for p in pts])
            vals = slab[:, lats, lons].reshape(-1)
        elif workload == "regional_box":
            box = cfg["regional_box"]
            vals = np.asarray(
                arr[
                    box["time"][0] : box["time"][1],
                    box["lat"][0] : box["lat"][1],
                    box["lon"][0] : box["lon"][1],
                ],
                dtype=np.float64,
            ).reshape(-1)
        else:
            t_idx = cfg["global_time_idx"]
            vals = np.asarray(arr[t_idx : t_idx + 1, :, :], dtype=np.float64).reshape(-1)
    elif workload == "wn3_forecast":
        cfg = manifest["wn3_mini"]
        arr = zarr.open_array(str(pathlib.Path(cfg["path"]) / "temperature_2m_mean"), mode="r")
        pts = cfg["stations_50"]
        slab = np.asarray(arr[:, :, :], dtype=np.float64)
        lats = np.array([p[0] for p in pts])
        lons = np.array([p[1] for p in pts])
        vals = slab[:, lats, lons].reshape(-1)
    else:
        raise ValueError(f"Unknown workload: {workload}")

    return {
        "row_count": int(vals.size),
        "sum_val": float(np.nansum(vals)),
        "min_val": float(np.nanmin(vals)),
        "max_val": float(np.nanmax(vals)),
    }


def _verify_summary(actual: dict[str, Any], truth: dict[str, Any], rtol: float = 1e-4) -> tuple[bool, str]:
    if int(actual["row_count"]) != int(truth["row_count"]):
        return False, f"row_count mismatch: got {actual['row_count']}, expected {truth['row_count']}"
    for k in ("sum_val", "min_val", "max_val"):
        a = float(actual[k])
        e = float(truth[k])
        if not math.isclose(a, e, rel_tol=rtol, abs_tol=1e-3):
            return False, f"{k} mismatch: got {a}, expected {e}"
    return True, ""


# ---------------------------------------------------------------------------
# Local workload builders (SQL for DuckDB backends, Python snippet for xarray)
# ---------------------------------------------------------------------------

def _build_local_specs(manifest: dict[str, Any], workload: str) -> dict[str, Any]:
    if workload == "single_station_timeseries":
        cfg = manifest["era5_mini"]
        store = cfg["path"]
        nt = cfg["shape"][0]
        la, lo = cfg["single_station"]
        la_c = cfg["lat_coords"][la]
        lo_c = cfg["lon_coords"][lo]
        zz_core = (
            f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
            f"slices := MAP {{'time': [0, {nt}]}}, "
            f"point_axes := ['lat', 'lon'], points := [[{la}, {lo}]])"
        )
        comm_core = (
            f"FROM read_zarr({sql_quote(store)}, array_path := 'temperature') "
            f"WHERE time >= 0 AND time < {nt} AND lat = {la_c}::FLOAT AND lon = {lo_c}::FLOAT"
        )
        xr_expr = f"ds['temperature'].isel(time=slice(0, {nt}), lat={la}, lon={lo})"
        return {
            "zz_sql": f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val {zz_core};",
            "zz_warmup_meta": f"SELECT count(*) FROM (SELECT point_id, time_idx FROM zarrzuela_scan({sql_quote(store)}, 'temperature', slices := MAP {{'time': [0, {nt}]}}, point_axes := ['lat', 'lon'], points := [[{la}, {lo}]])) t;",
            "comm_sql": f"SELECT count(temperature) AS row_count, sum(temperature::DOUBLE) AS sum_val, min(temperature::DOUBLE) AS min_val, max(temperature::DOUBLE) AS max_val {comm_core};",
            "xr_store": store,
            "xr_expr": xr_expr,
        }

    if workload == "paired_100_stations":
        cfg = manifest["era5_mini"]
        store = cfg["path"]
        t_stop = cfg["stations_100_time_stop"]
        pts = cfg["stations_100"]
        lat_c = cfg["lat_coords"]
        lon_c = cfg["lon_coords"]
        pts_sql = "[" + ", ".join(f"[{la}, {lo}]" for la, lo in pts) + "]"
        vals_sql = ", ".join(
            f"({i}, {lat_c[la]}::FLOAT, {lon_c[lo]}::FLOAT)" for i, (la, lo) in enumerate(pts)
        )
        lats_py = [p[0] for p in pts]
        lons_py = [p[1] for p in pts]
        return {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [0, {t_stop}]}}, "
                f"point_axes := ['lat', 'lon'], points := {pts_sql});"
            ),
            "zz_warmup_meta": (
                f"SELECT count(*) FROM (SELECT point_id, time_idx "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [0, {t_stop}]}}, "
                f"point_axes := ['lat', 'lon'], points := {pts_sql})) t;"
            ),
            "comm_sql": (
                f"WITH pts(pid, la, lo) AS (VALUES {vals_sql}) "
                f"SELECT count(z.temperature) AS row_count, sum(z.temperature::DOUBLE) AS sum_val, "
                f"min(z.temperature::DOUBLE) AS min_val, max(z.temperature::DOUBLE) AS max_val "
                f"FROM read_zarr({sql_quote(store)}, array_path := 'temperature') z "
                f"JOIN pts p ON z.lat = p.la AND z.lon = p.lo "
                f"WHERE z.time >= 0 AND z.time < {t_stop};"
            ),
            "xr_store": store,
            "xr_expr": (
                f"ds['temperature'].isel(time=slice(0, {t_stop}), "
                f"lat=xr.DataArray({lats_py!r}, dims='point'), "
                f"lon=xr.DataArray({lons_py!r}, dims='point'))"
            ),
        }

    if workload == "regional_box":
        cfg = manifest["era5_mini"]
        store = cfg["path"]
        box = cfg["regional_box"]
        t0, t1 = box["time"]
        la0, la1 = box["lat"]
        lo0, lo1 = box["lon"]
        lat_hi = cfg["lat_coords"][la0]
        lat_lo = cfg["lat_coords"][la1 - 1]
        lon_lo = cfg["lon_coords"][lo0]
        lon_hi = cfg["lon_coords"][lo1 - 1]
        return {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [{t0}, {t1}], 'lat': [{la0}, {la1}], 'lon': [{lo0}, {lo1}]}});"
            ),
            "zz_warmup_meta": (
                f"SELECT count(*) FROM (SELECT time_idx, lat_idx, lon_idx "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [{t0}, {t1}], 'lat': [{la0}, {la1}], 'lon': [{lo0}, {lo1}]}})) t;"
            ),
            "comm_sql": (
                f"SELECT count(temperature) AS row_count, sum(temperature::DOUBLE) AS sum_val, "
                f"min(temperature::DOUBLE) AS min_val, max(temperature::DOUBLE) AS max_val "
                f"FROM read_zarr({sql_quote(store)}, array_path := 'temperature') "
                f"WHERE time >= {t0} AND time < {t1} AND lat <= {lat_hi}::FLOAT AND lat >= {lat_lo}::FLOAT "
                f"AND lon >= {lon_lo}::FLOAT AND lon <= {lon_hi}::FLOAT;"
            ),
            "xr_store": store,
            "xr_expr": f"ds['temperature'].isel(time=slice({t0}, {t1}), lat=slice({la0}, {la1}), lon=slice({lo0}, {lo1}))",
        }

    if workload == "global_single_field":
        cfg = manifest["era5_mini"]
        store = cfg["path"]
        nt, nlat, nlon = cfg["shape"]
        t_idx = cfg["global_time_idx"]
        return {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [{t_idx}, {t_idx + 1}], 'lat': [0, {nlat}], 'lon': [0, {nlon}]}});"
            ),
            "zz_warmup_meta": (
                f"SELECT count(*) FROM (SELECT time_idx, lat_idx, lon_idx "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature', "
                f"slices := MAP {{'time': [{t_idx}, {t_idx + 1}], 'lat': [0, {nlat}], 'lon': [0, {nlon}]}})) t;"
            ),
            "comm_sql": (
                f"SELECT count(temperature) AS row_count, sum(temperature::DOUBLE) AS sum_val, "
                f"min(temperature::DOUBLE) AS min_val, max(temperature::DOUBLE) AS max_val "
                f"FROM read_zarr({sql_quote(store)}, array_path := 'temperature') "
                f"WHERE time = {t_idx};"
            ),
            "xr_store": store,
            "xr_expr": f"ds['temperature'].isel(time=slice({t_idx}, {t_idx + 1}))",
        }

    if workload == "wn3_forecast":
        cfg = manifest["wn3_mini"]
        store = cfg["path"]
        nlead = cfg["shape"][0]
        pts = cfg["stations_50"]
        lat_c = cfg["lat_coords"]
        lon_c = cfg["lon_coords"]
        pts_sql = "[" + ", ".join(f"[{la}, {lo}]" for la, lo in pts) + "]"
        vals_sql = ", ".join(
            f"({i}, {lat_c[la]}::FLOAT, {lon_c[lo]}::FLOAT)" for i, (la, lo) in enumerate(pts)
        )
        lats_py = [p[0] for p in pts]
        lons_py = [p[1] for p in pts]
        return {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature_2m_mean', "
                f"slices := MAP {{'lead_hours': [0, {nlead}]}}, "
                f"point_axes := ['lat', 'lon'], points := {pts_sql});"
            ),
            "zz_warmup_meta": (
                f"SELECT count(*) FROM (SELECT point_id, lead_hours_idx "
                f"FROM zarrzuela_scan({sql_quote(store)}, 'temperature_2m_mean', "
                f"slices := MAP {{'lead_hours': [0, {nlead}]}}, "
                f"point_axes := ['lat', 'lon'], points := {pts_sql})) t;"
            ),
            "comm_sql": (
                f"WITH pts(pid, la, lo) AS (VALUES {vals_sql}) "
                f"SELECT count(z.temperature_2m_mean) AS row_count, sum(z.temperature_2m_mean::DOUBLE) AS sum_val, "
                f"min(z.temperature_2m_mean::DOUBLE) AS min_val, max(z.temperature_2m_mean::DOUBLE) AS max_val "
                f"FROM read_zarr({sql_quote(store)}, array_path := 'temperature_2m_mean') z "
                f"JOIN pts p ON z.lat = p.la AND z.lon = p.lo "
                f"WHERE z.lead_hours >= 1 AND z.lead_hours <= {nlead};"
            ),
            "xr_store": store,
            "xr_expr": (
                f"ds['temperature_2m_mean'].isel(lead_hours=slice(0, {nlead}), "
                f"lat=xr.DataArray({lats_py!r}, dims='point'), "
                f"lon=xr.DataArray({lons_py!r}, dims='point'))"
            ),
        }

    raise ValueError(f"Unknown local workload: {workload}")


# ---------------------------------------------------------------------------
# Backend runners (fresh process per iteration)
# ---------------------------------------------------------------------------

def _run_duckdb_backend(
    *,
    workload: str,
    profile: str,
    cache_state: str,
    backend: str,
    cli: pathlib.Path,
    extension: pathlib.Path | None,
    timed_sql: str,
    warmup_sql: str | None,
    truth: dict[str, Any] | None,
    iterations: int,
    timeout: int = 300,
) -> BenchResult:
    samples_wall: list[float] = []
    samples_engine: list[float] = []
    rss_samples: list[int] = []
    succeeded = 0
    last_report: dict[str, Any] | None = None
    last_summary: dict[str, Any] | None = None
    correctness_ok: bool | None = True if truth is not None else None
    err_reason = ""

    is_zz = backend == "zarrzuela"
    load_sql = f"LOAD {sql_quote(extension)};\n" if is_zz else "LOAD zarr;\n"

    for _ in range(iterations):
        parts = [load_sql]
        if warmup_sql:
            parts.append(warmup_sql.rstrip(";") + ";\n")
        parts.append(timed_sql.rstrip(";") + ";\n")
        if is_zz:
            parts.append("SELECT * FROM zarrzuela_reports() LIMIT 1;\n")
        full_sql = "".join(parts)

        cmd = [str(cli), "-init", "/dev/null", "-batch", "-bail", "-json"]
        if is_zz:
            cmd.insert(1, "-unsigned")

        rc, stdout, stderr, wall_ms, peak_rss = _run_with_peak_rss(
            cmd, stdin_text=full_sql, timeout=timeout
        )
        if peak_rss is not None:
            rss_samples.append(peak_rss)
        if rc != 0:
            samples_wall.append(math.inf)
            samples_engine.append(math.inf)
            err_reason = (stderr.strip() or f"exit {rc}").splitlines()[-1][:220]
            continue

        arrays = _parse_json_arrays(stdout)
        expected_arrays = (1 if warmup_sql else 0) + 1 + (1 if is_zz else 0)
        if len(arrays) < expected_arrays:
            samples_wall.append(math.inf)
            samples_engine.append(math.inf)
            err_reason = f"expected {expected_arrays} JSON result sets, got {len(arrays)}"
            continue

        summary_idx = (1 if warmup_sql else 0)
        if not arrays[summary_idx]:
            samples_wall.append(math.inf)
            samples_engine.append(math.inf)
            err_reason = "empty summary result"
            continue
        last_summary = arrays[summary_idx][0]

        if is_zz:
            rep_rows = arrays[summary_idx + 1]
            if rep_rows:
                last_report = rep_rows[0]
                if last_report.get("elapsed_ms") is not None:
                    samples_engine.append(float(last_report["elapsed_ms"]))
                else:
                    samples_engine.append(wall_ms)
            else:
                samples_engine.append(wall_ms)
        else:
            samples_engine.append(wall_ms)

        if truth is not None:
            ok, msg = _verify_summary(last_summary, truth)
            if not ok:
                correctness_ok = False
                err_reason = msg
                samples_wall.append(math.inf)
                continue

        samples_wall.append(wall_ms)
        succeeded += 1

    status = "passed" if succeeded == iterations and (correctness_ok is not False) else "failed"
    if status == "failed" and not is_zz and any(
        tok in err_reason.lower() for tok in ("not supported", "unsupported", "shard", "unknown codec", "zarr v3", "invalid")
    ):
        status = "unsupported"

    row_count = int(last_summary["row_count"]) if last_summary and last_summary.get("row_count") is not None else None
    lat_summary = summarize_latency(samples_wall)
    eng_summary = summarize_latency(samples_engine)
    p50_ms = eng_summary["p50"] if eng_summary["p50"] is not None else lat_summary["p50"]
    throughput = round(row_count / (p50_ms / 1000.0), 1) if (row_count and p50_ms and p50_ms > 0) else None

    wire_disjoint = None
    meas_wire = None
    cache_ev = None
    if last_report:
        wire_disjoint = sum(
            int(last_report.get(k) or 0)
            for k in ("metadata_bytes", "index_bytes", "payload_bytes", "extra_bytes", "failed_bytes")
        )
        meas_wire = int(last_report.get("measurement_wire_bytes") or 0)
        cache_ev = {
            layer: {
                "hits": last_report.get(f"{layer}_hits"),
                "misses": last_report.get(f"{layer}_misses"),
                "resident_before": last_report.get(f"{layer}_resident_before"),
            }
            for layer in ("metadata", "coordinate", "index", "compressed", "decoded")
            if f"{layer}_hits" in last_report
        }

    return BenchResult(
        workload=workload,
        profile=profile,
        cache_state=cache_state,
        backend=backend,
        status=status,
        iterations=iterations,
        succeeded=succeeded,
        row_count=row_count,
        correctness_ok=correctness_ok if succeeded > 0 else False,
        latency_ms=lat_summary,
        engine_latency_ms=eng_summary,
        peak_rss_bytes=max(rss_samples) if rss_samples else None,
        engine_peak_bytes=int(last_report["peak_bytes"]) if (last_report and last_report.get("peak_bytes") is not None) else None,
        requests=int(last_report["requests"]) if (last_report and last_report.get("requests") is not None) else None,
        wire_bytes=wire_disjoint,
        measurement_wire_bytes=meas_wire,
        unique_decodes=int(last_report["unique_decodes"]) if (last_report and last_report.get("unique_decodes") is not None) else None,
        strategy=last_report.get("strategy") if last_report else None,
        cache_evidence=cache_ev,
        throughput_cells_per_s=throughput,
        reason=err_reason,
    )


def _run_xarray_backend(
    *,
    workload: str,
    profile: str,
    cache_state: str,
    backend: str,
    python_exe: pathlib.Path,
    store: str,
    xr_expr: str,
    storage_options: dict[str, Any] | None,
    truth: dict[str, Any] | None,
    iterations: int,
    timeout: int = 300,
) -> BenchResult:
    use_dask = backend == "xarray_dask"
    chunks_arg = "{}" if use_dask else "None"
    warmup_code = "" if cache_state == "cold" else (
        "_ = ds.sizes\n"
        if cache_state == "metadata_warm"
        else f"_ = np.asarray(({xr_expr}).values)\n"
    )
    script = (
        "import json, time, warnings\n"
        "import numpy as np\n"
        "import xarray as xr\n"
        "warnings.filterwarnings('ignore')\n"
        f"storage_options = {storage_options!r}\n"
        "open_kwargs = {'consolidated': None}\n"
        "if storage_options is not None: open_kwargs['storage_options'] = storage_options\n"
        f"ds = xr.open_zarr({store!r}, chunks={chunks_arg}, **open_kwargs)\n"
        f"{warmup_code}"
        "t0 = time.perf_counter()\n"
        f"sel = {xr_expr}\n"
        "vals = np.asarray(sel.compute().values if hasattr(sel, 'compute') else sel.values, dtype=np.float64).reshape(-1)\n"
        "elapsed_ms = (time.perf_counter() - t0) * 1000.0\n"
        "out = {'row_count': int(vals.size), 'sum_val': float(np.nansum(vals)), "
        "'min_val': float(np.nanmin(vals)), 'max_val': float(np.nanmax(vals)), 'elapsed_ms': elapsed_ms}\n"
        "print(json.dumps(out))\n"
    )

    samples_wall: list[float] = []
    samples_engine: list[float] = []
    rss_samples: list[int] = []
    succeeded = 0
    last_summary: dict[str, Any] | None = None
    correctness_ok: bool | None = True if truth is not None else None
    err_reason = ""

    for _ in range(iterations):
        rc, stdout, stderr, wall_ms, peak_rss = _run_with_peak_rss(
            [str(python_exe), "-c", script], timeout=timeout
        )
        if peak_rss is not None:
            rss_samples.append(peak_rss)
        if rc != 0:
            samples_wall.append(math.inf)
            samples_engine.append(math.inf)
            err_reason = (stderr.strip() or f"exit {rc}").splitlines()[-1][:220]
            continue
        try:
            last_summary = json.loads(stdout.strip().splitlines()[-1])
        except Exception as exc:
            samples_wall.append(math.inf)
            samples_engine.append(math.inf)
            err_reason = f"parse error: {exc}"
            continue
        if truth is not None:
            ok, msg = _verify_summary(last_summary, truth)
            if not ok:
                correctness_ok = False
                err_reason = msg
                samples_wall.append(math.inf)
                samples_engine.append(math.inf)
                continue
        samples_wall.append(wall_ms)
        samples_engine.append(float(last_summary["elapsed_ms"]))
        succeeded += 1

    status = "passed" if succeeded == iterations and (correctness_ok is not False) else "failed"
    row_count = int(last_summary["row_count"]) if last_summary else None
    lat_summary = summarize_latency(samples_wall)
    eng_summary = summarize_latency(samples_engine)
    p50_ms = eng_summary["p50"] if eng_summary["p50"] is not None else lat_summary["p50"]
    throughput = round(row_count / (p50_ms / 1000.0), 1) if (row_count and p50_ms and p50_ms > 0) else None

    return BenchResult(
        workload=workload,
        profile=profile,
        cache_state=cache_state,
        backend=backend,
        status=status,
        iterations=iterations,
        succeeded=succeeded,
        row_count=row_count,
        correctness_ok=correctness_ok if succeeded > 0 else False,
        latency_ms=lat_summary,
        engine_latency_ms=eng_summary,
        peak_rss_bytes=max(rss_samples) if rss_samples else None,
        throughput_cells_per_s=throughput,
        reason=err_reason,
    )


# ---------------------------------------------------------------------------
# Profile runners
# ---------------------------------------------------------------------------

def run_local_profile(
    *,
    cli: pathlib.Path,
    extension: pathlib.Path,
    python_exe: pathlib.Path,
    fixture_dir: pathlib.Path,
    workloads: list[str],
    backends: list[str],
    iterations: int,
    comm_info: dict[str, Any],
    pkg_versions: dict[str, str | None],
) -> list[BenchResult]:
    manifest = ensure_local_fixtures(fixture_dir)
    results: list[BenchResult] = []

    for wl in workloads:
        truth = _compute_local_truth(manifest, wl)
        specs = _build_local_specs(manifest, wl)
        cache_states = ("cold", "metadata_warm", "data_warm") if wl == "wn3_forecast" else ("cold",)

        for state in cache_states:
            for backend in backends:
                if backend == "zarrzuela":
                    warmup = (
                        specs["zz_warmup_meta"]
                        if state == "metadata_warm"
                        else (specs["zz_sql"] if state == "data_warm" else None)
                    )
                    results.append(
                        _run_duckdb_backend(
                            workload=wl,
                            profile="local",
                            cache_state=state,
                            backend="zarrzuela",
                            cli=cli,
                            extension=extension,
                            timed_sql=specs["zz_sql"],
                            warmup_sql=warmup,
                            truth=truth,
                            iterations=iterations,
                        )
                    )
                elif backend == "community_zarr":
                    if not comm_info["available"]:
                        results.append(
                            BenchResult(
                                workload=wl,
                                profile="local",
                                cache_state=state,
                                backend="community_zarr",
                                status="unavailable",
                                reason=comm_info["reason"],
                            )
                        )
                        continue
                    warmup = specs["comm_sql"] if state == "data_warm" else None
                    results.append(
                        _run_duckdb_backend(
                            workload=wl,
                            profile="local",
                            cache_state=state,
                            backend="community_zarr",
                            cli=cli,
                            extension=None,
                            timed_sql=specs["comm_sql"],
                            warmup_sql=warmup,
                            truth=truth,
                            iterations=iterations,
                        )
                    )
                elif backend in ("xarray_zarr", "xarray_dask"):
                    missing = [p for p in ("xarray", "zarr") if not pkg_versions.get(p)]
                    if backend == "xarray_dask" and not pkg_versions.get("dask"):
                        missing.append("dask")
                    if missing:
                        results.append(
                            BenchResult(
                                workload=wl,
                                profile="local",
                                cache_state=state,
                                backend=backend,
                                status="unavailable",
                                reason=f"missing Python package(s): {', '.join(missing)}",
                            )
                        )
                        continue
                    results.append(
                        _run_xarray_backend(
                            workload=wl,
                            profile="local",
                            cache_state=state,
                            backend=backend,
                            python_exe=python_exe,
                            store=specs["xr_store"],
                            xr_expr=specs["xr_expr"],
                            storage_options=None,
                            truth=truth,
                            iterations=iterations,
                        )
                    )
    return results


def run_online_era5_profile(
    *,
    cli: pathlib.Path,
    extension: pathlib.Path,
    python_exe: pathlib.Path,
    workloads: list[str],
    backends: list[str],
    iterations: int,
    era5_hours: int,
    comm_info: dict[str, Any],
    pkg_versions: dict[str, str | None],
) -> list[BenchResult]:
    """Run matched selections against public ARCO ERA5 on GCS (anonymous access)."""
    import numpy as np

    results: list[BenchResult] = []
    # Pinned time window starting at 2025-01-01T00:00:00Z (time_idx=745080 in ARCO ERA5 hourly since 1940-01-01).
    # Use explicit index slices across all backends so every engine reads the exact same cells.
    t_start = 745080
    t_stop = t_start + era5_hours
    rng = np.random.default_rng(100)
    st_lats = rng.integers(180, 540, size=100).tolist()
    st_lons = rng.integers(0, 1440, size=100).tolist()
    pts_100 = [[int(la), int(lo)] for la, lo in zip(st_lats, st_lons)]
    pts_100_hours = min(era5_hours, 6)
    box_hours = min(era5_hours, 4)

    era5_specs: dict[str, dict[str, Any]] = {
        "single_station_timeseries": {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, '2m_temperature', "
                f"slices := MAP {{'time': [{t_start}, {t_stop}]}}, "
                f"point_axes := ['latitude', 'longitude'], points := [[223, 436]], "
                f"objective := 'bandwidth');"
            ),
            "xr_expr": f"ds['2m_temperature'].isel(time=slice({t_start}, {t_stop}), latitude=223, longitude=436)",
        },
        "paired_100_stations": {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, '2m_temperature', "
                f"slices := MAP {{'time': [{t_start}, {t_start + pts_100_hours}]}}, "
                f"point_axes := ['latitude', 'longitude'], points := {pts_100!r}, "
                f"objective := 'auto');"
            ),
            "xr_expr": (
                f"ds['2m_temperature'].isel(time=slice({t_start}, {t_start + pts_100_hours}), "
                f"latitude=xr.DataArray({st_lats!r}, dims='point'), "
                f"longitude=xr.DataArray({st_lons!r}, dims='point'))"
            ),
        },
        "regional_box": {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, '2m_temperature', "
                f"slices := MAP {{'time': [{t_start}, {t_start + box_hours}], 'latitude': [220, 260], 'longitude': [420, 460]}}, "
                f"objective := 'bandwidth');"
            ),
            "xr_expr": f"ds['2m_temperature'].isel(time=slice({t_start}, {t_start + box_hours}), latitude=slice(220, 260), longitude=slice(420, 460))",
        },
        "global_single_field": {
            "zz_sql": (
                f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
                f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
                f"FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, '2m_temperature', "
                f"slices := MAP {{'time': [{t_start}, {t_start + 1}], 'latitude': [0, 721], 'longitude': [0, 1440]}}, "
                f"objective := 'auto');"
            ),
            "xr_expr": f"ds['2m_temperature'].isel(time=slice({t_start}, {t_start + 1}))",
        },
    }

    for wl in workloads:
        if wl not in era5_specs:
            continue
        spec = era5_specs[wl]
        for backend in backends:
            if backend == "zarrzuela":
                results.append(
                    _run_duckdb_backend(
                        workload=wl,
                        profile="online-era5",
                        cache_state="cold",
                        backend="zarrzuela",
                        cli=cli,
                        extension=extension,
                        timed_sql=spec["zz_sql"],
                        warmup_sql=None,
                        truth=None,
                        iterations=iterations,
                        timeout=300,
                    )
                )
            elif backend == "community_zarr":
                results.append(
                    BenchResult(
                        workload=wl,
                        profile="online-era5",
                        cache_state="cold",
                        backend="community_zarr",
                        status="unsupported" if comm_info["available"] else "unavailable",
                        reason=(
                            "community zarr does not support direct gs:// ARCO ERA5 Blosc partial-range scans"
                            if comm_info["available"]
                            else comm_info["reason"]
                        ),
                    )
                )
            elif backend in ("xarray_zarr", "xarray_dask"):
                missing = [p for p in ("xarray", "zarr", "gcsfs") if not pkg_versions.get(p)]
                if backend == "xarray_dask" and not pkg_versions.get("dask"):
                    missing.append("dask")
                if missing:
                    results.append(
                        BenchResult(
                            workload=wl,
                            profile="online-era5",
                            cache_state="cold",
                            backend=backend,
                            status="unavailable",
                            reason=f"missing Python package(s): {', '.join(missing)}",
                        )
                    )
                    continue
                results.append(
                    _run_xarray_backend(
                        workload=wl,
                        profile="online-era5",
                        cache_state="cold",
                        backend=backend,
                        python_exe=python_exe,
                        store=ARCO_ERA5_URI,
                        xr_expr=spec["xr_expr"],
                        storage_options={"token": "anon"},
                        truth=None,
                        iterations=iterations,
                        timeout=300,
                    )
                )
    return results


def run_online_wn3_profile(
    *,
    cli: pathlib.Path,
    extension: pathlib.Path,
    backends: list[str],
    iterations: int,
    wn3_init: str,
    wn3_leads: int,
    comm_info: dict[str, Any],
) -> list[BenchResult]:
    """Run WeatherNext 3 cold vs metadata_warm benchmark (requires approved user ADC)."""
    import numpy as np

    results: list[BenchResult] = []
    if not _adc_configured():
        for state in ("cold", "metadata_warm"):
            for backend in backends:
                results.append(
                    BenchResult(
                        workload="wn3_forecast",
                        profile="online-wn3",
                        cache_state=state,
                        backend=backend,
                        status="unavailable",
                        reason="no Google Application Default Credentials configured",
                    )
                )
        return results

    rng = np.random.default_rng(42)
    lats = rng.uniform(31.5, 39.5, size=50)
    lons = rng.uniform(105.5, 111.5, size=50)
    stations = [[round(float(lo), 4), round(float(la), 4)] for lo, la in zip(lons, lats)]
    zz_meta = (
        f"SELECT count(*) FROM (SELECT point_id, init_time, lead_hours "
        f"FROM zarrzuela_scan({sql_quote(WN3_URI)}, {sql_quote(WN3_ARRAY)}, "
        f"init_time := {sql_quote(wn3_init)}, lead_range := [1, {wn3_leads + 1}], "
        f"locations := {stations!r})) t;"
    )
    zz_sql = (
        f"SELECT count(value) AS row_count, sum(value::DOUBLE) AS sum_val, "
        f"min(value::DOUBLE) AS min_val, max(value::DOUBLE) AS max_val "
        f"FROM zarrzuela_scan({sql_quote(WN3_URI)}, {sql_quote(WN3_ARRAY)}, "
        f"init_time := {sql_quote(wn3_init)}, lead_range := [1, {wn3_leads + 1}], "
        f"locations := {stations!r}, objective := 'auto');"
    )

    for state in ("cold", "metadata_warm"):
        for backend in backends:
            if backend == "zarrzuela":
                results.append(
                    _run_duckdb_backend(
                        workload="wn3_forecast",
                        profile="online-wn3",
                        cache_state=state,
                        backend="zarrzuela",
                        cli=cli,
                        extension=extension,
                        timed_sql=zz_sql,
                        warmup_sql=zz_meta if state == "metadata_warm" else None,
                        truth=None,
                        iterations=iterations,
                        timeout=300,
                    )
                )
            elif backend == "community_zarr":
                results.append(
                    BenchResult(
                        workload="wn3_forecast",
                        profile="online-wn3",
                        cache_state=state,
                        backend="community_zarr",
                        status="unsupported" if comm_info["available"] else "unavailable",
                        reason="community zarr lacks WN3 ADC scoping and publication-gating semantics",
                    )
                )
            else:
                results.append(
                    BenchResult(
                        workload="wn3_forecast",
                        profile="online-wn3",
                        cache_state=state,
                        backend=backend,
                        status="unsupported",
                        reason="generic xarray open does not enforce WN3 publication gating (is_processed/max_lead_hours)",
                    )
                )
    return results


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Zarrzuela Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Profile**: `{report['profile']}`",
        f"- **DuckDB version**: `{report['duckdb_version']}`",
        f"- **Iterations**: `{report['iterations']}` (fresh process per iteration)",
        f"- **Host**: `{report['host']['os']} {report['host']['os_release']} ({report['host']['duckdb_platform']})`, {report['host']['cpu_count']} CPUs",
        f"- **Community `zarr`**: `{report['community_zarr']['version'] if report['community_zarr']['available'] else 'unavailable'}`",
        f"- **Python packages**: `{report['python_packages']}`",
        "",
        "| Workload | Cache | Backend | Status | Rows | Wall p50 / p95 (ms) | Engine p50 (ms) | Peak RSS (MiB) | Requests | Wire (B) | Unique decodes | Throughput (cells/s) |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt(val: Any) -> str:
        return "n/a" if val is None else str(val)

    for r in report["results"]:
        rss_mib = round(r["peak_rss_bytes"] / (1024 * 1024), 1) if r.get("peak_rss_bytes") else None
        lat = r["latency_ms"]
        eng = r["engine_latency_ms"]
        wall_str = f"{_fmt(lat['p50'])} / {_fmt(lat['p95'])}"
        lines.append(
            f"| `{r['workload']}` | `{r['cache_state']}` | `{r['backend']}` | `{r['status']}` | "
            f"{_fmt(r['row_count'])} | {wall_str} | {_fmt(eng['p50'])} | {_fmt(rss_mib)} | "
            f"{_fmt(r['requests'])} | {_fmt(r['wire_bytes'])} | {_fmt(r['unique_decodes'])} | "
            f"{_fmt(r['throughput_cells_per_s'])} |"
        )

    notes = [r for r in report["results"] if r.get("reason")]
    if notes:
        lines.extend(["", "## Notes / Unsupported / Unavailable", ""])
        for r in notes:
            lines.append(f"- `{r['workload']}` (`{r['cache_state']}`, `{r['backend']}`, `{r['status']}`): {r['reason']}")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible Zarrzuela comparison benchmark suite.")
    parser.add_argument("--profile", choices=("local", "online-era5", "online-wn3"), default="local")
    parser.add_argument("--duckdb-version", default="2.0.1")
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--python", dest="python_exe", type=pathlib.Path, default=pathlib.Path(sys.executable))
    parser.add_argument("--fixture-dir", type=pathlib.Path, default=REPO_ROOT / "build" / "bench-fixtures")
    parser.add_argument("--workloads", default=",".join(ALL_WORKLOADS))
    parser.add_argument("--backends", default=",".join(ALL_BACKENDS))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--era5-hours", type=int, default=24, help="Hours for online-era5 single_station_timeseries (use 8760 for full year)")
    parser.add_argument("--wn3-init", default=WN3_INIT_DEFAULT)
    parser.add_argument("--wn3-leads", type=int, default=24, help="Lead hours for online-wn3 (use 360 for full 15-day forecast)")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    parser.add_argument("--markdown-report", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    cli = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    extension = args.extension or (REPO_ROOT / "build" / args.duckdb_version / "zarrzuela.duckdb_extension")
    if not cli.is_file():
        raise SystemExit(f"DuckDB CLI not found: {cli}")
    if not extension.is_file():
        raise SystemExit(f"Zarrzuela extension not found: {extension}")

    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    comm_info = probe_community_zarr(cli)
    pkg_versions = collect_package_versions(args.python_exe)

    if args.profile == "local":
        results = run_local_profile(
            cli=cli,
            extension=extension,
            python_exe=args.python_exe,
            fixture_dir=args.fixture_dir,
            workloads=workloads,
            backends=backends,
            iterations=args.iterations,
            comm_info=comm_info,
            pkg_versions=pkg_versions,
        )
    elif args.profile == "online-era5":
        results = run_online_era5_profile(
            cli=cli,
            extension=extension,
            python_exe=args.python_exe,
            workloads=workloads,
            backends=backends,
            iterations=args.iterations,
            era5_hours=args.era5_hours,
            comm_info=comm_info,
            pkg_versions=pkg_versions,
        )
    else:
        results = run_online_wn3_profile(
            cli=cli,
            extension=extension,
            backends=backends,
            iterations=args.iterations,
            wn3_init=args.wn3_init,
            wn3_leads=args.wn3_leads,
            comm_info=comm_info,
        )

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": args.profile,
        "duckdb_version": args.duckdb_version,
        "iterations": args.iterations,
        "host": collect_host_info(),
        "community_zarr": comm_info,
        "python_packages": pkg_versions,
        "results": [dataclasses.asdict(r) for r in results],
    }

    md = render_markdown(report)
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_report:
        args.markdown_report.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_report.write_text(md, encoding="utf-8")
    print(md)
    failed = [r for r in results if r.status == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
