#!/usr/bin/env python3
"""Matched-selection benchmark & correctness comparison harness (T053).

Compares Zarrzuela against:
  (a) Independent full reference reads (`zarr-python` / NumPy)
  (b) DuckDB community `zarr` reader (`read_zarr`) when installed/available

Equivalent bounds, explicit column projection, and station joins are applied to
every supported comparison. Unsupported comparisons (missing codecs, missing
publication gating, missing objective controls, or unavailable community
binaries) are recorded explicitly with status `"unsupported"` or `"unavailable"`
instead of crashing or silently dropping them.

Cache states are cleanly isolated in fresh DuckDB processes:
  - `cold`          : brand-new process, zero prior scans or previews
  - `metadata_warm` : brand-new process, metadata-only warmup (outside timer)
                      followed by the timed scan
  - `data_warm`     : brand-new process, full data warmup (outside timer)
                      followed by an identical timed scan

Usage:
    .venv/bin/python test/integration/compare.py --self-test
    .venv/bin/python test/integration/compare.py --duckdb-version 2.0.0 --mode offline
    .venv/bin/python test/integration/compare.py --duckdb-version 2.0.0 --mode offline \
        --json-report build/reports/compare.json --markdown-report build/reports/compare.md
    .venv/bin/python test/integration/compare.py --duckdb-version 2.0.0 --mode online --profile era5
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_protocol as cp  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNTIME_MANIFEST = REPO_ROOT / "scripts" / "duckdb-runtimes.json"

ALL_CACHE_STATES = ("cold", "metadata_warm", "data_warm")
OFFLINE_PROFILES = ("all", "grid_v2", "grid_v3", "wn3_fixture")
ONLINE_PROFILES = ("era5", "weathernext3")
ALL_PROFILES = ("all", "grid_v2", "grid_v3", "wn3_fixture", "era5", "weathernext3")

ARCO_ERA5_URI = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_ERA5_HTTP_BASE = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
WN3_URI = "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr"
WN3_ARRAY = "res_0p1/temperature_2m_mean"
WN3_INIT_FULL = "2026-12-22T00:00:00Z"
WN3_MAP_BOX = [105.0, 31.0, 112.0, 40.0]

# Exact pinned ARCO ERA5 objects from docs/design.md#direct-byte-range-probe
ERA5_PINNED_OBJECTS = (
    {
        "name": "era5_2m_temp_point",
        "array_path": "2m_temperature",
        "chunk_key": "600000.0.0",
        "generation": "1695299076472937",
        "whole_bytes": 2_318_672,
        "time_idx": 600_000,
        "lat_idx": 360,
        "lon_idx": 720,
        "level_idx": None,
    },
    {
        "name": "era5_pres_temp_point",
        "array_path": "temperature",
        "chunk_key": "600000.0.0.0",
        "generation": "1695299351258481",
        "whole_bytes": 85_420_576,
        "time_idx": 600_000,
        "lat_idx": 360,
        "lon_idx": 720,
        "level_idx": 0,
    },
)


def sql_quote(value: str | pathlib.Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def nearest_rank_percentile(samples: list[float], percentile: float) -> float:
    """Nearest-rank percentile; failures represented as +inf sort last."""
    if not samples:
        raise ValueError("Cannot compute percentile of empty sample list")
    ordered = sorted(samples)
    rank = max(1, min(len(ordered), math.ceil((percentile / 100.0) * len(ordered))))
    return ordered[rank - 1]


def summarize_latency(samples_ms: list[float]) -> dict[str, float | None]:
    """Compute min, p50 (nearest-rank median), p95, and max latency in ms."""
    if not samples_ms:
        return {"min": None, "p50": None, "p95": None, "max": None}
    finite = [v for v in samples_ms if math.isfinite(v)]
    p50 = nearest_rank_percentile(samples_ms, 50.0)
    p95 = nearest_rank_percentile(samples_ms, 95.0)
    return {
        "min": round(min(finite), 3) if finite else None,
        "p50": round(p50, 3) if math.isfinite(p50) else None,
        "p95": round(p95, 3) if math.isfinite(p95) else None,
        "max": round(max(finite), 3) if finite else None,
    }


def parse_extension_footer_version(extension_path: pathlib.Path) -> dict[str, str] | None:
    """Extract DuckDB 2.0 CPP extension footer metadata without loading the binary."""
    if not extension_path.is_file():
        return None
    data = extension_path.read_bytes()
    if len(data) < 512:
        return None
    footer = data[-512:]
    return {
        "abi_type": footer[96:128].rstrip(b"\x00").decode("ascii", errors="replace"),
        "extension_version": footer[128:160].rstrip(b"\x00").decode("ascii", errors="replace"),
        "duckdb_version": footer[160:192].rstrip(b"\x00").decode("ascii", errors="replace"),
        "duckdb_platform": footer[192:224].rstrip(b"\x00").decode("ascii", errors="replace"),
        "metadata_version": footer[224:256].rstrip(b"\x00").decode("ascii", errors="replace"),
    }


def collect_host_info() -> dict[str, Any]:
    """Collect sanitized host hardware/OS metadata for benchmark reports."""
    cpu_model = None
    mem_total_bytes = None
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu model")):
                cpu_model = line.split(":", 1)[1].strip()
                break
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_total_bytes = int(parts[1]) * 1024
                break
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or cpu_model or "unknown",
        "cpu_model": cpu_model or "unknown",
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem_total_bytes,
        "python_version": platform.python_version(),
    }


def collect_reference_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "numpy": None,
        "zarr": None,
        "numcodecs": None,
    }
    for pkg in ("numpy", "zarr", "numcodecs"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = None
    return versions


def load_supported_versions() -> list[str]:
    if not RUNTIME_MANIFEST.is_file():
        return ["2.0.0", "2.0.1"]
    manifest = json.loads(RUNTIME_MANIFEST.read_text(encoding="utf-8"))
    return sorted(manifest.get("runtimes", {}).keys())


def verify_cli_version(cli: pathlib.Path, expected_version: str) -> str:
    manifest = json.loads(RUNTIME_MANIFEST.read_text(encoding="utf-8"))
    entry = manifest.get("runtimes", {}).get(expected_version)
    if not entry:
        supported = sorted(manifest.get("runtimes", {}).keys())
        raise ValueError(f"Unsupported DuckDB version {expected_version!r}; manifest supports {supported}")
    if not cli.is_file():
        raise FileNotFoundError(f"DuckDB CLI not found: {cli}")

    proc = subprocess.run(
        [str(cli), "-dark-mode", "--version"],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query DuckDB CLI version ({cli}): {proc.stderr.strip()}")

    output = (proc.stdout or proc.stderr).strip()
    m = re.search(r"\bv?(\d+\.\d+\.\d+)\b", output)
    if not m or m.group(1) != expected_version:
        raise ValueError(f"DuckDB CLI version mismatch: expected {expected_version}, got {output!r}")
    commit_prefix = entry["source_commit"][:10]
    if commit_prefix not in output:
        raise ValueError(f"DuckDB CLI commit mismatch: expected prefix {commit_prefix} in {output!r}")
    return output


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


def run_duckdb_measured(
    cli: pathlib.Path,
    sql: str,
    *,
    unsigned: bool = True,
    json_output: bool = True,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, int | None]:
    """Run SQL in a fresh DuckDB CLI process and measure wall time + child peak RSS."""
    cmd = [str(cli), "-no-agent", "-dark-mode", "-batch"]
    if unsigned:
        cmd.append("-unsigned")
    if json_output:
        cmd.append("-json")

    proc_env = os.environ.copy()
    if env:
        proc_env.update(env)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
        env=proc_env,
    )
    peak_rss_bytes: int | None = None
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        stdout, stderr = proc.communicate(input=sql, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Capture exact per-child peak RSS on POSIX via wait4 when available
        # (communicate already reaped the process; record None unless child not yet reaped).
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return -1, stdout or "", (stderr or "") + "\nTIMEOUT", elapsed_ms, None

    if hasattr(os, "wait4") and rc is not None:
        # Subprocess peak RSS via /proc is gone after exit; expose dedicated helper for exact measurement.
        peak_rss_bytes = _measure_peak_rss_fallback()
    return rc, stdout or "", stderr or "", elapsed_ms, peak_rss_bytes


def _measure_peak_rss_fallback() -> int | None:
    """Return None rather than misleading cumulative RUSAGE_CHILDREN across iterations."""
    return None


def run_duckdb_with_rss(
    cli: pathlib.Path,
    sql: str,
    *,
    unsigned: bool = True,
    json_output: bool = True,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, int | None]:
    """Run SQL in a fresh DuckDB CLI process, measuring exact per-process peak RSS via GNU or BSD `/usr/bin/time`."""
    time_bin = pathlib.Path("/usr/bin/time")
    is_darwin = sys.platform == "darwin"
    is_linux = sys.platform.startswith("linux")
    if (is_linux or is_darwin) and time_bin.is_file() and os.access(time_bin, os.X_OK):
        marker = "__ZARRZUELA_MAXRSS_KB__"
        if is_darwin:
            cmd = [str(time_bin), "-l", str(cli), "-no-agent", "-dark-mode", "-batch"]
        else:
            cmd = [str(time_bin), "-f", f"{marker}:%M", str(cli), "-no-agent", "-dark-mode", "-batch"]
        if unsigned:
            cmd.append("-unsigned")
        if json_output:
            cmd.append("-json")
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=sql,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            env=proc_env,
            timeout=timeout,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rss_bytes: int | None = None
        clean_err_lines: list[str] = []
        in_bsd_rusage = False
        for line in (proc.stderr or "").splitlines():
            if is_darwin:
                if not in_bsd_rusage and re.match(r"^\s*\d+\.\d+\s+real\s+\d+\.\d+\s+user\s+\d+\.\d+\s+sys\s*$", line):
                    in_bsd_rusage = True
                    continue
                if in_bsd_rusage:
                    m = re.match(r"^\s*(\d+)\s+maximum resident set size\s*$", line)
                    if m:
                        rss_bytes = int(m.group(1))
                    continue
                clean_err_lines.append(line)
            elif line.startswith(f"{marker}:"):
                val = line.split(":", 1)[1].strip()
                if val.isdigit():
                    rss_bytes = int(val) * 1024
            else:
                clean_err_lines.append(line)
        return proc.returncode, proc.stdout or "", "\n".join(clean_err_lines), elapsed_ms, rss_bytes

    return run_duckdb_measured(cli, sql, unsigned=unsigned, json_output=json_output, timeout=timeout, env=env)


def probe_community_zarr(cli: pathlib.Path) -> dict[str, Any]:
    """Detect whether the DuckDB community `zarr` extension is installed and its version."""
    rc, stdout, stderr, _, _ = run_duckdb_measured(
        cli,
        "SELECT extension_name, installed, extension_version FROM duckdb_extensions() WHERE extension_name = 'zarr';\n",
        unsigned=False,
        json_output=True,
        timeout=20,
    )
    if rc != 0:
        return {"available": False, "version": None, "reason": f"probe_failed: {stderr.strip()}"}
    arrays = _parse_all_json_arrays(stdout)
    rows = arrays[-1] if arrays else []
    if rows and rows[0].get("installed") is True:
        return {
            "available": True,
            "version": str(rows[0].get("extension_version") or "unknown"),
            "reason": None,
        }
    return {
        "available": False,
        "version": None,
        "reason": "community 'zarr' extension is not installed for this DuckDB runtime",
    }


def list_zarrzuela_functions(cli: pathlib.Path, extension: pathlib.Path) -> set[str]:
    sql = (
        f"LOAD {sql_quote(extension)};\n"
        "SELECT DISTINCT function_name FROM duckdb_functions() WHERE function_name LIKE 'zarrzuela%';\n"
    )
    rc, stdout, _, _, _ = run_duckdb_measured(cli, sql, unsigned=True, json_output=True, timeout=20)
    if rc != 0:
        return set()
    arrays = _parse_all_json_arrays(stdout)
    rows = arrays[-1] if arrays else []
    return {str(r["function_name"]) for r in rows}


def make_disjoint_wire_traffic(report_row: dict[str, Any] | None) -> dict[str, Any]:
    """Build disjoint wire traffic counters keeping measurement_wire_bytes explicitly separate."""
    if not report_row:
        return {
            "exposed": False,
            "metadata_bytes": None,
            "index_bytes": None,
            "payload_bytes": None,
            "extra_bytes": None,
            "failed_bytes": None,
            "disjoint_total_bytes": None,
            "measurement_wire_bytes_overlapping": None,
        }

    def _opt_int(key: str) -> int | None:
        v = report_row.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            return None
        return v

    meta_b = _opt_int("metadata_bytes")
    idx_b = _opt_int("index_bytes")
    pay_b = _opt_int("payload_bytes")
    extra_b = _opt_int("extra_bytes")
    fail_b = _opt_int("failed_bytes")
    parts = [meta_b, idx_b, pay_b, extra_b, fail_b]
    disjoint_total = sum(parts) if all(p is not None for p in parts) else None

    return {
        "exposed": True,
        "metadata_bytes": meta_b,
        "index_bytes": idx_b,
        "payload_bytes": pay_b,
        "extra_bytes": extra_b,
        "failed_bytes": fail_b,
        "disjoint_total_bytes": disjoint_total,
        # Subtotal over measurement objects ONLY; overlaps disjoint categories and must NOT be summed with them.
        "measurement_wire_bytes_overlapping": _opt_int("measurement_wire_bytes"),
    }


@dataclass
class ComparisonEntry:
    workload: str
    cache_state: str  # "cold" | "metadata_warm" | "data_warm"
    engine: str  # "zarrzuela" | "community_zarr" | "zarr_python"
    status: str  # "passed" | "failed" | "unsupported" | "unavailable" | "skipped"
    reason: str = ""
    iterations: int = 0
    succeeded: int = 0
    failed: int = 0
    correctness_ok: bool | None = None
    row_count: int | None = None
    mismatch_detail: str = ""
    retries: int | None = None
    unique_decodes: int | None = None
    peak_memory_bytes: int | None = None
    process_peak_rss_bytes: int | None = None
    engine_latency_ms: dict[str, float | None] = field(
        default_factory=lambda: {"min": None, "p50": None, "p95": None, "max": None}
    )
    client_latency_ms: dict[str, float | None] = field(
        default_factory=lambda: {"min": None, "p50": None, "p95": None, "max": None}
    )
    samples_engine_ms: list[float] = field(default_factory=list)
    samples_client_ms: list[float] = field(default_factory=list)
    wire_traffic: dict[str, Any] = field(default_factory=lambda: make_disjoint_wire_traffic(None))
    cache_protocol_status: str = "not_applicable"  # "verified" | "not_exposed" | "violation" | "not_applicable"
    cache_evidence: dict[str, Any] | None = None


def generate_seed42_stations() -> list[list[float]]:
    import numpy as np

    rng = np.random.default_rng(42)
    lats = rng.uniform(31.5, 39.5, size=50)
    lons = rng.uniform(105.5, 111.5, size=50)
    return [[float(lon), float(lat)] for lon, lat in zip(lons, lats)]


def _reconcile_rows(
    actual_rows: list[dict[str, Any]],
    expected_map: dict[tuple[Any, ...], float | None],
    key_fields: tuple[str, ...],
    value_field: str = "value",
    *,
    abs_tol: float = 1e-4,
    rel_tol: float = 1e-5,
) -> tuple[bool, str]:
    if len(actual_rows) != len(expected_map):
        return False, f"row count mismatch: actual={len(actual_rows)} expected={len(expected_map)}"
    seen: set[tuple[Any, ...]] = set()
    for row in actual_rows:
        key = tuple(row[k] for k in key_fields)
        if key in seen:
            return False, f"duplicate key {key}"
        seen.add(key)
        if key not in expected_map:
            return False, f"unexpected key {key}"
        exp_val = expected_map[key]
        act_val = row.get(value_field)
        if exp_val is None:
            if act_val is not None:
                return False, f"expected NULL at {key}, got {act_val!r}"
        else:
            if act_val is None:
                return False, f"unexpected NULL at {key}, expected {exp_val!r}"
            if not math.isclose(float(act_val), float(exp_val), rel_tol=rel_tol, abs_tol=abs_tol):
                return False, f"value mismatch at {key}: actual={act_val!r} expected={exp_val!r}"
    return True, ""


def _build_station_values_sql(stations: list[tuple[int, int, int]]) -> str:
    """Build SQL VALUES list (point_id, lat_idx, lon_idx) preserving duplicate requests."""
    return ", ".join(f"({pid}, {la}, {lo})" for pid, la, lo in stations)


def _reference_grid_read(
    store_path: pathlib.Path,
    array_name: str,
    mode: str,
) -> tuple[dict[tuple[Any, ...], float | None], float, int | None]:
    """Perform an independent full read via zarr-python / NumPy (outside DuckDB)."""
    import numpy as np
    import zarr

    t0 = time.perf_counter()
    grp = zarr.open_group(store_path, mode="r")
    arr = grp[array_name]
    full = np.asarray(arr[:])
    attrs = dict(arr.attrs)
    fill_val = arr.fill_value

    # Apply declared missing mask and optional scale/offset matching Zarr CF conventions
    data = full.astype(np.float64)
    if fill_val is not None and np.issubdtype(full.dtype, np.floating) and math.isnan(float(fill_val)):
        data = np.where(np.isnan(data), np.nan, data)
    elif "_FillValue" in attrs and attrs["_FillValue"] is not None:
        mv = float(attrs["_FillValue"])
        if math.isnan(mv):
            data = np.where(np.isnan(data), np.nan, data)
        else:
            data = np.where(full == attrs["_FillValue"], np.nan, data)
    elif "missing_value" in attrs and attrs["missing_value"] is not None:
        data = np.where(full == attrs["missing_value"], np.nan, data)

    if "scale_factor" in attrs:
        data = data * float(attrs["scale_factor"])
    if "add_offset" in attrs:
        data = data + float(attrs["add_offset"])

    result: dict[tuple[Any, ...], float | None] = {}
    if mode == "stations_72":
        points = [(1, 2), (3, 4), (1, 2)]
        for pid, (la, lo) in enumerate(points):
            for ti in range(24):
                v = float(data[ti, la, lo])
                result[(pid, ti, la, lo)] = None if math.isnan(v) else v
    elif mode == "edge_6":
        for la in range(3, 5):
            for lo in range(4, 7):
                v = float(data[0, la, lo])
                result[(0, la, lo)] = None if math.isnan(v) else v
    else:
        raise ValueError(f"Unknown reference grid mode: {mode!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms, int(full.nbytes)


def _reference_wn3_fixture_read(
    wn3_dir: pathlib.Path,
    mode: str,
) -> tuple[dict[tuple[Any, ...], float | None], float, int | None]:
    """Perform an independent full read on the local WN3 fixture via zarr-python / NumPy."""
    import numpy as np
    import zarr

    t0 = time.perf_counter()
    grp = zarr.open_group(wn3_dir, mode="r")["res_0p1"]
    lats = np.asarray(grp["lat"][:])
    lons = np.asarray(grp["lon"][:])
    leads = np.asarray(grp["prediction_timedelta"][:])
    lead_idx_map = {int(lh): i for i, lh in enumerate(leads)}
    arr = np.asarray(grp["temperature_2m_mean"][:])

    result: dict[tuple[Any, ...], float | None] = {}
    if mode == "series_50x360":
        stations = generate_seed42_stations()
        for pid, (lon, lat) in enumerate(stations):
            lat_i = int(np.argmin(np.abs(lats - lat)))
            lon_i = int(np.argmin(np.abs(lons - lon)))
            for lh in range(1, 361):
                v = float(arr[0, lead_idx_map[lh], lat_i, lon_i])
                result[(pid, lh)] = None if math.isnan(v) else v
    elif mode == "map_lead24":
        west, south, east, north = WN3_MAP_BOX
        lat_ids = np.where((lats >= south) & (lats <= north))[0]
        lon_ids = np.where((lons >= west) & (lons <= east))[0]
        l24 = lead_idx_map[24]
        for la in lat_ids:
            for lo in lon_ids:
                v = float(arr[0, l24, la, lo])
                result[(int(la), int(lo))] = None if math.isnan(v) else v
    else:
        raise ValueError(f"Unknown WN3 reference mode: {mode!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms, int(arr.nbytes)


def _run_engine_comparison(
    *,
    workload: str,
    cache_state: str,
    engine: str,
    cli: pathlib.Path,
    load_prefix: str,
    warmup_sql: str | None,
    timed_sql: str,
    report_fn: str | None,
    expected_map: dict[tuple[Any, ...], float | None],
    key_fields: tuple[str, ...],
    value_field: str,
    iterations: int,
    abs_tol: float = 1e-4,
    timeout: int = 120,
    env: dict[str, str] | None = None,
    require_coordinate: bool = True,
) -> ComparisonEntry:
    """Execute matched query across `iterations` fresh processes for one engine & cache state."""
    entry = ComparisonEntry(
        workload=workload,
        cache_state=cache_state,
        engine=engine,
        status="passed",
        iterations=iterations,
    )
    engine_samples: list[float] = []
    client_samples: list[float] = []
    last_report: dict[str, Any] | None = None
    last_rss: int | None = None
    last_ev: cp.CacheEvidence | None = None
    last_row_count: int | None = None
    cache_status = "not_exposed" if report_fn is None else "verified"

    for it in range(iterations):
        parts: list[str] = [load_prefix]
        warmup_rep_idx: int | None = None
        if cache_state in ("metadata_warm", "data_warm") and warmup_sql:
            parts.append(warmup_sql)
            if report_fn:
                parts.append(f"SELECT * FROM {report_fn}() LIMIT 1;")
                warmup_rep_idx = 1  # array[0] = warmup rows, array[1] = warmup report
        parts.append(timed_sql)
        if report_fn:
            parts.append(f"SELECT * FROM {report_fn}() LIMIT 1;")

        full_sql = "\n".join(parts) + "\n"
        rc, stdout, stderr, client_ms, rss_bytes = run_duckdb_with_rss(
            cli, full_sql, unsigned=(engine == "zarrzuela"), json_output=True, timeout=timeout, env=env
        )
        last_rss = rss_bytes

        if rc != 0:
            lower = stderr.lower()
            # Detect unsupported features/codecs/layouts in community reader cleanly
            if engine == "community_zarr" and any(
                tok in lower
                for tok in (
                    "not implemented",
                    "unsupported",
                    "unknown codec",
                    "binder error",
                    "not supported",
                    "invalid input error",
                )
            ):
                entry.status = "unsupported"
                entry.reason = stderr.strip().splitlines()[-1][:240]
                entry.failed += 1
                entry.correctness_ok = None
                entry.cache_protocol_status = "not_applicable"
                return entry

            entry.failed += 1
            entry.mismatch_detail = f"iter {it + 1} failed (rc={rc}): {stderr.strip()[:240]}"
            engine_samples.append(math.inf)
            client_samples.append(math.inf)
            continue

        arrays = _parse_all_json_arrays(stdout)
        if report_fn:
            expected_min = 4 if (warmup_rep_idx is not None) else 2
            if len(arrays) < expected_min:
                entry.failed += 1
                entry.mismatch_detail = f"iter {it + 1}: missing report output arrays ({len(arrays)} < {expected_min})"
                engine_samples.append(math.inf)
                client_samples.append(math.inf)
                continue
            scan_rows = arrays[-2]
            rep_row = arrays[-1][-1] if arrays[-1] else None
            last_report = rep_row

            if rep_row is not None:
                try:
                    ev = cp.CacheEvidence.from_report_row(rep_row, source_kind="public_reports")
                    last_ev = ev
                    if cache_state == "cold":
                        cp.assert_cold_run(ev)
                    elif cache_state == "metadata_warm":
                        w_rep = arrays[warmup_rep_idx][-1] if warmup_rep_idx is not None and arrays[warmup_rep_idx] else None
                        if w_rep is None:
                            raise cp.CacheProtocolViolation("Missing metadata warmup report row")
                        w_ev = cp.CacheEvidence.from_report_row(w_rep, source_kind="public_reports")
                        cp.assert_metadata_only_warmup(w_ev, require_coordinate=require_coordinate)
                        cp.assert_warm_metadata_cold_data(ev, require_coordinate=require_coordinate)
                    elif cache_state == "data_warm":
                        # Expect at least one positive hit across metadata/coordinate/decoded layers
                        if sum(ev.layers[name].hits for name in cp.CACHE_LAYERS) <= 0:
                            raise cp.CacheProtocolViolation("data_warm run recorded zero cache hits")
                except cp.CacheProtocolViolation as exc:
                    cache_status = "violation"
                    entry.reason = str(exc)
        else:
            scan_rows = arrays[-1] if arrays else []

        last_row_count = len(scan_rows)
        ok, err = _reconcile_rows(scan_rows, expected_map, key_fields, value_field, abs_tol=abs_tol)
        if not ok:
            entry.failed += 1
            entry.mismatch_detail = f"iter {it + 1}: {err}"
            engine_samples.append(math.inf)
            client_samples.append(math.inf)
            continue

        entry.succeeded += 1
        client_samples.append(client_ms)
        if last_report and isinstance(last_report.get("elapsed_ms"), (int, float)) and not isinstance(last_report.get("elapsed_ms"), bool):
            engine_samples.append(float(last_report["elapsed_ms"]))
        else:
            engine_samples.append(client_ms)

    entry.row_count = last_row_count
    entry.correctness_ok = (entry.failed == 0 and entry.succeeded == iterations)
    entry.samples_engine_ms = [round(v, 3) if math.isfinite(v) else -1.0 for v in engine_samples]
    entry.samples_client_ms = [round(v, 3) if math.isfinite(v) else -1.0 for v in client_samples]
    entry.engine_latency_ms = summarize_latency(engine_samples)
    entry.client_latency_ms = summarize_latency(client_samples)
    entry.process_peak_rss_bytes = last_rss
    entry.cache_protocol_status = cache_status
    entry.cache_evidence = last_ev.to_dict() if last_ev else None

    if last_report:
        entry.retries = int(last_report["retries"]) if isinstance(last_report.get("retries"), int) else None
        entry.unique_decodes = (
            int(last_report["unique_decodes"]) if isinstance(last_report.get("unique_decodes"), int) else None
        )
        entry.peak_memory_bytes = (
            int(last_report["peak_bytes"]) if isinstance(last_report.get("peak_bytes"), int) else None
        )
        entry.wire_traffic = make_disjoint_wire_traffic(last_report)
    else:
        entry.wire_traffic = make_disjoint_wire_traffic(None)

    if entry.failed > 0:
        entry.status = "failed"
    elif cache_status == "violation":
        entry.status = "failed"
    else:
        entry.status = "passed"
    return entry


def _run_reference_entry(
    workload: str,
    cache_state: str,
    loader_fn: Any,
    iterations: int,
) -> tuple[ComparisonEntry, dict[tuple[Any, ...], float | None]]:
    samples: list[float] = []
    expected_map: dict[tuple[Any, ...], float | None] = {}
    est_bytes: int | None = None
    for _ in range(iterations):
        expected_map, elapsed_ms, est_bytes = loader_fn()
        samples.append(elapsed_ms)
    entry = ComparisonEntry(
        workload=workload,
        cache_state=cache_state,
        engine="zarr_python",
        status="passed",
        iterations=iterations,
        succeeded=iterations,
        failed=0,
        correctness_ok=True,
        row_count=len(expected_map),
        retries=0,
        unique_decodes=1,
        peak_memory_bytes=est_bytes,
        engine_latency_ms=summarize_latency(samples),
        client_latency_ms=summarize_latency(samples),
        samples_engine_ms=[round(v, 3) for v in samples],
        samples_client_ms=[round(v, 3) for v in samples],
        wire_traffic=make_disjoint_wire_traffic(None),
        cache_protocol_status="not_applicable",
        reason="independent full reference read (zarr-python/NumPy)",
    )
    return entry, expected_map


def _build_offline_workloads(fixtures_dir: pathlib.Path, profile: str) -> list[dict[str, Any]]:
    grid_v2 = fixtures_dir / "grid.zarr"
    grid_v3 = fixtures_dir / "grid_v3.zarr"
    wn3_dir = fixtures_dir / "wn3"
    workloads: list[dict[str, Any]] = []

    if profile in ("all", "grid_v2") and grid_v2.is_dir():
        st_values = _build_station_values_sql([(0, 1, 2), (1, 3, 4), (2, 1, 2)])
        workloads.append(
            {
                "name": "grid_v2_stations_72",
                "kind": "grid",
                "store": grid_v2,
                "array": "temperature",
                "ref_mode": "stations_72",
                "key_fields": ("point_id", "time_idx", "lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'temperature', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "zz_sql": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'temperature', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "comm_warmup_meta": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx "
                    f"FROM read_zarr({sql_quote(grid_v2)}, array_path := 'temperature') LIMIT 0;"
                ),
                "comm_sql": (
                    f"WITH stations(point_id, lat_idx, lon_idx) AS (VALUES {st_values}) "
                    f"SELECT s.point_id, z.time AS time_idx, z.lat AS lat_idx, z.lon AS lon_idx, "
                    f"z.temperature AS value "
                    f"FROM read_zarr({sql_quote(grid_v2)}, array_path := 'temperature') z "
                    "JOIN stations s ON z.lat = s.lat_idx AND z.lon = s.lon_idx "
                    "WHERE z.time >= 0 AND z.time < 24;"
                ),
                "community_supported": True,
                "unsupported_reason": "",
            }
        )
        workloads.append(
            {
                "name": "grid_v2_edge_6",
                "kind": "grid",
                "store": grid_v2,
                "array": "temperature",
                "ref_mode": "edge_6",
                "key_fields": ("time_idx", "lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT time_idx, lat_idx, lon_idx "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'temperature', "
                    "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
                ),
                "zz_sql": (
                    f"SELECT time_idx, lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'temperature', "
                    "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
                ),
                "comm_warmup_meta": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx "
                    f"FROM read_zarr({sql_quote(grid_v2)}, array_path := 'temperature') LIMIT 0;"
                ),
                "comm_sql": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx, temperature AS value "
                    f"FROM read_zarr({sql_quote(grid_v2)}, array_path := 'temperature') "
                    "WHERE time >= 0 AND time < 1 AND lat >= 3 AND lat < 5 AND lon >= 4 AND lon < 7;"
                ),
                "community_supported": True,
                "unsupported_reason": "",
            }
        )
        workloads.append(
            {
                "name": "grid_v2_packed_72",
                "kind": "grid",
                "store": grid_v2,
                "array": "packed_temp",
                "ref_mode": "stations_72",
                "key_fields": ("point_id", "time_idx", "lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'packed_temp', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "zz_sql": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(grid_v2)}, 'packed_temp', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "comm_warmup_meta": None,
                "comm_sql": None,
                "community_supported": False,
                "unsupported_reason": "community reader does not guarantee mask-before-scale CF unpacking semantics",
            }
        )

    if profile in ("all", "grid_v3") and grid_v3.is_dir():
        st_values = _build_station_values_sql([(0, 1, 2), (1, 3, 4), (2, 1, 2)])
        workloads.append(
            {
                "name": "grid_v3_stations_72",
                "kind": "grid",
                "store": grid_v3,
                "array": "temperature",
                "ref_mode": "stations_72",
                "key_fields": ("point_id", "time_idx", "lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx "
                    f"FROM zarrzuela_scan({sql_quote(grid_v3)}, 'temperature', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "zz_sql": (
                    f"SELECT point_id, time_idx, lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(grid_v3)}, 'temperature', "
                    "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], "
                    "points := [[1, 2], [3, 4], [1, 2]]);"
                ),
                "comm_warmup_meta": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx "
                    f"FROM read_zarr({sql_quote(grid_v3)}, array_path := 'temperature') LIMIT 0;"
                ),
                "comm_sql": (
                    f"WITH stations(point_id, lat_idx, lon_idx) AS (VALUES {st_values}) "
                    f"SELECT s.point_id, z.time AS time_idx, z.lat AS lat_idx, z.lon AS lon_idx, "
                    f"z.temperature AS value "
                    f"FROM read_zarr({sql_quote(grid_v3)}, array_path := 'temperature') z "
                    "JOIN stations s ON z.lat = s.lat_idx AND z.lon = s.lon_idx "
                    "WHERE z.time >= 0 AND z.time < 24;"
                ),
                "community_supported": True,
                "unsupported_reason": "",
            }
        )
        workloads.append(
            {
                "name": "grid_v3_edge_6",
                "kind": "grid",
                "store": grid_v3,
                "array": "temperature",
                "ref_mode": "edge_6",
                "key_fields": ("time_idx", "lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT time_idx, lat_idx, lon_idx "
                    f"FROM zarrzuela_scan({sql_quote(grid_v3)}, 'temperature', "
                    "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
                ),
                "zz_sql": (
                    f"SELECT time_idx, lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(grid_v3)}, 'temperature', "
                    "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
                ),
                "comm_warmup_meta": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx "
                    f"FROM read_zarr({sql_quote(grid_v3)}, array_path := 'temperature') LIMIT 0;"
                ),
                "comm_sql": (
                    f"SELECT time AS time_idx, lat AS lat_idx, lon AS lon_idx, temperature AS value "
                    f"FROM read_zarr({sql_quote(grid_v3)}, array_path := 'temperature') "
                    "WHERE time >= 0 AND time < 1 AND lat >= 3 AND lat < 5 AND lon >= 4 AND lon < 7;"
                ),
                "community_supported": True,
                "unsupported_reason": "",
            }
        )

    if profile in ("all", "wn3_fixture") and wn3_dir.is_dir():
        stations = generate_seed42_stations()
        truth_path = wn3_dir / "forecast_truth.json"
        comm_join_values = ""
        if truth_path.is_file():
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            st_rows = truth.get("stations_seed42", [])
            comm_join_values = ", ".join(
                f"({int(r['point_id'])}, {float(r['matched_lat'])!r}, {float(r['matched_lon'])!r})"
                for r in st_rows
            )

        workloads.append(
            {
                "name": "wn3_fixture_stations_50x360",
                "kind": "wn3_fixture",
                "store": wn3_dir,
                "array": WN3_ARRAY,
                "ref_mode": "series_50x360",
                "key_fields": ("point_id", "lead_hours"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT point_id, init_time, lead_hours, longitude, latitude "
                    f"FROM zarrzuela_scan({sql_quote(wn3_dir)}, {sql_quote(WN3_ARRAY)}, "
                    f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [1, 361], "
                    f"locations := {stations!r});"
                ),
                "zz_sql": (
                    f"SELECT point_id, lead_hours, value "
                    f"FROM zarrzuela_scan({sql_quote(wn3_dir)}, {sql_quote(WN3_ARRAY)}, "
                    f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [1, 361], "
                    f"locations := {stations!r}, objective := 'auto');"
                ),
                "comm_warmup_meta": (
                    f"SELECT init_time, prediction_timedelta, lat, lon "
                    f"FROM read_zarr({sql_quote(wn3_dir)}, array_path := {sql_quote(WN3_ARRAY)}) LIMIT 0;"
                ),
                "comm_sql": (
                    f"WITH stations(point_id, matched_lat, matched_lon) AS (VALUES {comm_join_values}) "
                    f"SELECT s.point_id, z.prediction_timedelta AS lead_hours, z.value "
                    f"FROM read_zarr({sql_quote(wn3_dir)}, array_path := {sql_quote(WN3_ARRAY)}) z "
                    "JOIN stations s ON z.lat = s.matched_lat AND z.lon = s.matched_lon "
                    "WHERE z.init_time = TIMESTAMP '2026-12-22 00:00:00' "
                    "AND z.prediction_timedelta >= 1 AND z.prediction_timedelta < 361;"
                )
                if comm_join_values
                else None,
                "community_supported": bool(comm_join_values),
                "unsupported_reason": "" if comm_join_values else "forecast_truth.json missing matched station coordinates",
            }
        )
        workloads.append(
            {
                "name": "wn3_fixture_map_lead24",
                "kind": "wn3_fixture",
                "store": wn3_dir,
                "array": WN3_ARRAY,
                "ref_mode": "map_lead24",
                "key_fields": ("lat_idx", "lon_idx"),
                "value_field": "value",
                "zz_warmup_meta": (
                    f"SELECT lat_idx, lon_idx, latitude, longitude "
                    f"FROM zarrzuela_scan({sql_quote(wn3_dir)}, {sql_quote(WN3_ARRAY)}, "
                    f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [24, 25], "
                    f"bbox := {WN3_MAP_BOX!r});"
                ),
                "zz_sql": (
                    f"SELECT lat_idx, lon_idx, value "
                    f"FROM zarrzuela_scan({sql_quote(wn3_dir)}, {sql_quote(WN3_ARRAY)}, "
                    f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [24, 25], "
                    f"bbox := {WN3_MAP_BOX!r}, objective := 'auto');"
                ),
                "comm_warmup_meta": None,
                "comm_sql": None,
                "community_supported": False,
                "unsupported_reason": "community reader outputs coordinate labels rather than source (lat_idx, lon_idx) indices and lacks WN3 publication gating",
            }
        )

    return workloads


def run_offline_comparisons(
    *,
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
    profile: str,
    cache_states: list[str],
    iterations: int,
    comm_info: dict[str, Any],
    report_fn: str | None,
) -> tuple[list[ComparisonEntry], list[dict[str, str]]]:
    workloads = _build_offline_workloads(fixtures_dir, profile)
    if not workloads:
        raise FileNotFoundError(
            f"No offline fixtures matched profile={profile!r} under {fixtures_dir}. "
            "Run grid.py / forecast.py first."
        )

    entries: list[ComparisonEntry] = []
    unsupported_notes: list[dict[str, str]] = [
        {
            "workload": "wn3_publication_gating",
            "engine": "community_zarr",
            "status": "unsupported",
            "reason": "community zarr reader does not enforce is_processed / max_lead_hours publication checks",
        },
        {
            "workload": "era5_preliminary_and_pressure_semantics",
            "engine": "community_zarr",
            "status": "unsupported",
            "reason": "community zarr reader does not enforce ERA5 final vs ERA5T provisional gating or objective := 'bandwidth' partial Blosc planning",
        },
    ]
    zz_load = f"LOAD {sql_quote(extension)};"
    comm_load = "LOAD zarr;"

    for wl in workloads:
        name = wl["name"]
        if wl["kind"] == "grid":
            ref_loader = lambda w=wl: _reference_grid_read(w["store"], w["array"], w["ref_mode"])
        else:
            ref_loader = lambda w=wl: _reference_wn3_fixture_read(w["store"], w["ref_mode"])

        # Reference read once per cache state (independent full read, no DuckDB cache)
        ref_entry, expected_map = _run_reference_entry(name, "cold", ref_loader, iterations=1)
        entries.append(ref_entry)

        for state in cache_states:
            zz_warmup = wl["zz_warmup_meta"] if state == "metadata_warm" else (wl["zz_sql"] if state == "data_warm" else None)
            zz_entry = _run_engine_comparison(
                workload=name,
                cache_state=state,
                engine="zarrzuela",
                cli=cli,
                load_prefix=zz_load,
                warmup_sql=zz_warmup,
                timed_sql=wl["zz_sql"],
                report_fn=report_fn,
                expected_map=expected_map,
                key_fields=wl["key_fields"],
                value_field=wl["value_field"],
                iterations=iterations,
                require_coordinate=(wl["kind"] != "grid"),
            )
            entries.append(zz_entry)

            if not comm_info["available"]:
                entries.append(
                    ComparisonEntry(
                        workload=name,
                        cache_state=state,
                        engine="community_zarr",
                        status="unavailable",
                        reason=comm_info["reason"] or "community zarr extension not installed",
                        cache_protocol_status="not_applicable",
                    )
                )
            elif not wl["community_supported"] or not wl["comm_sql"]:
                entries.append(
                    ComparisonEntry(
                        workload=name,
                        cache_state=state,
                        engine="community_zarr",
                        status="unsupported",
                        reason=wl["unsupported_reason"],
                        cache_protocol_status="not_applicable",
                    )
                )
                unsupported_notes.append(
                    {
                        "workload": name,
                        "engine": "community_zarr",
                        "status": "unsupported",
                        "reason": wl["unsupported_reason"],
                    }
                )
            else:
                comm_warmup = (
                    wl["comm_warmup_meta"]
                    if state == "metadata_warm"
                    else (wl["comm_sql"] if state == "data_warm" else None)
                )
                comm_entry = _run_engine_comparison(
                    workload=name,
                    cache_state=state,
                    engine="community_zarr",
                    cli=cli,
                    load_prefix=comm_load,
                    warmup_sql=comm_warmup,
                    timed_sql=wl["comm_sql"],
                    report_fn=None,
                    expected_map=expected_map,
                    key_fields=wl["key_fields"],
                    value_field=wl["value_field"],
                    iterations=iterations,
                )
                entries.append(comm_entry)

    return entries, unsupported_notes


def _fetch_era5_pinned_truth(obj: dict[str, Any]) -> tuple[dict[tuple[Any, ...], float | None], float, int]:
    import numcodecs
    import numpy as np

    t0 = time.perf_counter()
    url = f"{ARCO_ERA5_HTTP_BASE}/{obj['array_path']}/{obj['chunk_key']}?generation={obj['generation']}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        raw = resp.read()
    decoded = numcodecs.blosc.decompress(raw)
    arr = np.frombuffer(decoded, dtype="<f4")
    if obj["level_idx"] is None:
        grid = arr.reshape(1, 721, 1440)
        val = float(grid[0, obj["lat_idx"], obj["lon_idx"]])
        expected = {(obj["time_idx"], obj["lat_idx"], obj["lon_idx"]): val}
    else:
        grid = arr.reshape(1, 37, 721, 1440)
        val = float(grid[0, obj["level_idx"], obj["lat_idx"], obj["lon_idx"]])
        expected = {(obj["time_idx"], obj["level_idx"], obj["lat_idx"], obj["lon_idx"]): val}
    return expected, (time.perf_counter() - t0) * 1000.0, len(raw)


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


def run_online_comparisons(
    *,
    cli: pathlib.Path,
    extension: pathlib.Path,
    profile: str,
    cache_states: list[str],
    iterations: int,
    comm_info: dict[str, Any],
    report_fn: str | None,
    truth_json: pathlib.Path | None,
) -> tuple[list[ComparisonEntry], list[dict[str, str]]]:
    entries: list[ComparisonEntry] = []
    unsupported_notes: list[dict[str, str]] = []
    zz_load = f"LOAD {sql_quote(extension)};"

    if profile == "era5":
        for obj in ERA5_PINNED_OBJECTS:
            expected_map, ref_ms, whole_bytes = _fetch_era5_pinned_truth(obj)
            entries.append(
                ComparisonEntry(
                    workload=obj["name"],
                    cache_state="cold",
                    engine="zarr_python",
                    status="passed",
                    iterations=1,
                    succeeded=1,
                    correctness_ok=True,
                    row_count=1,
                    peak_memory_bytes=whole_bytes,
                    engine_latency_ms=summarize_latency([ref_ms]),
                    client_latency_ms=summarize_latency([ref_ms]),
                    samples_engine_ms=[round(ref_ms, 3)],
                    samples_client_ms=[round(ref_ms, 3)],
                    reason=f"independent full GCS read generation={obj['generation']}",
                )
            )
            if obj["level_idx"] is None:
                slices_sql = f"MAP {{'time': [{obj['time_idx']}, {obj['time_idx'] + 1}], 'latitude': [{obj['lat_idx']}, {obj['lat_idx'] + 1}], 'longitude': [{obj['lon_idx']}, {obj['lon_idx'] + 1}]}}"
                key_fields = ("time_idx", "latitude_idx", "longitude_idx")
                select_cols = "time_idx, latitude_idx, longitude_idx, value"
                meta_cols = "time_idx, latitude_idx, longitude_idx"
            else:
                slices_sql = f"MAP {{'time': [{obj['time_idx']}, {obj['time_idx'] + 1}], 'level': [{obj['level_idx']}, {obj['level_idx'] + 1}], 'latitude': [{obj['lat_idx']}, {obj['lat_idx'] + 1}], 'longitude': [{obj['lon_idx']}, {obj['lon_idx'] + 1}]}}"
                key_fields = ("time_idx", "level_idx", "latitude_idx", "longitude_idx")
                select_cols = "time_idx, level_idx, latitude_idx, longitude_idx, value"
                meta_cols = "time_idx, level_idx, latitude_idx, longitude_idx"

            for state in cache_states:
                for objective in ("bandwidth", "auto"):
                    wl_name = f"{obj['name']}_{objective}"
                    zz_sql = (
                        f"SELECT {select_cols} FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, "
                        f"{sql_quote(obj['array_path'])}, slices := {slices_sql}, "
                        f"objective := {sql_quote(objective)});"
                    )
                    zz_meta = (
                        f"SELECT {meta_cols} FROM zarrzuela_scan({sql_quote(ARCO_ERA5_URI)}, "
                        f"{sql_quote(obj['array_path'])}, slices := {slices_sql}, "
                        f"objective := {sql_quote(objective)});"
                    )
                    warmup = zz_meta if state == "metadata_warm" else (zz_sql if state == "data_warm" else None)
                    entries.append(
                        _run_engine_comparison(
                            workload=wl_name,
                            cache_state=state,
                            engine="zarrzuela",
                            cli=cli,
                            load_prefix=zz_load,
                            warmup_sql=warmup,
                            timed_sql=zz_sql,
                            report_fn=report_fn,
                            expected_map=expected_map,
                            key_fields=key_fields,
                            value_field="value",
                            iterations=iterations,
                            timeout=180,
                        )
                    )
                    unsupported_notes.append(
                        {
                            "workload": wl_name,
                            "engine": "community_zarr",
                            "status": "unsupported" if comm_info["available"] else "unavailable",
                            "reason": "community reader lacks objective/partial Blosc range planning and version-pinned generation telemetry",
                        }
                    )
        return entries, unsupported_notes

    # Online WN3
    if not _adc_configured():
        entries.append(
            ComparisonEntry(
                workload="wn3_online_50x360",
                cache_state="metadata_warm",
                engine="zarrzuela",
                status="unavailable",
                reason="outstanding_missing_auth: no user ADC credentials configured",
            )
        )
        return entries, [
            {
                "workload": "wn3_online_50x360",
                "engine": "community_zarr",
                "status": "unsupported",
                "reason": "community reader lacks WN3 ADC scoping, publication gating, and shard-directory sharing telemetry",
            }
        ]

    if truth_json is None or not truth_json.is_file():
        entries.append(
            ComparisonEntry(
                workload="wn3_online_50x360",
                cache_state="metadata_warm",
                engine="zarrzuela",
                status="unavailable",
                reason="online WN3 comparison requires --truth-json with precomputed independent truth",
            )
        )
        return entries, unsupported_notes

    raw_truth = json.loads(truth_json.read_text(encoding="utf-8"))
    series_map: dict[tuple[Any, ...], float | None] = {
        (int(r["point_id"]), int(r["lead_hours"])): (None if r["value"] is None else float(r["value"]))
        for r in raw_truth["series_18000"]
    }
    stations = generate_seed42_stations()
    zz_meta = (
        f"SELECT point_id, init_time, lead_hours, longitude, latitude "
        f"FROM zarrzuela_scan({sql_quote(WN3_URI)}, {sql_quote(WN3_ARRAY)}, "
        f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [1, 361], "
        f"locations := {stations!r});"
    )
    zz_sql = (
        f"SELECT point_id, lead_hours, value "
        f"FROM zarrzuela_scan({sql_quote(WN3_URI)}, {sql_quote(WN3_ARRAY)}, "
        f"init_time := {sql_quote(WN3_INIT_FULL)}, lead_range := [1, 361], "
        f"locations := {stations!r}, objective := 'auto');"
    )
    for state in cache_states:
        warmup = zz_meta if state == "metadata_warm" else (zz_sql if state == "data_warm" else None)
        entries.append(
            _run_engine_comparison(
                workload="wn3_online_50x360",
                cache_state=state,
                engine="zarrzuela",
                cli=cli,
                load_prefix=zz_load,
                warmup_sql=warmup,
                timed_sql=zz_sql,
                report_fn=report_fn,
                expected_map=series_map,
                key_fields=("point_id", "lead_hours"),
                value_field="value",
                iterations=iterations,
                timeout=180,
            )
        )
    unsupported_notes.append(
        {
            "workload": "wn3_online_50x360",
            "engine": "community_zarr",
            "status": "unsupported" if comm_info["available"] else "unavailable",
            "reason": "community reader lacks WN3 publication gating, ADC scoping, and cache-protocol layer counters",
        }
    )
    return entries, unsupported_notes


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown comparison report."""
    lines: list[str] = []
    lines.append("# Zarrzuela Comparison Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: {report['timestamp_utc']}")
    lines.append(f"- **Mode / Profile**: `{report['mode']}` / `{report['profile']}`")
    lines.append(f"- **DuckDB version**: `{report['duckdb_version']}` (`{report['cli_version_banner']}`)")
    ext_meta = report.get("extension_metadata") or {}
    lines.append(f"- **Zarrzuela version**: `{ext_meta.get('extension_version', 'unknown')}` (ABI `{ext_meta.get('abi_type', 'unknown')}`, platform `{ext_meta.get('duckdb_platform', 'unknown')}`)")
    comm = report["community_reader"]
    if comm["available"]:
        lines.append(f"- **Community `zarr` reader**: `{comm['version']}`")
    else:
        lines.append(f"- **Community `zarr` reader**: unavailable ({comm['reason']})")
    host = report["host"]
    mem_gb = f"{host['mem_total_bytes'] / (1024 ** 3):.1f} GiB" if host.get("mem_total_bytes") else "n/a"
    lines.append(
        f"- **Host**: {host['os']} {host['os_release']} `{host['machine']}`, "
        f"{host['cpu_count']} CPUs ({host['cpu_model']}), RAM {mem_gb}"
    )
    lines.append(f"- **Reference readers**: `{report['reference_versions']}`")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| Workload | Cache state | Engine | Status | Rows | Retries | Min / p50 / p95 / Max (ms) | "
        "Peak mem (B) | Unique decodes | Disjoint wire (meta/idx/pay/extra/fail) | Meas. subtotal* |"
    )
    lines.append("| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |")

    def _fmt(v: Any) -> str:
        return "n/a" if v is None else str(v)

    for r in report["comparisons"]:
        lat = r["engine_latency_ms"]
        lat_str = f"{_fmt(lat['min'])} / {_fmt(lat['p50'])} / {_fmt(lat['p95'])} / {_fmt(lat['max'])}"
        wt = r["wire_traffic"]
        if wt.get("exposed"):
            wire_str = (
                f"{_fmt(wt['metadata_bytes'])}/{_fmt(wt['index_bytes'])}/"
                f"{_fmt(wt['payload_bytes'])}/{_fmt(wt['extra_bytes'])}/{_fmt(wt['failed_bytes'])}"
            )
            meas_str = _fmt(wt["measurement_wire_bytes_overlapping"])
        else:
            wire_str = "n/a"
            meas_str = "n/a"
        peak_val = r["peak_memory_bytes"] if r["peak_memory_bytes"] is not None else r["process_peak_rss_bytes"]
        lines.append(
            f"| `{r['workload']}` | `{r['cache_state']}` | `{r['engine']}` | `{r['status']}` | "
            f"{_fmt(r['row_count'])} | {_fmt(r['retries'])} | {lat_str} | {_fmt(peak_val)} | "
            f"{_fmt(r['unique_decodes'])} | {wire_str} | {meas_str} |"
        )

    lines.append("")
    lines.append(
        "_*`measurement_wire_bytes` overlaps the disjoint byte categories (metadata/index/payload/extra/failed) and must never be added to them._"
    )

    if report.get("unsupported_comparisons"):
        lines.append("")
        lines.append("## Unsupported / Unavailable Comparisons")
        lines.append("")
        lines.append("| Workload | Engine | Status | Reason |")
        lines.append("| --- | --- | --- | --- |")
        for note in report["unsupported_comparisons"]:
            lines.append(
                f"| `{note['workload']}` | `{note['engine']}` | `{note['status']}` | {note['reason']} |"
            )

    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    # 1. Nearest-rank latency statistics with failure ranked last
    stats = summarize_latency([40.0, 10.0, 30.0, 20.0, math.inf])
    assert stats == {"min": 10.0, "p50": 30.0, "p95": None, "max": 40.0}, stats

    stats_20 = summarize_latency([float(i) for i in range(1, 20)] + [math.inf])
    assert stats_20 == {"min": 1.0, "p50": 10.0, "p95": 19.0, "max": 19.0}, stats_20

    # 2. Disjoint wire traffic keeps overlapping subtotal strictly separate
    wt = make_disjoint_wire_traffic(
        {
            "metadata_bytes": 100,
            "index_bytes": 50,
            "payload_bytes": 200,
            "extra_bytes": 20,
            "failed_bytes": 10,
            "measurement_wire_bytes": 280,
        }
    )
    assert wt["disjoint_total_bytes"] == 380
    assert wt["measurement_wire_bytes_overlapping"] == 280

    # 3. Host info and reference versions
    host = collect_host_info()
    assert host["os"] and host["machine"] and host["cpu_count"]
    refs = collect_reference_versions()
    assert refs["python"]

    # 4. Extension footer parser against staged artifact if present
    for ver in ("2.0.0", "2.0.1"):
        ext = REPO_ROOT / "build" / ver / "zarrzuela.duckdb_extension"
        if ext.is_file():
            meta = parse_extension_footer_version(ext)
            assert meta is not None and meta["abi_type"] == "CPP" and meta["duckdb_version"] == f"v{ver}", meta

    # 5. Independent reference reads on local fixtures if present
    grid_v2 = REPO_ROOT / "build" / "fixtures" / "grid.zarr"
    if grid_v2.is_dir():
        ref_st, _, _ = _reference_grid_read(grid_v2, "temperature", "stations_72")
        assert len(ref_st) == 72
        ref_edge, _, _ = _reference_grid_read(grid_v2, "temperature", "edge_6")
        assert len(ref_edge) == 6
    wn3_dir = REPO_ROOT / "build" / "fixtures" / "wn3"
    if wn3_dir.is_dir():
        ref_series, _, _ = _reference_wn3_fixture_read(wn3_dir, "series_50x360")
        assert len(ref_series) == 18000
        ref_map, _, _ = _reference_wn3_fixture_read(wn3_dir, "map_lead24")
        assert len(ref_map) == 270

    # 6. Markdown rendering check
    sample_report = {
        "timestamp_utc": "2026-12-27T00:00:00Z",
        "mode": "offline",
        "profile": "all",
        "duckdb_version": "2.0.0",
        "cli_version_banner": "v2.0.0",
        "extension_metadata": {"extension_version": "0.1.0", "abi_type": "CPP", "duckdb_platform": "linux_arm64"},
        "community_reader": {"available": False, "version": None, "reason": "not installed"},
        "host": host,
        "reference_versions": refs,
        "comparisons": [asdict(ComparisonEntry(workload="grid_v2_stations_72", cache_state="cold", engine="zarrzuela", status="passed", row_count=72, wire_traffic=wt))],
        "unsupported_comparisons": [{"workload": "wn3_pub", "engine": "community_zarr", "status": "unsupported", "reason": "no gating"}],
    }
    md = render_markdown(sample_report)
    assert "# Zarrzuela Comparison Report" in md
    assert "grid_v2_stations_72" in md
    assert "measurement_wire_bytes" in md

    print("compare.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    supported = load_supported_versions()
    parser = argparse.ArgumentParser(
        description="Matched-selection benchmark and correctness comparison harness (T053)."
    )
    parser.add_argument("--duckdb-version", choices=supported, default=None, help="Pinned DuckDB version.")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--profile", choices=ALL_PROFILES, default="all")
    parser.add_argument(
        "--cache-state",
        choices=("all",) + ALL_CACHE_STATES,
        default="all",
        help="Run cold, metadata_warm, data_warm, or all three separated cache states.",
    )
    parser.add_argument("--iterations", type=int, default=1, help="Measured fresh-process iterations per case.")
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=REPO_ROOT / "build" / "fixtures")
    parser.add_argument("--truth-json", type=pathlib.Path, default=None, help="Precomputed truth JSON for online WN3.")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    parser.add_argument("--markdown-report", type=pathlib.Path, default=None)
    parser.add_argument("--skip-community-if-unavailable", action="store_true")
    parser.add_argument("--verify-cli-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.duckdb_version:
        parser.error("--duckdb-version is required unless --self-test is passed")
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    if args.mode == "online" and args.profile not in ONLINE_PROFILES:
        parser.error(f"--mode online requires --profile in {ONLINE_PROFILES}; got {args.profile!r}")
    if args.mode == "offline" and args.profile not in OFFLINE_PROFILES:
        parser.error(f"--mode offline requires --profile in {OFFLINE_PROFILES}; got {args.profile!r}")

    cli_path = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    ext_path = args.extension or (REPO_ROOT / "build" / args.duckdb_version / "zarrzuela.duckdb_extension")
    cache_states = list(ALL_CACHE_STATES) if args.cache_state == "all" else [args.cache_state]

    try:
        banner = verify_cli_version(cli_path, args.duckdb_version)
        if args.verify_cli_only:
            print(f"CLI version verified: {banner}")
            return 0
        if not ext_path.is_file():
            raise FileNotFoundError(f"Staged extension not found: {ext_path}")

        comm_info = probe_community_zarr(cli_path)
        funcs = list_zarrzuela_functions(cli_path, ext_path)
        report_fn = "zarrzuela_reports" if "zarrzuela_reports" in funcs else None
        ext_meta = parse_extension_footer_version(ext_path)

        if args.mode == "offline":
            entries, unsupported_notes = run_offline_comparisons(
                cli=cli_path,
                extension=ext_path,
                fixtures_dir=args.fixtures_dir,
                profile=args.profile,
                cache_states=cache_states,
                iterations=args.iterations,
                comm_info=comm_info,
                report_fn=report_fn,
            )
        else:
            entries, unsupported_notes = run_online_comparisons(
                cli=cli_path,
                extension=ext_path,
                profile=args.profile,
                cache_states=cache_states,
                iterations=args.iterations,
                comm_info=comm_info,
                report_fn=report_fn,
                truth_json=args.truth_json,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Deduplicate unsupported notes preserving order
    dedup_notes: list[dict[str, str]] = []
    seen_notes: set[tuple[str, str]] = set()
    for n in unsupported_notes:
        key = (n["workload"], n["engine"])
        if key not in seen_notes:
            seen_notes.add(key)
            dedup_notes.append(n)

    summary = {
        "passed": sum(1 for e in entries if e.status == "passed"),
        "failed": sum(1 for e in entries if e.status == "failed"),
        "unsupported": sum(1 for e in entries if e.status == "unsupported"),
        "unavailable": sum(1 for e in entries if e.status == "unavailable"),
        "skipped": sum(1 for e in entries if e.status == "skipped"),
    }
    report = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "profile": args.profile,
        "cache_states": cache_states,
        "iterations": args.iterations,
        "duckdb_version": args.duckdb_version,
        "cli_version_banner": banner,
        "extension_path": str(ext_path),
        "extension_metadata": ext_meta,
        "community_reader": comm_info,
        "reference_versions": collect_reference_versions(),
        "host": collect_host_info(),
        "summary": summary,
        "comparisons": [asdict(e) for e in entries],
        "unsupported_comparisons": dedup_notes,
    }

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_report is not None:
        args.markdown_report.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_report.write_text(render_markdown(report), encoding="utf-8")

    for e in entries:
        lat = e.engine_latency_ms
        print(
            f"[{e.status.upper()}] {e.workload} | {e.cache_state} | {e.engine} | "
            f"rows={e.row_count} p50={lat['p50']}ms"
            + (f" ({e.reason or e.mismatch_detail})" if (e.reason or e.mismatch_detail) else "")
        )
    print(
        f"Summary ({args.duckdb_version}, {args.mode}/{args.profile}): "
        f"{summary['passed']} passed, {summary['failed']} failed, "
        f"{summary['unsupported']} unsupported, {summary['unavailable']} unavailable"
    )
    if not comm_info["available"] and not args.skip_community_if_unavailable and args.mode == "offline":
        print(f"NOTE: {comm_info['reason']} (recorded explicitly as unavailable).")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
