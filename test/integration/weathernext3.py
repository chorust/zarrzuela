#!/usr/bin/env python3
"""WeatherNext 3 offline correctness, ADC fault, and SC-004 live gate suite (T036/T041/T042).

Covers:
  - Exact OmO seed-42 station draw (50 lats in [31.5, 39.5) then 50 lons in
    [105.5, 111.5), longitude-first, original order; extra anchor excluded).
  - Offline checks against `build/fixtures/wn3/` + `forecast_truth.json`:
      * 50 x 360 = 18,000 positions (17,760 non-null, 240 null, valid_time == init + lead)
      * Lead 48 & 49 shard-boundary parity (`mean` and `std` statistic retention + station vs map)
      * Lead-24 box `[105, 31, 112, 40]` (270 cells offline; 6,461 cells online)
      * Interim 48h rejection of lead 49 in BOTH coordinate and index mode
      * Unpublished `res_0p05` rejection without substituting `res_0p1`
      * Corrupt CRC shard (`corrupt_data`) vs absent expected shard (`unavailable`)
      * Controlled loopback ADC (401 single refresh, 403 revocation/redaction, identity change)
  - Online SC-004 gate (`--mode online --iterations 20`):
      * Cold first use recorded separately
      * Fresh process per trial: metadata-only warmup (outside timer) -> timed `auto` scan
      * Strict `cache_protocol` validation on every attempt (no silently dropped trials)
      * Nearest-rank median <= 8 s, >= 19/20 correct, <= 8,000,000 measurement+index bytes

Usage:
    .venv/bin/python test/integration/weathernext3.py --self-test
    .venv/bin/python test/integration/weathernext3.py --duckdb-version 2.0.0 --mode offline
    .venv/bin/python test/integration/weathernext3.py --duckdb-version 2.0.0 --mode online --iterations 20
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_protocol as cp  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SUPPORTED_VERSIONS = ("2.0.0", "2.0.1")

WN3_URI = "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr"
WN3_ARRAY = "res_0p1/temperature_2m_mean"
WN3_INIT_FULL = "2026-12-22T00:00:00Z"
WN3_INIT_INTERIM = "2026-12-22T06:00:00Z"
WN3_MAP_BOX = [105.0, 31.0, 112.0, 40.0]
WN3_ONLINE_BOX_CELLS = 6461

SC004_MIN_SUCCESSES_OF_20 = 19
SC004_MAX_MEDIAN_MS = 8000.0
SC004_MAX_MEASUREMENT_BYTES = 8_000_000

# SQL three-valued logic makes a missing label fail just like an incorrect one.
LABELS = f"""(init_time = TIMESTAMPTZ '{WN3_INIT_FULL}' AND statistic = 'mean'
    AND valid_time = init_time + to_hours(lead_hours::INT)) AS labels_ok"""


@dataclass
class CheckResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str = ""
    metrics: dict[str, Any] | None = None


def generate_seed42_stations() -> list[list[float]]:
    """Reproduce quickstart/OmO oracle: 50 lats then 50 lons with default_rng(42), lon-first."""
    rng = np.random.default_rng(42)
    lats = rng.uniform(31.5, 39.5, size=50)
    lons = rng.uniform(105.5, 111.5, size=50)
    return [[float(lon), float(lat)] for lon, lat in zip(lons, lats)]


def nearest_rank_percentile(samples_ms: list[float], percentile: float) -> float:
    """Nearest-rank percentile over samples where failures are represented as +inf."""
    if not samples_ms:
        raise ValueError("Cannot compute percentile of empty sample list")
    ordered = sorted(samples_ms)
    rank = max(1, min(len(ordered), math.ceil((percentile / 100.0) * len(ordered))))
    return ordered[rank - 1]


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


class LoopbackAdcServer:
    """Mock OAuth token + tokeninfo server for controlled ADC fault testing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.token_counter = 0
        self.subjects: list[str] = ["sub-alpha"]
        self.secret_val = "FakeClientSecret999"
        self.refresh_val = "FakeRefreshToken888"
        self.token_map: dict[str, str] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "LoopbackAdcServer":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                with outer._lock:
                    outer.token_counter += 1
                    tok = f"fake-access-{outer.token_counter}"
                    sub = outer.subjects.pop(0) if len(outer.subjects) > 1 else outer.subjects[0]
                    outer.token_map[tok] = sub
                body = json.dumps({"access_token": tok, "expires_in": 3600, "token_type": "Bearer"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != "/tokeninfo":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                auth = self.headers.get("Authorization", "")
                tok = auth[len("Bearer ") :] if auth.startswith("Bearer ") else ""
                with outer._lock:
                    sub = outer.token_map.get(tok)
                if sub is None:
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps({"sub": sub, "email": f"{sub}@example.com"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler


def run_offline_suite(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> list[CheckResult]:
    wn3_dir = fixtures_dir / "wn3"
    truth = json.loads((wn3_dir / "forecast_truth.json").read_text(encoding="utf-8"))
    stations = generate_seed42_stations()
    results: list[CheckResult] = []

    # Use the same independent, per-position oracle as the live workload.
    import zarr

    series, box = _read_wn3_truth(zarr.open_group(wn3_dir, mode="r")["res_0p1"], stations)
    sql_series, warmup, sql_box = _forecast_sql(wn3_dir, stations)
    sample: dict[str, Any] = {}
    _attempt(cli, extension, sql_series, series, sample, bridge=False, warmup=warmup)
    assert sample["correct"] and sample["rows"] == 18000, sample
    results.append(CheckResult("wn3_station_series_50x360", "passed", "18,000 rows matched truth & valid_time", sample))

    # 2. Lead 48 & 49 shard-boundary parity (`mean` and `std` + station vs map cell)
    s0 = stations[0]
    b_exp = truth["lead_48_49_boundary"]
    for stat_name, arr_path, field_key in (
        ("mean", "res_0p1/temperature_2m_mean", "temperature_2m_mean"),
        ("std", "res_0p1/temperature_2m_std", "temperature_2m_std"),
    ):
        sql_bnd = f"""
SELECT lead_hours, value, statistic
FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, {cp.sql_quote(arr_path)},
    init_time := {cp.sql_quote(WN3_INIT_FULL)},
    lead_range := [48, 50],
    locations := [{s0!r}])
ORDER BY lead_hours;
"""
        p_b = cp.run_isolated_duckdb(cli, extension, sql_bnd, json_output=True)
        assert p_b.returncode == 0, p_b.stderr
        rows = _parse_all_json_arrays(p_b.stdout)[0]
        assert len(rows) == 2, rows
        for act, exp in zip(rows, b_exp):
            assert act["lead_hours"] == exp["lead_hours"], (act, exp)
            assert act["statistic"] == stat_name, act
            assert math.isclose(float(act["value"]), exp[field_key], rel_tol=0.0, abs_tol=1e-5), (act, exp)
    results.append(CheckResult("wn3_lead_48_49_boundary", "passed", "mean & std match across shard 0->1"))

    # 3. Map box [105, 31, 112, 40] at lead 24 -> 270 cells
    map_sample: dict[str, Any] = {}
    _attempt(cli, extension, sql_box, box, map_sample, bridge=False, box=True)
    assert map_sample["correct"] and map_sample["rows"] == truth["map_lead24_box"]["cell_count"], map_sample
    results.append(CheckResult("wn3_map_lead24_box", "passed", f"{len(box)} cells matched truth", map_sample))

    # 4. Interim 48h run rejects lead 49 in BOTH coordinate and index mode
    for label, arr_path, init_iso in (
        ("interim_in_res_0p1", "res_0p1/temperature_2m_mean", WN3_INIT_INTERIM),
        ("interim_group", "res_0p1_interim/temperature_2m_mean", WN3_INIT_INTERIM),
    ):
        sql_48 = f"""
SELECT count(*) AS n
FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, {cp.sql_quote(arr_path)},
    init_time := {cp.sql_quote(init_iso)},
    lead_range := [1, 49],
    locations := [{s0!r}]);
"""
        p_48 = cp.run_isolated_duckdb(cli, extension, sql_48, json_output=True)
        assert p_48.returncode == 0, (label, p_48.stderr)
        n_48 = _parse_all_json_arrays(p_48.stdout)[0][0]["n"]
        assert n_48 == 48, (label, n_48)

        sql_49_coord = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, {cp.sql_quote(arr_path)},
    init_time := {cp.sql_quote(init_iso)},
    lead_range := [48, 50],
    locations := [{s0!r}]);
"""
        p_49c = cp.run_isolated_duckdb(cli, extension, sql_49_coord)
        assert p_49c.returncode != 0 and "unavailable" in p_49c.stderr.lower(), (label, p_49c.stderr)

    sql_49_idx = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, 'res_0p1_interim/temperature_2m_mean',
    slices := MAP {{'init_time': [0, 1], 'prediction_timedelta': [48, 49], 'lat': [0, 1], 'lon': [0, 1]}});
"""
    p_49i = cp.run_isolated_duckdb(cli, extension, sql_49_idx)
    assert p_49i.returncode != 0 and "unavailable" in p_49i.stderr.lower(), p_49i.stderr
    results.append(CheckResult("wn3_interim_lead49_rejected", "passed", "coord & index mode rejected lead 49"))

    # 5. Unpublished sibling group res_0p05 rejected without substitution
    sql_unpub = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, 'res_0p05/temperature_2m_mean',
    init_time := {cp.sql_quote(WN3_INIT_FULL)},
    lead_range := [1, 2],
    locations := [{s0!r}]);
"""
    p_u = cp.run_isolated_duckdb(cli, extension, sql_unpub)
    assert p_u.returncode != 0 and "unavailable" in p_u.stderr.lower(), p_u.stderr
    results.append(CheckResult("wn3_unpublished_group_rejected", "passed", "res_0p05 rejected with unavailable"))

    # 6. Corrupt CRC32C shard & absent expected shard (project `value` so shards are read)
    sql_crc = f"SELECT sum(value) FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, 'shard_edges/corrupt_crc_shard');"
    p_crc = cp.run_isolated_duckdb(cli, extension, sql_crc)
    assert p_crc.returncode != 0 and "corrupt_data" in p_crc.stderr.lower(), p_crc.stderr

    sql_fill = (
        f"SELECT count(*) AS n, count(value) AS present FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, 'shard_edges/absent_target_shard', "
        "slices := MAP {'init_time': [1, 2], 'lat': [0, 6], 'lon': [0, 6]});"
    )
    # Generic publication-like attributes must not turn an absent fill shard into a product error.
    fill = cp.run_isolated_duckdb(cli, extension, sql_fill, json_output=True)
    assert fill.returncode == 0 and json.loads(fill.stdout) == [{"n": 36, "present": 0}], (fill.stderr, fill.stdout)
    # The published run advertises all 360 hours, but the std fixture has only two shards.
    sql_abs = (f"SELECT sum(value) FROM zarrzuela_scan({cp.sql_quote(wn3_dir)}, 'res_0p1/temperature_2m_std', "
               f"init_time := {cp.sql_quote(WN3_INIT_FULL)}, lead_range := [97, 98], locations := [{s0!r}]);")
    p_abs = cp.run_isolated_duckdb(cli, extension, sql_abs)
    assert p_abs.returncode != 0 and "unavailable" in p_abs.stderr.lower(), p_abs.stderr
    results.append(CheckResult("wn3_corrupt_crc_and_absent_shard", "passed", "corrupt_data & unavailable verified"))

    # 7. Controlled ADC loopback tests (only when test-controls hooks are exported)
    funcs = cp._list_zarrzuela_functions(cli, extension)
    if "zarrzuela_test_set_adc_endpoint" in funcs:
        with LoopbackAdcServer() as adc, tempfile.TemporaryDirectory(prefix="zarrzuela-adc-") as tmp:
            adc_file = pathlib.Path(tmp) / "adc.json"
            adc_file.write_text(
                json.dumps(
                    {
                        "type": "authorized_user",
                        "client_id": "test-client",
                        "client_secret": adc.secret_val,
                        "refresh_token": adc.refresh_val,
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "GOOGLE_APPLICATION_CREDENTIALS": str(adc_file),
                "ZARRZUELA_TEST_ADC_ENDPOINT": f"{adc.base_url}/token",
                "ZARRZUELA_TEST_TOKENINFO_ENDPOINT": f"{adc.base_url}/tokeninfo",
            }
            # Ensure ADC secret/path never leak on test-bridge check
            proc_adc = cp.run_isolated_duckdb(
                cli,
                extension,
                "CALL zarrzuela_test_run_adc_matrix();",
                env=env,
                json_output=True,
            )
            combined = (proc_adc.stdout or "") + "\n" + (proc_adc.stderr or "")
            for secret in (adc.secret_val, adc.refresh_val, str(adc_file)):
                assert secret not in combined, f"ADC secret/path leaked in output: {secret!r}"
            assert proc_adc.returncode == 0, proc_adc.stderr
        results.append(CheckResult("wn3_adc_controlled_matrix", "passed", "401 refresh, 403 revoke, identity change ok"))
    else:
        results.append(
            CheckResult(
                "wn3_adc_controlled_matrix",
                "skipped",
                "zarrzuela_test_set_adc_endpoint not exported (run with test-controls build at T041)",
            )
        )

    return results


Truth = dict[tuple[int, int], float | None]


def _reconcile(rows: list[dict[str, Any]], truth: Truth, keys: tuple[str, str], abs_tol: float) -> tuple[bool, str]:
    if len(rows) != len(truth):
        return False, f"row count mismatch: actual={len(rows)} expected={len(truth)}"
    seen = set()
    for row in rows:
        key = (row[keys[0]], row[keys[1]])
        if key in seen or key not in truth:
            return False, f"duplicate or unexpected key {key}"
        seen.add(key)
        if row.get("labels_ok") is not True or (keys[0] == "lat_idx" and row["lead_hours"] != 24):
            return False, f"forecast label mismatch at {key}"
        expected, actual = truth[key], row["value"]
        if expected is None or actual is None:
            if expected is not actual:
                return False, f"missingness mismatch at {key}"
        elif not math.isclose(actual, expected, rel_tol=0.0, abs_tol=abs_tol):
            return False, f"value mismatch at {key}"
    return True, "ok"


def reconcile_series_with_truth(actual_rows: list[dict[str, Any]], expected_map: Truth, *, abs_tol: float = 1e-4) -> tuple[bool, str]:
    return _reconcile(actual_rows, expected_map, ("point_id", "lead_hours"), abs_tol)


def reconcile_box_with_truth(actual_rows: list[dict[str, Any]], expected_map: Truth, *, abs_tol: float = 1e-4) -> tuple[bool, str]:
    return _reconcile(actual_rows, expected_map, ("lat_idx", "lon_idx"), abs_tol)


def _duration(values: np.ndarray, units: str) -> np.ndarray:
    if np.issubdtype(values.dtype, np.timedelta64):
        return values
    unit = units.strip().lower()
    for name, code in (("day", "D"), ("hour", "h"), ("minute", "m"), ("second", "s"),
                       ("millisecond", "ms"), ("microsecond", "us"), ("nanosecond", "ns")):
        if unit in (name, name + "s", code):
            return values * np.timedelta64(1, code)
    raise ValueError("Unsupported forecast time units")


def _read_wn3_truth(group: Any, stations: list[list[float]]) -> tuple[Truth, Truth]:
    init = group["init_time"]
    lead = group["lead_time" if "lead_time" in group else "prediction_timedelta"]
    times = np.asarray(init[:])
    if not np.issubdtype(times.dtype, np.datetime64):
        unit, origin = init.attrs["units"].split(" since ")
        epoch = dt.datetime.fromisoformat(origin)
        if epoch.tzinfo:
            epoch = epoch.astimezone(dt.UTC).replace(tzinfo=None)
        times = np.datetime64(epoch) + _duration(times, unit)
    matches = np.flatnonzero(times == np.datetime64(WN3_INIT_FULL.rstrip("Z")))
    if matches.size != 1:
        raise ValueError("Pinned initialization unavailable or ambiguous")
    init_idx = int(matches[0])
    horizon = group["max_lead_hours"][init_idx]
    if group["is_processed"][init_idx] != 1 or not np.isfinite(horizon) or horizon < 360:
        raise ValueError("Pinned initialization unpublished or incomplete")
    offsets = _duration(np.asarray(lead[:]), lead.attrs.get("units", "hours"))
    lead_ids = []
    for hour in range(1, 361):
        indices = np.flatnonzero(offsets == np.timedelta64(hour, "h"))
        if indices.size != 1:
            raise ValueError(f"Missing or ambiguous lead {hour}")
        lead_ids.append(int(indices[0]))

    lats = np.asarray(group["lat"][:], dtype=np.float64)
    lons = np.asarray(group["lon"][:], dtype=np.float64) % 360
    west, south, east, north = WN3_MAP_BOX
    lat_ids = np.flatnonzero((lats >= south) & (lats <= north))
    lon_ids = np.flatnonzero((lons >= west) & (lons <= east))
    # All seed-42 stations lie inside the box. Read only this regional cube once.
    array = group["temperature_2m_mean"]
    cube = array.oindex[init_idx, np.asarray(lead_ids), lat_ids, lon_ids]

    def value(v: float) -> float | None:
        return None if math.isnan(v) else float(v)

    series: Truth = {}
    for pid, (lon, lat) in enumerate(stations):
        la = np.argmin(np.abs(lats[lat_ids] - lat))
        lo = np.argmin(np.abs(lons[lon_ids] - lon))
        for hour, v in enumerate(cube[:, la, lo], 1):
            series[pid, hour] = value(v)
    box = {(int(la), int(lo)): value(cube[23, i, j])
           for i, la in enumerate(lat_ids) for j, lo in enumerate(lon_ids)}
    return series, box


def _load_online_wn3_truth(
    stations: list[list[float]],
    truth_json: pathlib.Path | None,
) -> tuple[dict[tuple[int, int], float | None], dict[tuple[int, int], float | None]]:
    """Load independent online WN3 truth outside the timed scan (JSON or zarr-python)."""
    if truth_json is not None:
        raw = json.loads(truth_json.read_text(encoding="utf-8"))
        series_map: dict[tuple[int, int], float | None] = {
            (int(r["point_id"]), int(r["lead_hours"])): (None if r["value"] is None else float(r["value"]))
            for r in raw["series_18000"]
        }
        box_map: dict[tuple[int, int], float | None] = {
            (int(r["lat_idx"]), int(r["lon_idx"])): (None if r["value"] is None else float(r["value"]))
            for r in raw["box_lead24"]
        }
        if (len(raw["series_18000"]) != 18000 or len(raw["box_lead24"]) != WN3_ONLINE_BOX_CELLS
                or len(series_map) != 18000 or len(box_map) != WN3_ONLINE_BOX_CELLS
                or any(not (0 <= pid < 50 and 1 <= lead <= 360) for pid, lead in series_map)):
            raise ValueError(
                f"Online truth JSON incomplete: series={len(series_map)} (exp 18000), box={len(box_map)} (exp {WN3_ONLINE_BOX_CELLS})"
            )
        return series_map, box_map

    import zarr

    root = zarr.open_group(WN3_URI, mode="r", storage_options={"token": "google_default"})
    series, box = _read_wn3_truth(root["res_0p1"], stations)
    if len(box) != WN3_ONLINE_BOX_CELLS:
        raise ValueError("Independent truth does not cover the 6,461-cell map")
    return series, box


def _forecast_sql(uri: str | pathlib.Path, stations: list[list[float]]) -> tuple[str, str, str]:
    source = f"{cp.sql_quote(uri)}, {cp.sql_quote(WN3_ARRAY)}, init_time := {cp.sql_quote(WN3_INIT_FULL)}"
    selection = f"zarrzuela_scan({source}, lead_range := [1, 361], locations := {stations!r}, objective := 'auto')"
    series_sql = f"SELECT point_id, lead_hours, value, {LABELS} FROM {selection};"
    warmup = f"SELECT point_id, init_time, lead_hours, longitude, latitude FROM {selection};"
    box_sql = (f"SELECT lat_idx, lon_idx, lead_hours, value, {LABELS} FROM "
               f"zarrzuela_scan({source}, lead_range := [24, 25], bbox := {WN3_MAP_BOX!r}, objective := 'auto');")
    return series_sql, warmup, box_sql


def _query(proc: subprocess.Popen[bytes], sql: str) -> tuple[bytearray, float]:
    # DuckDB flushes stdout before reading each new line. Frame the result even
    # when a failed query emits no JSON, then request its terminal report separately.
    command = (sql + "\n.print END_OF_RESULT\n").encode()
    response = bytearray()
    start = time.perf_counter_ns()
    proc.stdin.write(command)
    proc.stdin.flush()
    for line in proc.stdout:
        if line.rstrip() == b"END_OF_RESULT":
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            return response, elapsed_ms
        response.extend(line)
    raise cp.CacheProtocolViolation("DuckDB exited before the result boundary. Missing terminal evidence")


def _report(proc: subprocess.Popen[bytes], bridge: bool) -> tuple[cp.CacheEvidence, dict[str, Any]]:
    fn = "zarrzuela_test_last_report" if bridge else "zarrzuela_reports"
    data, _ = _query(proc, f"SELECT * FROM {fn}() LIMIT 1;")
    rows = json.loads(data) if data else []
    if len(rows) != 1:
        raise cp.CacheProtocolViolation("Expected one terminal report")
    row = rows[0]
    ev = cp.CacheEvidence.from_report_row(row, source_kind="test_bridge" if bridge else "public_reports")
    if ev.objective != "auto" or ev.disjoint_wire_bytes is None:
        raise cp.CacheProtocolViolation("Missing auto objective or separate wire byte evidence")
    if ev.status == "complete" and row["error_code"] is not None:
        raise cp.CacheProtocolViolation("Complete report has an error code")
    detail = ev.to_dict()
    detail.update(ev.disjoint_wire_bytes)
    detail.update(engine_elapsed_ms=row["elapsed_ms"], first_batch_ms=row["first_batch_ms"],
                  error_code=row["error_code"], strategy=row["strategy"], requests=row["requests"], retries=row["retries"])
    return ev, detail


def _attempt(cli: pathlib.Path, extension: pathlib.Path, sql: str, truth: Truth,
             record: dict[str, Any], *, bridge: bool, warmup: str | None = None, box: bool = False) -> None:
    cmd = [str(cli), "-no-agent", "-dark-mode", "-batch", "-unsigned", "-json", "-no-init", ":memory:"]
    stderr_lines: list[str] = []
    timed_out = threading.Event()
    with subprocess.Popen(cmd, cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as proc:
        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                if len(stderr_lines) < 20:
                    stderr_lines.append(raw_line.decode("utf-8", errors="replace").rstrip())

        def _timeout_kill() -> None:
            timed_out.set()
            proc.kill()

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()
        watchdog = threading.Timer(180, _timeout_kill)
        watchdog.start()
        try:
            _query(proc, f".bail off\nLOAD {cp.sql_quote(extension)};")
            if warmup:
                data, _ = _query(proc, warmup)
                warm, record["warmup"] = _report(proc, bridge)
                cp.assert_metadata_only_warmup(warm)
                if not data or len(json.loads(data)) != len(truth):
                    raise cp.CacheProtocolViolation("Incomplete metadata warmup result")
                record["warmup_execution_id"] = warm.execution_id
            data, elapsed = _query(proc, sql)
            record["elapsed_ms"] = elapsed
            timed, detail = _report(proc, bridge)
            record.update(detail)
            if warmup:
                record["timed_execution_id"] = timed.execution_id
                cp.validate_warmup_attempt_pair(warm, timed)
            else:
                cp.assert_cold_run(timed)
            proc.stdin.close()
            rc = proc.wait(timeout=10)
        except cp.CacheProtocolViolation as exc:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
            exit_rc = proc.wait(timeout=5)
            stderr_thread.join(timeout=2)
            tail = " | ".join(line for line in stderr_lines if line)[-240:]
            extra = f" (timeout={timed_out.is_set()}, rc={exit_rc}" + (f", stderr={tail}" if tail else "") + ")"
            raise cp.CacheProtocolViolation(f"{exc}{extra}") from exc
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
            stderr_thread.join(timeout=2)
    record["exit_code"] = rc
    if timed.status == "complete" and (rc or not timed.measurement_wire_bytes):
        raise cp.CacheProtocolViolation("Complete cold-data report inconsistent with CLI exit or measurement bytes")
    if timed.status != "complete":
        record.update(correct=False, truth_ok=False, bytes_ok=None)
        return
    rows = json.loads(data)
    reconcile = reconcile_box_with_truth if box else reconcile_series_with_truth
    ok, detail = reconcile(rows, truth)
    record.update(rows=len(rows), truth_ok=ok, truth_error=None if ok else detail, correct=ok,
                  bytes_ok=timed.measurement_wire_bytes <= SC004_MAX_MEASUREMENT_BYTES)


def _score_trials(trials: list[dict[str, Any]]) -> tuple[bool, int, float, float]:
    samples = [t["elapsed_ms"] if t["correct"] else math.inf for t in trials]
    correct = sum(t["correct"] for t in trials)
    median = nearest_rank_percentile(samples, 50)
    p95 = nearest_rank_percentile(samples, 95)
    passed = (len(trials) == 20 and correct >= SC004_MIN_SUCCESSES_OF_20 and median <= SC004_MAX_MEDIAN_MS
              and all(t["bytes_ok"] for t in trials if t["status"] == "complete"))
    return passed, correct, median, p95


def run_online_suite(
    cli: pathlib.Path,
    extension: pathlib.Path,
    *,
    iterations: int = 20,
    allow_test_bridge: bool = False,
    truth_json: pathlib.Path | None = None,
) -> tuple[list[CheckResult], str]:
    """Execute authorized SC-004 20-attempt `auto` WN3 gate."""
    if iterations != 20:
        raise ValueError("SC-004 requires exactly 20 measured attempts")
    if not _adc_configured():
        return (
            [
                CheckResult(
                    "wn3_online_sc004_gate",
                    "skipped",
                    "outstanding_missing_auth: no user ADC file found in standard env/config paths",
                )
            ],
            "outstanding_missing_auth",
        )

    stations = generate_seed42_stations()
    if not allow_test_bridge:
        cp.assert_no_test_controls_exported(cli, extension)
    try:
        series_truth, box_truth = _load_online_wn3_truth(stations, truth_json)
    except (OSError, KeyError, ValueError) as exc:
        if truth_json is not None:
            raise
        return ([CheckResult("wn3_online_sc004_gate", "skipped", f"Independent truth unavailable ({type(exc).__name__})")],
                "outstanding_source")

    series_sql, warmup, box_sql = _forecast_sql(WN3_URI, stations)
    trials: list[dict[str, Any]] = []
    cold: dict[str, Any] = {}
    box: dict[str, Any] = {}
    metrics = {"cold_first_use": cold, "map": box, "iterations": iterations, "trials": trials,
               "timing": "client submission through final result", "init_time": WN3_INIT_FULL, "array": WN3_ARRAY}
    try:
        _attempt(cli, extension, series_sql, series_truth, cold, bridge=allow_test_bridge)
        if not cold["correct"]:
            raise cp.CacheProtocolViolation("Cold first use failed or disagreed with truth")
        cold["truth_verified"] = True
        _attempt(cli, extension, box_sql, box_truth, box, bridge=allow_test_bridge, box=True)
        if not box["correct"]:
            raise cp.CacheProtocolViolation("Lead-24 map failed or disagreed with truth")
        metrics["map_box_cells"] = box["rows"]
        for idx in range(iterations):
            trials.append({"attempt": idx + 1})
            _attempt(cli, extension, series_sql, series_truth, trials[-1], bridge=allow_test_bridge, warmup=warmup)
    except (cp.CacheProtocolViolation, OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, cp.CacheProtocolViolation) else type(exc).__name__
        return [CheckResult("wn3_online_sc004_gate", "failed", f"Benchmark invalidated: {reason}", metrics)], "failed"

    passed, correct, median, p95 = _score_trials(trials)
    status = "passed" if passed else "failed"
    metrics.update(correct_count=correct, median_ms=median if math.isfinite(median) else None,
                   p95_ms=p95 if math.isfinite(p95) else None)
    over_budget = sum(t["bytes_ok"] is False for t in trials)
    detail = f"correct={correct}/20, median={median:.1f}ms, p95={p95:.1f}ms, over_budget={over_budget}"
    return [CheckResult("wn3_online_sc004_gate", status, detail, metrics)], status


def run_self_test() -> None:
    # 1. Seed-42 station draw matches build/fixtures/wn3/forecast_truth.json exactly
    stations = generate_seed42_stations()
    assert len(stations) == 50
    truth_path = REPO_ROOT / "build" / "fixtures" / "wn3" / "forecast_truth.json"
    if truth_path.is_file():
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        for i, (lon, lat) in enumerate(stations):
            exp = truth["stations_seed42"][i]
            assert math.isclose(lon, exp["longitude"], rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(lat, exp["latitude"], rel_tol=0.0, abs_tol=1e-12)

    # 2. Nearest-rank median & P95 with failures ranked last
    samples = [100.0, 200.0, 300.0, 400.0, math.inf]
    assert nearest_rank_percentile(samples, 50.0) == 300.0
    assert nearest_rank_percentile(samples, 95.0) == math.inf

    samples_20 = [float(i * 100) for i in range(1, 20)] + [math.inf]
    assert nearest_rank_percentile(samples_20, 50.0) == 1000.0
    assert nearest_rank_percentile(samples_20, 95.0) == 1900.0

    # 3. Cache protocol rejects prewarmed measurement / missing warmup evidence
    bad_timed = cp.CacheEvidence.from_report_row(
        cp._make_synthetic_row(
            metadata_resident_before=2,
            metadata_hits=2,
            coordinate_resident_before=4,
            coordinate_hits=4,
            compressed_resident_before=1,
        )
    )
    rejected = False
    try:
        cp.assert_warm_metadata_cold_data(bad_timed)
    except cp.CacheProtocolViolation:
        rejected = True
    assert rejected, "Expected warm-metadata gate to reject prewarmed compressed layer"

    # 4. Truth reconciliation helpers reject value/null corruption
    exp_s = {(0, 1): 260.0, (0, 2): None}
    first = {"point_id": 0, "lead_hours": 1, "value": 260.0, "labels_ok": True}
    second = dict(first, lead_hours=2, value=None)
    assert reconcile_series_with_truth([first, second], exp_s)[0]
    for wrong in (dict(first, value=261.0), dict(first, labels_ok=False), second):
        assert not reconcile_series_with_truth([wrong, second], exp_s)[0]
    assert not reconcile_series_with_truth([first, dict(second, value=0)], exp_s)[0]
    cell = {"lat_idx": 4, "lon_idx": 4, "value": 264.5, "lead_hours": 24, "labels_ok": True}
    assert reconcile_box_with_truth([cell], {(4, 4): 264.5})[0]
    assert not reconcile_box_with_truth([dict(cell, lead_hours=23)], {(4, 4): 264.5})[0]
    assert _duration(np.array([3600000]), "milliseconds")[0] == np.timedelta64(1, "h")

    # One error is allowed, one over-budget completion or a short run is not.
    good = dict(correct=True, elapsed_ms=8000, status="complete", bytes_ok=True)
    failed = dict(correct=False, elapsed_ms=10, status="failed", bytes_ok=None)
    assert _score_trials([good] * 19 + [failed])[0]
    assert not _score_trials([good] * 19)[0]
    assert not _score_trials([good] * 19 + [dict(good, bytes_ok=False)])[0]
    assert not _score_trials([good] * 18 + [failed] * 2)[0]
    assert not _score_trials([good] * 9 + [dict(good, elapsed_ms=8001)] * 10 + [failed])[0]

    print("weathernext3.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WeatherNext 3 validation & SC-004 gate (T036/T042).")
    parser.add_argument("--duckdb-version", choices=SUPPORTED_VERSIONS, default=None)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=REPO_ROOT / "build" / "fixtures")
    parser.add_argument("--allow-test-bridge", action="store_true")
    parser.add_argument("--truth-json", type=pathlib.Path, default=None, help="Precomputed independent online truth JSON.")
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

    if args.mode == "online" and args.iterations != 20:
        parser.error("SC-004 requires --iterations 20")
    banner = ""
    try:
        banner = verify_cli_version(cli_path, args.duckdb_version)
        if args.verify_cli_only:
            print(f"CLI version verified: {banner}")
            return 0
        if not ext_path.is_file():
            raise FileNotFoundError(f"Staged extension not found: {ext_path}")
        if args.mode == "offline":
            results = run_offline_suite(cli_path, ext_path, args.fixtures_dir)
            gate_status = "failed" if any(r.status == "failed" for r in results) else "passed"
        else:
            results, gate_status = run_online_suite(
                cli_path,
                ext_path,
                iterations=args.iterations,
                allow_test_bridge=args.allow_test_bridge,
                truth_json=args.truth_json,
            )
    except Exception as exc:
        if args.mode == "offline":
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        # Provider exception text can contain credential paths or service responses.
        gate_status = "failed"
        results = [CheckResult("wn3_online_sc004_gate", "failed", f"Setup failed ({type(exc).__name__})")]

    report = {
        "duckdb_version": args.duckdb_version,
        "cli_version_banner": banner,
        "mode": args.mode,
        "gate_status": gate_status,
        "results": [asdict(r) for r in results],
    }
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in results:
        print(f"[{r.status.upper()}] {r.name}: {r.detail}")
    if gate_status.startswith("outstanding_"):
        return 2
    return 1 if gate_status != "passed" else 0


if __name__ == "__main__":
    sys.exit(main())
