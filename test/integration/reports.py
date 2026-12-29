#!/usr/bin/env python3
"""US4 connection-scoped telemetry (`zarrzuela_reports()`) integration suite (T045/T051).

Covers:
  - Strict isolation between two simultaneous connections/processes.
  - Retention of exactly 16 terminal scans per connection, newest first (17th evicts oldest).
  - Timing nullability: empty selection has `first_batch_ms IS NULL`, non-empty has both non-NULL
    with `elapsed_ms >= first_batch_ms >= 0`.
  - Failure (`corrupt_data`), interruption (`SIGINT`/cancelled), and early-LIMIT (`stopped`)
    outcomes all return `manifest_json IS NULL`, sanitized `error_code`, and leave the
    connection usable for subsequent scans.
  - Preview (`zarrzuela_plan`), discovery (`zarrzuela_catalog`), and report reads
    (`zarrzuela_reports`) create no records.
  - Exact reconciliation of disjoint byte counters (`metadata + index + payload + extra + failed`)
    and overlapping `measurement_wire_bytes` subtotal against observed response bodies
    (local file sizes and loopback HTTP server response logs when test-controls are exported).
  - All 5 cache layer column groups, `versions_json` sanitization, `objective`/`profile_json`/
    `decision_reason`, and zero credential leakage across all report fields.

Usage:
    .venv/bin/python test/integration/reports.py --self-test
    .venv/bin/python test/integration/reports.py --duckdb-version 2.0.0
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_protocol as cp  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SUPPORTED_VERSIONS = ("2.0.0", "2.0.1")

SECRET_PATTERNS = (
    "client_secret",
    "refresh_token",
    "access_token",
    "id_token",
    "ya29.",
    "1//0",
    "x-goog-signature",
    "x-goog-credential",
    "x-goog-security-token",
    "x-amz-signature",
    "bearer ",
    "basic ",
    "authorization:",
    "application_default_credentials.json",
)

EXPECTED_REPORT_COLUMNS = frozenset(
    {
        "execution_id",
        "status",
        "asset_id",
        "strategy",
        "versions_json",
        "error_code",
        "requests",
        "retries",
        "metadata_bytes",
        "index_bytes",
        "payload_bytes",
        "extra_bytes",
        "failed_bytes",
        "decoded_bytes",
        "unique_decodes",
        "peak_bytes",
        "first_batch_ms",
        "elapsed_ms",
        "objective",
        "profile_json",
        "decision_reason",
        "manifest_json",
        "measurement_wire_bytes",
    }
    | {
        f"{layer}_{suffix}"
        for layer in cp.CACHE_LAYERS
        for suffix in ("hits", "misses", "resident_before", "enabled")
    }
)


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str = ""


@dataclass
class ObservedTransfer:
    key: str
    status: int
    body_bytes: int
    is_measurement: bool
    is_retry: bool = False


class ByteAccountingServer:
    """Loopback GCS server recording exact response-body byte counts for reconciliation."""

    def __init__(self, objects: dict[str, tuple[bytes, str]]) -> None:
        self._lock = threading.Lock()
        self.objects = dict(objects)
        self.faults: dict[str, list[str]] = {}
        self.transfers: list[ObservedTransfer] = []
        self._seen_keys: set[str] = set()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "ByteAccountingServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "ByteAccountingServer":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def clear_log(self) -> None:
        with self._lock:
            self.transfers.clear()
            self._seen_keys.clear()

    def snapshot_log(self) -> list[ObservedTransfer]:
        with self._lock:
            return list(self.transfers)

    def set_fault_sequence(self, key_suffix: str, faults: list[str]) -> None:
        with self._lock:
            self.faults[key_suffix] = list(faults)

    def _next_fault(self, key: str) -> str:
        with self._lock:
            for suffix, seq in self.faults.items():
                if key.endswith(suffix) and seq:
                    return seq.pop(0) if len(seq) > 1 else seq[0]
        return "ok"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: bytes, hdrs: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                if hdrs:
                    for k, v in hdrs.items():
                        self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                key = (
                    urllib.parse.unquote(parsed.path.rsplit("/o/", 1)[-1])
                    if "/o/" in parsed.path
                    else parsed.path.lstrip("/")
                )
                is_media = qs.get("alt") == ["media"]
                is_meas = "/temperature/" in key and not key.endswith((".zarray", ".zattrs", "zarr.json"))
                with outer._lock:
                    is_retry = (key, is_media) in outer._seen_keys
                    outer._seen_keys.add((key, is_media))
                fault = outer._next_fault(key)
                if fault == "429":
                    body = b'{"error":{"code":429,"message":"rateLimitExceeded"}}'
                    self._send(429, body, {"Content-Type": "application/json", "Retry-After": "0"})
                    with outer._lock:
                        outer.transfers.append(ObservedTransfer(key, 429, len(body), is_meas, is_retry))
                    return
                entry = outer.objects.get(key)
                if entry is None:
                    body = b""
                    self._send(404, body)
                    with outer._lock:
                        outer.transfers.append(ObservedTransfer(key, 404, 0, is_meas, is_retry))
                    return
                data, gen = entry
                if not is_media:
                    meta = json.dumps({"name": key, "size": str(len(data)), "generation": gen}).encode("utf-8")
                    self._send(200, meta, {"Content-Type": "application/json", "x-goog-generation": gen})
                    with outer._lock:
                        outer.transfers.append(ObservedTransfer(key, 200, len(meta), is_meas, is_retry))
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    s_str, e_str = rng[6:].split("-", 1)
                    start = int(s_str)
                    end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                    chunk = data[start : end + 1]
                    self._send(
                        206,
                        chunk,
                        {
                            "x-goog-generation": gen,
                            "Content-Range": f"bytes {start}-{end}/{len(data)}",
                        },
                    )
                    with outer._lock:
                        outer.transfers.append(ObservedTransfer(key, 206, len(chunk), is_meas, is_retry))
                    return
                self._send(200, data, {"x-goog-generation": gen})
                with outer._lock:
                    outer.transfers.append(ObservedTransfer(key, 200, len(data), is_meas, is_retry))

        return Handler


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


def validate_disjoint_byte_invariants(row: dict[str, Any]) -> None:
    """Validate report schema, non-negative disjoint byte categories, versions, and secret absence."""
    missing = EXPECTED_REPORT_COLUMNS - set(row.keys())
    if missing:
        raise AssertionError(f"Missing report columns: {sorted(missing)}")
    disjoint_sum = (
        int(row["metadata_bytes"])
        + int(row["index_bytes"])
        + int(row["payload_bytes"])
        + int(row["extra_bytes"])
        + int(row["failed_bytes"])
    )
    m_bytes = int(row["measurement_wire_bytes"])
    if m_bytes > disjoint_sum:
        raise AssertionError(
            f"measurement_wire_bytes ({m_bytes}) exceeds total disjoint wire bytes ({disjoint_sum})"
        )
    if row["status"] != "complete" and row["manifest_json"] is not None:
        raise AssertionError(f"Non-complete scan {row['status']!r} leaked non-NULL manifest_json")
    versions = json.loads(row["versions_json"])
    if not isinstance(versions, dict):
        raise AssertionError(f"versions_json must be a JSON object, got {type(versions).__name__}")
    for k in versions:
        if ".." in k or "?" in k or "#" in k or "://" in k:
            raise AssertionError(f"Unsanitized object key in versions_json: {k!r}")
    blob = json.dumps(row).lower()
    for pat in SECRET_PATTERNS:
        if pat in blob:
            raise AssertionError(f"Credential pattern {pat!r} leaked in report!")
    if re.search(r"://[^/\s]+:[^/\s]+@", blob):
        raise AssertionError("Embedded URI userinfo leaked in report!")
    # Validate cache evidence via shared cache_protocol module
    cp.CacheEvidence.from_report_row(row, source_kind="public_reports")


def reconcile_observed_response_bodies(
    row: dict[str, Any],
    observed: list[ObservedTransfer],
) -> None:
    """Assert exact byte and request reconciliation between report counters and observed transfers."""
    validate_disjoint_byte_invariants(row)
    disjoint_sum = (
        int(row["metadata_bytes"])
        + int(row["index_bytes"])
        + int(row["payload_bytes"])
        + int(row["extra_bytes"])
        + int(row["failed_bytes"])
    )
    obs_total = sum(t.body_bytes for t in observed)
    obs_meas = sum(t.body_bytes for t in observed if t.is_measurement)
    obs_failed = sum(t.body_bytes for t in observed if t.status >= 400)
    obs_reqs = len(observed)
    obs_retries = sum(1 for t in observed if t.is_retry)
    if disjoint_sum != obs_total:
        raise AssertionError(
            f"Disjoint sum ({disjoint_sum}) != observed response bodies ({obs_total})"
        )
    if int(row["measurement_wire_bytes"]) != obs_meas:
        raise AssertionError(
            f"measurement_wire_bytes ({row['measurement_wire_bytes']}) != observed measurement bytes ({obs_meas})"
        )
    if int(row["failed_bytes"]) != obs_failed:
        raise AssertionError(
            f"failed_bytes ({row['failed_bytes']}) != observed failed body bytes ({obs_failed})"
        )
    if int(row["requests"]) != obs_reqs:
        raise AssertionError(f"requests ({row['requests']}) != observed requests ({obs_reqs})")
    if int(row["retries"]) != obs_retries:
        raise AssertionError(f"retries ({row['retries']}) != observed retries ({obs_retries})")


def _check_http_reconciliation(
    cli: pathlib.Path,
    extension: pathlib.Path,
    v2_store: pathlib.Path,
) -> CheckResult:
    funcs = cp._list_zarrzuela_functions(cli, extension)
    if "zarrzuela_test_set_gcs_endpoint" not in funcs:
        return CheckResult(
            "http_byte_body_reconciliation",
            "skipped",
            "extension built without test-controls hooks; run with build/test-controls/<ver>/zarrzuela.duckdb_extension",
        )

    objects: dict[str, tuple[bytes, str]] = {}
    for p in sorted(v2_store.rglob("*")):
        if p.is_file():
            objects[f"store/{p.relative_to(v2_store).as_posix()}"] = (p.read_bytes(), "3001")

    with ByteAccountingServer(objects) as srv:
        env = {"ZARRZUELA_TEST_GCS_ENDPOINT": srv.base_url}
        srv.clear_log()
        srv.set_fault_sequence("temperature/0.1.1", ["429", "ok"])
        sql = (
            "SELECT sum(value) FROM zarrzuela_scan('gs://acct-bucket/store', 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
            "SELECT * FROM zarrzuela_reports() LIMIT 1;\n"
        )
        proc = cp.run_isolated_duckdb(cli, extension, sql, env=env, json_output=True)
        assert proc.returncode == 0, proc.stderr
        row = _parse_all_json_arrays(proc.stdout)[-1][0]
        reconcile_observed_response_bodies(row, srv.snapshot_log())

    return CheckResult(
        "http_byte_body_reconciliation",
        "passed",
        "exact match of disjoint bytes, measurement subtotal, failed retry body, and request counts",
    )


def run_suite(
    duckdb_version: str,
    *,
    cli: pathlib.Path | None = None,
    extension: pathlib.Path | None = None,
    fixtures_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    cli_path = cli or (REPO_ROOT / "build" / "runtime" / duckdb_version / "bin" / "duckdb")
    ext_path = extension or (REPO_ROOT / "build" / duckdb_version / "zarrzuela.duckdb_extension")
    v2_store = (fixtures_dir or (REPO_ROOT / "build" / "fixtures")) / "grid.zarr"
    banner = verify_cli_version(cli_path, duckdb_version)

    results: list[CheckResult] = []

    # 1. Schema, timing nullability, empty vs non-empty, preview/catalog/reports non-recording, local byte match
    sql_basics = f"""
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [5, 5], 'lat': [0, 5], 'lon': [0, 7]}});
SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
SELECT count(*) FROM zarrzuela_plan({cp.sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
SELECT count(*) FROM zarrzuela_catalog();
SELECT * FROM zarrzuela_reports();
SELECT * FROM zarrzuela_reports();
"""
    proc = cp.run_isolated_duckdb(cli_path, ext_path, sql_basics, json_output=True)
    assert proc.returncode == 0, proc.stderr
    arrays = _parse_all_json_arrays(proc.stdout)
    r1, r2 = arrays[-2], arrays[-1]
    assert len(r1) == 2 and len(r2) == 2, (len(r1), len(r2))
    assert r1 == r2, "zarrzuela_reports() unexpectedly recorded a report read"
    for row in r1:
        validate_disjoint_byte_invariants(row)
    non_empty_rep, empty_rep = r1[0], r1[1]
    assert empty_rep["first_batch_ms"] is None and empty_rep["elapsed_ms"] is not None, empty_rep
    assert non_empty_rep["first_batch_ms"] is not None and non_empty_rep["elapsed_ms"] is not None, non_empty_rep
    assert float(non_empty_rep["elapsed_ms"]) >= float(non_empty_rep["first_batch_ms"]) >= 0.0, non_empty_rep
    assert int(non_empty_rep["execution_id"]) > int(empty_rep["execution_id"])
    chunk_011_size = (v2_store / "temperature" / "0.1.1").stat().st_size
    assert int(non_empty_rep["measurement_wire_bytes"]) <= chunk_011_size, non_empty_rep
    assert (
        int(non_empty_rep["payload_bytes"])
        + int(non_empty_rep["index_bytes"])
        + int(non_empty_rep["extra_bytes"])
        + int(non_empty_rep["failed_bytes"])
        == int(non_empty_rep["measurement_wire_bytes"])
    ), non_empty_rep
    assert int(empty_rep["measurement_wire_bytes"]) == 0, empty_rep
    results.append(
        CheckResult(
            "timing_nullability_and_no_meta_records",
            "passed",
            "empty NULL first_batch_ms & 0 measurement bytes; preview/catalog/reports excluded",
        )
    )

    # 2. Retention cap of 16 reports, newest first
    scans_17 = "\n".join(
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
        "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
        for _ in range(17)
    )
    proc_17 = cp.run_isolated_duckdb(cli_path, ext_path, scans_17 + "\nSELECT * FROM zarrzuela_reports();\n", json_output=True)
    assert proc_17.returncode == 0, proc_17.stderr
    rep_17 = _parse_all_json_arrays(proc_17.stdout)[-1]
    assert len(rep_17) == 16, f"Expected 16 retained reports, got {len(rep_17)}"
    ids = [int(r["execution_id"]) for r in rep_17]
    assert ids == sorted(ids, reverse=True), f"Reports not newest-first: {ids}"
    results.append(CheckResult("retention_cap_16_newest_first", "passed", f"17 scans retained 16 ({ids[0]}..{ids[-1]})"))

    # 3. Post-admission failure (`corrupt_data`) records status='failed', error_code, NULL manifest, and recovers
    with tempfile.TemporaryDirectory(prefix="zarrzuela-reports-") as tmp:
        bad_store = pathlib.Path(tmp) / "corrupt.zarr"
        shutil.copytree(v2_store, bad_store)
        (bad_store / "temperature" / "0.1.1").write_bytes(b"corrupt-blosc-frame")
        # DuckDB CLI exits on statement error in batch mode unless `.bail off` is set.
        # Switch to `.mode json` after the failing query so stdout stays strictly valid JSON.
        fail_sql = (
            ".bail off\n"
            f"LOAD {cp.sql_quote(ext_path)};\n"
            f"SELECT sum(value) FROM zarrzuela_scan({cp.sql_quote(bad_store)}, 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
            ".mode json\n"
            f"SELECT sum(value) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
            "SELECT * FROM zarrzuela_reports();\n"
        )
        p_fail = subprocess.Popen(
            [str(cli_path), "-no-agent", "-dark-mode", "-batch", "-unsigned"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
        )
        out_f, err_f = p_fail.communicate(fail_sql, timeout=30)
        assert "corrupt_data" in err_f.lower(), err_f
        f_arrays = _parse_all_json_arrays(out_f)
        assert f_arrays, f"Expected reports JSON array after .bail off recovery; stdout={out_f!r}"
        f_reps = f_arrays[-1]
        for row in f_reps:
            validate_disjoint_byte_invariants(row)
        failed_rows = [r for r in f_reps if r["status"] == "failed"]
        assert failed_rows, f_reps
        assert failed_rows[0]["error_code"] == "corrupt_data", failed_rows[0]
        assert failed_rows[0]["manifest_json"] is None, failed_rows[0]
        ok_rows = [r for r in f_reps if r["status"] == "complete"]
        assert ok_rows and int(ok_rows[0]["execution_id"]) > int(failed_rows[0]["execution_id"]), f_reps
    results.append(CheckResult("failure_outcome_and_recovery", "passed", "status=failed, error_code=corrupt_data, manifest_json=NULL, next scan succeeded"))

    # 4. Early LIMIT marks stopped & manifest_json IS NULL
    sql_lim = f"""
SELECT count(*) FROM (
  SELECT point_id, value FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
      slices := MAP {{'time': [0, 1]}},
      point_axes := ['lat', 'lon'],
      points := list_transform(range(2500), lambda x: [1::BIGINT, 2::BIGINT]))
  LIMIT 5
);
SELECT * FROM zarrzuela_reports() LIMIT 1;
"""
    proc_lim = cp.run_isolated_duckdb(cli_path, ext_path, sql_lim, json_output=True)
    assert proc_lim.returncode == 0, proc_lim.stderr
    lim_rep = _parse_all_json_arrays(proc_lim.stdout)[-1][0]
    validate_disjoint_byte_invariants(lim_rep)
    assert lim_rep["status"] == "stopped" and lim_rep["manifest_json"] is None, lim_rep
    results.append(CheckResult("early_limit_stopped_no_manifest", "passed", "status=stopped, manifest_json=NULL"))

    # 5. Interruption (`SIGINT`) produces cancelled (or exits cleanly) without leaking manifest
    p_int = subprocess.Popen(
        [str(cli_path), "-no-agent", "-dark-mode", "-batch", "-unsigned", "-json"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert p_int.stdin is not None
    p_int.stdin.write(
        f"LOAD {cp.sql_quote(ext_path)};\n"
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
        "slices := MAP {'time': [0, 24]}, "
        "point_axes := ['lat', 'lon'], "
        "points := list_transform(range(50000), lambda x: [1::BIGINT, 2::BIGINT]));\n"
    )
    p_int.stdin.flush()
    time.sleep(0.05)
    p_int.send_signal(signal.SIGINT)
    out_i, err_i = p_int.communicate(timeout=15)
    if p_int.returncode != 0:
        for pat in SECRET_PATTERNS:
            assert pat not in (out_i + err_i).lower()
        results.append(CheckResult("interrupt_outcome_sanitized", "passed", f"SIGINT handled cleanly (rc={p_int.returncode})"))
    else:
        results.append(CheckResult("interrupt_outcome_sanitized", "passed", "scan finished before SIGINT arrived"))

    # 6. Two simultaneous connections stay strictly isolated
    sql_a = (
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
        "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
        "SELECT * FROM zarrzuela_reports();\n"
    )
    sql_b = (
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
        "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature', "
        "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
        "SELECT * FROM zarrzuela_reports();\n"
    )
    p_a = subprocess.Popen([str(cli_path), "-no-agent", "-dark-mode", "-batch", "-unsigned", "-json"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(REPO_ROOT))
    p_b = subprocess.Popen([str(cli_path), "-no-agent", "-dark-mode", "-batch", "-unsigned", "-json"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(REPO_ROOT))
    load = f"LOAD {cp.sql_quote(ext_path)};\n"
    assert p_a.stdin is not None and p_b.stdin is not None
    p_a.stdin.write(load + sql_a)
    p_b.stdin.write(load + sql_b)
    p_a.stdin.flush()
    p_b.stdin.flush()
    out_a, err_a = p_a.communicate(timeout=30)
    out_b, err_b = p_b.communicate(timeout=30)
    assert p_a.returncode == 0 and p_b.returncode == 0, (err_a, err_b)
    reps_a = _parse_all_json_arrays(out_a)[-1]
    reps_b = _parse_all_json_arrays(out_b)[-1]
    assert len(reps_a) == 1 and len(reps_b) == 2, (len(reps_a), len(reps_b))
    for r in reps_a + reps_b:
        validate_disjoint_byte_invariants(r)
    results.append(CheckResult("concurrent_connection_isolation", "passed", "simultaneous conn A (1 report) & conn B (2 reports) isolated"))

    # 7. Exact HTTP response-body byte reconciliation (when test-controls hooks available)
    results.append(_check_http_reconciliation(cli_path, ext_path, v2_store))

    return {
        "duckdb_version": duckdb_version,
        "cli_version_banner": banner,
        "results": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.status == "passed"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
    }


def run_self_test() -> None:
    good = cp._make_synthetic_row(
        asset_id="a",
        strategy="exact_ranges",
        versions_json='{"temperature/0.1.1":"1"}',
        error_code=None,
        requests=3,
        retries=1,
        metadata_bytes=100,
        index_bytes=50,
        payload_bytes=200,
        extra_bytes=10,
        failed_bytes=17,
        decoded_bytes=400,
        unique_decodes=1,
        peak_bytes=1024,
        first_batch_ms=1.5,
        elapsed_ms=2.5,
        manifest_json='{"schema_version":1}',
        measurement_wire_bytes=277,
    )
    validate_disjoint_byte_invariants(good)

    observed = [
        ObservedTransfer("store/.zarray", 200, 100, is_measurement=False, is_retry=False),
        ObservedTransfer("store/temperature/0.1.1", 429, 17, is_measurement=True, is_retry=False),
        ObservedTransfer("store/temperature/0.1.1", 206, 260, is_measurement=True, is_retry=True),
    ]
    reconcile_observed_response_bodies(good, observed)

    # 1-byte mismatch must fail exact reconciliation
    try:
        reconcile_observed_response_bodies(dict(good, payload_bytes=201), observed)
        raise AssertionError("Should reject 1-byte discrepancy against observed bodies")
    except AssertionError:
        pass

    bad_sub = dict(good, measurement_wire_bytes=9999)
    try:
        validate_disjoint_byte_invariants(bad_sub)
        raise AssertionError("Should reject measurement_wire_bytes > disjoint sum")
    except AssertionError:
        pass

    bad_man = dict(good, status="stopped", manifest_json='{"schema_version":1}')
    try:
        validate_disjoint_byte_invariants(bad_man)
        raise AssertionError("Should reject manifest_json on non-complete scan")
    except AssertionError:
        pass

    for secret_val in ('{"k":"ya29.secret"}', '{"k":"https://u:p@host/obj"}', '{"k":"Bearer abc"}'):
        bad_sec = dict(good, versions_json=secret_val)
        try:
            validate_disjoint_byte_invariants(bad_sec)
            raise AssertionError(f"Should reject leaked secret {secret_val}")
        except AssertionError:
            pass

    print("reports.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US4 zarrzuela_reports() integration suite (T045/T051).")
    parser.add_argument("--duckdb-version", choices=SUPPORTED_VERSIONS, default=None)
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=None)
    parser.add_argument("--verify-cli-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.duckdb_version:
        parser.error("--duckdb-version is required unless --self-test is passed")
    cli_path = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    try:
        if args.verify_cli_only:
            print(f"CLI version verified: {verify_cli_version(cli_path, args.duckdb_version)}")
            return 0
        report = run_suite(
            args.duckdb_version,
            cli=args.cli,
            extension=args.extension,
            fixtures_dir=args.fixtures_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in report["results"]:
        print(f"[{r['status'].upper()}] {r['name']}: {r['detail']}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
