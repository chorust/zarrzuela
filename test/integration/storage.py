#!/usr/bin/env python3
"""Controlled store fault-injection, cancellation, and scope-isolation suite (T023).

Uses an in-process loopback HTTP server (`127.0.0.1:0`, zero external network)
for deterministic GCS fault scenarios (on test-controls builds) plus local-store
LIMIT, budget, and cancellation checks against staged DuckDB 2.0 extensions.

Usage:
    .venv/bin/python test/integration/storage.py --self-test
    .venv/bin/python test/integration/storage.py --duckdb-version 2.0.0 --verify-cli-only
    .venv/bin/python test/integration/storage.py --duckdb-version 2.0.0 --extension build/test-controls/2.0.0/zarrzuela.duckdb_extension
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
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
SECRET_MARKER = "ZarrzuelaSecretToken42"


@dataclass
class RecordedRequest:
    timestamp: float
    method: str
    path: str
    query: str
    range_header: str | None
    status_sent: int


@dataclass
class CheckResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str = ""


class FaultControlServer:
    """In-process loopback mock GCS server with scripted faults and request logging."""

    def __init__(self, objects: dict[str, tuple[bytes, str]] | None = None) -> None:
        self._lock = threading.Lock()
        self.objects: dict[str, tuple[bytes, str]] = dict(objects or {})
        self.faults: dict[str, list[str]] = {}
        self.requests: list[RecordedRequest] = []
        self.block_event = threading.Event()
        self.blocked_entered = threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "FaultControlServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.block_event.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "FaultControlServer":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def set_fault_sequence(self, key_suffix: str, faults: list[str]) -> None:
        with self._lock:
            self.faults[key_suffix] = list(faults)

    def clear_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def requests_since(self, ts: float) -> list[RecordedRequest]:
        with self._lock:
            return [r for r in self.requests if r.timestamp >= ts]

    def _next_fault(self, key: str) -> str:
        with self._lock:
            for suffix, seq in self.faults.items():
                if key.endswith(suffix) and seq:
                    return seq.pop(0) if len(seq) > 1 else seq[0]
        return "ok"

    def _record(
        self,
        method: str,
        path: str,
        query: str,
        range_hdr: str | None,
        status: int,
        *,
        timestamp: float | None = None,
    ) -> None:
        with self._lock:
            self.requests.append(
                RecordedRequest(
                    timestamp=time.monotonic() if timestamp is None else timestamp,
                    method=method,
                    path=path,
                    query=query,
                    range_header=range_hdr,
                    status_sent=status,
                )
            )

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:  # noqa: N802
                arrived_ts = time.monotonic()
                parsed = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                range_hdr = self.headers.get("Range")
                obj_key = urllib.parse.unquote(parsed.path.rsplit("/o/", 1)[-1]) if "/o/" in parsed.path else parsed.path.lstrip("/")
                is_media = qs.get("alt") == ["media"]

                fault = outer._next_fault(obj_key)
                if fault == "block_until_released":
                    outer.blocked_entered.set()
                    outer.block_event.wait(timeout=10.0)
                    fault = "ok"

                if fault == "403":
                    body = json.dumps(
                        {"error": {"code": 403, "message": f"Denied with token {SECRET_MARKER}"}}
                    ).encode("utf-8")
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 403, timestamp=arrived_ts)
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if fault == "412":
                    body = b'{"error":{"code":412,"message":"conditionNotMet"}}'
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 412, timestamp=arrived_ts)
                    self.send_response(412)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if fault == "429":
                    body = b'{"error":{"code":429,"message":"rateLimitExceeded"}}'
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 429, timestamp=arrived_ts)
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if fault == "ignored_range_200":
                    payload = b"X" * (4 * 1024 * 1024)
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 200, timestamp=arrived_ts)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("x-goog-generation", "1001")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    try:
                        self.wfile.write(payload)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                if fault == "short_body":
                    declared = 1024
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 206 if range_hdr else 200, timestamp=arrived_ts)
                    if range_hdr:
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes 0-{declared - 1}/{declared}")
                    else:
                        self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("x-goog-generation", "1001")
                    self.send_header("Content-Length", str(declared))
                    self.end_headers()
                    self.wfile.write(b"SHORT")
                    self.wfile.flush()
                    self.close_connection = True
                    return

                entry = outer.objects.get(obj_key)
                if entry is None:
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 404, timestamp=arrived_ts)
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                data, gen = entry
                if not is_media:
                    meta = json.dumps({"name": obj_key, "size": str(len(data)), "generation": gen}).encode("utf-8")
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 200, timestamp=arrived_ts)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("x-goog-generation", gen)
                    self.send_header("Content-Length", str(len(meta)))
                    self.end_headers()
                    self.wfile.write(meta)
                    return

                if range_hdr and range_hdr.startswith("bytes="):
                    start_s, end_s = range_hdr[len("bytes=") :].split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else len(data) - 1
                    if start < 0 or end >= len(data) or start > end:
                        outer._record("GET", parsed.path, parsed.query, range_hdr, 416, timestamp=arrived_ts)
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    outer._record("GET", parsed.path, parsed.query, range_hdr, 206, timestamp=arrived_ts)
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("x-goog-generation", gen)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                outer._record("GET", parsed.path, parsed.query, range_hdr, 200, timestamp=arrived_ts)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("x-goog-generation", gen)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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


def check_early_limit_and_reuse(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    v2_store = fixtures_dir / "grid.zarr"
    sql = f"""
WITH lim AS (
  SELECT point_id, time_idx, value
  FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
      slices := MAP {{'time': [0, 1]}},
      point_axes := ['lat', 'lon'],
      points := list_transform(range(2500), lambda x: [1::BIGINT, 2::BIGINT]))
  LIMIT 5
)
SELECT
  (SELECT count(*) FROM lim) AS lim_rows,
  (SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
      slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}})) AS full_rows;
"""
    proc = cp.run_isolated_duckdb(cli, extension, sql, json_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"Early LIMIT + reuse failed: {proc.stderr.strip()}")
    rows = json.loads(proc.stdout.strip())
    assert rows == [{"lim_rows": 5, "full_rows": 6}], rows
    return CheckResult("early_limit_and_reuse", "passed", "LIMIT 5 stopped cleanly and next scan returned 6")


def check_budget_exhaustion_and_recovery(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    v2_store = fixtures_dir / "grid.zarr"
    sql_fail = f"""
SELECT count(*)
FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 24]}},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]],
    memory_bytes := 64);
"""
    proc_fail = cp.run_isolated_duckdb(cli, extension, sql_fail)
    if proc_fail.returncode == 0 or "budget_exceeded" not in proc_fail.stderr.lower():
        raise AssertionError(f"Expected budget_exceeded for tiny limit, got rc={proc_fail.returncode}: {proc_fail.stderr}")

    sql_ok = f"""
SELECT count(*) AS n
FROM zarrzuela_scan({cp.sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
"""
    proc_ok = cp.run_isolated_duckdb(cli, extension, sql_ok, json_output=True)
    if proc_ok.returncode != 0:
        raise AssertionError(f"Recovery query after budget_exceeded failed: {proc_ok.stderr}")
    rows = json.loads(proc_ok.stdout.strip())
    assert rows == [{"n": 6}], rows
    return CheckResult("budget_exhaustion_and_recovery", "passed", "budget_exceeded raised and recovery scan succeeded")


def _check_test_bridge_faults(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> list[CheckResult]:
    """Run deterministic HTTP fault & controlled-scope checks when test controls are present."""
    funcs = cp._list_zarrzuela_functions(cli, extension)
    if "zarrzuela_test_set_gcs_endpoint" not in funcs:
        return [
            CheckResult(
                "http_fault_and_scope_matrix",
                "skipped",
                "extension built without test-controls hooks; run with build/test-controls/<ver>/zarrzuela.duckdb_extension at T028",
            )
        ]

    v2_store = fixtures_dir / "grid.zarr"
    # Populate in-memory mock GCS bucket from local grid.zarr files
    objects: dict[str, tuple[bytes, str]] = {}
    for p in sorted(v2_store.rglob("*")):
        if p.is_file():
            rel = p.relative_to(v2_store).as_posix()
            objects[f"store/{rel}"] = (p.read_bytes(), "1001")

    results: list[CheckResult] = []
    with FaultControlServer(objects) as srv:
        ep = srv.base_url
        base_env = {"ZARRZUELA_TEST_GCS_ENDPOINT": ep}

        def run_fault(label: str, fault_seq: list[str], key_suffix: str, expect_substr: str | None) -> CheckResult:
            srv.clear_log()
            srv.set_fault_sequence(key_suffix, fault_seq)
            sql = f"""
SELECT sum(value) AS total
FROM zarrzuela_scan('gs://fault-bucket/store', 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
"""
            proc = cp.run_isolated_duckdb(cli, extension, sql, env=base_env, json_output=True)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if SECRET_MARKER in combined:
                raise AssertionError(f"Secret token leaked in {label}!")
            if expect_substr is None:
                if proc.returncode != 0:
                    raise AssertionError(f"{label} failed unexpectedly: {proc.stderr}")
                return CheckResult(label, "passed", "recovered cleanly")
            if proc.returncode == 0 or expect_substr.lower() not in proc.stderr.lower():
                raise AssertionError(
                    f"{label} expected {expect_substr!r}, got rc={proc.returncode}: {proc.stderr}"
                )
            return CheckResult(label, "passed", f"raised {expect_substr} (zero secret leak)")

        results.append(run_fault("fault_403_access_denied", ["403"], "0.1.1", "access_denied"))
        results.append(run_fault("fault_412_source_changed", ["412"], "0.1.1", "source_changed"))
        results.append(run_fault("fault_ignored_range_200", ["ignored_range_200"], "0.1.1", "corrupt_data"))
        results.append(run_fault("fault_short_body", ["short_body"], "0.1.1", "corrupt_data"))
        results.append(run_fault("fault_429_retry_recovery", ["429", "429", "ok"], "0.1.1", None))
        results.append(run_fault("fault_429_persistent_cap", ["429"], "0.1.1", "transport"))

        # Blocked cancellation + zero post-cancel dispatch check
        srv.clear_log()
        srv.block_event.clear()
        srv.blocked_entered.clear()
        srv.set_fault_sequence("0.1.1", ["block_until_released"])
        proc_env = os.environ.copy()
        proc_env.update(base_env)
        p = subprocess.Popen(
            [str(cli), "-no-agent", "-dark-mode", "-batch", "-unsigned"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
            env=proc_env,
        )
        assert p.stdin is not None
        p.stdin.write(
            f"LOAD {cp.sql_quote(extension)};\n"
            "SELECT sum(value) FROM zarrzuela_scan('gs://fault-bucket/store', 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
        )
        p.stdin.flush()
        srv.blocked_entered.wait(timeout=5.0)
        cancel_ts = time.monotonic()
        p.send_signal(signal.SIGINT)
        time.sleep(0.25)
        srv.block_event.set()
        p.communicate(timeout=10)
        post_cancel = srv.requests_since(cancel_ts)
        if post_cancel:
            raise AssertionError(f"Post-cancel HTTP dispatches observed: {post_cancel}")
        results.append(CheckResult("blocked_cancellation_no_post_dispatch", "passed", "0 post-cancel dispatches"))

        # Controlled access-scope cache isolation (public/private, principals, revocation, unverified)
        if "zarrzuela_test_set_scope" in funcs:
            scan_stmt = (
                "SELECT sum(value) FROM zarrzuela_scan('gs://fault-bucket/store', 'temperature', "
                "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});"
            )
            report_fn = "zarrzuela_reports" if "zarrzuela_reports" in funcs else "zarrzuela_test_last_report"
            src_kind = "public_reports" if report_fn == "zarrzuela_reports" else "test_bridge"

            scope_cases = [
                (
                    "scope_same_verified_principal_hits",
                    f"CALL zarrzuela_test_set_scope('verified_private', 'principal-a');\n{scan_stmt}\n{scan_stmt}\nSELECT * FROM {report_fn}() LIMIT 1;",
                    "hit",
                ),
                (
                    "scope_cross_principal_zero_hits",
                    f"CALL zarrzuela_test_set_scope('verified_private', 'principal-a');\n{scan_stmt}\nCALL zarrzuela_test_set_scope('verified_private', 'principal-b');\n{scan_stmt}\nSELECT * FROM {report_fn}() LIMIT 1;",
                    "zero",
                ),
                (
                    "scope_public_vs_private_zero_hits",
                    f"CALL zarrzuela_test_set_scope('public', '');\n{scan_stmt}\nCALL zarrzuela_test_set_scope('verified_private', 'principal-a');\n{scan_stmt}\nSELECT * FROM {report_fn}() LIMIT 1;",
                    "zero",
                ),
                (
                    "scope_revoked_zero_hits",
                    f"CALL zarrzuela_test_set_scope('verified_private', 'principal-a');\n{scan_stmt}\nCALL zarrzuela_test_revoke_scope('verified_private', 'principal-a');\nCALL zarrzuela_test_set_scope('verified_private', 'principal-a');\n{scan_stmt}\nSELECT * FROM {report_fn}() LIMIT 1;",
                    "zero",
                ),
                (
                    "scope_unverified_private_zero_hits",
                    f"CALL zarrzuela_test_set_scope('unverified_private', '');\n{scan_stmt}\n{scan_stmt}\nSELECT * FROM {report_fn}() LIMIT 1;",
                    "zero",
                ),
            ]
            for label, sql, expect in scope_cases:
                proc = cp.run_isolated_duckdb(cli, extension, sql, env=base_env, json_output=True)
                if proc.returncode != 0:
                    raise AssertionError(f"{label} failed: {proc.stderr}")
                # Extract the final JSON array emitted by the trailing report query
                dec = json.JSONDecoder()
                raw = proc.stdout.strip()
                last_arr: list[dict[str, Any]] = []
                pos = 0
                while pos < len(raw):
                    while pos < len(raw) and raw[pos].isspace():
                        pos += 1
                    if pos >= len(raw):
                        break
                    val, pos = dec.raw_decode(raw, pos)
                    if isinstance(val, list):
                        last_arr = val
                if not last_arr:
                    raise AssertionError(f"{label} produced no report rows: {raw!r}")
                ev = cp.CacheEvidence.from_report_row(last_arr[-1], source_kind=src_kind)
                if expect == "hit":
                    cp.assert_positive_control_hit(ev, layer="decoded")
                    cp.assert_positive_control_hit(ev, layer="metadata")
                    results.append(CheckResult(label, "passed", "same principal hit metadata + decoded"))
                else:
                    cp.assert_zero_cross_scope_hits(ev)
                    results.append(CheckResult(label, "passed", "0 cross-scope hits across all 5 layers"))
        else:
            results.append(
                CheckResult(
                    "controlled_scope_cache_isolation",
                    "skipped",
                    "zarrzuela_test_set_scope not exported; awaits T028 test-controls bridge",
                )
            )

    return results


def run_self_test() -> None:
    """Verify FaultControlServer fault modes and request logging without an extension binary."""
    import urllib.error
    import urllib.request

    data = bytes(range(256))
    with FaultControlServer({"b/obj": (data, "42")}) as srv:
        url_meta = f"{srv.base_url}/storage/v1/b/test/o/b%2Fobj"
        url_media = f"{url_meta}?alt=media"

        with urllib.request.urlopen(url_meta) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            assert meta == {"name": "b/obj", "size": "256", "generation": "42"}, meta

        req = urllib.request.Request(url_media, headers={"Range": "bytes=10-19"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 206
            assert resp.headers["Content-Range"] == "bytes 10-19/256"
            assert resp.headers["x-goog-generation"] == "42"
            assert resp.read() == data[10:20]

        for fault, code in (("403", 403), ("412", 412), ("429", 429)):
            srv.set_fault_sequence("b/obj", [fault])
            try:
                urllib.request.urlopen(url_media)
                raise AssertionError(f"Expected HTTP {code}")
            except urllib.error.HTTPError as exc:
                assert exc.code == code, (fault, exc.code)
                if code == 403:
                    assert SECRET_MARKER in exc.read().decode("utf-8")

        srv.set_fault_sequence("b/obj", ["ignored_range_200"])
        req2 = urllib.request.Request(url_media, headers={"Range": "bytes=0-3"})
        with urllib.request.urlopen(req2) as resp:
            assert resp.status == 200
            resp.read(16)  # caller aborts early

        srv.set_fault_sequence("b/obj", ["429", "ok"])
        try:
            urllib.request.urlopen(url_media)
            raise AssertionError("Expected first 429")
        except urllib.error.HTTPError as exc:
            assert exc.code == 429
        with urllib.request.urlopen(url_media) as resp:
            assert resp.status == 200 and resp.read() == data

        # Verify blocked request records arrival timestamp (before cancel_ts)
        srv.clear_log()
        srv.block_event.clear()
        srv.blocked_entered.clear()
        srv.set_fault_sequence("b/obj", ["block_until_released"])
        done_err: list[Exception] = []

        def fetch_blocked() -> None:
            try:
                with urllib.request.urlopen(url_media) as r:
                    r.read()
            except Exception as exc:  # pragma: no cover
                done_err.append(exc)

        t = threading.Thread(target=fetch_blocked)
        t.start()
        assert srv.blocked_entered.wait(timeout=5.0)
        cancel_ts = time.monotonic()
        time.sleep(0.05)
        srv.block_event.set()
        t.join(timeout=5.0)
        assert not done_err, done_err
        assert srv.requests_since(cancel_ts) == [], f"Pre-cancel request mis-stamped after cancel_ts: {srv.requests_since(cancel_ts)}"

    print("storage.py self-test PASSED")


def run_suite(
    duckdb_version: str,
    *,
    cli: pathlib.Path | None = None,
    extension: pathlib.Path | None = None,
    fixtures_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    cli_path = cli or (REPO_ROOT / "build" / "runtime" / duckdb_version / "bin" / "duckdb")
    ext_path = extension or (REPO_ROOT / "build" / duckdb_version / "zarrzuela.duckdb_extension")
    fix_path = fixtures_dir or (REPO_ROOT / "build" / "fixtures")

    banner = verify_cli_version(cli_path, duckdb_version)
    if not ext_path.is_file():
        raise FileNotFoundError(f"Staged extension not found: {ext_path}")

    results: list[CheckResult] = [
        check_early_limit_and_reuse(cli_path, ext_path, fix_path),
        check_budget_exhaustion_and_recovery(cli_path, ext_path, fix_path),
    ]
    results.extend(_check_test_bridge_faults(cli_path, ext_path, fix_path))

    return {
        "duckdb_version": duckdb_version,
        "cli_version_banner": banner,
        "extension": str(ext_path),
        "results": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.status == "passed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "failed": sum(1 for r in results if r.status == "failed"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled storage fault and cancellation suite (T023).")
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
    print(
        f"Summary ({args.duckdb_version}): "
        f"{report['passed']} passed, {report['skipped']} skipped, {report['failed']} failed"
    )
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
