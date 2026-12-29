#!/usr/bin/env python3
"""US4 version-manifest export (`COPY ...`) and pinned replay suite (T045/T051).

Covers:
  - Real DuckDB SQL export:
      COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports()
            WHERE execution_id = ... AND status = 'complete' AND manifest_json IS NOT NULL)
      TO '<path>' (FORMAT JSON, ARRAY false);
  - Replay via `zarrzuela_scan(..., version_manifest := ...)` and `zarrzuela_plan(..., version_manifest := ...)`.
  - Different `objective` / `memory_bytes` allowed on replay.
  - Negative replay checks:
      * Changed metadata (`.zarray` mutated) -> `source_changed`
      * Local measurement file mutation -> `source_changed`
      * Present chunk deleted -> `source_changed`
      * Changed fill absence (absent block appears) -> `source_changed`
      * Projection mismatch -> `invalid_manifest`
      * Selection mismatch -> `invalid_manifest`
      * Empty / malformed / missing-envelope / bad-schema / duplicate-key /
        traversal / absolute / backslash / query-string / URI / empty-segment /
        cross-origin / non-decimal-generation / missing-dependency manifest -> `invalid_manifest`
      * Ineligible scan export rejection: failed (`corrupt_data`), early-LIMIT (`stopped`),
        preview (`zarrzuela_plan` creates no report), and empty COPY export rejected
      * Controlled versioned remote replay (when test-controls hooks are exported):
        retained generations across all 4 dependency roles (`metadata`, `coordinate`,
        `publication`, `measurement`), zero requests to newer/latest generation,
        missing old generation failure (`source_changed`), remote fill-absent appearance
        (`source_changed`), and revoked credentials failure (`access_denied`).

Usage:
    .venv/bin/python test/integration/replay.py --self-test
    .venv/bin/python test/integration/replay.py --duckdb-version 2.0.0
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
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
REQUIRED_ROLES = ("metadata", "coordinate", "publication", "measurement")


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str = ""


class VersionedGcsServer:
    """In-memory multi-generation GCS mock verifying pinned generation replay & no latest fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # key -> {generation_str: bytes}
        self.versions: dict[str, dict[str, bytes]] = {}
        self.latest: dict[str, str] = {}
        self.deny_all = False
        self.requests: list[tuple[str, str | None, int]] = []  # (key, requested_gen, status)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "VersionedGcsServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "VersionedGcsServer":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def put_version(self, key: str, generation: str, body: bytes) -> None:
        with self._lock:
            self.versions.setdefault(key, {})[generation] = body
            self.latest[key] = generation

    def delete_version(self, key: str, generation: str) -> None:
        with self._lock:
            if key in self.versions:
                self.versions[key].pop(generation, None)
                if self.latest.get(key) == generation:
                    remaining = sorted(self.versions[key].keys())
                    if remaining:
                        self.latest[key] = remaining[-1]
                    else:
                        self.latest.pop(key, None)

    def clear_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def snapshot_log(self) -> list[tuple[str, str | None, int]]:
        with self._lock:
            return list(self.requests)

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
                key = (
                    urllib.parse.unquote(parsed.path.rsplit("/o/", 1)[-1])
                    if "/o/" in parsed.path
                    else parsed.path.lstrip("/")
                )
                qs = urllib.parse.parse_qs(parsed.query)
                is_media = qs.get("alt") == ["media"]
                req_gen = qs.get("generation", [None])[0]
                if outer.deny_all:
                    self._send(
                        403,
                        b'{"error":{"code":403,"message":"AccessDenied"}}',
                        {"Content-Type": "application/json"},
                    )
                    with outer._lock:
                        outer.requests.append((key, req_gen, 403))
                    return
                with outer._lock:
                    vers = outer.versions.get(key, {})
                    if req_gen is not None:
                        data = vers.get(req_gen)
                        gen = req_gen
                    else:
                        gen = outer.latest.get(key)
                        data = vers.get(gen) if gen else None
                if data is None or gen is None:
                    self._send(404, b"")
                    with outer._lock:
                        outer.requests.append((key, req_gen, 404))
                    return
                if not is_media:
                    meta = json.dumps({"name": key, "size": str(len(data)), "generation": gen}).encode("utf-8")
                    self._send(200, meta, {"Content-Type": "application/json", "x-goog-generation": gen})
                    with outer._lock:
                        outer.requests.append((key, req_gen, 200))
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
                        outer.requests.append((key, req_gen, 206))
                    return
                self._send(200, data, {"x-goog-generation": gen})
                with outer._lock:
                    outer.requests.append((key, req_gen, 200))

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


def build_invalid_manifests(valid_envelope: dict[str, Any], out_dir: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """Create negative manifest variants covering every invalid_manifest condition."""
    base = valid_envelope["manifest"]
    cases: list[tuple[str, str]] = [
        ("empty_file", ""),
        ("malformed_json", "{not json"),
        ("missing_envelope", json.dumps(base)),
        ("bad_schema_version", json.dumps({"manifest": {**base, "schema_version": 99}})),
        (
            "traversal_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "../escape",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "absolute_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "/etc/passwd",
                                "role": "metadata",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "backslash_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "temperature\\0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "query_string_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "temperature/0.1.1?generation=1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "uri_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "gs://evil/temperature/0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "empty_segment_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "temperature//0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "duplicate_schema_key",
            '{"manifest": {"schema_version": 1, "schema_version": 1}}',
        ),
        (
            "duplicate_object_key",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "temperature/0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "1",
                            },
                            {
                                "key": "temperature/0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "2",
                            },
                        ],
                    }
                }
            ),
        ),
        (
            "non_decimal_generation",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "objects": [
                            {
                                "key": "temperature/0.1.1",
                                "role": "measurement",
                                "state": "present",
                                "size_bytes": 1,
                                "generation": "latest",
                            }
                        ],
                    }
                }
            ),
        ),
        (
            "missing_dependencies",
            json.dumps({**valid_envelope, "manifest": {**base, "objects": []}}),
        ),
        (
            "cross_origin_source",
            json.dumps(
                {
                    "manifest": {
                        **base,
                        "source": "gs://other-evil-bucket/store",
                    }
                }
            ),
        ),
    ]
    paths: list[tuple[str, pathlib.Path]] = []
    for name, body in cases:
        p = out_dir / f"{name}.json"
        p.write_text(body, encoding="utf-8")
        paths.append((name, p))
    return paths


def _check_remote_versioned_replay(
    cli: pathlib.Path,
    extension: pathlib.Path,
    src_v2: pathlib.Path,
    tmp_path: pathlib.Path,
) -> CheckResult:
    """Exercise retained generations across all 4 roles, missing old generation, and revoked creds."""
    funcs = cp._list_zarrzuela_functions(cli, extension)
    if "zarrzuela_test_set_gcs_endpoint" not in funcs:
        return CheckResult(
            "remote_versioned_role_replay",
            "skipped",
            "extension built without test-controls hooks; run with build/test-controls/<ver>/zarrzuela.duckdb_extension",
        )

    with VersionedGcsServer() as srv:
        env = {"ZARRZUELA_TEST_GCS_ENDPOINT": srv.base_url}
        for p in sorted(src_v2.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_v2).as_posix()
                srv.put_version(f"store/{rel}", "1001", p.read_bytes())

        manifest_path = tmp_path / "remote-replay.json"
        exp_sql = (
            "SELECT time_idx, lat_idx, lon_idx, value, units "
            "FROM zarrzuela_scan('gs://replay-bucket/store', 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}) "
            "ORDER BY time_idx, lat_idx, lon_idx;\n"
            "COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports() "
            "WHERE status = 'complete' AND manifest_json IS NOT NULL LIMIT 1) "
            f"TO {cp.sql_quote(manifest_path)} (FORMAT JSON, ARRAY false);\n"
        )
        p_exp = cp.run_isolated_duckdb(cli, extension, exp_sql, env=env, json_output=True)
        assert p_exp.returncode == 0, p_exp.stderr
        orig_rows = _parse_all_json_arrays(p_exp.stdout)[0]
        env_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded_objects: list[dict[str, Any]] = env_obj["manifest"]["objects"]
        assert isinstance(recorded_objects, list) and recorded_objects, env_obj

        # Advance every recorded object (metadata, coordinate, publication, measurement) to gen 2002
        for obj in recorded_objects:
            rel_key = obj["key"]
            if obj["state"] == "present":
                srv.put_version(f"store/{rel_key}", "2002", b"newer-incompatible-generation-bytes")

        # Replay MUST succeed using retained gen 1001 and NEVER request gen 2002 or unpinned latest
        srv.clear_log()
        replay_sql = (
            "SELECT time_idx, lat_idx, lon_idx, value, units "
            "FROM zarrzuela_scan('gs://replay-bucket/store', 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}, "
            f"version_manifest := {cp.sql_quote(manifest_path)}) "
            "ORDER BY time_idx, lat_idx, lon_idx;\n"
        )
        p_rep = cp.run_isolated_duckdb(cli, extension, replay_sql, env=env, json_output=True)
        assert p_rep.returncode == 0, p_rep.stderr
        assert _parse_all_json_arrays(p_rep.stdout)[0] == orig_rows
        bad_gens = [entry for entry in srv.snapshot_log() if entry[1] != "1001"]
        assert not bad_gens, f"Replay fetched unpinned or newer generation(s): {bad_gens}"

        # Delete old generation for every recorded object -> must fail source_changed with zero latest read
        for obj in recorded_objects:
            rel_key = obj["key"]
            if obj["state"] != "present":
                continue
            srv.delete_version(f"store/{rel_key}", "1001")
            srv.clear_log()
            p_miss = cp.run_isolated_duckdb(cli, extension, replay_sql, env=env)
            assert p_miss.returncode != 0 and "source_changed" in p_miss.stderr.lower(), (rel_key, p_miss.stderr)
            latest_fallbacks = [entry for entry in srv.snapshot_log() if entry[1] is None or entry[1] == "2002"]
            assert not latest_fallbacks, f"Replay fell back to latest after missing {rel_key}: {latest_fallbacks}"
            # Restore gen 1001 before checking next object
            orig_file = src_v2 / rel_key
            srv.put_version(f"store/{rel_key}", "1001", orig_file.read_bytes())

        # Revoked credentials -> access_denied
        srv.deny_all = True
        p_rev = cp.run_isolated_duckdb(cli, extension, replay_sql, env=env)
        assert p_rev.returncode != 0 and "access_denied" in p_rev.stderr.lower(), p_rev.stderr

    return CheckResult(
        "remote_versioned_role_replay",
        "passed",
        "pinned gen 1001 replayed with retained 2002; missing old gens failed source_changed; revoked creds denied",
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
    src_v2 = (fixtures_dir or (REPO_ROOT / "build" / "fixtures")) / "grid.zarr"
    banner = verify_cli_version(cli_path, duckdb_version)

    results: list[CheckResult] = []
    with tempfile.TemporaryDirectory(prefix="zarrzuela-replay-") as tmp:
        tmp_path = pathlib.Path(tmp)
        store_copy = tmp_path / "grid.zarr"
        shutil.copytree(src_v2, store_copy)
        manifest_path = tmp_path / "grid-replay.json"

        # 1. Export real manifest via DuckDB COPY (FORMAT JSON, ARRAY false)
        export_sql = f"""
SELECT time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}})
ORDER BY time_idx, lat_idx, lon_idx;

COPY (
  SELECT manifest_json::JSON AS manifest
  FROM zarrzuela_reports()
  WHERE status = 'complete' AND manifest_json IS NOT NULL
  LIMIT 1
) TO {cp.sql_quote(manifest_path)} (FORMAT JSON, ARRAY false);
"""
        p_exp = cp.run_isolated_duckdb(cli_path, ext_path, export_sql, json_output=True)
        assert p_exp.returncode == 0, p_exp.stderr
        assert manifest_path.is_file(), "COPY did not create replay manifest"
        env_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "manifest" in env_obj and env_obj["manifest"]["schema_version"] == 1, env_obj
        orig_rows = _parse_all_json_arrays(p_exp.stdout)[0]
        results.append(CheckResult("export_manifest_copy", "passed", "exported schema_version=1 envelope"))

        # 2. Replay succeeds with identical values + different objective/memory_bytes + plan preview
        replay_sql = f"""
SELECT time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}},
    objective := 'bandwidth',
    memory_bytes := 67108864,
    version_manifest := {cp.sql_quote(manifest_path)})
ORDER BY time_idx, lat_idx, lon_idx;
"""
        p_rep = cp.run_isolated_duckdb(cli_path, ext_path, replay_sql, json_output=True)
        assert p_rep.returncode == 0, p_rep.stderr
        assert _parse_all_json_arrays(p_rep.stdout)[0] == orig_rows
        results.append(CheckResult("round_trip_replay_and_objective_change", "passed", "identical values on replay"))

        # Bind knows the schema, but DuckDB only supplies the requested columns at start.
        partial_path = tmp_path / "value-only.json"
        partial = f"""SELECT value FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature',
            slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}}"""
        p = cp.run_isolated_duckdb(cli_path, ext_path, f"""
{partial}) ORDER BY value;
COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports() LIMIT 1)
TO {cp.sql_quote(partial_path)} (FORMAT JSON, ARRAY false);
{partial}, version_manifest := {cp.sql_quote(partial_path)}) ORDER BY value;
""", json_output=True)
        assert p.returncode == 0, p.stderr
        assert json.loads(partial_path.read_text())["manifest"]["projection"] == ["value"]
        before, after = _parse_all_json_arrays(p.stdout)
        assert before == after and len(after) == 6, (before, after)
        results.append(CheckResult("partial_projection_replay", "passed", "value-only COPY and replay"))

        plan_rep = cp.run_isolated_duckdb(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan({cp.sql_quote(store_copy)}, 'temperature', "
            f"slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}}, "
            f"version_manifest := {cp.sql_quote(manifest_path)});",
            json_output=True,
        )
        assert plan_rep.returncode == 0, plan_rep.stderr
        results.append(CheckResult("plan_respects_manifest", "passed", "preview succeeded with manifest"))

        # 3. Projection & selection mismatches fail with invalid_manifest
        for label, bad_sql in (
            (
                "projection_mismatch",
                f"SELECT time_idx, value FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature', "
                f"slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}}, "
                f"version_manifest := {cp.sql_quote(manifest_path)});",
            ),
            (
                "selection_mismatch",
                f"SELECT time_idx, lat_idx, lon_idx, value, units FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature', "
                f"slices := MAP {{'time': [0, 2], 'lat': [3, 5], 'lon': [4, 7]}}, "
                f"version_manifest := {cp.sql_quote(manifest_path)});",
            ),
        ):
            p = cp.run_isolated_duckdb(cli_path, ext_path, bad_sql)
            assert p.returncode != 0 and "invalid_manifest" in p.stderr.lower(), (label, p.stderr)
        results.append(CheckResult("projection_and_selection_mismatch", "passed", "both failed invalid_manifest"))

        # 4. Full invalid_manifest matrix (empty, malformed, missing envelope, escaping keys, dup keys, etc.)
        inv_cases = build_invalid_manifests(env_obj, tmp_path)
        for label, bad_path in inv_cases:
            p = cp.run_isolated_duckdb(
                cli_path,
                ext_path,
                f"SELECT time_idx, lat_idx, lon_idx, value, units FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature', "
                f"slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}}, "
                f"version_manifest := {cp.sql_quote(bad_path)});",
            )
            assert p.returncode != 0 and "invalid_manifest" in p.stderr.lower(), (label, p.stderr)
        results.append(CheckResult("invalid_manifest_matrix", "passed", f"all {len(inv_cases)} invalid manifests rejected"))

        # 5. Ineligible scan export rejection: failed, LIMIT stopped, preview, and empty COPY export
        inelig_sql = f"""
SELECT count(*) FROM (
  SELECT point_id, value FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature',
      slices := MAP {{'time': [0, 1]}},
      point_axes := ['lat', 'lon'],
      points := list_transform(range(2500), lambda x: [1::BIGINT, 2::BIGINT]))
  LIMIT 5
);
SELECT count(*) FROM zarrzuela_plan({cp.sql_quote(store_copy)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
SELECT status, manifest_json FROM zarrzuela_reports();
"""
        p_in = cp.run_isolated_duckdb(cli_path, ext_path, inelig_sql, json_output=True)
        assert p_in.returncode == 0, p_in.stderr
        in_reps = _parse_all_json_arrays(p_in.stdout)[-1]
        assert len(in_reps) == 1 and in_reps[0]["status"] == "stopped" and in_reps[0]["manifest_json"] is None, in_reps

        # Failed scan (corrupted chunk after bind) emits status='failed' & manifest_json IS NULL;
        # empty COPY export from ineligible scans fails invalid_manifest on replay.
        bad_store = tmp_path / "corrupt_inelig.zarr"
        shutil.copytree(src_v2, bad_store)
        (bad_store / "temperature" / "0.1.1").write_bytes(b"corrupt-blosc")
        empty_exp_path = tmp_path / "empty-export.json"
        p_fail_exp = subprocess.Popen(
            [str(cli_path), "-no-agent", "-dark-mode", "-batch", "-unsigned"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
        )
        fail_exp_sql = (
            ".bail off\n"
            f"LOAD {cp.sql_quote(ext_path)};\n"
            f"SELECT sum(value) FROM zarrzuela_scan({cp.sql_quote(bad_store)}, 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});\n"
            f"COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports() "
            f"WHERE manifest_json IS NOT NULL) TO {cp.sql_quote(empty_exp_path)} (FORMAT JSON, ARRAY false);\n"
            ".mode json\n"
            "SELECT status, error_code, manifest_json FROM zarrzuela_reports();\n"
        )
        out_fe, err_fe = p_fail_exp.communicate(fail_exp_sql, timeout=30)
        assert "corrupt_data" in err_fe.lower(), err_fe
        fe_reps = _parse_all_json_arrays(out_fe)[-1]
        assert len(fe_reps) == 1 and fe_reps[0]["status"] == "failed" and fe_reps[0]["manifest_json"] is None, fe_reps
        if empty_exp_path.is_file():
            p_empty_rep = cp.run_isolated_duckdb(
                cli_path,
                ext_path,
                f"SELECT time_idx, lat_idx, lon_idx, value, units FROM zarrzuela_scan({cp.sql_quote(store_copy)}, 'temperature', "
                f"slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}}, "
                f"version_manifest := {cp.sql_quote(empty_exp_path)});",
            )
            assert p_empty_rep.returncode != 0 and "invalid_manifest" in p_empty_rep.stderr.lower(), p_empty_rep.stderr
        results.append(CheckResult("ineligible_scan_export_rejected", "passed", "failed/stopped/preview scans emitted no manifest_json; empty export rejected"))

        # 6. Local metadata mutation fails with source_changed
        zarray_path = store_copy / "temperature" / ".zarray"
        orig_zarray = zarray_path.read_bytes()
        zarray_path.write_bytes(orig_zarray + b"\n")
        p_meta = cp.run_isolated_duckdb(cli_path, ext_path, replay_sql)
        assert p_meta.returncode != 0 and "source_changed" in p_meta.stderr.lower(), p_meta.stderr
        zarray_path.write_bytes(orig_zarray)
        results.append(CheckResult("local_metadata_mutation_source_changed", "passed", "mutated .zarray failed source_changed"))

        # 7. Local measurement mutation fails with source_changed
        mut_chunk = store_copy / "temperature" / "0.1.1"
        orig_chunk = mut_chunk.read_bytes()
        mut_chunk.write_bytes(orig_chunk + b"\x00")
        p_mut = cp.run_isolated_duckdb(cli_path, ext_path, replay_sql)
        assert p_mut.returncode != 0 and "source_changed" in p_mut.stderr.lower(), p_mut.stderr
        mut_chunk.unlink()
        p_del = cp.run_isolated_duckdb(cli_path, ext_path, replay_sql)
        assert p_del.returncode != 0 and "source_changed" in p_del.stderr.lower(), p_del.stderr
        mut_chunk.write_bytes(orig_chunk)
        results.append(CheckResult("local_mutation_and_deletion_source_changed", "passed", "mutated and deleted chunks failed source_changed"))

        # 8. Absent-chunk appearance fails with source_changed
        abs_store = tmp_path / "absent.zarr"
        shutil.copytree(src_v2, abs_store)
        abs_manifest = tmp_path / "absent-replay.json"
        exp_abs_sql = f"""
SELECT time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({cp.sql_quote(abs_store)}, 'valid_fill',
    slices := MAP {{'time': [12, 14], 'lat': [3, 5], 'lon': [4, 7]}});
COPY (
  SELECT manifest_json::JSON AS manifest
  FROM zarrzuela_reports()
  WHERE status = 'complete' AND manifest_json IS NOT NULL
  LIMIT 1
) TO {cp.sql_quote(abs_manifest)} (FORMAT JSON, ARRAY false);
"""
        p_ae = cp.run_isolated_duckdb(cli_path, ext_path, exp_abs_sql)
        assert p_ae.returncode == 0, p_ae.stderr
        (abs_store / "valid_fill" / "2.1.1").write_bytes(b"appeared")
        p_ar = cp.run_isolated_duckdb(
            cli_path,
            ext_path,
            f"SELECT time_idx, lat_idx, lon_idx, value, units FROM zarrzuela_scan({cp.sql_quote(abs_store)}, 'valid_fill', "
            f"slices := MAP {{'time': [12, 14], 'lat': [3, 5], 'lon': [4, 7]}}, "
            f"version_manifest := {cp.sql_quote(abs_manifest)});",
        )
        assert p_ar.returncode != 0 and "source_changed" in p_ar.stderr.lower(), p_ar.stderr
        results.append(CheckResult("fill_absent_appearance_source_changed", "passed", "appeared block failed source_changed"))

        # 9. Inaccessible local manifest / store (non-root only)
        if os.geteuid() != 0:
            os.chmod(manifest_path, 0o000)
            try:
                p_den = cp.run_isolated_duckdb(cli_path, ext_path, replay_sql)
                assert p_den.returncode != 0 and any(
                    tok in p_den.stderr.lower() for tok in ("access_denied", "permission", "invalid_manifest")
                ), p_den.stderr
            finally:
                os.chmod(manifest_path, 0o644)
            results.append(CheckResult("unreadable_manifest_rejected", "passed", "unreadable manifest denied"))

        # 10. Remote versioned replay across all dependency roles (when test-controls hooks available)
        results.append(_check_remote_versioned_replay(cli_path, ext_path, src_v2, tmp_path))

    return {
        "duckdb_version": duckdb_version,
        "cli_version_banner": banner,
        "results": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.status == "passed"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
    }


def run_self_test() -> None:
    sample_env = {
        "manifest": {
            "schema_version": 1,
            "source": "/tmp/grid.zarr",
            "collection_id": None,
            "asset_id": None,
            "array_path": "temperature",
            "selection": {},
            "projection": ["time_idx", "value"],
            "objects": [],
        }
    }
    with tempfile.TemporaryDirectory(prefix="zarrzuela-replay-self-") as tmp:
        cases = build_invalid_manifests(sample_env, pathlib.Path(tmp))
        assert len(cases) == 15, len(cases)
        case_map = dict(cases)
        assert all(p.is_file() for p in case_map.values())
        skip_json_obj_check = {"empty_file", "malformed_json", "duplicate_schema_key", "missing_envelope"}
        for name, path in cases:
            if name in skip_json_obj_check:
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            assert isinstance(doc["manifest"]["objects"], list), (name, type(doc["manifest"]["objects"]))
        dup_doc = json.loads(case_map["duplicate_object_key"].read_text(encoding="utf-8"))
        dup_objs = dup_doc["manifest"]["objects"]
        assert len(dup_objs) == 2
        assert dup_objs[0]["key"] == dup_objs[1]["key"] == "temperature/0.1.1"
        assert dup_objs[0]["generation"] != dup_objs[1]["generation"]

    # Sanity-check VersionedGcsServer generation retention & deletion
    with VersionedGcsServer() as srv:
        srv.put_version("k", "1", b"old")
        srv.put_version("k", "2", b"new")
        assert srv.versions["k"]["1"] == b"old"
        assert srv.latest["k"] == "2"
        srv.delete_version("k", "1")
        assert "1" not in srv.versions["k"] and srv.latest["k"] == "2"

    assert set(REQUIRED_ROLES) == {"metadata", "coordinate", "publication", "measurement"}
    print("replay.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US4 manifest export & replay suite (T045/T051).")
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
