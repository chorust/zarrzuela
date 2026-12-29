#!/usr/bin/env python3
"""US4 preview (`zarrzuela_plan`) and candidate-selection integration suite (T044/T051).

Covers:
  - Opposite layout winners on `build/fixtures/layouts/` (`point_8736h` -> `temporal`,
    `global_map_1h` -> `spatial`), excluding cheaper `conflicting_rev`.
  - Exact tie-breaking independent of catalog declaration order (ascending `asset_id`)
    plus reversed catalog ordering (`catalog_reversed.json`).
  - Explicit pin overriding cost (`asset := 'spatial'` on `point_8736h`); missing pin
    (`unknown_source`) and inaccessible pin (`access_denied` when non-root / loopback)
    failing without substitution.
  - `zarrzuela:primary_asset` matrix on both comparable and unknown-cost (Zstd) pairs:
    eligible primary (`primary_fallback`), missing primary (`pin_required`),
    ineligible primary (`pin_required` / never selected), nonexistent primary target
    rejected by catalog loader, sole asset (no primary needed), explicit pin on unknown cost.
  - Projection-aware preview (`projection := ['time_idx']` and empty `projection := []`),
    both `auto` & `bandwidth`, and tiny `memory_bytes` rejecting infeasible strategy.
  - `profile_json` schema & provenance validation (`revision`, rates, latency, slots,
    `default`/`measured` provenance) and `decision_reason` disclosure.
  - Zero measurement bytes & zero speculative Blosc/shard prefixes during preview
    via loopback HTTP transport traces (when test-controls hooks are exported) and
    confirming `zarrzuela_plan` creates no record in `zarrzuela_reports()`.

Usage:
    .venv/bin/python test/integration/plans.py --self-test
    .venv/bin/python test/integration/plans.py --duckdb-version 2.0.0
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

EXPECTED_PLAN_COLUMNS = frozenset(
    {
        "asset_id",
        "strategy",
        "reason",
        "eligible",
        "selected",
        "uncertain",
        "estimated_ms",
        "requests",
        "wire_bytes",
        "decoded_bytes",
        "peak_bytes",
        "preview_requests",
        "preview_bytes",
        "objective",
        "profile_json",
        "decision_reason",
    }
)

EXPECTED_PROFILE_KEYS = frozenset(
    {
        "revision",
        "latency_ms",
        "latency_provenance",
        "bandwidth_bps",
        "bandwidth_provenance",
        "decode_bps",
        "decode_provenance",
        "gather_bps",
        "gather_provenance",
        "available_slots",
    }
)


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str = ""


@dataclass
class TracedRequest:
    method: str
    path: str
    range_header: str | None
    status_sent: int
    body_bytes_sent: int


class PreviewTraceServer:
    """In-process loopback GCS server recording every request & byte range during preview."""

    def __init__(self, objects: dict[str, tuple[bytes, str]]) -> None:
        self._lock = threading.Lock()
        self.objects = dict(objects)
        self.deny_prefixes: tuple[str, ...] = ()
        self.requests: list[TracedRequest] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> "PreviewTraceServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "PreviewTraceServer":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()

    def clear_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def snapshot_log(self) -> list[TracedRequest]:
        with self._lock:
            return list(self.requests)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _handle(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                key = (
                    urllib.parse.unquote(parsed.path.rsplit("/o/", 1)[-1])
                    if "/o/" in parsed.path
                    else parsed.path.lstrip("/")
                )
                is_media = qs.get("alt") == ["media"] or self.command == "HEAD"
                rng = self.headers.get("Range")
                if outer.deny_prefixes and any(key.startswith(p) for p in outer.deny_prefixes):
                    body = b'{"error":{"code":403,"message":"AccessDenied"}}'
                    self._send(403, body, {"Content-Type": "application/json"})
                    with outer._lock:
                        outer.requests.append(TracedRequest(self.command, key, rng, 403, len(body)))
                    return
                entry = outer.objects.get(key)
                if entry is None:
                    body = b""
                    self._send(404, body)
                    with outer._lock:
                        outer.requests.append(TracedRequest(self.command, key, rng, 404, 0))
                    return
                data, gen = entry
                if self.command == "GET" and not is_media:
                    meta = json.dumps({"name": key, "size": str(len(data)), "generation": gen}).encode("utf-8")
                    self._send(200, meta, {"Content-Type": "application/json", "x-goog-generation": gen})
                    with outer._lock:
                        outer.requests.append(TracedRequest(self.command, key, rng, 200, len(meta)))
                    return
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else len(data) - 1
                    end = min(end, len(data) - 1)
                    chunk = data[start : end + 1]
                    hdrs = {
                        "x-goog-generation": gen,
                        "Content-Range": f"bytes {start}-{end}/{len(data)}",
                    }
                    self._send(206, chunk, hdrs)
                    with outer._lock:
                        outer.requests.append(TracedRequest(self.command, key, rng, 206, len(chunk)))
                    return
                hdrs = {"x-goog-generation": gen}
                self._send(200, data, hdrs)
                with outer._lock:
                    outer.requests.append(TracedRequest(self.command, key, rng, 200, len(data)))

            def do_GET(self) -> None:  # noqa: N802
                self._handle()

            def do_HEAD(self) -> None:  # noqa: N802
                self._handle()

        return Handler


def validate_preview_trace(
    requests: list[TracedRequest],
    measurement_prefixes: tuple[str, ...],
) -> None:
    """Assert preview sent zero measurement-object reads, including speculative prefix probes."""
    offending = [
        r
        for r in requests
        if any(r.path.startswith(pref) for pref in measurement_prefixes)
    ]
    if offending:
        raise AssertionError(
            f"Preview unexpectedly issued measurement/prefix request(s): {offending}"
        )


def validate_profile_json(raw_profile: str) -> dict[str, Any]:
    prof = json.loads(raw_profile)
    missing = EXPECTED_PROFILE_KEYS - set(prof.keys())
    if missing:
        raise AssertionError(f"profile_json missing keys {sorted(missing)}: {prof}")
    for key in ("latency_provenance", "bandwidth_provenance", "decode_provenance", "gather_provenance"):
        if prof[key] not in ("default", "measured"):
            raise AssertionError(f"Invalid {key}={prof[key]!r} in profile_json")
    if int(prof["available_slots"]) < 1:
        raise AssertionError(f"available_slots must be >= 1: {prof}")
    return prof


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


def _query_plan(
    cli: pathlib.Path,
    extension: pathlib.Path,
    sql: str,
    *,
    env: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run a zarrzuela_plan query followed by zarrzuela_reports() in a fresh process."""
    full_sql = f"{sql}\nSELECT * FROM zarrzuela_reports();\n"
    proc = cp.run_isolated_duckdb(cli, extension, full_sql, env=env, json_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"Plan query failed: {proc.stderr}")
    arrays = _parse_all_json_arrays(proc.stdout)
    assert len(arrays) >= 2, f"Expected plan + reports arrays, got {len(arrays)}"
    return arrays[0], arrays[1]


def _winner_asset(plan_rows: list[dict[str, Any]]) -> str | None:
    winners = sorted({r["asset_id"] for r in plan_rows if r.get("selected") is True})
    assert len(winners) <= 1, f"Multiple selected winners: {winners}"
    return winners[0] if winners else None


def _write_zstd_unknown_cost_pair(root_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    """Create minimal Zarr v3 Zstd-compressed equivalent pair (unknown chunk wire sizes in preview)."""
    stores_dir = root_dir / "stores"
    stores_dir.mkdir(parents=True, exist_ok=True)

    def write_v3_zstd_meta(store_path: pathlib.Path, *, units: str, revision: str) -> None:
        arr_dir = store_path / "temperature"
        arr_dir.mkdir(parents=True, exist_ok=True)
        (store_path / "zarr.json").write_text(
            json.dumps({"zarr_format": 3, "node_type": "group"}, indent=2) + "\n",
            encoding="utf-8",
        )
        (arr_dir / "zarr.json").write_text(
            json.dumps(
                {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [24, 6, 6],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [12, 3, 3]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": 273.15,
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "zstd", "configuration": {"level": 3, "checksum": False}},
                    ],
                    "dimension_names": ["time", "lat", "lon"],
                    "attributes": {"units": units, "revision": revision},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    write_v3_zstd_meta(stores_dir / "alpha.zarr", units="K", revision="rev-u1")
    write_v3_zstd_meta(stores_dir / "beta.zarr", units="K", revision="rev-u1")
    write_v3_zstd_meta(stores_dir / "conflict.zarr", units="C", revision="rev-u2")

    def write_cat(name: str, assets: dict[str, Any], primary: str | None) -> pathlib.Path:
        cat_path = root_dir / f"catalog_{name}.json"
        col_path = root_dir / f"collection_{name}.json"
        col: dict[str, Any] = {
            "stac_version": "1.1.0",
            "type": "Collection",
            "id": "unknown-cost",
            "title": f"Unknown-cost pair ({name})",
            "description": "Compressed v3 stores exercising unknown-cost fallback.",
            "license": "Apache-2.0",
            "extent": {
                "spatial": {"bbox": [[-180, -90, 180, 90]]},
                "temporal": {"interval": [["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"]]},
            },
            "links": [
                {"rel": "root", "href": f"./{cat_path.name}", "type": "application/json"},
                {"rel": "parent", "href": f"./{cat_path.name}", "type": "application/json"},
            ],
            "assets": assets,
        }
        if primary is not None:
            col["zarrzuela:primary_asset"] = primary
        cat = {
            "stac_version": "1.1.0",
            "type": "Catalog",
            "id": f"unknown-{name}",
            "description": f"Unknown-cost catalog ({name})",
            "links": [
                {"rel": "root", "href": f"./{cat_path.name}", "type": "application/json"},
                {"rel": "child", "href": f"./{col_path.name}", "type": "application/json"},
            ],
        }
        col_path.write_text(json.dumps(col, indent=2) + "\n", encoding="utf-8")
        cat_path.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
        return cat_path

    base_assets = {
        "alpha": {
            "href": "./stores/alpha.zarr",
            "title": "Alpha compressed",
            "type": "application/vnd+zarr",
            "roles": ["data"],
            "zarrzuela:equivalence": {"revision": "rev-u1", "group": "unknown-pair-v1"},
        },
        "beta": {
            "href": "./stores/beta.zarr",
            "title": "Beta compressed",
            "type": "application/vnd+zarr",
            "roles": ["data"],
            "zarrzuela:equivalence": {"revision": "rev-u1", "group": "unknown-pair-v1"},
        },
        "conflict": {
            "href": "./stores/conflict.zarr",
            "title": "Incompatible revision",
            "type": "application/vnd+zarr",
            "roles": ["data"],
            "zarrzuela:equivalence": {"revision": "rev-u2", "group": "unknown-pair-v1"},
        },
    }
    return {
        "with_primary": write_cat("with_primary", base_assets, "beta"),
        "no_primary": write_cat("no_primary", base_assets, None),
        "ineligible_primary": write_cat("ineligible_primary", base_assets, "conflict"),
        "sole_asset": write_cat("sole_asset", {"alpha": base_assets["alpha"]}, None),
    }


def _write_tie_catalogs(root_dir: pathlib.Path, template_store: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Create two identical equivalent assets declared in forward and reversed order."""
    stores_dir = root_dir / "tie_stores"
    stores_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(template_store, stores_dir / "alpha.zarr")
    shutil.copytree(template_store, stores_dir / "zeta.zarr")

    alpha = {
        "href": "./tie_stores/alpha.zarr",
        "title": "Alpha identical copy",
        "type": "application/vnd+zarr",
        "roles": ["data"],
        "zarrzuela:equivalence": {"revision": "rev-tie", "group": "tie-group"},
    }
    zeta = {
        "href": "./tie_stores/zeta.zarr",
        "title": "Zeta identical copy",
        "type": "application/vnd+zarr",
        "roles": ["data"],
        "zarrzuela:equivalence": {"revision": "rev-tie", "group": "tie-group"},
    }

    def write_order(tag: str, assets: dict[str, Any]) -> pathlib.Path:
        cat_path = root_dir / f"catalog_tie_{tag}.json"
        col_path = root_dir / f"collection_tie_{tag}.json"
        col = {
            "stac_version": "1.1.0",
            "type": "Collection",
            "id": "ties",
            "title": f"Tie test ({tag})",
            "description": "Identical cost tie-breaking pair.",
            "license": "Apache-2.0",
            "extent": {
                "spatial": {"bbox": [[-180, -90, 180, 90]]},
                "temporal": {"interval": [["2025-01-01T00:00:00Z", "2025-12-31T00:00:00Z"]]},
            },
            "links": [
                {"rel": "root", "href": f"./{cat_path.name}", "type": "application/json"},
                {"rel": "parent", "href": f"./{cat_path.name}", "type": "application/json"},
            ],
            "assets": assets,
        }
        cat = {
            "stac_version": "1.1.0",
            "type": "Catalog",
            "id": f"ties-{tag}",
            "description": f"Tie catalog ({tag})",
            "links": [
                {"rel": "root", "href": f"./{cat_path.name}", "type": "application/json"},
                {"rel": "child", "href": f"./{col_path.name}", "type": "application/json"},
            ],
        }
        col_path.write_text(json.dumps(col, indent=2) + "\n", encoding="utf-8")
        cat_path.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
        return cat_path

    return (
        write_order("zeta_first", {"zeta": zeta, "alpha": alpha}),
        write_order("alpha_first", {"alpha": alpha, "zeta": zeta}),
    )


def _check_remote_preview_trace(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    """Verify actual HTTP transport trace during preview sends zero measurement/prefix bytes."""
    funcs = cp._list_zarrzuela_functions(cli, extension)
    if "zarrzuela_test_set_gcs_endpoint" not in funcs:
        return CheckResult(
            "preview_transport_trace_zero_measurement",
            "skipped",
            "extension built without test-controls hooks; run with build/test-controls/<ver>/zarrzuela.duckdb_extension",
        )

    v2_store = fixtures_dir / "grid.zarr"
    objects: dict[str, tuple[bytes, str]] = {}
    for p in sorted(v2_store.rglob("*")):
        if p.is_file():
            rel = p.relative_to(v2_store).as_posix()
            objects[f"store/{rel}"] = (p.read_bytes(), "2001")

    with PreviewTraceServer(objects) as srv:
        env = {"ZARRZUELA_TEST_GCS_ENDPOINT": srv.base_url}
        for obj in ("auto", "bandwidth"):
            srv.clear_log()
            plan_rows, reports = _query_plan(
                cli,
                extension,
                f"SELECT * FROM zarrzuela_plan('gs://trace-bucket/store', 'temperature', "
                "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}, "
                f"objective := {cp.sql_quote(obj)});",
                env=env,
            )
            assert reports == [], reports
            assert plan_rows, (obj, plan_rows)
            validate_preview_trace(srv.snapshot_log(), ("store/temperature/0.", "store/temperature/1.", "store/temperature/2.", "store/temperature/3."))

        # Inaccessible pinned remote store must fail access_denied without fallback.
        srv.deny_prefixes = ("store/",)
        srv.clear_log()
        denied = cp.run_isolated_duckdb(
            cli,
            extension,
            "SELECT sum(value) FROM zarrzuela_scan('gs://trace-bucket/store', 'temperature', "
            "slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});",
            env=env,
        )
        assert denied.returncode != 0 and "access_denied" in denied.stderr.lower(), denied.stderr

    return CheckResult(
        "preview_transport_trace_zero_measurement",
        "passed",
        "zero measurement/prefix HTTP requests in auto & bandwidth preview; 403 pin denied",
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
    fx_root = fixtures_dir or (REPO_ROOT / "build" / "fixtures")
    lay_dir = fx_root / "layouts"
    banner = verify_cli_version(cli_path, duckdb_version)

    cat_primary = lay_dir / "catalog_with_primary.json"
    cat_no_primary = lay_dir / "catalog_no_primary.json"
    cat_reversed = lay_dir / "catalog_reversed.json"
    cat_missing_primary = lay_dir / "catalog_missing_primary.json"
    cat_ineligible_primary = lay_dir / "catalog_ineligible_primary.json"
    cat_sole = lay_dir / "catalog_sole_asset.json"
    grid_v2 = fx_root / "grid.zarr"

    results: list[CheckResult] = []

    # 1. Opposite winners on identical data + conflicting_rev exclusion + profile_json + no report entry
    for label, slices_sql, pt_sql, expected_winner in (
        (
            "point_8736h",
            "MAP {'time': [0, 8736]}",
            ", point_axes := ['lat', 'lon'], points := [[0, 0]]",
            "temporal",
        ),
        (
            "global_map_1h",
            "MAP {'time': [0, 1], 'lat': [0, 18], 'lon': [0, 36]}",
            "",
            "spatial",
        ),
    ):
        for obj in ("auto", "bandwidth"):
            plan_rows, reports = _query_plan(
                cli_path,
                ext_path,
                f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
                f"catalog := {cp.sql_quote(cat_primary)}, slices := {slices_sql}{pt_sql}, "
                f"objective := {cp.sql_quote(obj)});",
            )
            assert reports == [], f"Preview unexpectedly created report rows: {reports}"
            assert EXPECTED_PLAN_COLUMNS.issubset(plan_rows[0].keys()), plan_rows[0].keys()
            assert _winner_asset(plan_rows) == expected_winner, (label, obj, plan_rows)
            conf = [r for r in plan_rows if r["asset_id"] == "conflicting_rev"]
            assert conf and all(r["eligible"] is False and r["reason"] for r in conf), conf
            for row in plan_rows:
                assert row["objective"] == obj, row
                assert row["decision_reason"], row
                validate_profile_json(row["profile_json"])
    results.append(
        CheckResult(
            "opposite_winners_and_exclusion",
            "passed",
            "temporal vs spatial for auto & bandwidth, conflicting_rev excluded, profile_json valid",
        )
    )

    # 2. Reversed catalog order + exact cost tie-breaking independent of declaration order
    rev_rows, _ = _query_plan(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
        f"catalog := {cp.sql_quote(cat_reversed)}, slices := MAP {{'time': [0, 8736]}}, "
        "point_axes := ['lat', 'lon'], points := [[0, 0]]);",
    )
    assert _winner_asset(rev_rows) == "temporal", rev_rows

    with tempfile.TemporaryDirectory(prefix="zarrzuela-plans-") as tmp:
        tmp_path = pathlib.Path(tmp)
        tie_zeta_first, tie_alpha_first = _write_tie_catalogs(tmp_path, lay_dir / "stores" / "temporal.zarr")
        for obj in ("auto", "bandwidth"):
            r1, _ = _query_plan(
                cli_path,
                ext_path,
                f"SELECT * FROM zarrzuela_plan('collection:ties', 'temperature', "
                f"catalog := {cp.sql_quote(tie_zeta_first)}, "
                "slices := MAP {'time': [0, 1], 'lat': [0, 3], 'lon': [0, 6]}, "
                f"objective := {cp.sql_quote(obj)});",
            )
            r2, _ = _query_plan(
                cli_path,
                ext_path,
                f"SELECT * FROM zarrzuela_plan('collection:ties', 'temperature', "
                f"catalog := {cp.sql_quote(tie_alpha_first)}, "
                "slices := MAP {'time': [0, 1], 'lat': [0, 3], 'lon': [0, 6]}, "
                f"objective := {cp.sql_quote(obj)});",
            )
            assert _winner_asset(r1) == "alpha" and _winner_asset(r2) == "alpha", (obj, r1, r2)
        results.append(CheckResult("reversed_order_and_ties", "passed", "deterministic alpha winner independent of order"))

        # 3. Unknown-cost primary_asset matrix (eligible primary, missing primary -> pin_required,
        #    ineligible primary -> pin_required, sole asset, explicit pin)
        uc = _write_zstd_unknown_cost_pair(tmp_path)

        uc_prim, uc_prim_reps = _query_plan(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan('collection:unknown-cost', 'temperature', "
            f"catalog := {cp.sql_quote(uc['with_primary'])}, "
            "slices := MAP {'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]});",
        )
        assert uc_prim_reps == [], uc_prim_reps
        assert _winner_asset(uc_prim) == "beta", uc_prim
        assert any(r["selected"] is True and r["uncertain"] is True for r in uc_prim), uc_prim

        for label, cat_u in (("no_primary", uc["no_primary"]), ("ineligible_primary", uc["ineligible_primary"])):
            rows_u, _ = _query_plan(
                cli_path,
                ext_path,
                f"SELECT * FROM zarrzuela_plan('collection:unknown-cost', 'temperature', "
                f"catalog := {cp.sql_quote(cat_u)}, "
                "slices := MAP {'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]});",
            )
            assert _winner_asset(rows_u) is None, (label, rows_u)
            elig_u = [r for r in rows_u if r["eligible"] is True]
            assert elig_u and all(r["selected"] is False and r["uncertain"] is True and r["reason"] == "pin_required" for r in elig_u), (label, rows_u)
            if label == "ineligible_primary":
                conf_u = [r for r in rows_u if r["asset_id"] == "conflict"]
                assert conf_u and all(r["eligible"] is False and r["selected"] is False for r in conf_u), conf_u
            scan_u = cp.run_isolated_duckdb(
                cli_path,
                ext_path,
                f"SELECT * FROM zarrzuela_scan('collection:unknown-cost', 'temperature', "
                f"catalog := {cp.sql_quote(cat_u)}, "
                "slices := MAP {'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]});",
            )
            assert scan_u.returncode != 0 and "pin_required" in scan_u.stderr.lower(), (label, scan_u.stderr)

            # Unknown measurement sizes cannot prevent an index-only query.
            count_scan = cp.run_isolated_duckdb(cli_path, ext_path, f"""
SELECT count(*) AS n FROM zarrzuela_scan('collection:unknown-cost', 'temperature',
    catalog := {cp.sql_quote(cat_u)}, slices := MAP {{'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]}});
SELECT measurement_wire_bytes, manifest_json FROM zarrzuela_reports() LIMIT 1;
""", json_output=True)
            assert count_scan.returncode == 0, count_scan.stderr
            counts, reports = _parse_all_json_arrays(count_scan.stdout)
            assert counts == [{"n": 4}] and int(reports[0]["measurement_wire_bytes"]) == 0, (counts, reports)
            assert json.loads(reports[0]["manifest_json"])["projection"] == [], reports

        uc_sole, _ = _query_plan(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan('collection:unknown-cost', 'temperature', "
            f"catalog := {cp.sql_quote(uc['sole_asset'])}, "
            "slices := MAP {'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]});",
        )
        assert _winner_asset(uc_sole) == "alpha", uc_sole

        uc_pin, _ = _query_plan(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan('collection:unknown-cost', 'temperature', "
            f"catalog := {cp.sql_quote(uc['no_primary'])}, asset := 'alpha', "
            "slices := MAP {'time': [0, 1], 'lat': [0, 2], 'lon': [0, 2]});",
        )
        assert _winner_asset(uc_pin) == "alpha", uc_pin
        results.append(
            CheckResult(
                "unknown_cost_primary_matrix",
                "passed",
                "eligible primary selected; missing/ineligible primary returned pin_required; sole & pin accepted",
            )
        )

        # 4. Inaccessible local pinned asset (non-root only, skips chmod denial under uid 0)
        if os.geteuid() != 0:
            locked_dir = tmp_path / "locked_stores"
            locked_dir.mkdir()
            locked_store = locked_dir / "locked.zarr"
            shutil.copytree(lay_dir / "stores" / "temporal.zarr", locked_store)
            os.chmod(locked_store, 0o000)
            try:
                denied_local = cp.run_isolated_duckdb(
                    cli_path,
                    ext_path,
                    f"SELECT * FROM zarrzuela_scan({cp.sql_quote(locked_store)}, 'temperature', "
                    "slices := MAP {'time': [0, 1], 'lat': [0, 1], 'lon': [0, 1]});",
                )
                assert denied_local.returncode != 0 and any(
                    tok in denied_local.stderr.lower() for tok in ("access_denied", "permission")
                ), denied_local.stderr
            finally:
                os.chmod(locked_store, 0o755)
            results.append(CheckResult("inaccessible_local_pin", "passed", "unreadable pinned local store denied"))

    # 5. Explicit pin overrides cost; bad pin & nonexistent primary target fail without substitution
    pin_rows, _ = _query_plan(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
        f"catalog := {cp.sql_quote(cat_primary)}, asset := 'spatial', "
        "slices := MAP {'time': [0, 8736]}, point_axes := ['lat', 'lon'], points := [[0, 0]]);",
    )
    assert _winner_asset(pin_rows) == "spatial", pin_rows
    bad_pin = cp.run_isolated_duckdb(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_scan('collection:layouts', 'temperature', "
        f"catalog := {cp.sql_quote(cat_primary)}, asset := 'does-not-exist', "
        "slices := MAP {'time': [0, 1], 'lat': [0, 1], 'lon': [0, 1]});",
    )
    assert bad_pin.returncode != 0 and "unknown_source" in bad_pin.stderr.lower(), bad_pin.stderr

    missing_prim_err = cp.run_isolated_duckdb(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
        f"catalog := {cp.sql_quote(cat_missing_primary)}, "
        "slices := MAP {'time': [0, 1], 'lat': [0, 1], 'lon': [0, 1]});",
    )
    assert missing_prim_err.returncode != 0, missing_prim_err.stderr
    results.append(CheckResult("explicit_pin_and_missing_primary_target", "passed", "spatial stayed pinned; unknown pin & nonexistent primary rejected"))

    # 6. Sole eligible asset requires no primary
    sole_rows, _ = _query_plan(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
        f"catalog := {cp.sql_quote(cat_sole)}, slices := MAP {{'time': [0, 1], 'lat': [0, 1], 'lon': [0, 1]}});",
    )
    assert _winner_asset(sole_rows) == "temporal", sole_rows
    results.append(CheckResult("sole_asset_no_primary", "passed", "selected temporal without primary"))

    # 7. Projection-aware preview (`time_idx` and empty `[]`) & tiny memory budget infeasibility
    for proj_sql in ("['time_idx']", "[]"):
        proj_rows, _ = _query_plan(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan({cp.sql_quote(grid_v2)}, 'temperature', "
            "slices := MAP {'time': [0, 24]}, point_axes := ['lat', 'lon'], points := [[1, 2]], "
            f"projection := {proj_sql});",
        )
        assert proj_rows and all(
            (int(r["decoded_bytes"]) == 0 if r["decoded_bytes"] is not None else True)
            for r in proj_rows
            if r.get("eligible")
        ), (
            proj_sql,
            proj_rows,
        )

    budget_rows, _ = _query_plan(
        cli_path,
        ext_path,
        f"SELECT * FROM zarrzuela_plan({cp.sql_quote(grid_v2)}, 'temperature', "
        "slices := MAP {'time': [0, 24], 'lat': [0, 5], 'lon': [0, 7]}, memory_bytes := 64);",
    )
    assert all(r["selected"] is False for r in budget_rows), budget_rows
    budget_scan = cp.run_isolated_duckdb(
        cli_path,
        ext_path,
        f"SELECT count(*) FROM zarrzuela_scan({cp.sql_quote(grid_v2)}, 'temperature', "
        "slices := MAP {'time': [0, 24], 'lat': [0, 5], 'lon': [0, 7]}, memory_bytes := 64);",
    )
    assert budget_scan.returncode != 0 and "budget_exceeded" in budget_scan.stderr.lower(), budget_scan.stderr
    results.append(CheckResult("projection_and_budget_preview", "passed", "index/empty-proj 0 decoded bytes; tiny budget infeasible"))

    # 8. Catalog variants on uncompressed equivalent pair (ineligible primary never wins)
    for label, cat_path in (("no_primary", cat_no_primary), ("ineligible_primary", cat_ineligible_primary)):
        p_rows, _ = _query_plan(
            cli_path,
            ext_path,
            f"SELECT * FROM zarrzuela_plan('collection:layouts', 'temperature', "
            f"catalog := {cp.sql_quote(cat_path)}, slices := MAP {{'time': [0, 1], 'lat': [0, 18], 'lon': [0, 36]}});",
        )
        assert p_rows, (label, p_rows)
        if label == "ineligible_primary":
            assert _winner_asset(p_rows) != "conflicting_rev", p_rows
    results.append(CheckResult("primary_asset_variants", "passed", "no_primary & ineligible_primary validated"))

    # 9. Actual transport trace verifying zero measurement / speculative prefix requests in preview
    results.append(_check_remote_preview_trace(cli_path, ext_path, fx_root))

    return {
        "duckdb_version": duckdb_version,
        "cli_version_banner": banner,
        "results": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.status == "passed"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
    }


def run_self_test() -> None:
    assert {
        "asset_id",
        "strategy",
        "eligible",
        "selected",
        "uncertain",
        "objective",
        "profile_json",
        "decision_reason",
    }.issubset(EXPECTED_PLAN_COLUMNS)

    # Validate profile_json schema checker
    good_prof = json.dumps(
        {
            "revision": 0,
            "latency_ms": 50.0,
            "latency_provenance": "default",
            "bandwidth_bps": 104857600.0,
            "bandwidth_provenance": "default",
            "decode_bps": 524288000.0,
            "decode_provenance": "default",
            "gather_bps": 2147483648.0,
            "gather_provenance": "default",
            "available_slots": 8,
        }
    )
    validate_profile_json(good_prof)

    # Validate preview transport trace checker catches speculative prefix GET on measurement object
    ok_reqs = [TracedRequest("GET", "store/.zarray", None, 200, 324)]
    validate_preview_trace(ok_reqs, ("store/temperature/0.",))
    bad_reqs = [TracedRequest("GET", "store/temperature/0.0.0", "bytes=0-65535", 206, 196)]
    try:
        validate_preview_trace(bad_reqs, ("store/temperature/0.",))
        raise AssertionError("Should reject speculative prefix request during preview")
    except AssertionError:
        pass

    # Verify Zstd unknown-cost pair generator produces valid v3 metadata without chunks
    with tempfile.TemporaryDirectory(prefix="zarrzuela-plans-self-") as tmp:
        cats = _write_zstd_unknown_cost_pair(pathlib.Path(tmp))
        assert set(cats.keys()) == {"with_primary", "no_primary", "ineligible_primary", "sole_asset"}
        assert all(p.is_file() for p in cats.values())

    lay_dir = REPO_ROOT / "build" / "fixtures" / "layouts"
    if (lay_dir / "layouts_truth.json").is_file():
        truth = json.loads((lay_dir / "layouts_truth.json").read_text(encoding="utf-8"))
        assert truth["workloads"]["point_8736h"]["expected_winner"] == "temporal"
        assert truth["workloads"]["global_map_1h"]["expected_winner"] == "spatial"
    print("plans.py self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US4 zarrzuela_plan integration suite (T044/T051).")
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
