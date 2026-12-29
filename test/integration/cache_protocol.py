#!/usr/bin/env python3
"""Shared fresh-process cache protocol and evidence verifier (T028/T034/T036/T042/T051).

Implements the strict cold vs metadata-only warmup checks defined in
`specs/001-query-zarr-catalog/quickstart.md#cache-protocol`.

Release binaries use public `zarrzuela_reports()` exclusively and must NOT export
`zarrzuela_test_*` control hooks. Early M3 test builds may opt into the
test-only bridge when `zarrzuela_reports()` is not yet registered.

Usage:
    .venv/bin/python test/integration/cache_protocol.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_LAYERS = ("metadata", "coordinate", "index", "compressed", "decoded")
MEASUREMENT_LAYERS = ("index", "compressed", "decoded")


class CacheProtocolViolation(AssertionError):
    """Raised when cache state evidence is missing, inconsistent, or violates protocol."""


def sql_quote(value: str | pathlib.Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _require_bool(row: dict[str, Any], key: str) -> bool:
    if key not in row:
        raise CacheProtocolViolation(f"Missing required evidence field: {key!r}")
    val = row[key]
    if not isinstance(val, bool):
        raise CacheProtocolViolation(f"Field {key!r} must be bool, got {type(val).__name__}: {val!r}")
    return val


def _require_nonneg_int(row: dict[str, Any], key: str) -> int:
    if key not in row:
        raise CacheProtocolViolation(f"Missing required evidence field: {key!r}")
    val = row[key]
    if isinstance(val, str) and val and val.isascii() and val.isdigit():
        return int(val)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise CacheProtocolViolation(
            f"Field {key!r} must be non-negative int (or ASCII-digit string for UBIGINT), "
            f"got {type(val).__name__}: {val!r}"
        )
    return val


@dataclass(frozen=True)
class LayerEvidence:
    enabled: bool
    hits: int
    misses: int
    resident_before: int

    def validate(self, layer_name: str) -> None:
        if not isinstance(self.enabled, bool):
            raise CacheProtocolViolation(f"{layer_name}.enabled must be bool")
        for field_name in ("hits", "misses", "resident_before"):
            v = getattr(self, field_name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise CacheProtocolViolation(f"{layer_name}.{field_name} must be non-negative int, got {v!r}")
        if not self.enabled and (self.hits != 0 or self.misses != 0 or self.resident_before != 0):
            raise CacheProtocolViolation(
                f"Disabled layer {layer_name!r} must report zero counts, got "
                f"hits={self.hits}, misses={self.misses}, resident_before={self.resident_before}"
            )


@dataclass(frozen=True)
class CacheEvidence:
    execution_id: int
    status: str
    measurement_wire_bytes: int
    layers: dict[str, LayerEvidence]
    source_kind: str = "public_reports"  # "public_reports" | "test_bridge" | "synthetic"
    profile_json: str | None = None
    objective: str | None = None
    decision_reason: str | None = None
    intra_scan_reuses: dict[str, int] | None = None
    disjoint_wire_bytes: dict[str, int] | None = None

    def validate(self) -> None:
        if isinstance(self.execution_id, bool) or not isinstance(self.execution_id, int) or self.execution_id <= 0:
            raise CacheProtocolViolation(f"Invalid execution_id: {self.execution_id!r}")
        if self.status not in ("complete", "failed", "cancelled", "stopped"):
            raise CacheProtocolViolation(f"Invalid status: {self.status!r}")
        if (
            isinstance(self.measurement_wire_bytes, bool)
            or not isinstance(self.measurement_wire_bytes, int)
            or self.measurement_wire_bytes < 0
        ):
            raise CacheProtocolViolation(
                f"Invalid measurement_wire_bytes: {self.measurement_wire_bytes!r}"
            )
        for name in CACHE_LAYERS:
            if name not in self.layers:
                raise CacheProtocolViolation(f"Missing cache layer {name!r} in evidence")
            self.layers[name].validate(name)
        if self.intra_scan_reuses is not None:
            for name, count in self.intra_scan_reuses.items():
                if name not in CACHE_LAYERS:
                    raise CacheProtocolViolation(f"Unknown intra-scan reuse layer {name!r}")
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise CacheProtocolViolation(
                        f"Invalid intra_scan_reuses[{name!r}]: {count!r}"
                    )
        if self.disjoint_wire_bytes is not None:
            wire = self.disjoint_wire_bytes
            for key, val in wire.items():
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise CacheProtocolViolation(f"Invalid disjoint wire byte field {key!r}: {val!r}")
            # Failed bodies may belong to either metadata or measurement requests.
            measured = wire["index_bytes"] + wire["payload_bytes"] + wire["extra_bytes"]
            if not measured <= self.measurement_wire_bytes <= measured + wire["failed_bytes"]:
                raise CacheProtocolViolation("measurement_wire_bytes inconsistent with disjoint wire bytes")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_report_row(
        cls,
        row: dict[str, Any],
        *,
        source_kind: str = "public_reports",
    ) -> "CacheEvidence":
        layers: dict[str, LayerEvidence] = {}
        intra_scan: dict[str, int] = {}
        has_intra = False
        for name in CACHE_LAYERS:
            layers[name] = LayerEvidence(
                enabled=_require_bool(row, f"{name}_enabled"),
                hits=_require_nonneg_int(row, f"{name}_hits"),
                misses=_require_nonneg_int(row, f"{name}_misses"),
                resident_before=_require_nonneg_int(row, f"{name}_resident_before"),
            )
            intra_key = f"{name}_intra_scan_reuses"
            if intra_key in row:
                has_intra = True
                intra_scan[name] = _require_nonneg_int(row, intra_key)
        wire_keys = ("metadata_bytes", "index_bytes", "payload_bytes", "extra_bytes", "failed_bytes")
        disjoint: dict[str, int] | None = None
        if any(k in row for k in wire_keys):
            disjoint = {k: _require_nonneg_int(row, k) for k in wire_keys}
        ev = cls(
            execution_id=_require_nonneg_int(row, "execution_id"),
            status=str(row["status"]) if isinstance(row.get("status"), str) else "",
            measurement_wire_bytes=_require_nonneg_int(row, "measurement_wire_bytes"),
            layers=layers,
            source_kind=source_kind,
            profile_json=row.get("profile_json") if isinstance(row.get("profile_json"), str) else None,
            objective=row.get("objective") if isinstance(row.get("objective"), str) else None,
            decision_reason=row.get("decision_reason") if isinstance(row.get("decision_reason"), str) else None,
            intra_scan_reuses=intra_scan if has_intra else None,
            disjoint_wire_bytes=disjoint,
        )
        ev.validate()
        return ev


def assert_cold_run(evidence: CacheEvidence) -> None:
    """Cold run: zero pre-bind residency and zero pre-existing hits on ALL 5 layers."""
    evidence.validate()
    for name in CACHE_LAYERS:
        layer = evidence.layers[name]
        if layer.resident_before != 0:
            raise CacheProtocolViolation(
                f"Cold run violated: {name}_resident_before={layer.resident_before} (expected 0)"
            )
        if layer.hits != 0:
            raise CacheProtocolViolation(
                f"Cold run violated: {name}_hits={layer.hits} (expected 0)"
            )


def assert_metadata_only_warmup(
    warmup: CacheEvidence,
    *,
    require_coordinate: bool = True,
) -> None:
    """Metadata-only warmup: zero measurement bytes & zero measurement-layer activity."""
    warmup.validate()
    if warmup.status != "complete":
        raise CacheProtocolViolation(
            f"Metadata-only warmup must complete cleanly, got status={warmup.status!r}"
        )
    if warmup.measurement_wire_bytes != 0:
        raise CacheProtocolViolation(
            f"Warmup read measurement bytes: measurement_wire_bytes={warmup.measurement_wire_bytes}"
        )
    for name in MEASUREMENT_LAYERS:
        layer = warmup.layers[name]
        if layer.hits or layer.misses or layer.resident_before or (warmup.intra_scan_reuses or {}).get(name):
            raise CacheProtocolViolation(
                f"Warmup touched measurement layer {name!r}: "
                f"hits={layer.hits}, misses={layer.misses}, resident_before={layer.resident_before}"
            )
    meta = warmup.layers["metadata"]
    if not meta.enabled or (meta.misses + meta.hits) <= 0:
        raise CacheProtocolViolation(
            f"Warmup did not populate/query metadata layer: {meta}"
        )
    if require_coordinate:
        coord = warmup.layers["coordinate"]
        if not coord.enabled or (coord.misses + coord.hits) <= 0:
            raise CacheProtocolViolation(
                f"Warmup did not populate/query coordinate layer: {coord}"
            )


def assert_warm_metadata_cold_data(
    timed: CacheEvidence,
    *,
    require_coordinate: bool = True,
) -> None:
    """Timed WN3 scan: metadata/coord warm before bind & hit; all 3 measurement layers cold."""
    timed.validate()
    meta = timed.layers["metadata"]
    if not meta.enabled or meta.resident_before <= 0 or meta.hits <= 0:
        raise CacheProtocolViolation(
            f"Expected warm metadata residency and hit: {meta}"
        )
    if require_coordinate:
        coord = timed.layers["coordinate"]
        if not coord.enabled or coord.resident_before <= 0 or coord.hits <= 0:
            raise CacheProtocolViolation(
                f"Expected warm coordinate residency and hit: {coord}"
            )
    for name in MEASUREMENT_LAYERS:
        layer = timed.layers[name]
        if layer.resident_before != 0:
            raise CacheProtocolViolation(
                f"Measurement layer {name!r} prewarmed: resident_before={layer.resident_before}"
            )
        if layer.hits != 0:
            raise CacheProtocolViolation(
                f"Measurement layer {name!r} had pre-existing hit: hits={layer.hits}"
            )


def assert_data_warm_run(
    evidence: CacheEvidence,
    *,
    layers: tuple[str, ...] = ("decoded",),
    require_metadata_warm: bool = True,
) -> None:
    """Data-warm repeat scan: specified measurement layer(s) pre-resident and hit."""
    evidence.validate()
    if require_metadata_warm:
        meta = evidence.layers["metadata"]
        if not meta.enabled or meta.resident_before <= 0 or meta.hits <= 0:
            raise CacheProtocolViolation(f"Data-warm run expected warm metadata layer, got {meta}")
    for name in layers:
        if name not in evidence.layers:
            raise CacheProtocolViolation(f"Unknown cache layer {name!r}")
        le = evidence.layers[name]
        if not le.enabled or le.resident_before <= 0 or le.hits <= 0:
            raise CacheProtocolViolation(
                f"Data-warm run expected warm residency and hit in {name!r}, got {le}"
            )


def assert_positive_control_hit(evidence: CacheEvidence, *, layer: str = "decoded") -> None:
    """Verify same-principal positive control produces a hit in the specified layer."""
    evidence.validate()
    if layer not in evidence.layers:
        raise CacheProtocolViolation(f"Unknown cache layer {layer!r}")
    le = evidence.layers[layer]
    if not le.enabled or le.hits <= 0:
        raise CacheProtocolViolation(
            f"Positive control expected hit in {layer!r}, got {le}"
        )


def assert_zero_cross_scope_hits(evidence: CacheEvidence) -> None:
    """Verify no cache reuse occurred across principals, scopes, or revocations."""
    evidence.validate()
    for name in CACHE_LAYERS:
        layer = evidence.layers[name]
        if layer.hits != 0:
            raise CacheProtocolViolation(
                f"Cross-scope cache leak detected in {name!r}: hits={layer.hits}"
            )


def run_isolated_duckdb(
    cli: pathlib.Path,
    extension: pathlib.Path,
    sql: str,
    *,
    env: dict[str, str] | None = None,
    json_output: bool = False,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Run SQL in a brand-new DuckDB process with a fresh :memory: database."""
    cmd = [str(cli), "-no-agent", "-dark-mode", "-batch", "-unsigned", "-no-init"]
    if json_output:
        cmd.append("-json")
    full_sql = f"LOAD {sql_quote(extension)};\n{sql}\n"
    proc_env = os.environ.copy()
    if env:
        proc_env.update(env)
    return subprocess.run(
        cmd,
        input=full_sql,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=proc_env,
        timeout=timeout,
        check=False,
    )


def _list_zarrzuela_functions(cli: pathlib.Path, extension: pathlib.Path) -> set[str]:
    proc = run_isolated_duckdb(
        cli,
        extension,
        "SELECT DISTINCT function_name FROM duckdb_functions() WHERE function_name LIKE 'zarrzuela%';",
        json_output=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query duckdb_functions(): {proc.stderr.strip()}")
    rows = json.loads(proc.stdout.strip()) if proc.stdout.strip() else []
    return {str(r["function_name"]) for r in rows}


def assert_no_test_controls_exported(cli: pathlib.Path, extension: pathlib.Path) -> None:
    """Release-binary gate: reject any exported `zarrzuela_test_*` SQL function."""
    funcs = _list_zarrzuela_functions(cli, extension)
    leaked = sorted(f for f in funcs if f.startswith("zarrzuela_test_"))
    if leaked:
        raise CacheProtocolViolation(
            f"Release binary {extension} unexpectedly exports test-control functions: {leaked}"
        )


def assert_no_test_controls(cli: pathlib.Path, extension: pathlib.Path) -> None:
    """Release-binary gate: reject any exported `zarrzuela_test_*` SQL function."""
    assert_no_test_controls_exported(cli, extension)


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


def compare_report_rows(
    public_row: dict[str, Any],
    bridge_row: dict[str, Any],
) -> tuple[CacheEvidence, CacheEvidence]:
    """Validate and compare public `zarrzuela_reports()` row against test bridge row field-for-field."""
    pub_ev = CacheEvidence.from_report_row(public_row, source_kind="public_reports")
    br_ev = CacheEvidence.from_report_row(bridge_row, source_kind="test_bridge")
    if set(public_row.keys()) != set(bridge_row.keys()):
        only_pub = sorted(set(public_row.keys()) - set(bridge_row.keys()))
        only_br = sorted(set(bridge_row.keys()) - set(public_row.keys()))
        raise CacheProtocolViolation(
            f"Report column mismatch between public_reports and test_bridge: "
            f"only_public={only_pub}, only_bridge={only_br}"
        )
    diffs: list[str] = []
    for key in sorted(public_row.keys()):
        if public_row[key] != bridge_row[key]:
            diffs.append(f"{key}: public={public_row[key]!r} vs bridge={bridge_row[key]!r}")
    if diffs:
        raise CacheProtocolViolation(
            "public_reports and test_bridge rows disagree: " + "; ".join(diffs)
        )
    return pub_ev, br_ev


def cross_check_report_bridge(
    cli: pathlib.Path,
    extension: pathlib.Path,
    prior_sql: str,
    *,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> tuple[CacheEvidence, CacheEvidence]:
    """T051 cross-check: verify `zarrzuela_reports() LIMIT 1` matches `zarrzuela_test_last_report()`."""
    funcs = _list_zarrzuela_functions(cli, extension)
    if "zarrzuela_reports" not in funcs or "zarrzuela_test_last_report" not in funcs:
        raise CacheProtocolViolation(
            "cross_check_report_bridge requires both zarrzuela_reports and zarrzuela_test_last_report "
            f"(found: {sorted(funcs)})"
        )
    query_sql = (
        f"{prior_sql}\n"
        "SELECT * FROM zarrzuela_reports() LIMIT 1;\n"
        "SELECT * FROM zarrzuela_test_last_report();\n"
    )
    proc = run_isolated_duckdb(cli, extension, query_sql, env=env, json_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Cross-check scan failed (rc={proc.returncode}): {proc.stderr.strip()}")
    arrays = _parse_all_json_arrays(proc.stdout)
    if len(arrays) < 2 or not arrays[-2] or not arrays[-1]:
        raise CacheProtocolViolation("Cross-check queries did not both return a report row")
    return compare_report_rows(arrays[-2][0], arrays[-1][0])


def validate_warmup_attempt_pair(
    warmup: CacheEvidence,
    timed: CacheEvidence,
    *,
    require_coordinate: bool = True,
) -> None:
    """Validate paired warmup + timed WN3 attempt per quickstart.md#cache-protocol."""
    assert_cold_run(warmup)
    assert_metadata_only_warmup(warmup, require_coordinate=require_coordinate)
    assert_warm_metadata_cold_data(timed, require_coordinate=require_coordinate)
    if timed.execution_id <= warmup.execution_id:
        raise CacheProtocolViolation(
            f"Timed execution_id ({timed.execution_id}) must follow warmup execution_id ({warmup.execution_id})"
        )
    for record in (warmup, timed):
        if record.objective != "auto" or record.disjoint_wire_bytes is None:
            raise CacheProtocolViolation("WN3 requires auto objective and separate wire byte counters")
        try:
            profile = json.loads(record.profile_json or "")
        except json.JSONDecodeError as exc:
            raise CacheProtocolViolation("Missing or invalid profile_json provenance") from exc
        if not isinstance(profile, dict):
            raise CacheProtocolViolation("Expected profile_json object")


def fetch_latest_evidence(
    cli: pathlib.Path,
    extension: pathlib.Path,
    prior_sql: str,
    *,
    allow_test_bridge: bool = False,
    require_release_clean: bool = False,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> CacheEvidence:
    """Execute `prior_sql` in an isolated process and read its terminal cache evidence."""
    funcs = _list_zarrzuela_functions(cli, extension)
    if require_release_clean:
        leaked = sorted(f for f in funcs if f.startswith("zarrzuela_test_"))
        if leaked:
            raise CacheProtocolViolation(
                f"Release binary {extension} unexpectedly exports test-control functions: {leaked}"
            )
    if "zarrzuela_reports" in funcs:
        source_kind = "public_reports"
        query_sql = f"{prior_sql}\nSELECT * FROM zarrzuela_reports() LIMIT 1;"
    elif allow_test_bridge and "zarrzuela_test_last_report" in funcs:
        source_kind = "test_bridge"
        query_sql = f"{prior_sql}\nSELECT * FROM zarrzuela_test_last_report();"
    else:
        raise CacheProtocolViolation(
            "No cache evidence source available (zarrzuela_reports missing"
            + ("" if not allow_test_bridge else " and zarrzuela_test_last_report missing")
            + ")"
        )
    proc = run_isolated_duckdb(cli, extension, query_sql, env=env, json_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated scan failed (rc={proc.returncode}): {proc.stderr.strip()}")
    rows = json.loads(proc.stdout.strip()) if proc.stdout.strip() else []
    if not rows:
        raise CacheProtocolViolation("Report query returned zero rows")
    return CacheEvidence.from_report_row(rows[0], source_kind=source_kind)


def _make_synthetic_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "execution_id": 1,
        "status": "complete",
        "measurement_wire_bytes": 0,
        "profile_json": "{}",
        "objective": "auto",
        "decision_reason": "sole_asset",
    }
    for name in CACHE_LAYERS:
        row[f"{name}_enabled"] = True
        row[f"{name}_hits"] = 0
        row[f"{name}_misses"] = 0
        row[f"{name}_resident_before"] = 0
    row.update(overrides)
    return row


def run_self_test() -> None:
    # 1. Cold run valid & violations
    cold = CacheEvidence.from_report_row(_make_synthetic_row(metadata_misses=1, decoded_misses=1))
    assert_cold_run(cold)

    for bad_key in ("metadata_resident_before", "decoded_resident_before", "metadata_hits", "index_hits"):
        try:
            assert_cold_run(CacheEvidence.from_report_row(_make_synthetic_row(**{bad_key: 1})))
            raise AssertionError(f"Expected CacheProtocolViolation for {bad_key}=1")
        except CacheProtocolViolation:
            pass

    # 2. Metadata-only warmup valid & violations
    warm_ok = CacheEvidence.from_report_row(
        _make_synthetic_row(metadata_misses=2, coordinate_misses=4, measurement_wire_bytes=0,
                            metadata_bytes=100, index_bytes=0, payload_bytes=0, extra_bytes=0, failed_bytes=0)
    )
    assert_metadata_only_warmup(warm_ok)

    for bad_kw in (
        {"measurement_wire_bytes": 128},
        {"index_misses": 1},
        {"index_intra_scan_reuses": 1},
        {"compressed_resident_before": 1},
        {"decoded_hits": 1},
        {"metadata_misses": 0},
        {"coordinate_misses": 0},
        {"status": "failed"},
    ):
        row = _make_synthetic_row(metadata_misses=2, coordinate_misses=4)
        row.update(bad_kw)
        try:
            assert_metadata_only_warmup(CacheEvidence.from_report_row(row))
            raise AssertionError(f"Expected warmup rejection for {bad_kw}")
        except CacheProtocolViolation:
            pass

    # 3. Warm metadata + cold data valid & violations (incl. disabled optional layer)
    timed_ok = CacheEvidence.from_report_row(
        _make_synthetic_row(
            metadata_resident_before=2,
            metadata_hits=2,
            coordinate_resident_before=4,
            coordinate_hits=4,
            index_enabled=False,
            compressed_misses=1,
            decoded_misses=1,
            measurement_wire_bytes=4096,
        )
    )
    assert_warm_metadata_cold_data(timed_ok)

    for bad_kw in (
        {"metadata_resident_before": 0},
        {"coordinate_hits": 0},
        {"index_resident_before": 1},
        {"compressed_hits": 1},
        {"decoded_hits": 1},
    ):
        row = _make_synthetic_row(
            metadata_resident_before=2,
            metadata_hits=2,
            coordinate_resident_before=4,
            coordinate_hits=4,
        )
        row.update(bad_kw)
        try:
            assert_warm_metadata_cold_data(CacheEvidence.from_report_row(row))
            raise AssertionError(f"Expected warm-metadata rejection for {bad_kw}")
        except CacheProtocolViolation:
            pass

    # 4. Disabled layer with non-zero counts must fail validation
    try:
        CacheEvidence.from_report_row(_make_synthetic_row(decoded_enabled=False, decoded_misses=1))
        raise AssertionError("Expected disabled layer non-zero rejection")
    except CacheProtocolViolation:
        pass

    # 5. Missing required column must fail validation
    incomplete = _make_synthetic_row()
    del incomplete["measurement_wire_bytes"]
    try:
        CacheEvidence.from_report_row(incomplete)
        raise AssertionError("Expected missing field rejection")
    except CacheProtocolViolation:
        pass

    # 6. Positive control & cross-scope checks
    hit_ev = CacheEvidence.from_report_row(_make_synthetic_row(decoded_hits=1))
    assert_positive_control_hit(hit_ev, layer="decoded")
    try:
        assert_zero_cross_scope_hits(hit_ev)
        raise AssertionError("Expected cross-scope hit rejection")
    except CacheProtocolViolation:
        pass
    assert_zero_cross_scope_hits(cold)

    # 7. Data-warm validator & paired warmup/timed attempt checks
    data_warm_ok = CacheEvidence.from_report_row(
        _make_synthetic_row(
            metadata_resident_before=2,
            metadata_hits=2,
            decoded_resident_before=1,
            decoded_hits=1,
        )
    )
    assert_data_warm_run(data_warm_ok, layers=("decoded",))
    for bad_dw in (
        _make_synthetic_row(metadata_resident_before=2, metadata_hits=2, decoded_resident_before=0, decoded_hits=1),
        _make_synthetic_row(metadata_resident_before=2, metadata_hits=2, decoded_resident_before=1, decoded_hits=0),
        _make_synthetic_row(metadata_resident_before=0, metadata_hits=0, decoded_resident_before=1, decoded_hits=1),
    ):
        try:
            assert_data_warm_run(CacheEvidence.from_report_row(bad_dw), layers=("decoded",))
            raise AssertionError(f"Expected data-warm rejection for {bad_dw}")
        except CacheProtocolViolation:
            pass

    timed_id2 = CacheEvidence.from_report_row(
        _make_synthetic_row(
            execution_id=2,
            metadata_bytes=20, index_bytes=96, payload_bytes=4000, extra_bytes=0, failed_bytes=0,
            metadata_resident_before=2,
            metadata_hits=2,
            coordinate_resident_before=4,
            coordinate_hits=4,
            compressed_misses=1,
            decoded_misses=1,
            measurement_wire_bytes=4096,
        )
    )
    validate_warmup_attempt_pair(warm_ok, timed_id2)
    failed = replace(timed_id2, status="failed")
    validate_warmup_attempt_pair(warm_ok, failed)
    for invalid in (replace(failed, disjoint_wire_bytes=None), replace(failed, profile_json=None),
                    replace(failed, measurement_wire_bytes=4000), replace(failed, objective="bandwidth")):
        try:
            validate_warmup_attempt_pair(warm_ok, invalid)
            raise AssertionError("Incomplete evidence accepted on a failed attempt")
        except CacheProtocolViolation:
            pass
    try:
        validate_warmup_attempt_pair(warm_ok, timed_ok)  # both execution_id=1
        raise AssertionError("Expected rejection when timed execution_id <= warmup execution_id")
    except CacheProtocolViolation:
        pass

    # 8. Optional intra-scan reuse & disjoint wire byte validation
    ext_row = _make_synthetic_row(
        metadata_bytes=100,
        index_bytes=50,
        payload_bytes=200,
        extra_bytes=10,
        failed_bytes=0,
        measurement_wire_bytes=260,
        decoded_intra_scan_reuses=3,
    )
    ext_ev = CacheEvidence.from_report_row(ext_row)
    assert ext_ev.intra_scan_reuses == {"decoded": 3}
    assert ext_ev.disjoint_wire_bytes is not None
    try:
        CacheEvidence.from_report_row(dict(ext_row, measurement_wire_bytes=999))
        raise AssertionError("Expected rejection when measurement_wire_bytes exceeds disjoint sum")
    except CacheProtocolViolation:
        pass

    # 9. Report bridge cross-check comparator (T051)
    pub_row = _make_synthetic_row(execution_id=7, metadata_hits=2, measurement_wire_bytes=128)
    compare_report_rows(pub_row, dict(pub_row))
    for bad_br in (
        dict(pub_row, measurement_wire_bytes=129),
        {k: v for k, v in pub_row.items() if k != "measurement_wire_bytes"},
    ):
        try:
            compare_report_rows(pub_row, bad_br)
            raise AssertionError(f"Expected compare_report_rows rejection for {bad_br}")
        except CacheProtocolViolation:
            pass

    # 10. DuckDB 2.0 -json encodes UBIGINT as ASCII-digit strings
    str_ev = CacheEvidence.from_report_row(
        _make_synthetic_row(
            execution_id="12",
            metadata_hits="2",
            metadata_misses="0",
            metadata_resident_before="4",
            measurement_wire_bytes="473",
        )
    )
    assert str_ev.execution_id == 12
    assert str_ev.layers["metadata"].hits == 2
    assert str_ev.measurement_wire_bytes == 473
    for bad_str in ("-1", "1.5", "", " 1 ", "abc", "²", True, 1.5):
        try:
            CacheEvidence.from_report_row(_make_synthetic_row(metadata_hits=bad_str))
            raise AssertionError(f"Expected rejection for invalid UBIGINT value {bad_str!r}")
        except CacheProtocolViolation:
            pass

    print("cache_protocol self-test PASSED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cache protocol validator and self-test.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in validator self-tests.")
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
