#!/usr/bin/env python3
"""US1 DuckDB 2.0 host access, coexistence, and macro integration suite (T014).

Verifies:
  1. Matching DuckDB CLI version before running any test (fails on mismatch).
  2. Native `zarrzuela_scan` works without installing `sql/install.sql`, and
     neither bare `read_zarr` nor `.zarr` path interception is registered.
  3. Prepared-statement access recheck on `enable_external_access = false`,
     `allowed_paths`, `disabled_filesystems = 'LocalFileSystem'`, and
     credential-bearing URI rejection without leaking secrets.
  4. Non-destructive optional macro install via `sql/install.sql` forwarding
     `zarrzuela.read_zarr` to `zarrzuela_scan` without replacing existing objects.
  5. Both community `zarr` load orders:
     (zarrzuela -> zarr) and (zarr -> zarrzuela).
     If community `zarr` is not installed for the target DuckDB version, fails
     loudly unless `--skip-community-if-unavailable` is explicitly passed.
  6. Exact cell-by-cell reconciliation of `stations_72` and `edge_window_6`
     against `build/fixtures/grid_truth.json` for both v2 and v3 stores.

Usage:
    .venv/bin/python test/integration/host.py --duckdb-version 2.0.0
    .venv/bin/python test/integration/host.py --duckdb-version 2.0.1 --skip-community-if-unavailable
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SUPPORTED_VERSIONS = ("2.0.0", "2.0.1")


@dataclass
class CheckResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str = ""


def sql_quote(value: str | pathlib.Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def run_duckdb(
    cli: pathlib.Path,
    sql: str,
    *,
    unsigned: bool = True,
    json_output: bool = False,
    db_path: pathlib.Path | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(cli), "-no-agent", "-dark-mode", "-batch"]
    if unsigned:
        cmd.append("-unsigned")
    if json_output:
        cmd.append("-json")
    if db_path is not None:
        cmd.append(str(db_path))
    return subprocess.run(
        cmd,
        input=sql,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
        check=False,
    )


def verify_cli_version(cli: pathlib.Path, expected_version: str) -> str:
    if expected_version not in SUPPORTED_VERSIONS:
        raise ValueError(
            f"Unsupported DuckDB version {expected_version!r}; expected one of {SUPPORTED_VERSIONS}"
        )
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
    match = re.search(r"\bv?(\d+\.\d+\.\d+)\b", output)
    if not match:
        raise RuntimeError(f"Could not parse DuckDB CLI version from: {output!r}")
    actual = match.group(1)
    if actual != expected_version:
        raise ValueError(
            f"DuckDB CLI version mismatch: expected {expected_version}, got {actual} ({output})"
        )
    return output


def parse_json_rows(proc: subprocess.CompletedProcess[str]) -> list[dict[str, Any]]:
    if proc.returncode != 0:
        raise AssertionError(
            f"DuckDB command failed (rc={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    text = proc.stdout.strip()
    if not text:
        return []
    return json.loads(text)


def load_stmt(extension: pathlib.Path) -> str:
    return f"LOAD {sql_quote(extension)};\n"


def community_zarr_installed(cli: pathlib.Path) -> bool:
    proc = run_duckdb(
        cli,
        "SELECT installed FROM duckdb_extensions() WHERE extension_name = 'zarr';\n",
        unsigned=False,
        json_output=True,
    )
    rows = parse_json_rows(proc)
    return bool(rows and rows[0].get("installed") is True)


def reconcile_rows_with_truth(
    actual_rows: list[dict[str, Any]],
    expected_rows: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    expected_units: str | None = "K",
) -> None:
    """Compare DuckDB scan rows cell-by-cell against independent grid_truth.json rows."""
    if len(actual_rows) != len(expected_rows):
        raise AssertionError(
            f"Row count mismatch: actual={len(actual_rows)} expected={len(expected_rows)}"
        )

    actual_by_key = {tuple(int(r[k]) for k in key_fields): r for r in actual_rows}
    expected_by_key = {tuple(int(r[k]) for k in key_fields): r for r in expected_rows}

    if len(actual_by_key) != len(actual_rows):
        raise AssertionError(f"Duplicate keys found in actual rows for key={key_fields}")
    if set(actual_by_key.keys()) != set(expected_by_key.keys()):
        missing = sorted(set(expected_by_key) - set(actual_by_key))[:5]
        extra = sorted(set(actual_by_key) - set(expected_by_key))[:5]
        raise AssertionError(f"Coordinate identity mismatch: missing={missing} extra={extra}")

    for key, exp in expected_by_key.items():
        act = actual_by_key[key]
        if expected_units is not None and act.get("units") != expected_units:
            raise AssertionError(
                f"Units mismatch at {key}: actual={act.get('units')!r} expected={expected_units!r}"
            )
        act_val = act.get("value")
        exp_val = exp.get("value")
        if exp["is_missing"]:
            if act_val is not None:
                raise AssertionError(f"Expected NULL/missing at {key}, got {act_val!r}")
        else:
            if act_val is None or not math.isclose(float(act_val), float(exp_val), rel_tol=0.0, abs_tol=1e-9):
                raise AssertionError(f"Value mismatch at {key}: actual={act_val!r} expected={exp_val!r}")


def check_native_access_without_macro(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    v2_store = fixtures_dir / "grid.zarr"
    v3_store = fixtures_dir / "grid_v3.zarr"

    # 1. Fresh :memory: DB without running sql/install.sql
    sql = (
        load_stmt(extension)
        + f"""
SELECT
  (SELECT count(*) FROM zarrzuela_scan({sql_quote(v2_store)}, 'temperature',
      slices := MAP {{'time': [0, 24]}},
      point_axes := ['lat', 'lon'],
      points := [[1, 2], [3, 4], [1, 2]])) AS v2_rows,
  (SELECT count(*) FROM zarrzuela_scan({sql_quote(v3_store)}, 'temperature',
      slices := MAP {{'time': [0, 24]}},
      point_axes := ['lat', 'lon'],
      points := [[1, 2], [3, 4], [1, 2]])) AS v3_rows,
  (SELECT count(*) FROM duckdb_functions()
     WHERE function_name = 'read_zarr' AND schema_name = 'main') AS bare_read_zarr,
  (SELECT count(*) FROM duckdb_functions()
     WHERE function_name = 'read_zarr' AND schema_name = 'zarrzuela') AS macro_read_zarr;
"""
    )
    rows = parse_json_rows(run_duckdb(cli, sql, json_output=True))
    assert len(rows) == 1
    r = rows[0]
    assert r["v2_rows"] == 72, r
    assert r["v3_rows"] == 72, r
    assert r["bare_read_zarr"] == 0, f"Unexpected bare read_zarr registered: {r}"
    assert r["macro_read_zarr"] == 0, f"zarrzuela.read_zarr existed before install.sql: {r}"

    # 2. Verify .zarr path replacement scan is NOT intercepted by Zarrzuela
    repl_proc = run_duckdb(
        cli,
        load_stmt(extension) + f"SELECT * FROM {sql_quote(v2_store)};\n",
    )
    if repl_proc.returncode == 0:
        raise AssertionError("Zarrzuela unexpectedly intercepted a bare .zarr path")
    # Strip the echoed path / repo root prefix so repo directory name doesn't false-positive.
    repl_stderr = (
        (repl_proc.stderr or "")
        .replace(str(v2_store), "<store>")
        .replace(str(REPO_ROOT), "<repo>")
    )
    if "catalog error" not in repl_stderr.lower() or "does not exist" not in repl_stderr.lower():
        raise AssertionError(
            f"Expected standard DuckDB Catalog Error for bare .zarr path, got: {repl_proc.stderr}"
        )
    if "zarrzuela" in repl_stderr.lower():
        raise AssertionError(
            f"Zarrzuela unexpectedly handled bare .zarr replacement scan: {repl_proc.stderr}"
        )

    # 3. Verify native access works when attached DB is read-only (no macro install possible)
    with tempfile.TemporaryDirectory(prefix="zarrzuela-ro-") as tmp:
        ro_db = pathlib.Path(tmp) / "ro.duckdb"
        init_proc = run_duckdb(cli, "CREATE TABLE sentinel(x INT); INSERT INTO sentinel VALUES (1);\n", db_path=ro_db)
        assert init_proc.returncode == 0, init_proc.stderr

        ro_sql = (
            load_stmt(extension)
            + f"""
ATTACH {sql_quote(ro_db)} AS ro_db (READ_ONLY);
USE ro_db;
SELECT count(*) AS n
FROM zarrzuela_scan({sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
"""
        )
        ro_rows = parse_json_rows(run_duckdb(cli, ro_sql, json_output=True))
        assert ro_rows == [{"n": 6}], ro_rows

    return CheckResult("native_access_without_macro", "passed", "v2/v3=72, ro=6, no bare read_zarr or .zarr hijack")


def check_prepared_access_changes(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    v2_store = fixtures_dir / "grid.zarr"
    v2_abs = v2_store.resolve()

    # Case A: enable_external_access flipped false after PREPARE + first EXECUTE
    sql_ext = (
        load_stmt(extension)
        + f"""
PREPARE q AS
  SELECT count(*) AS n
  FROM zarrzuela_scan({sql_quote(v2_abs)}, 'temperature',
      slices := MAP {{'time': [0, 24]}},
      point_axes := ['lat', 'lon'],
      points := [[1, 2], [3, 4], [1, 2]]);
EXECUTE q;
SELECT 'FIRST_EXECUTE_OK';
SET enable_external_access = false;
EXECUTE q;
"""
    )
    proc_ext = run_duckdb(cli, sql_ext)
    if "FIRST_EXECUTE_OK" not in proc_ext.stdout:
        raise AssertionError(
            f"First EXECUTE did not succeed before disabling external access:\nSTDOUT: {proc_ext.stdout}\nSTDERR: {proc_ext.stderr}"
        )
    if proc_ext.returncode == 0:
        raise AssertionError("Prepared query succeeded after SET enable_external_access = false")
    if "access_denied" not in proc_ext.stderr.lower():
        raise AssertionError(f"Expected access_denied after disabling external access, got: {proc_ext.stderr}")

    # Case B: allowed_directories permits fixture dir (succeeds) and unrelated dir fails
    # (DuckDB DBConfig::CanAccessFile matches allowed_paths by exact file path and
    # allowed_directories by directory prefix.)
    with tempfile.TemporaryDirectory(prefix="zarrzuela-deny-") as deny_dir:
        sql_allow_ok = (
            load_stmt(extension)
            + f"""
SET allowed_directories = [{sql_quote(fixtures_dir.resolve())}];
SET enable_external_access = false;
SELECT count(*) AS n
FROM zarrzuela_scan({sql_quote(v2_abs)}, 'temperature',
    slices := MAP {{'time': [0, 24]}},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]]);
"""
        )
        ok_rows = parse_json_rows(run_duckdb(cli, sql_allow_ok, json_output=True))
        assert ok_rows == [{"n": 72}], ok_rows

        sql_allow_deny = (
            load_stmt(extension)
            + f"""
PREPARE q AS
  SELECT count(*) AS n
  FROM zarrzuela_scan({sql_quote(v2_abs)}, 'temperature',
      slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
EXECUTE q;
SELECT 'FIRST_EXECUTE_OK';
SET allowed_directories = [{sql_quote(pathlib.Path(deny_dir).resolve())}];
SET enable_external_access = false;
EXECUTE q;
"""
        )
        proc_deny = run_duckdb(cli, sql_allow_deny)
        if "FIRST_EXECUTE_OK" not in proc_deny.stdout:
            raise AssertionError(
                f"First EXECUTE did not succeed before restricting allowed_directories:\nSTDOUT: {proc_deny.stdout}\nSTDERR: {proc_deny.stderr}"
            )
        if proc_deny.returncode == 0:
            raise AssertionError("Prepared query succeeded after restricting allowed_directories")
        if "access_denied" not in proc_deny.stderr.lower():
            raise AssertionError(f"Expected access_denied for disallowed allowed_directories, got: {proc_deny.stderr}")

    # Case C: disabled_filesystems = 'LocalFileSystem' after PREPARE + first EXECUTE
    sql_fs = (
        load_stmt(extension)
        + f"""
PREPARE q AS
  SELECT count(*) AS n
  FROM zarrzuela_scan({sql_quote(v2_abs)}, 'temperature',
      slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
EXECUTE q;
SELECT 'FIRST_EXECUTE_OK';
SET disabled_filesystems = 'LocalFileSystem';
EXECUTE q;
"""
    )
    proc_fs = run_duckdb(cli, sql_fs)
    if "FIRST_EXECUTE_OK" not in proc_fs.stdout:
        raise AssertionError(
            f"First EXECUTE did not succeed before disabling LocalFileSystem:\nSTDOUT: {proc_fs.stdout}\nSTDERR: {proc_fs.stderr}"
        )
    if proc_fs.returncode == 0:
        raise AssertionError("Prepared query succeeded after disabling LocalFileSystem")
    if "access_denied" not in proc_fs.stderr.lower():
        raise AssertionError(f"Expected access_denied after disabling LocalFileSystem, got: {proc_fs.stderr}")

    # Case D: Credential-bearing URI rejected before opening and secret never echoed
    # (Strip DuckDB's own SQL query source echo block `LINE <n>: ...` because DuckDB
    # itself renders the caller's literal SQL query below the exception message.)
    secret_marker = "SuperSecretToken98765"
    sql_cred = (
        load_stmt(extension)
        + f"SELECT * FROM zarrzuela_scan('https://alice:{secret_marker}@example.com/store.zarr', 'temperature');\n"
    )
    proc_cred = run_duckdb(cli, sql_cred)
    if proc_cred.returncode == 0:
        raise AssertionError("Credential-bearing URI unexpectedly succeeded")
    err_without_sql_echo = re.split(r"\nLINE \d+:", proc_cred.stderr or "", maxsplit=1)[0]
    combined_out = (proc_cred.stdout or "") + "\n" + err_without_sql_echo
    if secret_marker in combined_out:
        raise AssertionError(f"Credential secret leaked in error message: {combined_out}")
    lower_err = err_without_sql_echo.lower()
    if "access_denied" not in lower_err and "invalid_selection" not in lower_err:
        raise AssertionError(f"Unexpected error for credential-bearing URI: {proc_cred.stderr}")

    return CheckResult(
        "prepared_access_changes",
        "passed",
        "external_access, allowed_paths, disabled_filesystems, and credential-URI redaction enforced",
    )


def check_non_destructive_macro_install(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
    install_sql: pathlib.Path,
) -> CheckResult:
    if not install_sql.is_file():
        raise FileNotFoundError(f"Macro installer not found: {install_sql}")
    installer = install_sql.read_text(encoding="utf-8")
    v2_store = fixtures_dir / "grid.zarr"
    v3_store = fixtures_dir / "grid_v3.zarr"

    # 1. Clean install forwards identically to zarrzuela_scan on v2 and v3
    sql_clean = (
        load_stmt(extension)
        + installer
        + "\n"
        + f"""
SELECT
  (SELECT count(*) FROM zarrzuela.read_zarr({sql_quote(v2_store)}, 'temperature',
      slices := MAP {{'time': [0, 24]}},
      point_axes := ['lat', 'lon'],
      points := [[1, 2], [3, 4], [1, 2]])) AS v2_macro,
  (SELECT count(*) FROM zarrzuela.read_zarr({sql_quote(v3_store)}, 'temperature',
      slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}})) AS v3_macro,
  (SELECT count(*) FROM duckdb_functions()
     WHERE function_name = 'read_zarr' AND schema_name = 'main') AS bare_read_zarr;
"""
    )
    rows = parse_json_rows(run_duckdb(cli, sql_clean, json_output=True))
    assert rows == [{"v2_macro": 72, "v3_macro": 6, "bare_read_zarr": 0}], rows

    # 2. Existing zarrzuela.read_zarr object MUST NOT be replaced by sql/install.sql
    sentinel_setup = """
CREATE SCHEMA IF NOT EXISTS zarrzuela;
CREATE MACRO zarrzuela.read_zarr(a, b) AS TABLE SELECT 'existing_sentinel' AS marker;
"""
    proc_existing = run_duckdb(
        cli,
        load_stmt(extension) + sentinel_setup + installer + "\n",
    )
    # Installer may either fail cleanly (non-destructive CREATE MACRO) or succeed via no-op;
    # in either case, the pre-existing sentinel MUST remain intact.
    if proc_existing.returncode == 0:
        check_sql = (
            load_stmt(extension)
            + sentinel_setup
            + installer
            + "\nSELECT marker FROM zarrzuela.read_zarr('x', 'y');\n"
        )
        check_rows = parse_json_rows(run_duckdb(cli, check_sql, json_output=True))
        assert check_rows == [{"marker": "existing_sentinel"}], (
            f"sql/install.sql clobbered existing zarrzuela.read_zarr: {check_rows}"
        )
        outcome = "preserved sentinel (no-op)"
    else:
        outcome = "refused to overwrite existing sentinel"

    return CheckResult("non_destructive_macro_install", "passed", f"v2=72, v3=6, bare=0, {outcome}")


def check_community_load_orders(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
    *,
    skip_if_unavailable: bool,
) -> CheckResult:
    if not community_zarr_installed(cli):
        msg = f"Community 'zarr' extension is not installed for {cli}"
        if skip_if_unavailable:
            return CheckResult("community_load_orders", "skipped", msg)
        raise AssertionError(msg)

    v2_store = fixtures_dir / "grid.zarr"
    community_query = f"""
SELECT * FROM read_zarr({sql_quote(v2_store)}, array_path := 'temperature') ORDER BY ALL;
"""
    # Counts alone miss changes in coordinates, values, or which cells are NULL.
    baseline = parse_json_rows(run_duckdb(cli, "LOAD zarr;\n" + community_query, json_output=True))
    if len(baseline) != 840 or sum(row["temperature"] is not None for row in baseline) != 838:
        raise AssertionError("Standalone community reader returned unexpected grid or missingness")
    truth = json.loads((fixtures_dir / "grid_truth.json").read_text(encoding="utf-8"))
    station_query = f"""
SELECT point_id, time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({sql_quote(v2_store)}, 'temperature',
    slices := MAP {{'time': [0, 24]}},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]]);
"""
    for label, prefix in (
        ("zarrzuela_then_zarr", load_stmt(extension) + "LOAD zarr;\n"),
        ("zarr_then_zarrzuela", "LOAD zarr;\n" + load_stmt(extension)),
    ):
        rows = parse_json_rows(run_duckdb(cli, prefix + community_query, json_output=True))
        if rows != baseline:
            raise AssertionError(f"{label}: community reader output changed after loading both readers")
        reconcile_rows_with_truth(
            parse_json_rows(run_duckdb(cli, prefix + station_query, json_output=True)),
            truth["cases"]["stations_72"]["rows"],
            key_fields=("point_id", "time_idx", "lat_idx", "lon_idx"),
        )

    return CheckResult(
        "community_load_orders",
        "passed",
        "both load orders succeeded (zarrzuela=72, community=840/838 non-null)",
    )


def check_exact_cell_reconciliation(
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
) -> CheckResult:
    truth = json.loads((fixtures_dir / "grid_truth.json").read_text(encoding="utf-8"))
    st_expected = truth["cases"]["stations_72"]["rows"]
    edge_expected = truth["cases"]["edge_window_6"]["rows"]

    for store_name in ("grid.zarr", "grid_v3.zarr"):
        store_path = fixtures_dir / store_name
        st_sql = (
            load_stmt(extension)
            + f"""
SELECT point_id, time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({sql_quote(store_path)}, 'temperature',
    slices := MAP {{'time': [0, 24]}},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]]);
"""
        )
        reconcile_rows_with_truth(
            parse_json_rows(run_duckdb(cli, st_sql, json_output=True)),
            st_expected,
            key_fields=("point_id", "time_idx", "lat_idx", "lon_idx"),
        )

        edge_sql = (
            load_stmt(extension)
            + f"""
SELECT time_idx, lat_idx, lon_idx, value, units
FROM zarrzuela_scan({sql_quote(store_path)}, 'temperature',
    slices := MAP {{'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]}});
"""
        )
        reconcile_rows_with_truth(
            parse_json_rows(run_duckdb(cli, edge_sql, json_output=True)),
            edge_expected,
            key_fields=("time_idx", "lat_idx", "lon_idx"),
        )

    return CheckResult("exact_cell_reconciliation", "passed", "v2 and v3 match grid_truth.json (72 + 6 cells each)")


def run_suite(
    duckdb_version: str,
    *,
    cli: pathlib.Path | None = None,
    extension: pathlib.Path | None = None,
    fixtures_dir: pathlib.Path | None = None,
    install_sql: pathlib.Path | None = None,
    skip_community_if_unavailable: bool = False,
) -> dict[str, Any]:
    cli_path = cli or (REPO_ROOT / "build" / "runtime" / duckdb_version / "bin" / "duckdb")
    ext_path = extension or (REPO_ROOT / "build" / duckdb_version / "zarrzuela.duckdb_extension")
    fix_path = fixtures_dir or (REPO_ROOT / "build" / "fixtures")
    inst_path = install_sql or (REPO_ROOT / "sql" / "install.sql")

    version_banner = verify_cli_version(cli_path, duckdb_version)
    if not ext_path.is_file():
        raise FileNotFoundError(f"Staged extension not found: {ext_path}")
    if not (fix_path / "grid_truth.json").is_file():
        raise FileNotFoundError(
            f"Fixtures not found in {fix_path}; run test/fixtures/grid.py --output-dir {fix_path} --verify"
        )

    checks: list[CheckResult] = []
    for fn in (
        lambda: check_native_access_without_macro(cli_path, ext_path, fix_path),
        lambda: check_prepared_access_changes(cli_path, ext_path, fix_path),
        lambda: check_non_destructive_macro_install(cli_path, ext_path, fix_path, inst_path),
        lambda: check_community_load_orders(
            cli_path, ext_path, fix_path, skip_if_unavailable=skip_community_if_unavailable
        ),
        lambda: check_exact_cell_reconciliation(cli_path, ext_path, fix_path),
    ):
        checks.append(fn())

    return {
        "duckdb_version": duckdb_version,
        "cli_version_banner": version_banner,
        "cli": str(cli_path),
        "extension": str(ext_path),
        "fixtures_dir": str(fix_path),
        "results": [asdict(c) for c in checks],
        "failed": sum(1 for c in checks if c.status == "failed"),
        "skipped": sum(1 for c in checks if c.status == "skipped"),
        "passed": sum(1 for c in checks if c.status == "passed"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US1 DuckDB host & coexistence integration tests.")
    parser.add_argument("--duckdb-version", required=True, choices=SUPPORTED_VERSIONS)
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=None)
    parser.add_argument("--install-sql", type=pathlib.Path, default=None)
    parser.add_argument(
        "--skip-community-if-unavailable",
        action="store_true",
        help="Record community zarr load-order check as skipped if not installed for this DuckDB version.",
    )
    parser.add_argument("--verify-cli-only", action="store_true", help="Only verify DuckDB CLI version match.")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    cli_path = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    try:
        if args.verify_cli_only:
            banner = verify_cli_version(cli_path, args.duckdb_version)
            print(f"CLI version verified: {banner}")
            return 0
        report = run_suite(
            args.duckdb_version,
            cli=args.cli,
            extension=args.extension,
            fixtures_dir=args.fixtures_dir,
            install_sql=args.install_sql,
            skip_community_if_unavailable=args.skip_community_if_unavailable,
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
