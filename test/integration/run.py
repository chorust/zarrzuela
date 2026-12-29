#!/usr/bin/env python3
"""Unified DuckDB 2.0 SQLLogicTest and integration test runner (T005).

Safety invariants:
  - Always verifies the staged DuckDB CLI matches `--duckdb-version` and the
    pinned `source_commit` prefix in `scripts/duckdb-runtimes.json`.
  - Always rejects empty test selections (0 tests matched or executed).
  - Always requires an explicit online profile (`era5` or `weathernext3`) and
    validates `--iterations >= 1`.
  - Never falls back silently when a specifically requested suite is missing.

Usage:
    .venv/bin/python test/integration/run.py --mode offline --duckdb-version 2.0.0
    .venv/bin/python test/integration/run.py --mode offline --duckdb-version 2.0.0 --sql-test test/sql/direct.test
    .venv/bin/python test/integration/run.py --mode online --duckdb-version 2.0.0 --profile weathernext3 --iterations 20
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
RUNTIME_MANIFEST = REPO_ROOT / "scripts" / "duckdb-runtimes.json"

ALL_PROFILES = (
    "all",
    "direct",
    "catalog",
    "host",
    "storage",
    "plans",
    "reports",
    "replay",
    "era5",
    "weathernext3",
    "compare",
)
ONLINE_PROFILES = ("era5", "weathernext3")

SQL_SUITES: dict[str, pathlib.Path] = {
    "direct": REPO_ROOT / "test" / "sql" / "direct.test",
    "catalog": REPO_ROOT / "test" / "sql" / "catalog.test",
}
PY_SUITES: dict[str, pathlib.Path] = {
    "host": REPO_ROOT / "test" / "integration" / "host.py",
    "storage": REPO_ROOT / "test" / "integration" / "storage.py",
    "plans": REPO_ROOT / "test" / "integration" / "plans.py",
    "reports": REPO_ROOT / "test" / "integration" / "reports.py",
    "replay": REPO_ROOT / "test" / "integration" / "replay.py",
    "compare": REPO_ROOT / "test" / "integration" / "compare.py",
    "era5": REPO_ROOT / "test" / "integration" / "era5.py",
    "weathernext3": REPO_ROOT / "test" / "integration" / "weathernext3.py",
}
OFFLINE_DEFAULT_ORDER = ("direct", "catalog", "host", "storage", "plans", "reports", "replay")


@dataclass
class BlockResult:
    line: int
    kind: str
    status: str  # "passed" | "failed"
    detail: str = ""


@dataclass
class SuiteResult:
    name: str
    kind: str  # "sql" | "python"
    status: str  # "passed" | "failed" | "skipped"
    tests_run: int
    tests_failed: int
    detail: str = ""


def sql_quote(value: str | pathlib.Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def load_runtime_entry(version: str) -> dict[str, Any]:
    manifest = json.loads(RUNTIME_MANIFEST.read_text(encoding="utf-8"))
    entry = manifest.get("runtimes", {}).get(version)
    if not entry:
        supported = sorted(manifest.get("runtimes", {}).keys())
        raise ValueError(f"Unsupported DuckDB version {version!r}; manifest supports {supported}")
    return entry


def verify_cli_version(cli: pathlib.Path, expected_version: str) -> str:
    entry = load_runtime_entry(expected_version)
    expected_commit_prefix = entry["source_commit"][:10]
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
    actual_version = match.group(1)
    if actual_version != expected_version:
        raise ValueError(
            f"DuckDB CLI version mismatch: expected {expected_version}, got {actual_version} ({output})"
        )
    if expected_commit_prefix not in output:
        raise ValueError(
            f"DuckDB CLI commit mismatch: expected commit prefix {expected_commit_prefix} in {output!r}"
        )
    return output


def run_duckdb(
    cli: pathlib.Path,
    sql: str,
    *,
    unsigned: bool = True,
    json_output: bool = False,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(cli), "-no-agent", "-dark-mode", "-batch"]
    if unsigned:
        cmd.append("-unsigned")
    if json_output:
        cmd.append("-json")
    return subprocess.run(
        cmd,
        input=sql,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=timeout,
        check=False,
    )


def parse_sqllogictest(path: pathlib.Path) -> list[dict[str, Any]]:
    """Parse standard DuckDB SQLLogicTest directives (`statement ok`, `statement error`, `query`)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        start_line = i + 1
        if stripped == "statement ok":
            i += 1
            sql_lines: list[str] = []
            while i < len(lines) and lines[i].strip() != "":
                sql_lines.append(lines[i])
                i += 1
            sql = "\n".join(sql_lines).strip()
            if not sql:
                raise ValueError(f"{path}:{start_line}: empty `statement ok` block")
            blocks.append({"line": start_line, "kind": "statement_ok", "sql": sql})
            continue

        if stripped == "statement error":
            i += 1
            sql_lines = []
            while i < len(lines) and lines[i].strip() != "----":
                sql_lines.append(lines[i])
                i += 1
            if i >= len(lines) or lines[i].strip() != "----":
                raise ValueError(f"{path}:{start_line}: missing `----` separator in `statement error`")
            i += 1
            err_lines: list[str] = []
            while i < len(lines) and lines[i].strip() != "":
                err_lines.append(lines[i])
                i += 1
            blocks.append(
                {
                    "line": start_line,
                    "kind": "statement_error",
                    "sql": "\n".join(sql_lines).strip(),
                    "expected_error": "\n".join(err_lines).strip(),
                }
            )
            continue

        if stripped.startswith("query "):
            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"{path}:{start_line}: invalid query directive {stripped!r}")
            types = parts[1]
            sort_mode = parts[2] if len(parts) > 2 else "nosort"
            if any(ch not in "IRT" for ch in types):
                raise ValueError(f"{path}:{start_line}: unsupported type spec {types!r}")
            i += 1
            sql_lines = []
            while i < len(lines) and lines[i].strip() != "----":
                sql_lines.append(lines[i])
                i += 1
            if i >= len(lines) or lines[i].strip() != "----":
                raise ValueError(f"{path}:{start_line}: missing `----` separator in `query`")
            i += 1
            exp_lines: list[str] = []
            while i < len(lines) and lines[i].strip() != "":
                exp_lines.append(lines[i])
                i += 1
            expected_rows = [row.split("\t") for row in exp_lines]
            for row in expected_rows:
                if len(row) != len(types):
                    raise ValueError(
                        f"{path}:{start_line}: expected {len(types)} columns for {types!r}, got {len(row)}: {row!r}"
                    )
            blocks.append(
                {
                    "line": start_line,
                    "kind": "query",
                    "types": types,
                    "sort_mode": sort_mode,
                    "sql": "\n".join(sql_lines).strip(),
                    "expected_rows": expected_rows,
                }
            )
            continue

        raise ValueError(f"{path}:{start_line}: unsupported SQLLogicTest directive {stripped!r}")
    return blocks


def _format_cell(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _cells_match(actual: Any, expected: str, type_ch: str) -> bool:
    if expected.startswith("<REGEX>:"):
        pattern = expected[len("<REGEX>:") :]
        return re.search(pattern, _format_cell(actual)) is not None
    if expected == "NULL":
        return actual is None
    if actual is None:
        return False
    if type_ch == "I":
        if isinstance(actual, bool):
            return False
        try:
            return int(actual) == int(expected)
        except (TypeError, ValueError):
            return False
    if type_ch == "R":
        try:
            act_f = float(actual)
            exp_f = float(expected)
            if math.isnan(act_f) and math.isnan(exp_f):
                return True
            return math.isclose(act_f, exp_f, rel_tol=1e-6, abs_tol=1e-6)
        except (TypeError, ValueError):
            return False
    return _format_cell(actual) == expected


def _error_matches(stderr: str, expected_error: str) -> bool:
    if not expected_error:
        return True
    if expected_error.startswith("<REGEX>:"):
        pattern = expected_error[len("<REGEX>:") :]
        return re.search(pattern, stderr, re.IGNORECASE) is not None
    return expected_error.lower() in stderr.lower()


def run_sqllogictest(
    cli: pathlib.Path,
    extension: pathlib.Path,
    test_path: pathlib.Path,
    *,
    verbose: bool = False,
) -> SuiteResult:
    if not test_path.is_file():
        raise FileNotFoundError(f"SQLLogicTest file not found: {test_path}")

    blocks = parse_sqllogictest(test_path)
    if not blocks:
        raise ValueError(f"Empty SQLLogicTest selection: {test_path}")

    prefix_stmts: list[str] = [f"LOAD {sql_quote(extension)};"]
    failed = 0
    results: list[BlockResult] = []

    for blk in blocks:
        line = blk["line"]
        kind = blk["kind"]
        sql = blk["sql"]
        full_sql = "\n".join(prefix_stmts + [sql]) + "\n"

        if kind == "statement_ok":
            proc = run_duckdb(cli, full_sql, json_output=False)
            if proc.returncode != 0:
                failed += 1
                results.append(
                    BlockResult(line, kind, "failed", f"rc={proc.returncode}: {proc.stderr.strip()}")
                )
            else:
                prefix_stmts.append(sql if sql.endswith(";") else sql + ";")
                results.append(BlockResult(line, kind, "passed"))
            continue

        if kind == "statement_error":
            proc = run_duckdb(cli, full_sql, json_output=False)
            if proc.returncode == 0:
                failed += 1
                results.append(BlockResult(line, kind, "failed", "expected error, but query succeeded"))
            elif not _error_matches(proc.stderr, blk["expected_error"]):
                failed += 1
                results.append(
                    BlockResult(
                        line,
                        kind,
                        "failed",
                        f"error did not match {blk['expected_error']!r}; got: {proc.stderr.strip()}",
                    )
                )
            else:
                results.append(BlockResult(line, kind, "passed"))
            continue

        # query
        proc = run_duckdb(cli, full_sql, json_output=True)
        if proc.returncode != 0:
            failed += 1
            results.append(
                BlockResult(line, kind, "failed", f"rc={proc.returncode}: {proc.stderr.strip()}")
            )
            continue

        raw_out = proc.stdout.strip()
        try:
            json_rows: list[dict[str, Any]] = json.loads(raw_out) if raw_out else []
        except json.JSONDecodeError as exc:
            failed += 1
            results.append(BlockResult(line, kind, "failed", f"invalid JSON output: {exc}: {raw_out[:200]}"))
            continue

        actual_rows: list[list[Any]] = [list(row.values()) for row in json_rows]
        expected_rows: list[list[str]] = blk["expected_rows"]
        types: str = blk["types"]

        if len(actual_rows) != len(expected_rows):
            failed += 1
            results.append(
                BlockResult(
                    line,
                    kind,
                    "failed",
                    f"row count mismatch: actual={len(actual_rows)} expected={len(expected_rows)}",
                )
            )
            continue

        if blk["sort_mode"] == "rowsort":
            actual_cmp = sorted(actual_rows, key=lambda r: tuple(_format_cell(c) for c in r))
            expected_cmp = sorted(expected_rows, key=lambda r: tuple(r))
        else:
            actual_cmp = actual_rows
            expected_cmp = expected_rows

        mismatch = ""
        for r_idx, (act_row, exp_row) in enumerate(zip(actual_cmp, expected_cmp)):
            if len(act_row) != len(types):
                mismatch = f"row {r_idx}: column count actual={len(act_row)} expected={len(types)}"
                break
            for c_idx, (act_val, exp_val, t_ch) in enumerate(zip(act_row, exp_row, types)):
                if not _cells_match(act_val, exp_val, t_ch):
                    mismatch = (
                        f"row {r_idx} col {c_idx} ({t_ch}): "
                        f"actual={_format_cell(act_val)!r} expected={exp_val!r}"
                    )
                    break
            if mismatch:
                break

        if mismatch:
            failed += 1
            results.append(BlockResult(line, kind, "failed", mismatch))
        else:
            results.append(BlockResult(line, kind, "passed"))

    if verbose or failed:
        for res in results:
            if res.status == "failed" or verbose:
                print(f"  [{res.status.upper()}] {test_path.name}:{res.line} ({res.kind}) {res.detail}")

    return SuiteResult(
        name=str(test_path.relative_to(REPO_ROOT)) if test_path.is_relative_to(REPO_ROOT) else str(test_path),
        kind="sql",
        status="failed" if failed else "passed",
        tests_run=len(blocks),
        tests_failed=failed,
        detail=f"{len(blocks) - failed}/{len(blocks)} blocks passed",
    )


def ensure_offline_fixtures(fixtures_dir: pathlib.Path) -> None:
    grid_script = REPO_ROOT / "test" / "fixtures" / "grid.py"
    if grid_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(grid_script), "--output-dir", str(fixtures_dir), "--verify"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"grid.py fixture generation failed:\n{proc.stderr or proc.stdout}")

    forecast_script = REPO_ROOT / "test" / "fixtures" / "forecast.py"
    if forecast_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(forecast_script), "--output-dir", str(fixtures_dir / "wn3"), "--verify"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"forecast.py fixture generation failed:\n{proc.stderr or proc.stdout}")

    layouts_script = REPO_ROOT / "test" / "fixtures" / "layouts.py"
    if layouts_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(layouts_script), "--output-dir", str(fixtures_dir / "layouts"), "--verify"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"layouts.py fixture generation failed:\n{proc.stderr or proc.stdout}")


def run_python_suite(
    name: str,
    script: pathlib.Path,
    *,
    duckdb_version: str,
    cli: pathlib.Path,
    extension: pathlib.Path,
    fixtures_dir: pathlib.Path,
    iterations: int,
    mode: str,
    skip_community_if_unavailable: bool,
    online_report: dict[str, Any] | None = None,
) -> SuiteResult:
    if not script.is_file():
        raise FileNotFoundError(f"Integration suite script not found: {script}")

    cmd = [
        sys.executable,
        str(script),
        "--duckdb-version",
        duckdb_version,
        "--cli",
        str(cli),
        "--extension",
        str(extension),
    ]
    if name in ("host", "storage", "plans", "reports", "replay", "compare"):
        cmd.extend(["--fixtures-dir", str(fixtures_dir)])
    if name == "host" and skip_community_if_unavailable:
        cmd.append("--skip-community-if-unavailable")
    if mode == "online":
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "gate.json"
            cmd.extend(["--mode", "online", "--iterations", str(iterations), "--json-report", str(path)])
            proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
            if not path.is_file():
                raise RuntimeError(f"Online {name} produced no gate evidence (exit={proc.returncode})")
            evidence = json.loads(path.read_text(encoding="utf-8"))
        if evidence.get("mode") != "online" or evidence.get("duckdb_version") != duckdb_version:
            raise ValueError(f"Mismatched online {name} evidence")
        status = evidence["gate_status"]
        checks = evidence["results"]
        outstanding = status.startswith("outstanding_")
        expected_exit = 2 if outstanding else 0 if status == "passed" else 1
        if proc.returncode != expected_exit or status not in ("passed", "failed") and not outstanding:
            status = "failed"
        if status == "passed" and (not checks or any(r["status"] != "passed" for r in checks)):
            status = "failed"
        if online_report is not None:
            online_report.update(evidence, gate_status=status)
        failures = sum(r["status"] == "failed" for r in checks)
        return SuiteResult(name, "python", status, len(checks), max(failures, int(status == "failed")),
                           f"exit={proc.returncode}, gate={status}")

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=False, check=False)
    status = "passed" if proc.returncode == 0 else "failed"
    return SuiteResult(
        name=name,
        kind="python",
        status=status,
        tests_run=1,
        tests_failed=0 if proc.returncode == 0 else 1,
        detail=f"exit={proc.returncode}",
    )


def select_suites(
    *,
    mode: str,
    profile: str | None,
    sql_tests: list[pathlib.Path],
    suite_filters: list[str],
) -> tuple[list[tuple[str, pathlib.Path]], list[tuple[str, pathlib.Path]]]:
    selected_sql: list[tuple[str, pathlib.Path]] = []
    selected_py: list[tuple[str, pathlib.Path]] = []

    if mode == "online":
        if not profile or profile not in ONLINE_PROFILES:
            raise ValueError(
                f"Online mode requires an explicit --profile in {ONLINE_PROFILES}; got {profile!r}"
            )
        if sql_tests or suite_filters:
            raise ValueError("--sql-test and --suite are only supported in offline mode")
        script = PY_SUITES[profile]
        if not script.is_file():
            raise FileNotFoundError(f"Online profile suite not implemented yet: {script}")
        return [], [(profile, script)]

    # Explicit file/suite overrides
    if sql_tests or suite_filters:
        for p in sql_tests:
            resolved = p if p.is_absolute() else (REPO_ROOT / p)
            if not resolved.is_file():
                raise FileNotFoundError(f"Requested SQL test not found: {resolved}")
            selected_sql.append((str(p), resolved))
        for name in suite_filters:
            if name in SQL_SUITES:
                path = SQL_SUITES[name]
                if not path.is_file():
                    raise FileNotFoundError(f"Requested SQL suite not found: {path}")
                selected_sql.append((name, path))
            elif name in PY_SUITES and name not in ONLINE_PROFILES:
                path = PY_SUITES[name]
                if not path.is_file():
                    raise FileNotFoundError(f"Requested Python suite not found: {path}")
                selected_py.append((name, path))
            else:
                raise ValueError(f"Unknown offline suite {name!r}")
        return selected_sql, selected_py

    eff_profile = profile or "all"
    if eff_profile in ONLINE_PROFILES:
        raise ValueError(f"Profile {eff_profile!r} requires --mode online")

    if eff_profile == "all":
        for name in OFFLINE_DEFAULT_ORDER:
            if name in SQL_SUITES and SQL_SUITES[name].is_file():
                selected_sql.append((name, SQL_SUITES[name]))
            elif name in PY_SUITES and PY_SUITES[name].is_file():
                selected_py.append((name, PY_SUITES[name]))
    elif eff_profile in SQL_SUITES:
        path = SQL_SUITES[eff_profile]
        if not path.is_file():
            raise FileNotFoundError(f"Requested SQL suite not found: {path}")
        selected_sql.append((eff_profile, path))
    elif eff_profile in PY_SUITES:
        path = PY_SUITES[eff_profile]
        if not path.is_file():
            raise FileNotFoundError(f"Requested Python suite not found: {path}")
        selected_py.append((eff_profile, path))
    else:
        raise ValueError(f"Unknown profile {eff_profile!r}")

    if not selected_sql and not selected_py:
        raise ValueError("Empty test selection: no test suites matched")
    return selected_sql, selected_py


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zarrzuela DuckDB 2.0 test runner.")
    parser.add_argument("--duckdb-version", required=True, help="Pinned DuckDB version (e.g. 2.0.0, 2.0.1)")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--profile", choices=ALL_PROFILES, default=None)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--cli", type=pathlib.Path, default=None)
    parser.add_argument("--extension", type=pathlib.Path, default=None)
    parser.add_argument("--fixtures-dir", type=pathlib.Path, default=REPO_ROOT / "build" / "fixtures")
    parser.add_argument("--sql-test", action="append", type=pathlib.Path, default=[])
    parser.add_argument("--suite", action="append", default=[])
    parser.add_argument("--skip-fixtures", action="store_true")
    parser.add_argument("--skip-community-if-unavailable", action="store_true")
    parser.add_argument("--verify-cli-only", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json-report", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "online" and args.profile == "weathernext3" and args.iterations != 20:
        print("ERROR: SC-004 requires --iterations 20", file=sys.stderr)
        return 1
    if args.iterations < 1:
        print(f"ERROR: --iterations must be >= 1, got {args.iterations}", file=sys.stderr)
        return 1

    cli_path = args.cli or (REPO_ROOT / "build" / "runtime" / args.duckdb_version / "bin" / "duckdb")
    ext_path = args.extension or (REPO_ROOT / "build" / args.duckdb_version / "zarrzuela.duckdb_extension")

    try:
        banner = verify_cli_version(cli_path, args.duckdb_version)
        if args.verify_cli_only:
            print(f"CLI version verified: {banner}")
            return 0

        if not ext_path.is_file():
            raise FileNotFoundError(f"Staged extension not found: {ext_path}")

        selected_sql, selected_py = select_suites(
            mode=args.mode,
            profile=args.profile,
            sql_tests=args.sql_test,
            suite_filters=args.suite,
        )
        if not selected_sql and not selected_py:
            raise ValueError("Empty test selection")

        if args.mode == "offline" and not args.skip_fixtures:
            ensure_offline_fixtures(args.fixtures_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    suite_results: list[SuiteResult] = []
    online_report: dict[str, Any] = {}
    for name, path in selected_sql:
        print(f"==> SQL suite [{name}]: {path}")
        try:
            res = run_sqllogictest(cli_path, ext_path, path, verbose=args.verbose)
        except Exception as exc:
            res = SuiteResult(name=name, kind="sql", status="failed", tests_run=0, tests_failed=1, detail=str(exc))
        print(f"    [{res.status.upper()}] {res.name}: {res.detail}")
        suite_results.append(res)

    for name, path in selected_py:
        print(f"==> Python suite [{name}]: {path}")
        try:
            res = run_python_suite(
                name,
                path,
                duckdb_version=args.duckdb_version,
                cli=cli_path,
                extension=ext_path,
                fixtures_dir=args.fixtures_dir,
                iterations=args.iterations,
                mode=args.mode,
                skip_community_if_unavailable=args.skip_community_if_unavailable,
                online_report=online_report,
            )
        except Exception as exc:
            res = SuiteResult(name=name, kind="python", status="failed", tests_run=0, tests_failed=1, detail=str(exc))
        print(f"    [{res.status.upper()}] {res.name}: {res.detail}")
        suite_results.append(res)

    total_run = sum(r.tests_run for r in suite_results)
    total_failed = sum(r.tests_failed for r in suite_results)
    if args.mode == "online":
        online_report.setdefault("gate_status", "failed")
        online_report.setdefault("results", [])
        if args.json_report is None:
            args.json_report = REPO_ROOT / "build" / "reports" / f"{args.profile}-online-{args.duckdb_version}.json"

    report = {
        **online_report,
        "duckdb_version": args.duckdb_version,
        "cli_version_banner": banner,
        "mode": args.mode,
        "profile": args.profile or ("all" if args.mode == "offline" else None),
        "iterations": args.iterations,
        "extension": str(ext_path),
        "suites": [asdict(r) for r in suite_results],
        "tests_run": total_run,
        "tests_failed": total_failed,
    }
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Summary ({args.duckdb_version}, {args.mode}): "
        f"{len(suite_results)} suites, {total_run} checks, {total_failed} failed"
    )
    if online_report.get("gate_status", "").startswith("outstanding_"):
        return 2
    if total_run == 0:
        print("ERROR: empty test execution (0 tests ran)", file=sys.stderr)
        return 1
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
