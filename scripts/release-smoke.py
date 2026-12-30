#!/usr/bin/env python3
"""Install and load a release on the host using the exact pinned DuckDB CLI."""

import argparse
import json
import os
import pathlib
import runpy
import subprocess
import tempfile


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
FUNCTIONS = {"zarrzuela_catalog", "zarrzuela_plan", "zarrzuela_reports", "zarrzuela_scan"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duckdb-version", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--asset-dir", type=lambda path: pathlib.Path(path).resolve())
    args = parser.parse_args()

    runtime = runpy.run_path(str(SCRIPT_DIR / "prepare-runtime.py"))
    host = runtime["detect_host_platform"]()
    if host["duckdb_platform"] != args.platform:
        raise SystemExit(f"Expected host platform {args.platform}, found {host['duckdb_platform']}")
    manifest = runtime["load_manifest"](SCRIPT_DIR / "duckdb-runtimes.json")
    pinned = manifest["runtimes"][args.duckdb_version]
    cli_pin = pinned["platforms"][args.platform]
    with tempfile.TemporaryDirectory(prefix="zarrzuela-release-smoke-") as tmp:
        root = pathlib.Path(tmp)
        cli = root / "duckdb"
        archive = runtime["fetch_verified_archive"](
            cli_pin["cli_archive_url"], cli_pin["cli_archive_sha256"], root / "cli.tar.gz", "pinned DuckDB CLI", False
        )
        runtime["stage_cli_binary"](archive, cli, "pinned DuckDB CLI")
        runtime["verify_cli_version"](cli, pinned["tag"], pinned["source_commit"])
        home = root / "home"
        home.mkdir()
        env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home)}
        prefix = root / "installed"
        install = [
            "bash", str(SCRIPT_DIR / "install.sh"), "--duckdb", str(cli), "--release", args.release,
            "--prefix", str(prefix),
        ]
        if args.asset_dir:
            install.extend(["--asset-dir", str(args.asset_dir)])
        installed = subprocess.check_output(install, text=True, cwd=root, env=env).strip()
        expected = prefix / "zarrzuela.duckdb_extension"
        if installed != str(expected) or not expected.is_file() or expected.is_symlink():
            raise SystemExit(f"Installer did not produce the expected extension: {installed!r}")
        sql = (
            "LOAD '" + str(expected).replace("'", "''") + "';\n"
            "SELECT DISTINCT function_name FROM duckdb_functions() "
            "WHERE starts_with(function_name, 'zarrzuela_') ORDER BY 1;\n"
        )
        output = subprocess.check_output(
            [str(cli), "-unsigned", "-init", "/dev/null", "-batch", "-bail", "-json"],
            input=sql, text=True, cwd=root, env=env,
        )
        functions = {row["function_name"] for row in json.loads(output)}
        if not FUNCTIONS <= functions or any(name.startswith("zarrzuela_test_") for name in functions):
            raise SystemExit(f"Unexpected release catalog: {sorted(functions)}")
        print(f"Installed and loaded {args.release} on DuckDB {args.duckdb_version} ({args.platform})")


if __name__ == "__main__":
    main()
