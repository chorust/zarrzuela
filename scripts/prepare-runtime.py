#!/usr/bin/env python3
"""Prepare and verify pinned DuckDB runtime inputs for Zarrzuela builds and tests.

Stages isolated inputs per DuckDB version under build/runtime/<version>/:
  - duckdb/                  pinned DuckDB source tree
  - extension-ci-tools/      pinned duckdb/extension-ci-tools tree
  - <platform>/duckdb        verified DuckDB CLI binary
  - bin/duckdb               symlink to active host platform CLI binary
  - runtime-manifest.json    verified pins, checksums, host identity, and paths

Downloaded archives are cached and SHA256-verified under build/cache/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "scripts" / "duckdb-runtimes.json"
DEFAULT_CACHE_DIR = REPO_ROOT / "build" / "cache"
DEFAULT_RUNTIME_ROOT = REPO_ROOT / "build" / "runtime"
HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_URL_PREFIXES = (
    "https://github.com/duckdb/duckdb/",
    "https://github.com/duckdb/extension-ci-tools/",
)
VERSION_TOKEN_RE = re.compile(r"\b(v\d+\.\d+\.\d+)\b")
SHORT_HASH_RE = re.compile(r"\b([0-9a-f]{7,40})\b")


class RuntimePrepError(RuntimeError):
    """Raised when runtime resolution, verification, or staging fails."""


def normalize_version(raw: str) -> str:
    ver = raw.strip()
    if ver.startswith("v"):
        ver = ver[1:]
    if not re.fullmatch(r"\d+\.\d+\.\d+", ver):
        raise RuntimePrepError(f"Invalid DuckDB version {raw!r}; expected X.Y.Z")
    return ver


def detect_host_platform() -> dict[str, str]:
    system = platform.system().lower()
    machine = platform.machine().lower()

    os_prefix = {"linux": "linux", "darwin": "osx"}.get(system)
    if os_prefix is None:
        raise RuntimePrepError(
            f"Unsupported host OS {platform.system()!r}; expected Linux or macOS (Darwin)"
        )

    arch_map = {
        "aarch64": "arm64",
        "arm64": "arm64",
        "x86_64": "amd64",
        "amd64": "amd64",
    }
    arch = arch_map.get(machine)
    if arch is None:
        raise RuntimePrepError(
            f"Unsupported host architecture {platform.machine()!r}; expected arm64/aarch64 or amd64/x86_64"
        )

    duckdb_platform = f"{os_prefix}_{arch}"
    rust_targets = {
        "linux_arm64": "aarch64-unknown-linux-gnu",
        "linux_amd64": "x86_64-unknown-linux-gnu",
        "osx_arm64": "aarch64-apple-darwin",
        "osx_amd64": "x86_64-apple-darwin",
    }
    rust_target = rust_targets[duckdb_platform]
    return {
        "os": system,
        "machine": machine,
        "arch": arch,
        "duckdb_platform": duckdb_platform,
        "rust_target": rust_target,
        "release": platform.release(),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sha256(value: str, label: str) -> str:
    if not isinstance(value, str) or not HEX_SHA256_RE.fullmatch(value):
        raise RuntimePrepError(f"Invalid SHA256 pin for {label}: {value!r}")
    return value


def validate_url(url: str, label: str) -> str:
    if not isinstance(url, str) or not url.startswith(ALLOWED_URL_PREFIXES):
        raise RuntimePrepError(
            f"Disallowed archive URL for {label}: {url!r}"
        )
    return url


def fetch_verified_archive(
    url: str,
    expected_sha256: str,
    dest_path: Path,
    label: str,
    skip_download: bool,
) -> Path:
    validate_url(url, label)
    validate_sha256(expected_sha256, label)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.is_file():
        actual = sha256_file(dest_path)
        if actual != expected_sha256:
            raise RuntimePrepError(
                f"SHA256 mismatch for cached {label} ({dest_path}): "
                f"expected {expected_sha256}, got {actual}. "
                f"Inspect and remove the corrupted file before retrying."
            )
        return dest_path

    if skip_download:
        raise RuntimePrepError(
            f"Cached {label} not found at {dest_path} and --skip-download was set"
        )

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.", suffix=".tmp", dir=dest_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "zarrzuela-prepare-runtime/1.0"}
        )
        digest = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
            if resp.status != 200:
                raise RuntimePrepError(
                    f"Unexpected HTTP status {resp.status} downloading {label} from {url}"
                )
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise RuntimePrepError(
                f"SHA256 mismatch downloading {label} from {url}: "
                f"expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp_path, dest_path)
        return dest_path
    except urllib.error.URLError as exc:
        raise RuntimePrepError(f"Failed to download {label} from {url}: {exc}") from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _check_safe_relative_path(raw_name: str, label: str) -> PurePosixPath:
    rel = PurePosixPath(raw_name)
    if rel.is_absolute():
        raise RuntimePrepError(f"Absolute path in {label} archive: {raw_name!r}")
    if ".." in rel.parts:
        raise RuntimePrepError(f"Path traversal in {label} archive: {raw_name!r}")
    return rel


def safe_extract_tar_gz(archive_path: Path, dest_dir: Path, label: str) -> list[str]:
    """Extract a .tar.gz safely, rejecting absolute paths, traversal, and escaping links."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    top_levels: set[str] = set()

    with tarfile.open(archive_path, mode="r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            if member.name in ("", "."):
                continue
            # PAX global headers are metadata only, not filesystem entries.
            if member.type in (tarfile.XGLTYPE, tarfile.XHDTYPE):
                continue
            rel = _check_safe_relative_path(member.name, label)
            if not rel.parts:
                continue
            top_levels.add(rel.parts[0])
            target_path = (dest_resolved / Path(*rel.parts)).resolve(strict=False)
            if target_path != dest_resolved and dest_resolved not in target_path.parents:
                raise RuntimePrepError(
                    f"Archive member escapes destination in {label}: {member.name!r}"
                )
            if member.isdev() or member.isfifo():
                raise RuntimePrepError(
                    f"Disallowed special file in {label} archive: {member.name!r}"
                )
            if member.issym():
                link_target = PurePosixPath(member.linkname)
                if link_target.is_absolute():
                    raise RuntimePrepError(
                        f"Absolute symlink in {label} archive: {member.name!r} -> {member.linkname!r}"
                    )
                link_resolved = (target_path.parent / Path(*link_target.parts)).resolve(strict=False)
                if link_resolved != dest_resolved and dest_resolved not in link_resolved.parents:
                    raise RuntimePrepError(
                        f"Escaping symlink in {label} archive: {member.name!r} -> {member.linkname!r}"
                    )
            elif member.islnk():
                link_rel = _check_safe_relative_path(member.linkname, label)
                link_resolved = (dest_resolved / Path(*link_rel.parts)).resolve(strict=False)
                if link_resolved != dest_resolved and dest_resolved not in link_resolved.parents:
                    raise RuntimePrepError(
                        f"Escaping hardlink in {label} archive: {member.name!r} -> {member.linkname!r}"
                    )

        # Extract manually after validation so Python version differences in filter= never surprise us.
        for member in members:
            if member.name in ("", ".") or member.type in (tarfile.XGLTYPE, tarfile.XHDTYPE):
                continue
            rel = PurePosixPath(member.name)
            out_path = dest_resolved / Path(*rel.parts)
            if member.isdir():
                out_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimePrepError(f"Failed to read file member {member.name!r} in {label}")
                with src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                mode = stat.S_IMODE(member.mode) & 0o777
                os.chmod(out_path, mode or 0o644)
            elif member.issym():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.is_symlink() or out_path.exists():
                    out_path.unlink()
                os.symlink(member.linkname, out_path)
            elif member.islnk():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.exists():
                    out_path.unlink()
                link_src = dest_resolved / Path(*PurePosixPath(member.linkname).parts)
                os.link(link_src, out_path)

    return sorted(top_levels)


def replace_dir(src: Path, dst: Path) -> None:
    """Replace dst directory with src directory via rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if dst.exists() or dst.is_symlink():
        backup = dst.parent / f".{dst.name}.old.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        dst.rename(backup)
    try:
        src.rename(dst)
    except Exception:
        if backup is not None and backup.exists() and not dst.exists():
            backup.rename(dst)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)


def stage_source_tree(
    archive_path: Path,
    target_dir: Path,
    expected_top_dir: str,
    label: str,
) -> None:
    """Extract a GitHub commit archive and verify its exact commit-named root folder."""
    tmp_root = Path(
        tempfile.mkdtemp(prefix=f".stage-{target_dir.name}-", dir=target_dir.parent)
    )
    try:
        top_levels = safe_extract_tar_gz(archive_path, tmp_root, label)
        if top_levels != [expected_top_dir]:
            raise RuntimePrepError(
                f"Unexpected top-level directory in {label} archive: "
                f"expected [{expected_top_dir!r}], got {top_levels!r}"
            )
        extracted_root = tmp_root / expected_top_dir
        if not extracted_root.is_dir():
            raise RuntimePrepError(
                f"Expected directory missing after extracting {label}: {extracted_root}"
            )
        replace_dir(extracted_root, target_dir)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def stage_cli_binary(
    archive_path: Path,
    dest_binary: Path,
    label: str,
) -> str:
    """Extract the duckdb CLI executable from a release tarball and return its SHA256."""
    dest_binary.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(
        tempfile.mkdtemp(prefix=".stage-cli-", dir=dest_binary.parent)
    )
    try:
        safe_extract_tar_gz(archive_path, tmp_root, label)
        candidates = [
            p for p in tmp_root.rglob("duckdb")
            if p.is_file() and not p.is_symlink()
        ]
        if len(candidates) != 1:
            raise RuntimePrepError(
                f"Expected exactly 1 'duckdb' binary in {label}, found {len(candidates)}: "
                f"{[str(p.relative_to(tmp_root)) for p in candidates]}"
            )
        src_bin = candidates[0]
        os.chmod(src_bin, 0o755)
        tmp_dest = dest_binary.parent / f".duckdb.tmp.{os.getpid()}"
        shutil.copy2(src_bin, tmp_dest)
        os.chmod(tmp_dest, 0o755)
        os.replace(tmp_dest, dest_binary)
        return sha256_file(dest_binary)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def update_cli_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(target_path, start=link_path.parent)
    if link_path.is_symlink():
        if os.readlink(link_path) == rel_target:
            return
        link_path.unlink()
    elif link_path.exists():
        link_path.unlink()
    os.symlink(rel_target, link_path)


def verify_cli_version(
    cli_path: Path,
    expected_tag: str,
    expected_commit: str,
) -> str:
    try:
        proc = subprocess.run(
            [str(cli_path), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except OSError as exc:
        raise RuntimePrepError(f"Failed to execute DuckDB CLI at {cli_path}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimePrepError(f"DuckDB CLI --version timed out at {cli_path}") from exc

    output = (proc.stdout or proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimePrepError(
            f"DuckDB CLI {cli_path} --version exited with {proc.returncode}: {output!r}"
        )

    ver_match = VERSION_TOKEN_RE.search(output)
    if not ver_match or ver_match.group(1) != expected_tag:
        raise RuntimePrepError(
            f"DuckDB CLI version mismatch at {cli_path}: "
            f"expected {expected_tag!r}, got {output!r}"
        )

    hash_match = SHORT_HASH_RE.search(output)
    if hash_match:
        cli_hash = hash_match.group(1)
        if not expected_commit.startswith(cli_hash):
            raise RuntimePrepError(
                f"DuckDB CLI commit mismatch at {cli_path}: "
                f"expected prefix of {expected_commit}, got {cli_hash!r} in {output!r}"
            )
    return output


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimePrepError(f"Unable to read manifest {manifest_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimePrepError(f"Invalid JSON in manifest {manifest_path}: {exc}") from exc

    if data.get("schema_version") != 1:
        raise RuntimePrepError(
            f"Unsupported manifest schema_version: {data.get('schema_version')!r}"
        )
    return data


def is_staged_manifest_valid(
    staged_manifest_path: Path,
    expected_record: dict[str, Any],
    source_dir: Path,
    ci_tools_dir: Path,
    cli_binary: Path,
) -> bool:
    if not (
        staged_manifest_path.is_file()
        and source_dir.is_dir()
        and ci_tools_dir.is_dir()
        and cli_binary.is_file()
    ):
        return False
    try:
        existing = json.loads(staged_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    keys_to_match = (
        "schema_version",
        "version",
        "tag",
        "version_directory",
        "platform",
        "rust_target",
        "target_triple",
        "abi",
        "source_commit",
        "source_archive_sha256",
        "extension_ci_tools_commit",
        "extension_ci_tools_archive_sha256",
        "cli_archive_sha256",
    )
    for key in keys_to_match:
        if existing.get(key) != expected_record.get(key):
            return False

    expected_cli_sha = existing.get("cli_binary_sha256")
    if not isinstance(expected_cli_sha, str) or not HEX_SHA256_RE.fullmatch(expected_cli_sha):
        return False
    if sha256_file(cli_binary) != expected_cli_sha:
        return False

    return True


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def prepare_runtime(
    version: str,
    requested_platform: str | None,
    manifest_path: Path,
    cache_dir: Path,
    runtime_root: Path,
    skip_download: bool,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    host = detect_host_platform()

    platform_key = requested_platform or host["duckdb_platform"]
    if platform_key not in manifest.get("platforms", {}):
        supported = ", ".join(sorted(manifest.get("platforms", {})))
        raise RuntimePrepError(
            f"Unknown platform {platform_key!r}; supported platforms: {supported}"
        )

    if platform_key != host["duckdb_platform"]:
        raise RuntimePrepError(
            f"Host identity mismatch: requested platform {platform_key!r}, "
            f"but detected host is {host['duckdb_platform']!r} "
            f"(os={host['os']}, machine={host['machine']})"
        )

    platform_meta = manifest["platforms"][platform_key]
    if platform_meta.get("os") != host["os"] or platform_meta.get("arch") != host["arch"]:
        raise RuntimePrepError(
            f"Platform metadata mismatch for {platform_key!r}: manifest={platform_meta}, host={host}"
        )

    runtimes = manifest.get("runtimes", {})
    if version not in runtimes:
        supported = ", ".join(sorted(runtimes))
        raise RuntimePrepError(
            f"Unsupported DuckDB version {version!r}; supported versions: {supported}"
        )

    rt = runtimes[version]
    if platform_key not in rt.get("platforms", {}):
        raise RuntimePrepError(
            f"DuckDB {version} has no pinned CLI archive for platform {platform_key!r}"
        )
    plat_rt = rt["platforms"][platform_key]
    ci_tools = manifest["extension_ci_tools"]

    source_commit = rt["source_commit"]
    ci_commit = ci_tools["commit"]
    expected_tag = rt["tag"]

    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise RuntimePrepError(f"Invalid DuckDB source commit pin: {source_commit!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", ci_commit):
        raise RuntimePrepError(f"Invalid extension-ci-tools commit pin: {ci_commit!r}")
    if expected_tag != f"v{version}":
        raise RuntimePrepError(
            f"Manifest tag {expected_tag!r} does not match version {version!r}"
        )

    runtime_dir = runtime_root / version
    source_dir = runtime_dir / "duckdb"
    ci_tools_dir = runtime_dir / "extension-ci-tools"
    cli_binary = runtime_dir / platform_key / "duckdb"
    cli_link = runtime_dir / "bin" / "duckdb"
    staged_manifest_path = runtime_dir / "runtime-manifest.json"

    expected_record: dict[str, Any] = {
        "schema_version": manifest["schema_version"],
        "version": version,
        "tag": expected_tag,
        "version_directory": rt["version_directory"],
        "platform": platform_key,
        "rust_target": plat_rt["rust_target"],
        "target_triple": plat_rt["target_triple"],
        "abi": rt["abi"],
        "source_commit": source_commit,
        "source_archive_sha256": validate_sha256(rt["source_archive_sha256"], f"duckdb {version} source"),
        "extension_ci_tools_commit": ci_commit,
        "extension_ci_tools_archive_sha256": validate_sha256(
            ci_tools["archive_sha256"], "extension-ci-tools"
        ),
        "cli_archive_sha256": validate_sha256(
            plat_rt["cli_archive_sha256"], f"duckdb {version} CLI ({platform_key})"
        ),
    }

    already_staged = is_staged_manifest_valid(
        staged_manifest_path, expected_record, source_dir, ci_tools_dir, cli_binary
    )

    if already_staged:
        cli_sha256 = sha256_file(cli_binary)
        update_cli_symlink(cli_link, cli_binary)
        cli_version_output = verify_cli_version(cli_binary, expected_tag, source_commit)
        status = "reused"
    else:
        runtime_dir.mkdir(parents=True, exist_ok=True)
        src_archive = fetch_verified_archive(
            rt["source_archive_url"],
            expected_record["source_archive_sha256"],
            cache_dir / f"duckdb-src-v{version}-{source_commit[:12]}.tar.gz",
            f"DuckDB {version} source",
            skip_download,
        )
        ci_archive = fetch_verified_archive(
            ci_tools["archive_url"],
            expected_record["extension_ci_tools_archive_sha256"],
            cache_dir / f"extension-ci-tools-{ci_commit[:12]}.tar.gz",
            "extension-ci-tools",
            skip_download,
        )
        cli_archive = fetch_verified_archive(
            plat_rt["cli_archive_url"],
            expected_record["cli_archive_sha256"],
            cache_dir / f"duckdb-cli-v{version}-{platform_key}.tar.gz",
            f"DuckDB {version} CLI ({platform_key})",
            skip_download,
        )

        stage_source_tree(
            src_archive, source_dir, f"duckdb-{source_commit}", f"DuckDB {version} source"
        )
        stage_source_tree(
            ci_archive,
            ci_tools_dir,
            f"extension-ci-tools-{ci_commit}",
            "extension-ci-tools",
        )
        cli_sha256 = stage_cli_binary(
            cli_archive, cli_binary, f"DuckDB {version} CLI ({platform_key})"
        )
        update_cli_symlink(cli_link, cli_binary)
        cli_version_output = verify_cli_version(cli_binary, expected_tag, source_commit)
        status = "staged"

    record = {
        **expected_record,
        "host": host,
        "status": status,
        "runtime_dir": str(runtime_dir),
        "source_dir": str(source_dir),
        "extension_ci_tools_dir": str(ci_tools_dir),
        "cli_binary_path": str(cli_binary),
        "cli_link_path": str(cli_link),
        "cli_binary_sha256": cli_sha256,
        "cli_version_output": cli_version_output,
    }
    write_json_atomic(staged_manifest_path, record)
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage and verify pinned DuckDB source, extension-ci-tools, and CLI."
    )
    parser.add_argument(
        "--version",
        required=True,
        help="DuckDB version to prepare (e.g. 2.0.0 or 2.0.1).",
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="Expected DuckDB platform tag (e.g. linux_arm64 or linux_amd64). Defaults to host.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to duckdb-runtimes.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for verified downloaded archives.",
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=DEFAULT_RUNTIME_ROOT,
        help="Root directory for isolated staged runtimes.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Fail instead of downloading if an archive is missing from --cache-dir.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print the verified runtime manifest record as JSON to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        version = normalize_version(args.version)
        record = prepare_runtime(
            version=version,
            requested_platform=args.platform,
            manifest_path=args.manifest.resolve(),
            cache_dir=args.cache_dir.resolve(),
            runtime_root=args.runtime_root.resolve(),
            skip_download=args.skip_download,
        )
    except RuntimePrepError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.emit_json:
        print(json.dumps(record, indent=2))
    else:
        print(
            f"[{record['status']}] DuckDB {record['version']} ({record['platform']}, "
            f"{record['target_triple']})"
        )
        print(f"  source:     {record['source_dir']} ({record['source_commit']})")
        print(
            f"  ci-tools:   {record['extension_ci_tools_dir']} "
            f"({record['extension_ci_tools_commit']})"
        )
        print(f"  cli:        {record['cli_binary_path']} -> {record['cli_version_output']}")
        print(f"  manifest:   {Path(record['runtime_dir']) / 'runtime-manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
