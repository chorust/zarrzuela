#!/usr/bin/env python3
"""Build the downloadable release assets from verified CI packages."""

import argparse
import gzip
import hashlib
import json
import pathlib
import tarfile


EXTENSION = "zarrzuela.duckdb_extension"
PACKAGE_FILES = {EXTENSION, "metadata.json", "install.sql", "LICENSE", "SHA256SUMS"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_sums(path, checksums):
    path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in checksums.items()),
        encoding="utf-8",
    )


def archive_package(path, package, root):
    with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            directory = tarfile.TarInfo(root + "/")
            directory.type = tarfile.DIRTYPE
            directory.mode = 0o755
            tar.addfile(directory)
            for name in sorted(PACKAGE_FILES):
                member = package / name
                info = tarfile.TarInfo(f"{root}/{name}")
                info.mode = 0o755 if name == EXTENSION else 0o644
                info.size = member.stat().st_size
                with member.open("rb") as stream:
                    tar.addfile(info, stream)


def assemble(raw, output, version, matrix):
    targets = {(row["duckdb_version"], row["duckdb_platform"]) for row in matrix["include"]}
    packages = {f"zarrzuela-{db}-{platform}" for db, platform in targets}
    if len(targets) != len(matrix["include"]) or {path.name for path in raw.iterdir()} != packages:
        raise SystemExit("Staged artifact directories do not match the release matrix")

    output.mkdir()
    archives, checksums, metadata = {}, {}, []
    for db, platform in sorted(targets):
        root = f"{db}/{platform}"
        package = raw / f"zarrzuela-{db}-{platform}"
        if {path.name for path in package.iterdir()} != PACKAGE_FILES or any(
            not path.is_file() or path.is_symlink() for path in package.iterdir()
        ):
            raise SystemExit(f"Unexpected staged files in {package}")
        entries = {name: sha256(package / name) for name in sorted(PACKAGE_FILES - {"SHA256SUMS"})}
        expected_sums = "".join(f"{digest}  {name}\n" for name, digest in entries.items())
        if (package / "SHA256SUMS").read_text(encoding="utf-8") != expected_sums:
            raise SystemExit(f"Package checksum mismatch in {package}")
        meta = json.loads((package / "metadata.json").read_text(encoding="utf-8"))
        expected_meta = {
            "extension": "zarrzuela",
            "extension_version": version,
            "duckdb_version": db,
            "platform": platform,
            "test_controls": False,
            "artifact": EXTENSION,
            "artifact_size_bytes": (package / EXTENSION).stat().st_size,
            "artifact_sha256": entries[EXTENSION],
        }
        if any(meta.get(key) != value for key, value in expected_meta.items()):
            raise SystemExit(f"Package metadata mismatch in {package}")
        metadata.append(meta)
        checksums.update({f"{root}/{name}": digest for name, digest in entries.items()})
        name = f"zarrzuela-{version}-duckdb{db}-{platform}.tar.gz"
        archive_package(output / name, package, root)
        archives[name] = sha256(output / name)

    manifest = {
        "extension": "zarrzuela",
        "extension_version": version,
        "artifact_count": len(metadata),
        "artifacts": metadata,
    }
    (output / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_sums(output / "SHA256SUMS.txt", checksums)
    for name in ("RELEASE_MANIFEST.json", "SHA256SUMS.txt"):
        archives[name] = sha256(output / name)
    write_sums(output / "ARCHIVE_SHA256SUMS.txt", archives)
    archives["ARCHIVE_SHA256SUMS.txt"] = sha256(output / "ARCHIVE_SHA256SUMS.txt")
    return {name: f"sha256:{digest}" for name, digest in archives.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("version")
    parser.add_argument("matrix", help="JSON from the release matrix discovery step")
    args = parser.parse_args()
    print(json.dumps(assemble(args.raw, args.output, args.version, json.loads(args.matrix)), separators=(",", ":")))


if __name__ == "__main__":
    main()
