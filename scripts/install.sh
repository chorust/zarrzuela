#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash install.sh --release vX.Y.Z [--duckdb PATH] [--prefix DIR] [--asset-dir DIR]

Install the GitHub Release binary for the given DuckDB CLI's exact version and
platform. Defaults: duckdb on PATH; $XDG_DATA_HOME (or $HOME/.local/share) under
zarrzuela/<duckdb-version>/<platform>. Print the installed absolute path.
--asset-dir uses an already downloaded archive and ARCHIVE_SHA256SUMS.txt.
EOF
}

die() { printf 'zarrzuela: %s\n' "$*" >&2; exit 1; }

cli=duckdb
release=
prefix=
asset_dir=
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --release|--duckdb|--prefix|--asset-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
      case "$1" in
        --release) release=$2 ;;
        --duckdb) cli=$2 ;;
        --prefix) prefix=$2 ;;
        --asset-dir) asset_dir=$2 ;;
      esac
      shift 2 ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ "$release" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die 'pass a release tag such as --release v0.1.0'
command -v -- "$cli" >/dev/null || die "DuckDB CLI not found: $cli"

# Ask DuckDB, not uname: an Intel CLI under Rosetta needs osx_amd64.
runtime=$("$cli" -init /dev/null -batch -bail -csv -noheader -c 'SELECT version(); PRAGMA platform;') \
  || die 'could not query the DuckDB version and platform'
version=${runtime%%$'\n'*}
platform=${runtime#*$'\n'}
[[ "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "unsupported DuckDB version: $version"
case "$platform" in
  linux_amd64|linux_arm64|osx_amd64|osx_arm64) ;;
  *) die "unsupported DuckDB platform: $platform" ;;
esac
version=${version#v}
archive="zarrzuela-${release#v}-duckdb${version}-${platform}.tar.gz"
sums=ARCHIVE_SHA256SUMS.txt

work=$(mktemp -d "${TMPDIR:-/tmp}/zarrzuela.XXXXXXXX")
staged=
trap '[[ -z "$staged" ]] || rm -f -- "$staged"; rm -rf -- "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

asset() {
  if [[ -n "$asset_dir" ]]; then
    [[ -f "$asset_dir/$1" ]] || die "missing release asset: $asset_dir/$1"
    printf '%s\n' "$asset_dir/$1"
  else
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
      --retry 2 --connect-timeout 15 --max-time 120 --output "$work/$1" \
      "https://github.com/chorust/zarrzuela/releases/download/$release/$1" || die "cannot download $release/$1"
    printf '%s\n' "$work/$1"
  fi
}

manifest=$(asset "$sums")
expected=$(awk -v archive="$archive" '$2 == archive {print $1}' < "$manifest")
[[ "$expected" =~ ^[a-f0-9]{64}$ ]] || die "$release has no unique SHA-256 for DuckDB $version ($platform)"
archive_path=$(asset "$archive")
if command -v sha256sum >/dev/null; then
  digest=$(sha256sum < "$archive_path")
else
  digest=$(shasum -a 256 < "$archive_path")
fi
[[ "${digest%% *}" == "$expected" ]] || die "SHA-256 mismatch for $archive"

prefix=${prefix:-${XDG_DATA_HOME:-$HOME/.local/share}/zarrzuela/$version/$platform}
mkdir -p -- "$prefix"
prefix=$(CDPATH= cd -- "$prefix" && pwd -P)
target="$prefix/zarrzuela.duckdb_extension"
[[ ! -d "$target" ]] || die "cannot replace directory: $target"
staged=$(mktemp "$prefix/.zarrzuela.XXXXXXXX")
# Stream exactly one file; never extract archive paths into the destination.
tar -xOzf "$archive_path" "$version/$platform/zarrzuela.duckdb_extension" > "$staged"
[[ -s "$staged" ]] || die "empty extension in $archive"
chmod 0755 "$staged"
mv -f -- "$staged" "$target"
staged=
printf '%s\n' "$target"
