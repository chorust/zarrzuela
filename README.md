# Zarrzuela

**Chunk-aware Zarr scans for DuckDB 2.0, powered by Rust.**

Zarrzuela is a standalone, read-only DuckDB 2.0 CPP ABI extension (Rust 1.100.0 edition 2024 core + C++17 host layer) that groups paired point requests and spatial regions into minimal physical reads and decodes before expanding rows. Its initial workloads are ARCO ERA5 hourly global fields and WeatherNext 3 (WN3) indexed forecast statistics, alongside direct local and `gs://` Zarr v2/v3 numeric arrays.

- **Zero test controls in release builds**: no `zarrzuela_test_*` hooks.
- **Independent of OmO**: no runtime dependency on OmO or a hosted catalog service.

## Quick start

Install an exact DuckDB CLI version from [DuckDB Releases](https://github.com/duckdb/duckdb/releases). Zarrzuela uses DuckDB's C++ ABI: builds for `2.0.0` and `2.0.1` are not interchangeable.

| OS | CPU | DuckDB platforms | DuckDB releases |
| --- | --- | --- | --- |
| Linux | x86-64, ARM64 | `linux_amd64`, `linux_arm64` | `2.0.0`, `2.0.1` |
| macOS | Intel, Apple Silicon | `osx_amd64`, `osx_arm64` | `2.0.0`, `2.0.1` |

No source checkout, compiler, test data, or cloud credentials required:

```bash
curl -fL -o install-zarrzuela.sh \
  https://raw.githubusercontent.com/chorust/zarrzuela/main/scripts/install.sh
# Review the downloaded script before running it.
bash install-zarrzuela.sh --release v0.1.1 --duckdb "$(command -v duckdb)" --prefix ./extensions

duckdb -init /dev/null -unsigned -batch -bail -c "
  LOAD './extensions/zarrzuela.duckdb_extension';
  SELECT collection_id, asset_id FROM zarrzuela_catalog() ORDER BY 1, 2;"
```

Expect `era5 / arco-hourly` and `weathernext3 / canonical-statistics`. The installer queries the CLI for its version and platform, then verifies the matching archive against `ARCHIVE_SHA256SUMS.txt`. To install manually, download the same archive and checksum from [GitHub Releases](https://github.com/chorust/zarrzuela/releases), verify the checksum, unpack it, and `LOAD` the full path to `zarrzuela.duckdb_extension`. Omit `--prefix` to install under `${XDG_DATA_HOME:-$HOME/.local/share}/zarrzuela/<duckdb-version>/<platform>`.

The release binaries are **unsigned**. `-unsigned` relaxes signature verification for that DuckDB process; use it only to load extensions you trust. It does not bypass the DuckDB version/platform check. DuckDB 1.x, other patches, and other platforms have no published binaries.

## Real-data examples

| Example | What it does | Access |
| --- | --- | --- |
| [`examples/era5.sql`](examples/era5.sql) | Computes daily station temperatures for Xi'an and Lanzhou and summarizes an hourly regional field. | Public ARCO ERA5; no credentials. |
| [`examples/weathernext3.sql`](examples/weathernext3.sql) | Reads 24 forecast leads at two sites and summarizes a lead-24 regional field. | [WeatherNext 3 approval](https://developers.google.com/weathernext/guides/access-forecast) and authorized-user ADC. |

Download either SQL file (or use it from a checkout) and run it after loading the extension. For example:

```bash
duckdb -init /dev/null -unsigned -batch -bail \
  -cmd "LOAD './extensions/zarrzuela.duckdb_extension';" < era5.sql
```

`locations` accepts paired `[longitude, latitude]` coordinates; `bbox` is `[west, south, east, north]`. Both scripts report temperatures in °C and show scan strategy, requests, bytes, and decodes. WN3 requires a published initialization/horizon; change `init_time` in both queries if the example cycle is no longer available. Configure ADC with `gcloud auth application-default login` for an approved Google account or set `GOOGLE_APPLICATION_CREDENTIALS` to an existing approved authorized-user ADC JSON file.

## Benchmarks

Measured on `Linux 6.17 (linux_arm64, 20 CPUs)` with DuckDB `2.0.1`, Community `zarr v0.2.2`, `xarray 2026.12.0`, `dask 2026.11.0`, and `zarr 3.5.0` (fresh process per iteration; full tables, caveats, and commands in [`benchmarks/README.md`](benchmarks/README.md)):

### Local Zarr v2 / sharded v3 (`--profile local --iterations 3`, NumPy parity verified)

| Workload (`cold`) | Zarrzuela Wall / RSS | Community `zarr` Wall / RSS | `xarray + zarr` Wall / RSS | `xarray + dask` Wall / RSS |
| --- | --- | --- | --- | --- |
| `single_station_timeseries` (180 rows) | **44.0 ms** / 73.4 MiB | 525.5 ms / 55.1 MiB | 351.1 ms / 94.5 MiB | 579.6 ms / 110.5 MiB |
| `paired_100_stations` (2,400 rows) | **35.2 ms** / 58.7 MiB | 593.0 ms / 78.9 MiB | 316.2 ms / 94.3 MiB | 391.5 ms / 102.8 MiB |
| `regional_box` (14,400 rows) | **40.4 ms** / 57.6 MiB | 528.6 ms / 55.3 MiB | 310.5 ms / 93.7 MiB | 390.4 ms / 101.2 MiB |
| `global_single_field` (16,200 rows) | **36.7 ms** / 53.8 MiB | 325.9 ms / 53.2 MiB | 281.9 ms / 91.4 MiB | 338.3 ms / 97.8 MiB |
| `wn3_forecast` (2,400 rows) | **40.9 ms** / 57.7 MiB | 113.0 ms / 65.8 MiB | 344.8 ms / 95.2 MiB | 369.2 ms / 102.9 MiB |

### Online public ARCO ERA5 (`--profile online-era5 --era5-hours 4 --iterations 1`, `cold`)

| Workload (`cold`) | Zarrzuela Wall / Req / RSS | `xarray + zarr` Wall / RSS | `xarray + dask` Wall / RSS |
| --- | --- | --- | --- |
| `single_station_timeseries` (4 rows) | **2,556.4 ms** / 14 / 74.1 MiB | 5,560.0 ms / 196.1 MiB | 37,817.3 ms / 17,156.1 MiB |
| `paired_100_stations` (400 rows) | **2,858.9 ms** / 14 / 79.2 MiB | 3,712.6 ms / 208.6 MiB | 38,271.7 ms / 17,156.5 MiB |
| `regional_box` (6,400 rows) | **2,572.8 ms** / 14 / 74.2 MiB | 3,505.9 ms / 197.2 MiB | 39,248.0 ms / 17,156.2 MiB |
| `global_single_field` (1,038,240 rows) | **2,714.5 ms** / 7 / 74.4 MiB | 3,179.5 ms / 197.8 MiB | 37,982.0 ms / 17,156.6 MiB |

Community `zarr` is `unsupported` on direct `gs://` ARCO ERA5 Blosc partial-range scans; `xarray + dask` (`chunks={}`) consumes ~17.2 GiB RSS constructing the full ARCO ERA5 time-axis task graph. See [`benchmarks/README.md`](benchmarks/README.md) for WeatherNext 3 cold/warm cache measurements and reproduction scripts.

## SQL surface

Loading the extension registers four native table functions (without registering bare `read_zarr` or intercepting `.zarr` paths):

| Function | Purpose |
| --- | --- |
| `zarrzuela_catalog(catalog := path)` | Lists assets from the embedded STAC 1.1 catalog (or a local STAC root) with zero remote opens. Returns `collection_id`, `title`, `description`, `asset_id`, `href`, `media_type`, `access_description`, `extent_json`. |
| `zarrzuela_scan(source, array_path, ...)` | Read-only scan of a local path, `gs://` root, or `collection:<id>`. Accepts 15 optional named parameters: `catalog`, `asset`, `slices`, `point_axes`, `points`, `locations`, `bbox`, `time_range`, `level`, `allow_preliminary`, `init_time`, `lead_range`, `memory_bytes` (default `268435456`), `objective` (`'auto'` or `'bandwidth'`), and `version_manifest`. |
| `zarrzuela_plan(source, array_path, ..., projection := [...])` | Metadata-only preview returning one row per candidate/strategy (`asset_id`, `strategy`, `reason`, `eligible`, `selected`, `uncertain`, `estimated_ms`, `requests`, `wire_bytes`, `decoded_bytes`, `peak_bytes`, `preview_requests`, `preview_bytes`, `objective`, `profile_json`, `decision_reason`) with zero measurement-object reads. |
| `zarrzuela_reports()` | Returns the executing connection's most recent 16 terminal scans (newest first) with `execution_id`, `status`, `asset_id`, `strategy`, `versions_json`, `error_code`, disjoint byte categories (`metadata_bytes`, `index_bytes`, `payload_bytes`, `extra_bytes`, `failed_bytes`), overlapping `measurement_wire_bytes` subtotal, per-layer cache residency/hits/misses (`metadata`, `coordinate`, `index`, `compressed`, `decoded`), `decoded_bytes`, `unique_decodes`, `peak_bytes`, timings, `objective`, `profile_json`, `decision_reason`, and `manifest_json` (complete scans only). |

An optional, non-destructive macro installer at [`sql/install.sql`](sql/install.sql) creates `zarrzuela.read_zarr(...)` forwarding all 15 named parameters to `zarrzuela_scan` without overwriting existing objects. Native functions work without installing the macro (including in read-only databases) and coexist with the community `zarr` extension in both load orders.

```sql
LOAD './build/2.0.0/zarrzuela.duckdb_extension';

-- Offline discovery (zero remote requests)
SELECT collection_id, asset_id, href FROM zarrzuela_catalog() ORDER BY 1, 2;

-- Direct paired-point scan preserving duplicate station IDs
SELECT point_id, count(*) AS positions, sum(value) AS total
FROM zarrzuela_scan(
    'build/fixtures/grid.zarr', 'temperature',
    slices := MAP {'time': [0, 24]},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]]
)
GROUP BY point_id ORDER BY point_id;

-- Connection-local telemetry for the completed scan
SELECT execution_id, status, unique_decodes, measurement_wire_bytes, elapsed_ms
FROM zarrzuela_reports() LIMIT 1;
```

See the full [SQL contract](specs/001-query-zarr-catalog/contracts/sql.md) and [host contract](specs/001-query-zarr-catalog/contracts/host.md).

## Security and credential policy

- **Bind + execution recheck**: [`src/access.cpp`](src/access.cpp) enforces DuckDB's `enable_external_access`, `allowed_paths`, `allowed_directories`, and `disabled_filesystems` (`LocalFileSystem`, `GCSFileSystem`/`HTTPFileSystem`/`httpfs`, `*`) at both bind and execution time (including prepared-statement re-execution). Only `VirtualFileSystem` / `OpenerFileSystem - VirtualFileSystem` are allowed; custom DuckDB filesystems fail closed.
- **Credential-bearing URIs**: rejected before open without echoing secrets.
- **WeatherNext 3 ADC**: [`crates/zarrzuela-core/src/store/auth.rs`](crates/zarrzuela-core/src/store/auth.rs) uses Google authorized-user ADC pinned to `https://oauth2.googleapis.com/token`, `https://oauth2.googleapis.com/tokeninfo`, and `storage.googleapis.com`, performs at most one token refresh on `401`, revokes cached scopes on `403` or principal change, and redacts secrets/tokens/paths from catalogs, errors, reports, and manifests. WeatherNext 3 [requires data access approval](https://developers.google.com/weathernext/guides/access-forecast).

## Build and test

Pinned runtimes live in [`scripts/duckdb-runtimes.json`](scripts/duckdb-runtimes.json). Build and run offline suites from the repository root:

```bash
make release DUCKDB_VERSION=2.0.0
make test-offline DUCKDB_VERSION=2.0.0
make release DUCKDB_VERSION=2.0.1
make test-offline DUCKDB_VERSION=2.0.1
cargo test --workspace
```

See [`specs/001-query-zarr-catalog/quickstart.md`](specs/001-query-zarr-catalog/quickstart.md) for `make test-build`, `make test-controls-offline`, `test/integration/compare.py`, `test/integration/cache_protocol.py`, and online profiles.

## Verification status and unsupported scope

- **v0.1.0**: the [release's acceptance run](https://github.com/chorust/zarrzuela/actions/runs/52485215120) validated all eight DuckDB/runtime combinations, including offline tests and live ERA5 and WeatherNext 3 gates. The separate [tag-triggered run](https://github.com/chorust/zarrzuela/actions/runs/52494455552) did not package: both `osx_arm64` jobs were cancelled. The published assets came from the successful acceptance run.
- **Live measurements**: see [ERA5 byte-range and WeatherNext 3 gate results](docs/design.md#verification-status-and-measurements). These are correctness and performance gates for Zarrzuela, not comparisons with other readers.
- **Explicitly unsupported**: writes, live catalog hosting, DuckDB 1.x, unverified alternate cloud providers (e.g., S3/Icechunk), custom DuckDB `FileSystem` plugins, unsupported codecs/layouts, unpublished/incomplete forecast groups (fail closed with `unavailable`), and silent fallback from pinned manifests.

## Documentation

- [Design, architecture, and benchmark notes](docs/design.md)
- [Validation guide and commands](specs/001-query-zarr-catalog/quickstart.md)
- [SQL contract](specs/001-query-zarr-catalog/contracts/sql.md) · [Host contract](specs/001-query-zarr-catalog/contracts/host.md)
- [Apache License 2.0](LICENSE)

The name combines **Zarr** and *zarzuela*, a Spanish musical theatre form, in the spirit of [Chorust](https://github.com/chorust)'s musical project names.
