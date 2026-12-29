# Zarrzuela

**Chunk-aware Zarr scans for DuckDB 2.0, powered by Rust.**

Zarrzuela is a standalone, read-only DuckDB 2.0 CPP ABI extension (Rust 1.100.0 edition 2024 core + C++17 host layer) that groups paired point requests and spatial regions into minimal physical reads and decodes before expanding rows. Its initial workloads are ARCO ERA5 hourly global fields and WeatherNext 3 (WN3) indexed forecast statistics, alongside direct local and `gs://` Zarr v2/v3 numeric arrays.

- **Targets**: DuckDB **2.0.0** and **2.0.1** (CPP ABI with strict version/platform footer verification, `linux_arm64` verified locally, `linux_amd64` configured in [release CI](.github/workflows/release.yml)). DuckDB 1.x is unsupported.
- **Zero test controls in release builds**: release artifacts under `build/<version>/zarrzuela.duckdb_extension` export only `zarrzuela_duckdb_cpp_init` and the four public SQL table functions (no `zarrzuela_test_*` hooks).
- **Independent of OmO**: no runtime dependency on OmO or a hosted catalog service.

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

- **Verified locally (`linux_arm64`)**: Release binaries on both DuckDB `2.0.0` and `2.0.1` export only the 4 public SQL functions (zero `zarrzuela_test_*` exports), match their pinned CPP footers and minimal system `DT_NEEDED` libraries, and pass all 7 default offline suites (`direct.test` 37/37, `catalog.test` 22/22, `host.py` 5/5 including both community `zarr` load orders on both patches, `storage.py` 2/2, `plans.py` 8/8, `reports.py` 6/6, `replay.py` 11/11 — 64 checks, 0 failed) plus `cache_protocol.py` report/bridge cross-check.
- **Live acceptance** — Both ARM64 patches (`2.0.0` and `2.0.1`) passed both online gates: ERA5 pinned point/field checks (`bandwidth` and `auto`) and the 20-attempt WeatherNext 3 benchmark (`20/20` correct, median `6.065 s` / `6.014 s`, `6,331,620` bytes/attempt, positive cache evidence). See [verification status](docs/design.md#verification-status-and-measurements) for measured results. `linux_amd64` release packaging runs the same gates in CI.
- **Explicitly unsupported**: writes, live catalog hosting, DuckDB 1.x, unverified alternate cloud providers (e.g., S3/Icechunk), custom DuckDB `FileSystem` plugins, unsupported codecs/layouts, unpublished/incomplete forecast groups (fail closed with `unavailable`), and silent fallback from pinned manifests.

## Documentation

- [Design, architecture, and benchmark notes](docs/design.md)
- [Validation guide and commands](specs/001-query-zarr-catalog/quickstart.md)
- [SQL contract](specs/001-query-zarr-catalog/contracts/sql.md) · [Host contract](specs/001-query-zarr-catalog/contracts/host.md)
- [Apache License 2.0](LICENSE)

The name combines **Zarr** and *zarzuela*, a Spanish musical theatre form, in the spirit of [Chorust](https://github.com/chorust)'s musical project names.
