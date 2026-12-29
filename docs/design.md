# Scan design and implementation notes

Zarrzuela is a read-only Rust scan engine and DuckDB 2.0 CPP ABI extension. It optimizes time to first usable batch and completion time under explicit memory and transfer budgets. Its initial workloads contrast two layouts: ARCO ERA5 hourly global fields in Zarr v2 Blosc chunks and WeatherNext 3 (WN3) forecast statistics in Zarr v3 indexed spatial shards. Both share the same selection compiler, scheduler, authorization scope, cache layers, and cost model.

The [community `zarr` extension](https://duckdb.org/community_extensions/extensions/zarr) supports projection, sharding, and explicit inclusive coordinate bounds. Zarrzuela preserves correlated `(longitude, latitude)` or explicit `(axis, ...)` point tuples, temporal windows, and caller `point_id`s through planning so physical byte ranges are deduplicated and grouped across all points before expanding rows.

## Delivered DuckDB 2.0 host interface

Target runtimes are pinned in [`scripts/duckdb-runtimes.json`](../scripts/duckdb-runtimes.json): DuckDB **2.0.0** (minimum lane, `d54cbbe3df`) and **2.0.1** (latest patch lane, `8d78114e90`). Extensions are built with `EXTENSION_STATIC_BUILD=ON`, `NATIVE_ARCH=FALSE`, `DUCKDB_OPTIMIZATION_PROFILE=NONE`, locked Rust 1.100.0 edition 2024 (`cargo build --locked`), and the DuckDB **CPP ABI** exporting `zarrzuela_duckdb_cpp_init`. Each staged binary carries a 512-byte DuckDB metadata footer encoding `CPP`, extension version `0.1.0`, exact DuckDB tag (`v2.0.0` / `v2.0.1`), exact platform (`linux_arm64` / `linux_amd64`), and metadata version `4`. Release builds disable `ZARRZUELA_TESTING` / `test-controls`, link only standard system libraries (`libc`, `libm`, `libstdc++`, `libgcc_s`, dynamic loader), and export zero `zarrzuela_test_*` symbols or SQL functions.

DuckDB 1.x compatibility is explicitly out of scope.

### Registered SQL surface

Loading the extension registers four native table functions (never bare `read_zarr` or `.zarr` replacement scans):

1. **`zarrzuela_catalog(catalog := path)`** — Reads the embedded STAC 1.1 catalog ([`catalog/catalog.json`](../catalog/catalog.json)) or a local STAC root with zero remote opens. Returns `collection_id`, `title`, `description`, `asset_id`, `href`, `media_type`, `access_description`, `extent_json`. Supports optional trusted `zarrzuela:primary_asset` declarations without granting trust, permissions, or equivalence.
2. **`zarrzuela_scan(source, array_path, ...)`** — Reads a local directory, `gs://` store root, or `collection:<id>`. Supports 15 optional named parameters: `catalog`, `asset`, `slices`, `point_axes`, `points`, `locations`, `bbox`, `time_range`, `level`, `allow_preliminary`, `init_time`, `lead_range`, `memory_bytes` (default 256 MiB / `268435456`), `objective` (`'auto'` or `'bandwidth'`), and `version_manifest`.
3. **`zarrzuela_plan(source, array_path, ..., projection := [...])`** — Projection-aware preview returning one row per candidate and strategy (`asset_id`, `strategy`, `reason`, `eligible`, `selected`, `uncertain`, `estimated_ms`, `requests`, `wire_bytes`, `decoded_bytes`, `peak_bytes`, `preview_requests`, `preview_bytes`, `objective`, `profile_json`, `decision_reason`). Never reads measurement objects. Unresolved incomparable equivalents without an eligible primary return `reason = 'pin_required'`.
4. **`zarrzuela_reports()`** — Connection-local ring buffer of the 16 most recent terminal scans (newest first). Exposes `execution_id`, `status`, `asset_id`, `strategy`, `versions_json`, `error_code`, disjoint byte counters (`metadata_bytes`, `index_bytes`, `payload_bytes`, `extra_bytes`, `failed_bytes`), overlapping `measurement_wire_bytes` subtotal, `decoded_bytes`, `unique_decodes`, `peak_bytes`, `first_batch_ms`, `elapsed_ms`, `objective`, `profile_json`, `decision_reason`, `manifest_json` (complete scans only), and per-layer cache columns (`<layer>_hits`, `<layer>_misses`, `<layer>_resident_before`, `<layer>_enabled`) for `metadata`, `coordinate`, `index`, `compressed`, and `decoded`.

An optional non-destructive installer ([`sql/install.sql`](../sql/install.sql)) creates schema `zarrzuela` and forwarding table macro `zarrzuela.read_zarr(...)` with all 15 named parameters. It does not overwrite existing objects. Both load orders (`zarrzuela -> zarr` and `zarr -> zarrzuela`) are verified against DuckDB 2.0.0 and 2.0.1 with community `zarr v0.2.2`.

```sql
SELECT point_id, valid_time, value
FROM zarrzuela.read_zarr(
    'collection:era5', '2m_temperature',
    time_range := ['2025-01-01T00:00:00Z', '2025-01-02T00:00:00Z'],
    locations := [[108.9, 34.3], [116.4, 39.9]]
);

SELECT point_id, init_time, lead_hours, valid_time, value
FROM zarrzuela.read_zarr(
    'collection:weathernext3', 'res_0p1/temperature_2m_mean',
    asset := 'canonical-statistics',
    init_time := '2026-12-22T00:00:00Z', lead_range := [1, 361],
    locations := [[108.9, 34.3], [116.4, 39.9]]
);
```

## Architecture and separation of concerns

- **Host layer (`src/`, `crates/zarrzuela-ffi/`)**: Owns DuckDB lifecycle, nested argument parsing, host-owned output vectors, lease release on `LIMIT`/error/shutdown, interrupt polling (<= 50 ms wait slices), connection-scoped report retention, and permission enforcement. No C++ exception or Rust panic crosses the versioned private C ABI ([`src/include/zarrzuela_ffi.h`](../src/include/zarrzuela_ffi.h)).
- **Access & credential policy (`src/access.cpp`, `crates/zarrzuela-core/src/store/identity.rs`, `store/auth.rs`)**:
  - Host permissions (`enable_external_access`, `allowed_paths`, `allowed_directories`, `disabled_filesystems` including `LocalFileSystem`, `GCSFileSystem`/`HTTPFileSystem`/`httpfs`, `*`) are evaluated at **both** bind and execution time, protecting prepared statements after policy tightening.
  - Only `VirtualFileSystem` and `OpenerFileSystem - VirtualFileSystem` are accepted; custom DuckDB `FileSystem` implementations fail closed.
  - Traversal (`..`), backslashes, query/fragment delimiters on paths/URIs, unsupported URI schemes, and credential-bearing URIs are rejected before open.
  - WeatherNext 3 uses isolated Google authorized-user ADC pinned to `https://oauth2.googleapis.com/token`, `https://oauth2.googleapis.com/tokeninfo`, and `storage.googleapis.com`. Secrets are zeroized in memory (`Drop`), never printed in `Debug`/`Display`, refreshed at most once on `401`, and revoked on `403` or principal change. Scopes isolate cache and calibration entries across principals and billing contexts.
- **Core engine (`crates/zarrzuela-core/src/`)**:
  - `selection.rs`: compiles zero-based half-open slices and ordered point tuples into lazy spans and grouped ordinals without Cartesian expansion.
  - `products/`: `grid.rs` (periodic longitude normalization, descending axes, lowest-index ties, seam-crossing boxes), `era5.rs` (surface vs pressure levels, UTC labels, final vs `allow_preliminary` ERA5T gating), `weathernext3.rs` (`is_processed`, `max_lead_hours`, statistic retention, `valid_time = init_time + lead_hours`).
  - `codecs/`: full v2/v3 decode via `zarrs` 0.23.14, validated Blosc 1 directory parsing + bounded LZ4 partial-block decode (`blosc.rs`), and indexed Zarr v3 shard directory decoding with CRC32C validation (`shard.rs`). Missing inner chunks vs absent expected shards are distinguished cleanly; `NaN` declared fill values mask to SQL `NULL` while valid finite fill values are preserved.
  - `planner/`: candidate equivalence & primary-asset rules (`candidates.rs`), frozen per-execution bootstrap/EMA calibration profiles (`profile.rs`), wave/bandwidth/CPU/memory cost model (`cost.rs`), ERA5 Blosc prefix/partial/full planner (`era5.rs`), and WN3 directory-sharing/pipelined tile planner (`forecast.rs`).
  - `scheduler.rs`, `cache.rs`, `runtime.rs`: per-origin bounded concurrency (initial 8 slots, backoff on throttling, up to 3 transient retries within 120 s), 64 MiB idle database cache cap, 256 MiB default per-scan working memory budget, disjoint byte counters, and cancellation token propagation.
  - `manifest.rs`: versioned replay manifest envelope export (complete scans only; inner JSON stored in `zarrzuela_reports().manifest_json` so DuckDB `COPY (SELECT manifest_json::JSON AS manifest ...)` produces one `{"manifest": {...}}` envelope), strict pre-bind validation (`invalid_manifest`), exact version pinning across all dependency roles including absence records and cache hits, and fail-closed `source_changed` / `access_denied` errors without falling back to latest.

### Planning and cost model

For each dependent phase, estimated time is `ceil(requests / available_slots) * request_latency + wire_bytes / aggregate_bandwidth`, plus decoded bytes divided by codec throughput and gathered bytes divided by gather throughput. `auto` minimizes estimated completion time; `bandwidth` minimizes transferred bytes. Ties break deterministically by ascending asset ID, bytes, requests, and strategy name. Each preview or execution captures one immutable calibration snapshot (remote bootstrap 50 ms / 100 MiB/s; local bootstrap 0.1 ms / 1 GiB/s; decode 500 MiB/s; gather 2 GiB/s), replacing bootstrap with the arithmetic mean after 4 valid observations and applying `0.75 * prev + 0.25 * sample` thereafter. Previews never mutate calibration profiles.

## First two data sources

### ARCO ERA5 on GCS

`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3` uses Zarr v2 arrays (`2m_temperature`, `temperature`), C-order little-endian float32, Blosc LZ4 with byte shuffle, and `_ARRAY_DIMENSIONS`. Availability is governed by published `valid_time_stop` / `valid_time_stop_era5t` metadata rather than preallocated shape.

#### Direct byte-range probe (reference)

One point at `(latitude_idx, longitude_idx) = (360, 720)`, time index 600000, level index 0 where applicable (HTTP 206 probe outside DuckDB; excludes metadata and HTTP overhead):

| Pinned object | Chunk shape | Blosc blocks | Selected byte interval | Prefix + block (B) | Whole object (B) |
| --- | --- | ---: | --- | ---: | ---: |
| [2m_temperature/600000.0.0](https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/2m_temperature/600000.0.0?generation=1695299076472937) | 1 × 721 × 1440 | 8 | [866717, 1160973) | 298,352 | 2,318,672 |
| [temperature/600000.0.0.0](https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/temperature/600000.0.0.0?generation=1695299351258481) | 1 × 37 × 721 × 1440 | 294 | [850846, 1144420) | 297,670 | 85,420,576 |

### WeatherNext 3 on GCS

`gs://weathernext_3_0_0_statistics/zarr/predictions.zarr` (`res_0p1/temperature_2m_mean`) uses Zarr v3 indexed shards (`1 × 48 × 405 × 360` with `1 × 48 × 45 × 45` inner chunks). `is_processed` and `max_lead_hours` are checked per group for both coordinate and index requests; interim 48-hour runs reject lead 49 and unpublished sibling groups fail with `unavailable` without substitution.

## Verification status and measurements

| Scope | Status | Evidence |
| --- | --- | --- |
| Release binaries (`linux_arm64`, DuckDB `2.0.0` & `2.0.1`) | Verified | Footer (`CPP`, `0.1.0`, `v2.0.0`/`v2.0.1`, `linux_arm64`, format `4`), 5 standard system `DT_NEEDED` libs, zero `RPATH`/`RUNPATH`, exported `zarrzuela_duckdb_cpp_init`, zero `zarrzuela_test_*` exports. |
| Default offline release suite (`run.py --mode offline --profile all`) | Passed on `2.0.0` & `2.0.1` | 7 suites, 64 checks, 0 failed: `direct.test` (37/37), `catalog.test` (22/22), `host.py` (5/5, both community `zarr v0.2.2` load orders on both patches), `storage.py` (2/2), `plans.py` (8/8), `reports.py` (6/6), `replay.py` (11/11). |
| `cache_protocol.py` report/bridge cross-check | Passed on `2.0.0` & `2.0.1` | `zarrzuela_reports() LIMIT 1` matches `zarrzuela_test_last_report()` field-for-field. |
| Matched-selection comparison (`compare.py`, DuckDB `2.0.0` and `2.0.1` with community `zarr v0.2.2`) | Verified offline | `grid_v2_stations_72` (72 rows), `grid_v2_edge_6` (6 rows), `wn3_fixture_stations_50x360` (18,000 rows) reconcile cell-by-cell against `zarr-python` and community `read_zarr`; `grid_v2_packed_72` and `wn3_fixture_map_lead24` explicitly separated as `unsupported`. |
| `test-controls` loopback/ADC/fault suite (`make test-controls-offline`) | Verified on both patches | `storage.py` (14/14), `plans.py` (9/9, zero-measurement preview trace), `reports.py` (7/7, exact 429 failed-body byte reconciliation), `replay.py` (12/12, remote multi-gen replay), and offline `weathernext3.py` (7/7, including controlled ADC 401/403/identity-change matrix). |
| `linux_amd64` release matrix | CI-configured | Automated via [`.github/workflows/release.yml`](../.github/workflows/release.yml) driven by `scripts/duckdb-runtimes.json`. |
| Offline product checks | Passed on both patches | ERA5 checks all 48 station-hours individually, including missingness and pressure labels. A prepared query is repeated after a coordinate change. WN3 checks 18,000 station-hours, valid times and the lead-24 map. |
| Online SC-003 (ERA5) | Passed on both ARM64 patches | Fresh processes matched both pinned generations and point values. Under `bandwidth`, point and field reads used 298,352 and 2,318,672 bytes for surface temperature, 297,670 and 2,338,894 bytes for pressure temperature. Separate `auto` runs transferred the same byte counts. |
| Online SC-004 (WN3) | Passed on both ARM64 patches | 20/20 correct on both `2.0.0` (median `6.065 s`, P95 `7.502 s`, cold first use `15.552 s`) and `2.0.1` (median `6.014 s`, P95 `8.452 s`, cold first use `15.555 s`), `6,461` map cells and `50 × 360` station truth, `6,331,620` measurement/index bytes per attempt (`0` retries, `0` warmup measurement bytes, min `5` metadata hits and `11` coordinate hits). |

### Unsupported cases

- Writes, mutations, or automatic creation of alternate store layouts.
- Live STAC catalog hosting or remote catalog traversal.
- DuckDB 1.x series.
- Unverified cloud providers (S3/Icechunk, Azure) and custom DuckDB `FileSystem` plugins.
- Unsupported codecs/layouts or corrupt frames (fail closed with `unsupported_layout` / `corrupt_data`).
- Unpublished or truncated forecast runs/groups (fail closed with `unavailable` without substitution).
- Replay fallback to latest object generation when a pinned generation is missing or mutated (fail closed with `source_changed`).

### Prior reference evidence from OmO

For historical context only (OmO worker measurements with prewarmed metadata/coordinates, **not** Zarrzuela results): OmO recorded a first-request median of 5.175 s for one station over 48 hours and 1.371 s with metadata/coordinates ready (<= 211,044 bytes). On WN3 0.1° (50 stations, 360 hours, 20 live attempts), raising concurrency from 4 to 8 lowered P50 from 12.290 s to 6.776 s with merging on (6.832 s with merging off at concurrency 8).
