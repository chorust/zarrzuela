# Query validation guide

## Prerequisites

- Rust `1.100.0` (pinned in [`rust-toolchain.toml`](../../rust-toolchain.toml)), C++17 compiler, CMake, Make, and Python 3 with the pinned dependencies in [`test/requirements.txt`](../../test/requirements.txt) (`.venv/bin/python`).
- Run build and test commands from the repository root. To install a published binary without building, follow the [README quick start](../../README.md#quick-start). Use `-unsigned` only for extensions you trust.
- Pinned DuckDB source trees, `extension-ci-tools`, and CLI binaries are defined in [`scripts/duckdb-runtimes.json`](../../scripts/duckdb-runtimes.json) and staged automatically by [`scripts/prepare-runtime.py`](../../scripts/prepare-runtime.py).

## Local catalog discovery (no extension needed)

```sql
SELECT c.json->>'id' AS collection_id, a.key AS asset_id
FROM read_json_objects('catalog/*/collection.json') AS c,
     LATERAL json_each(c.json, '$.assets') AS a
ORDER BY 1, 2;
```

Expect `era5/arco-hourly` and `weathernext3/canonical-statistics` with zero credentials or remote reads.

## Build and offline verification

Build and validate both DuckDB 2.0 patch targets (`2.0.0` and `2.0.1`):

```bash
# Rust unit and integration tests (no DuckDB link required)
cargo test --workspace

# Staged release extensions (no test-controls) + default offline matrix
for version in 2.0.0 2.0.1; do
  make release DUCKDB_VERSION="$version" || exit 1
  make test-offline DUCKDB_VERSION="$version" || exit 1
done
```

`make release` stages `build/<version>/zarrzuela.duckdb_extension` with `ZARRZUELA_TESTING=OFF`, `NATIVE_ARCH=FALSE`, `DUCKDB_OPTIMIZATION_PROFILE=NONE`, and `--locked`.

`make test-offline` invokes [`test/integration/run.py`](../../test/integration/run.py) (`--mode offline --profile all`), generates local fixtures under `build/fixtures/` (`grid.zarr`, `grid_v3.zarr`, `wn3/`), verifies the exact DuckDB CLI version/commit prefix, and executes the 7 default suites: `direct.test`, `catalog.test`, `host.py`, `storage.py`, `plans.py`, `reports.py`, and `replay.py`.

To run a single suite or offline product suite directly:

```bash
.venv/bin/python test/integration/run.py --mode offline --duckdb-version 2.0.0 --profile direct
.venv/bin/python test/integration/run.py --mode offline --duckdb-version 2.0.0 --sql-test test/sql/catalog.test
.venv/bin/python test/integration/era5.py --mode offline --duckdb-version 2.0.0
.venv/bin/python test/integration/weathernext3.py --mode offline --duckdb-version 2.0.0
```

### Opt-in test-controls build and loopback suites

Test-only endpoints, fault injection, and the counter bridge are strictly isolated under `build/test-controls/<version>/zarrzuela.duckdb_extension` and never linked into release binaries:

```bash
# Build isolated test-controls extension
make test-build DUCKDB_VERSION=2.0.0

# Run loopback HTTP/ADC fault, preview trace, byte-accounting, and multi-gen replay suites
make test-controls-offline DUCKDB_VERSION=2.0.0

# Self-test the shared cache-protocol validator
.venv/bin/python test/integration/cache_protocol.py --self-test
```

### Matched-selection comparison harness

Compare Zarrzuela against independent `zarr-python`/NumPy full reads and the DuckDB community `zarr` reader (when installed for the target DuckDB version), cleanly separating `cold`, `metadata_warm`, `data_warm`, `unsupported`, and `unavailable` cases:

```bash
.venv/bin/python test/integration/compare.py --self-test
.venv/bin/python test/integration/compare.py \
  --duckdb-version 2.0.0 \
  --mode offline \
  --profile all \
  --cache-state all \
  --json-report build/reports/compare-2.0.0.json \
  --markdown-report build/reports/compare-2.0.0.md
```

### Interactive SQL smoke check

```sql
LOAD './build/2.0.0/zarrzuela.duckdb_extension';
SELECT collection_id, asset_id FROM zarrzuela_catalog() ORDER BY 1, 2;

SELECT point_id, count(*) AS positions, sum(value) AS total
FROM zarrzuela_scan('build/fixtures/grid.zarr', 'temperature',
    slices := MAP {'time': [0, 24]},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]])
GROUP BY point_id ORDER BY point_id;

SELECT execution_id, status, strategy, unique_decodes, measurement_wire_bytes, elapsed_ms
FROM zarrzuela_reports() LIMIT 1;
```

Expect 24 rows per point before aggregation and equal totals for `point_id` 0 and 2. For the clipped edge window (`time: [0,1)`, `lat: [3,5)`, `lon: [4,7)`), expect exactly 6 cells with the declared missing cell as SQL `NULL`.

To install the optional non-destructive forwarding macro in a writable database:

```sql
.read sql/install.sql
SELECT count(*) FROM zarrzuela.read_zarr('build/fixtures/grid.zarr', 'temperature',
    slices := MAP {'time': [0, 1], 'lat': [3, 5], 'lon': [4, 7]});
```

### Version replay example

Export a completed scan's `manifest_json` (which stores the inner manifest object so `COPY ... AS manifest` wraps it once in `{"manifest": {...}}`) and replay against the exact pinned versions:

```sql
COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports()
      WHERE execution_id = 1 AND status = 'complete' AND manifest_json IS NOT NULL)
TO 'replay.json' (FORMAT JSON, ARRAY false);

SELECT * FROM zarrzuela_scan('build/fixtures/grid.zarr', 'temperature',
    slices := MAP {'time': [0, 24]},
    point_axes := ['lat', 'lon'],
    points := [[1, 2], [3, 4], [1, 2]],
    version_manifest := 'replay.json');
```

See [SQL contract — Version replay](contracts/sql.md#version-replay) for full validation rules.

## Authorized online reference runs

Use public GCS access for ERA5 and approved user ADC for WeatherNext 3. Never commit provider responses, tokens, or truth arrays. Keep network location and resource settings identical across competing strategies.

### Cache protocol

Use a fresh process and in-memory database per attempt with no persistent cache:
- **Cold**: zero prior scans or previews; verify zero pre-bind residency and zero hits across all 5 layers (`metadata`, `coordinate`, `index`, `compressed`, `decoded`).
- **Metadata-only warmup (WN3)**: warm up once in the same process with identical source, selection, and principal, projecting only indices and coordinate labels. Require `measurement_wire_bytes = 0` and zero activity on `index`, `compressed`, and `decoded`. Before the timed scan require positive `metadata` and `coordinate` residency and hits, and zero residency/hits on all three measurement layers.
- Enforce all checks via [`test/integration/cache_protocol.py`](../../test/integration/cache_protocol.py). Missing or inconsistent evidence invalidates the benchmark rather than dropping trials.

### Online workloads

```bash
make test-online DUCKDB_VERSION=2.0.0 PROFILE=era5
make test-online DUCKDB_VERSION=2.0.0 PROFILE=weathernext3 ITERATIONS=20
```

Repeat on `2.0.1`. Pass `RUN_ARGS="--json-report build/reports/<profile>-<version>.json"` with a distinct filename for each run. Each WN3 trial measures wall time from SQL submission through the final result, excluding the warmup and report query. A failed process without a terminal report invalidates the run. Missing credentials or unavailable pinned revisions keep the corresponding online gate open without affecting offline checks.

- **ERA5 (SC-003)**: tests the [two pinned objects](../../docs/design.md#direct-byte-range-probe) at indices `(360, 720)`, time `600000`, and level index `0` where present. Under `objective := 'bandwidth'`, cold point transfers must be <= 20% and full fields <= 110% of the object size. Repeat cold under `objective := 'auto'` and record latency, strategy, bytes, and value parity separately.
- **WN3 (SC-004)**: `res_0p1/temperature_2m_mean`, init `2026-12-22T00:00:00Z`, leads `[1, 361)`, 50 seed-42 stations (`numpy.random.default_rng(42)`: 50 latitudes in `[31.5, 39.5)` then 50 longitudes in `[105.5, 111.5)`, lon-first) plus lead-24 box `[105, 31, 112, 40]` (6,461 cells). Record cold first use separately; across 20 metadata-warm `auto` trials require >= 19 correct completions, nearest-rank median <= 8 s, and <= 8,000,000 measurement+index bytes per success.

## Automated CI release builds

Select `run_online_gates` on a manual run from `main` to rehearse the complete release matrix without publishing. To publish, push a `vX.Y.Z` tag matching `EXTENSION_VERSION` in [`extension_config.cmake`](../../extension_config.cmake). Configure the Actions secret `WEATHERNEXT3_ADC_JSON` with approved authorized-user ADC JSON. The workflow writes it to a temporary file for the WN3 step and removes it on exit. Pull requests run offline without provider credentials.

[Release CI](../../.github/workflows/release.yml) verifies both DuckDB patches against Linux and macOS on ARM64 and x86-64. It checks the C++ ABI footer, entry point, test-control isolation, offline suites, both live gates, and community reader load orders where that reader is available. Packaging produces eight runtime-specific archives, `RELEASE_MANIFEST.json`, `SHA256SUMS.txt` for unpacked contents, and `ARCHIVE_SHA256SUMS.txt` for the archives and manifests. Tag releases install the downloaded archives with the target DuckDB CLI as part of publication; a CI rehearsal only stages workflow artifacts.
