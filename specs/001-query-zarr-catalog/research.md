# Research for catalog-aware Zarr queries

## DuckDB host and release units

**Decision** — Use a thin DuckDB C++ host with a Rust static library behind a private C ABI. Build and load against each exact host release. Pin 2.0.0 and 2.0.1 initially and refresh the latest patch lane from the [release calendar](https://duckdb.org/release_calendar). First prove Linux arm64, then Linux amd64 with the same checks.

**Rationale** — The [2.0.0 extension header](https://github.com/duckdb/duckdb/blob/v2.0.0/src/include/duckdb_extension.h) exposes the table function client context at bind and projection at init. `duckdb_interrupt` requests interruption. The table scan needs to observe interruption while blocked, recheck external access at execution of a prepared statement, and associate reports with the executing connection. [DuckIce's host](https://github.com/chorust/duckice/blob/main/ARCHITECTURE.md) provides a working precedent for those lifecycle responsibilities. Keep DuckDB objects outside Rust. The cost is a separate binary per platform and patch, with toolchain and source pins recorded alongside each artifact.

**Alternatives** — The [Rust C extension template](https://github.com/duckdb/extension-template-rs) is simpler for projection alone. The public 2.0.0 C table callbacks lack a direct execution-time interruption probe. This decision supersedes the C-only packaging proposal in [the initial design](../../docs/design.md#scan-interface). Retain `zarrzuela_scan` and an optional schema-qualified macro. The [community reader](https://github.com/xqlsystems/duckdb-zarr/blob/78a19c11beb5aa371ba59fbac21b8c526b253ae9/crates/zarr-core/src/bounds.rs) already handles coordinate bounds. Compare equivalent selections using its bounds and projection.

[DuckDB loader validation](https://github.com/duckdb/duckdb/blob/v2.0.1/src/main/extension.cpp#L44-L109) and [DuckIce runtime pins](https://github.com/chorust/duckice/blob/main/scripts/duckdb-runtimes.json) establish the build matrix. Use source revisions `d54cbbe3df17e8e5ce68312f483b4155836112aa` and `8d78114e90a53823803660bf821f6073ac87da8c` respectively. Check the host interruption flag between bounded waits following [DuckIce scan ownership](https://github.com/chorust/duckice/blob/main/src/scan.cpp). Store completed reports per connection and execution so concurrent queries cannot overwrite each other's attribution.

## Discovery and identity

**Decision** — Embed the [local STAC root](../../catalog/catalog.json) and its linked collections in the distribution. Resolve collection IDs to concrete assets offline. Allow an explicit local STAC root for application catalogs. Trust product rules only for recognized stores and validate them against real metadata. Group equivalent assets using an operator-controlled mapping with revision evidence.

**Rationale** — [STAC collection assets](https://github.com/radiantearth/stac-spec/blob/v1.1.0/collection-spec/collection-spec.md#assets) support stores spanning many dates. The [Datacube extension](https://github.com/stac-extensions/datacube) describes variables and coordinates. Neither provides an automatic guarantee that two products have identical values or availability. Revalidate run, grid, coverage and authorization before ranking. When no equivalence proof exists require a unique source or explicit pin.

**Alternatives** — A live STAC service, per-hour items and automatic substitution of Earthmover or spatial WN3 would add availability dependencies or change semantics. Use controlled copies for multi-layout tests.

## ERA5 partial reads

**Decision** — First implement full decode with zarrs for comparison. Then specialize validated Blosc 1 LZ4 byte-shuffled C-order float32 frames with no external filters. Read a bounded prefix, group selected byte offsets by physical block, fetch missing spans once and decode with a bounded decoder. Handle valid unsupported variants through the reference path. Fail malformed reads.

**Rationale** — The two [generation-pinned measurements](../../docs/design.md#direct-byte-range-probe) used 298,352 of 2,318,672 bytes and 297,670 of 85,420,576 bytes. They fit SC-003's 20% sparse limit. Use physical starts sorted by offset for lengths, retaining the original logical mapping. Check sizes, split framing, last short block, shuffle, offsets and overflow before allocating. Account for padding at array edges. The [Blosc format](https://github.com/Blosc/c-blosc/blob/main/README_CHUNK_FORMAT.rst) and the actual array metadata take precedence over the store suffix.

**Alternatives** — A full GET can win for dense selections or high latency. Choose it before a directory request for full coverage. Do not assume that lower transfer always means lower latency. A non-leap year of hourly objects still needs 8,760 distinct objects on this source.

For the supported fast path follow [c-blosc split handling](https://github.com/Blosc/c-blosc/blob/v1.21.6/blosc/blosc.c#L713-L813). Copy raw splits of the expected length, otherwise use bounded [LZ4 decompression](https://github.com/lz4/lz4/blob/v1.9.4/lib/lz4.h#L188-L204) with exact output length, then byte-unshuffle. Require exact consumption within each physical interval. A short final block has a single split. The pinned frames end with 482,944 and 43,136 decoded bytes. Test both against the full reader. Reframing a short block as a normal split block would lose this distinction.

## Store consistency and preview

**Decision** — Use the caller's [GCS metadata access](https://cloud.google.com/storage/docs/json_api/v1/objects/get) and capture generation and size. Apply [generation conditions](https://cloud.google.com/storage/docs/request-preconditions) to subsequent requests. Only accept 206 with the exact range, length, object size and generation for partial reads. Abort an [ignored Range](https://cloud.google.com/storage/docs/transcoding#range) before buffering the body. Verify index and codec checksums. A [whole-object checksum](https://cloud.google.com/storage/docs/data-validation#client-validation-reads) cannot authenticate a partial range. Require a complete read where policy demands whole-object validation.

**Rationale** — Preview may fetch metadata, coordinate and publication arrays, plus exact fixed-size shard index ranges. A speculative 4 KiB Blosc prefix can contain measurements. Reserve that optimization for execution. Charge preview traffic separately and leave unresolved sizes unknown.

**Alternatives** — Explicit generations support retained historical objects. Restarting with the newest generation after a conflict would mix results. Abort instead. Enforce [billing policy](https://cloud.google.com/storage/docs/requester-pays#requirements) before any billable access.

## Extraction from OmO

**Decision** — Start from [the worker's codec pins](https://github.com/chorust/OmO/blob/main/crates/omo-worker/Cargo.toml) and extract checked selection grouping, generation validation, cache identity, permit lifetime and retry classification from [its Zarr modules](https://github.com/chorust/OmO/tree/main/crates/omo-worker/src/zarr). Use anonymous public ERA5 reads and authorized user ADC for WN3 through separate policies. Reject unconfigured billing. Restrict authenticated requests to the approved GCS endpoint and bucket, with identity encoding, TLS and no redirects. Refresh once on 401, revoke on principal change or denial. Do not pass tokens through SQL.

**Rationale** — OmO's four fixed axes, closed lead intervals, consolidated v3 assumption, tail-only index cache and materialized scatter results do not generalize to ERA5. Derive rank, index location and codec from each array, keep run checks in the WN3 adapter and retain decode ownership across batches. For an expected published WN3 shard, absence is a publication error. The format-defined empty inner slot still uses fill semantics.

**Alternatives** — A dependency on the worker would bring in application authentication, RPC and UI assumptions. Use the real encoded fixtures from [zarr_single](https://github.com/chorust/OmO/blob/main/crates/omo-worker/tests/zarr_single.rs) and [zarr_batch](https://github.com/chorust/OmO/blob/main/crates/omo-worker/tests/zarr_batch.rs) as parity references. Keep synthetic transport failures separate from numerical evidence.

## WeatherNext 3 and replay

**Decision** — Start with [canonical statistics](https://developers.google.com/weathernext/guides/gcs), validate readiness per group, and resolve actual lead indices. Share [shard indices](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/) among inner tiles. Rank ranges by physical offset after index validation. Never use inner ordinal as a byte offset.

**Rationale** — The nominal statistics layout packs 72 spatial tiles per shard and 48 leads per tile. The [OmO oracle](https://github.com/chorust/OmO/blob/main/docs/spikes/wn3-zarr/oracle.py) draws 50 latitudes then 50 longitudes with NumPy seed 42. Reverse its coordinate pairs for longitude-first SQL. Its additional anchor is excluded from the timed batch. [T032](https://github.com/chorust/OmO/blob/main/docs/010/evidence/us2.md) showed a larger median change from raising concurrency than from merging at concurrency eight. Compare each independently. The worker results establish a comparison workload only.

**Alternatives** — A fixed eight-request policy ignores host limits and throttling. Whole shards are candidates for dense windows. Switching to another forecast store requires independent publication and equivalence evidence.

## Planning objectives and replay

**Decision** — Use time as the default objective and transfer bytes for the pinned ERA5 acceptance gate. Calibrate per [the plan](plan.md#calibration-contract). Resolve unknown estimates using an eligible declared primary or an explicit pin. Export per-object revisions for replay through the [SQL contract](contracts/sql.md#version-replay).

**Rationale** — The surface sample saves about 2 MB but requires another dependent request. Under high latency a full GET can finish first. Average transfer savings cannot establish latency gains. The two goals need separate observations. Cost assumptions are local to a host and an access context. Stable data versions must survive changes in either.

**Alternatives** — A hard-coded byte threshold for all operators would penalize latency-sensitive applications. An asset ID alone cannot reproduce a revision. Mutating a shared cache before each trial risks cross-query interference. Use a fresh database instance per trial and projection-only warmup where required.
