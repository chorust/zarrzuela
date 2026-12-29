# Implementation Plan: Query Zarr weather data by catalog or location

**Branch**: `main` | **Spec Kit feature**: `001-query-zarr-catalog` | **Date**: 2026-12-27 | **Spec**: [spec.md](spec.md)

## Summary

Ship an independent, read-only DuckDB 2.0 extension. A direct store and a STAC asset resolve to the same array selection. Apply product rules before selecting a source. Plan each eligible layout against the actual point tuples or region before expanding rows. Measure first-batch latency, completion and transfer together. Keep OmO as a reference consumer throughout.

## Technical Context

- **Language/Version** — Rust 1.100.0, edition 2024 for scanning, C++17 for DuckDB lifecycle. Use the DuckDB CPP extension ABI with a private C interface to Rust. This changes the [early host proposal](../../docs/design.md#scan-interface) for execution-time permissions and interrupt handling. See [research](research.md#duckdb-host-and-release-units).
- **Primary dependencies** — zarrs 0.23.14 with sharding, CRC32C, Blosc and Zstd. Use bounded LZ4 decode for eligible partial blocks. Use serde_json, ureq 3.5 with rustls, the OmO authorized-user credential flow and a bounded worker pool. Pin Cargo.lock, DuckDB source, extension-ci-tools and native dependencies. Avoid nested decoder thread pools.
- **Storage** — Read local files and GCS objects. Bundle the static STAC catalog. Keep authorized caches in memory. Keep credential material outside the catalog and reports.
- **Testing** — Rust fixture tests, DuckDB SQLLogicTest and Python integration with independent zarr-python truth, controlled transport faults and separate live gates. No dependency on a running OmO instance.
- **Target platform** — Linux arm64 first, Linux amd64 next. Build separately for DuckDB 2.0.0 and 2.0.1, maintaining the latest 2.0 patch lane. Require matching platform and version at load time.
- **Project type** — Native loadable extension plus standalone Rust library. Deliver one extension binary per target, optional SQL macro installer and checksums.
- **Performance goals** — SC-003 in `bandwidth` mode limits sparse ERA5 transfers to 20% and full fields to 110% of the pinned object. SC-004 in `auto` mode with verified metadata-only warmup requires 19 correct runs of 20, median at most 8 s and at most 8,000,000 measurement and index bytes per successful run. These are release gates awaiting implementation.
- **Constraints** — Default per-scan working budget 256 MiB. Start with at most eight active network requests per origin, reduce on throttling and reserve bytes before dispatch. Retry transient failures up to three times within a 120 s logical read deadline. Reassess using controlled measurements. Limit idle caches to 64 MiB per database initially. These are proposed settings, independent of process RSS.
- **Scale/scope** — One numeric array per call, actual ERA5 surface and level fields and WN3 canonical statistics. Test sparse year-long planning, 50 × 360 series, map frames and cancellation. Defer writes, live catalog hosting, unverified alternate providers, 1.x and application UI changes.

## Constitution Check

Before Phase 0 the [constitution](../../.specify/memory/constitution.md) contains only unratified template text. No enforceable project gates or exceptions were found. The feature specification governs scope.

After Phase 1 all requirements have a planned verification path below. No constitutional conflicts or unresolved design questions remain. Release evidence still requires compiled artifacts and authorized data.

## Project Structure

### Documentation (this feature)

- [Research decisions](research.md) cover dependency selection, extraction and alternatives.
- [Data model](data-model.md) defines identity, planning invariants and lifecycle.
- [SQL contract](contracts/sql.md) and [host contract](contracts/host.md) define public behavior and the internal ownership rules.
- [Quickstart](quickstart.md) separates available checks from planned acceptance commands.

### Source Code (repository root)

Proposed implementation layout, with the existing catalog as input.

```text
catalog/                            STAC root and product collections
Cargo.toml, Cargo.lock              workspace and pinned dependency graph
crates/zarrzuela-core/src/          selection, catalog, products, planner, stores, codecs, execution
crates/zarrzuela-ffi/src/           opaque handles and checked batch transfers
src/                                extension registration, scan callbacks, client state
src/include/                        private ABI declarations
sql/                                optional qualified macro installer
CMakeLists.txt, extension_config.cmake, Makefile
scripts/                            version pins, build matrix and packaging
test/fixtures/                      generated local stores and controlled layout pairs
test/sql/                           public SQL behavior
test/integration/                   host, reference, fault and online validation
```

Keep all layout decisions in the core. Adding an equivalent asset changes catalog and trusted metadata. A new forecast family can add publication rules independently of storage. Extract reusable code from OmO with explicit conversion at its protocol boundary. Do not introduce a dependency on OmO or DuckIce.

## Delivery sequence and acceptance mapping

| Increment | Work and exit condition | Coverage |
| --- | --- | --- |
| 1. Direct local scan | Prove both host builds, load orders and host access checks. Implement generic v2/v3 full decode, paired selection and clipped windows. Pass duplicate and edge fixtures across output batches. | US1, FR-001, FR-002, FR-004, FR-005, FR-010, SC-002 |
| 2. Catalog and store | Embed linked collections, support a local override, verify permissions and pin versions. Add cancellation, memory admission and per-execution counters before optimizing remote reads. Prove offline listing and fault recovery. Establish provider-independent scopes, objective inputs and cache evidence here. Use controlled identities before WN3 credentials. | US2, FR-003, FR-012, FR-013, SC-001, SC-006 |
| 3. Product reads | Implement ERA5 availability and levels, then the bounded Blosc path. Implement WN3 publication and indexed reads. Compare every position against full reference reads. The two product paths can proceed independently after increment 2. Run the [cache protocol](quickstart.md#cache-protocol) using test-build counters for early product gates. | US2–3, FR-005, FR-006, FR-007, FR-010, SC-002, SC-003, SC-004 |
| 4. Cost and explanation | Rank equivalent layouts, expose preview and terminal reports, verify no measurement traffic in preview, enforce source pins and compare cold versus warm execution. Validate manifest export and pinned replay, then expose calibration and per-layer measurements on release binaries. | US4, FR-008, FR-009, FR-011, FR-012, SC-005, SC-006 |
| 5. Release validation | Run the matrix, controlled failures and live checks on staged binaries. Attach versioned reports and comparison against equivalent bounded community scans. Check that no provider credentials or restricted fixtures enter the package. Repeat both product gates using public reports and fresh processes. | All stories and SC-001 through SC-006 |

## Planning rules

Apply authorization, semantic equivalence, explicit pins and hard memory limits first. For each dependent phase estimate seconds as `ceil(requests / available_slots) × request_latency + wire_bytes / aggregate_bandwidth`. Sum phases and add decoded bytes divided by codec throughput and gathered bytes divided by gather throughput. Subtract overlap only with measured evidence. Count cached bytes only after authorization and version checks. Include remaining directory and metadata work. Rank `auto` by estimated seconds and `bandwidth` by transferred bytes. Resolve equal scores by ascending asset ID, then bytes, requests and strategy name. Unknown secondary keys sort last. See [candidate rules](data-model.md#planning-and-resource-rules) for incomplete primary scores.

### Calibration contract

Use one immutable profile snapshot per preview or execution. Bootstrap remote latency at 50 ms, local at 0.1 ms, aggregate transfer at 100 MiB/s remote or 1 GiB/s local, decode at 500 MiB/s and gather at 2 GiB/s. These are versioned starting assumptions, not measured results. Use actual free scheduler slots with a floor of one for estimation. Key transport observations by backend, origin and authorization domain, and CPU observations by codec chain and dtype within that domain. Keep profiles in memory per database. Never share observations across principals.

Collect time to first byte on successful requests, aggregate body bytes per union of active transfer intervals, decoded bytes per decode second and output bytes per gather second. Ignore zero-duration, cache-only, failed, throttled and cancelled samples. After four valid observations per metric replace its bootstrap with their arithmetic mean. Thereafter update with `0.75 × previous + 0.25 × sample` after completion. Preview never trains. Freeze the snapshot for in-object refinement as well. Record revision, inputs and default versus measured provenance. Tests inject fixed profiles and a clock without live timing dependencies.

Estimate sizes from authorized version-matched directories, fixed-width layouts or object lengths for whole reads. Leave unknown compressed spans NULL until resolved. Never extrapolate a missing size as zero. For a single source with uncertain spans, `bandwidth` probes a safe addressable directory before payload reads, while `auto` compares known options again after resolving the directory. Dense full coverage skips the probe.

Use a full read when dense coverage warrants it. When partial reads are valid, compare exact and merged ranges within one versioned object. Merge only when the selected objective improves or unchanged bytes save requests. Pipeline independent objects while resolving their directories. The preview uses safe metadata only. Execution can refine byte decisions after pinning an asset. Record differences between estimated and actual work. Validate opposing layout decisions using identical data and controlled costs before enabling automatic asset choice.
