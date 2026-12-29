# Tasks: Query Zarr weather data by catalog or location

**Input** — [Specification](spec.md), [implementation plan](plan.md), [research](research.md), [data model](data-model.md), [SQL contract](contracts/sql.md), [host contract](contracts/host.md) and [validation guide](quickstart.md).

## Format and path conventions

Paths start at the repository root. A task starts only after its prerequisites in the execution waves below. `[P]` means the listed tasks can proceed concurrently within that wave. Story labels follow the specification. The owner of a new Rust module also registers it with its parent at integration. Serialize shared module declarations and build lists at the join.

Use the specification's acceptance scenarios as executable checks. Establish a failing case before implementing each behavior, then run the relevant checks at the story checkpoint. Record unavailable live evidence separately and keep its gate open.

## Phase 1 — Setup

**Purpose** — Establish reproducible DuckDB 2.0 builds and an offline validation entry point.

- [X] T001 Create the Rust 1.100.0 edition 2024 workspace in `Cargo.toml`, `rust-toolchain.toml`, `crates/zarrzuela-core/Cargo.toml` and `crates/zarrzuela-ffi/Cargo.toml` with library roots, staticlib output, planned codec and TLS features, and a generated `Cargo.lock`.
- [X] T002 [P] Pin DuckDB 2.0.0 and 2.0.1 source commits from research, matching CLI checksums, platform triples and extension-ci-tools in `scripts/duckdb-runtimes.json` and verify downloads and host identity in `scripts/prepare-runtime.py`.
- [X] T003 [P] Define isolated build outputs, generated fixture paths and private evidence exclusions in `.gitignore` and pin the independent NumPy, zarr-python and test dependencies in `test/requirements.txt`.
- [X] T004 Wire `CMakeLists.txt`, `extension_config.cmake` and `Makefile` to build the locked Rust archive and C++17 loadable extension for `DUCKDB_VERSION`, disable native tuning and stage `build/<version>/zarrzuela.duckdb_extension` with the matching CPP footer.
- [X] T005 Add `test/integration/run.py` and Makefile targets in `Makefile` for matching CLI SQLLogicTests, isolated offline fixtures and explicit online profiles with iteration counts. Reject an incorrect CLI version or empty test selection.

**Checkpoint** — Both runtime configurations resolve to separate verified inputs. The first loadable scan is delivered in US1.

## Phase 2 — Foundational contracts

**Purpose** — Give all scans the same selection, permission, ownership and accounting rules.

- [X] T006 Define request, projection, schema, source identity, typed errors and sanitized terminal outcomes in `crates/zarrzuela-core/src/model.rs` using the SQL contract. Keep DuckDB, OmO and provider credentials outside public values. Include `auto` and `bandwidth` objectives and typed `pin_required` and `invalid_manifest` errors.
- [X] T007 [P] Define checked array descriptors and physical layouts in `crates/zarrzuela-core/src/layout.rs` from v2 and v3 metadata. Validate axes, shape products, endianness, order, fill and codec support, including padded edges and unnamed dimensions.
- [X] T008 [P] Define authorized metadata, exact range and full read operations plus object-version and cancellation requirements in `crates/zarrzuela-core/src/store/mod.rs`. Distinguish absence, denial, invalid responses and revision conflicts. Define public and verified private access scopes, billing context, principal and revocation epochs in `crates/zarrzuela-core/src/store/identity.rs`. Prevent unverified cross-query reuse.
- [X] T009 [P] Implement per-execution identities, disjoint byte counters, steady-clock timings and byte reservations in `crates/zarrzuela-core/src/runtime.rs`. Enforce the 256 MiB default across selection, scratch, queued output and in-flight work with checked arithmetic and release on error. Capture bind-time layer residency, pre-existing hits and misses, separate intra-scan reuse, and measurement-object bytes including failed responses.
- [X] T010 [P] Specify versioned request, descriptor, opaque execution, leased batch and owned error records in `src/include/zarrzuela_ffi.h` and `crates/zarrzuela-ffi/src/types.rs`. Assert matching layouts and validate lengths, nullability and integer conversions.
- [X] T011 Implement host external-access, allowed-path, filesystem and origin checks in `src/access.cpp` and `src/include/access.hpp` for both bind and execution. Reject unsupported restrictions, unsafe paths and credential-bearing URIs before opening them.

**Checkpoint** — Both language layers agree on input and ownership. A refused or oversized request can fail before any measurement read.

## Phase 3 — US1 Retrieve observations from a known store (P1, MVP)

**Goal** — Query local numeric Zarr v2 and v3 arrays independently of OmO and any catalog.

**Independent test** — Return 72 positions for three requests over 24 hours and exactly six cells in the clipped edge window. Verify duplicate identities, missingness, one decode per unit across vectors and both community reader load orders.

- [X] T012 [P] [US1] Generate the quickstart's 24 × 5 × 7 v2 and v3 grids and independent truth in `test/fixtures/grid.py`. Include permuted axes, non-divisible tiles, declared missing values, valid fill and packed numeric data.
- [X] T013 [P] [US1] Define paired-point, edge, empty, conflicting axis, out-of-bounds and duplicate-across-vector cases in `test/sql/direct.test` with exact values and identities. Include count-only projection and malformed metadata.
- [X] T014 [P] [US1] Exercise prepared access changes, both reader load orders, native access without macro installation and non-destructive macro installation in `test/integration/host.py` on each supported DuckDB version.
- [X] T015 [P] [US1] Implement authorized positional file reads in `crates/zarrzuela-core/src/store/local.rs`. Verify file and path identity before and after reading and reject truncation, replacement and traversal.
- [X] T016 [P] [US1] Compile zero-based half-open slices and ordered tuples into lazy spans and grouped point ordinals in `crates/zarrzuela-core/src/selection.rs`. Validate complete coverage, preserve duplicate labels and avoid Cartesian expansion.
- [X] T017 [P] [US1] Implement full numeric v2/v3 decode in `crates/zarrzuela-core/src/codecs/mod.rs` using zarrs. Preserve typed values, distinguish absent blocks from errors, mask before scaling and use physical strides for padded edges.
- [X] T018 [US1] Compose local metadata binding, projected unit scheduling, one decode per unit and bounded vector-sized gathers in `crates/zarrzuela-core/src/scan.rs`. Retain unfinished units across batches, bypass payloads for empty or index-only results and close admission on cancellation.
- [X] T019 [US1] Implement descriptor ownership, start, bounded next, release, cancel and close in `crates/zarrzuela-ffi/src/lib.rs` and `crates/zarrzuela-ffi/src/scan.rs`. Contain panics, copy retained input and prevent close racing an active next call.
- [X] T020 [US1] Register `zarrzuela_scan` and the CPP entry point in `src/zarrzuela_extension.cpp`. Implement nested arguments, schema binding, execution permission recheck, projection and host-owned output vectors in `src/scan.cpp`. Poll interrupts at most 50 ms apart during waits and release leases on LIMIT, errors and shutdown.
- [X] T021 [US1] Add the explicit forwarding macro installer in `sql/install.sql` without taking over bare `read_zarr` or `.zarr` paths. Run `test/integration/host.py` and `test/sql/direct.test` against both staged binaries and reconcile each cell with `test/fixtures/grid.py`.

**Checkpoint M1** — US1 passes without GCS, a catalog, a running workbench or the optional macro.

## Phase 4 — US2 Discover and query ERA5 history (P1)

**Goal** — Discover the two bundled products offline and read historical temperatures by location, valid time and optional level.

**Independent test** — List two assets offline, return 48 hourly positions for two locations on a final UTC day, enforce preliminary coverage and meet the pinned sparse and dense byte ceilings.

### Shared catalog and transport milestone

- [X] T022 [P] [US2] Add `test/sql/catalog.test` for offline asset discovery, complete descriptions, access terms, relative links, local overrides, duplicate IDs, forbidden traversal and direct URI pinning. Validate the optional collection primary, including duplicate and nonexistent targets.
- [X] T023 [P] [US2] Implement controlled store and host failure scenarios in `test/integration/storage.py` for 403, 412, ignored ranges, short bodies, throttling, credential isolation, blocked cancellation, early LIMIT and budget exhaustion. Assert recovery and no post-cancel dispatch. Use controlled access scopes from T008 for public/private separation, separate principals, revocation and unknown identities. Exercise each cache layer with a repeated small scan and verify zero cross-scope hits. Reserve ADC behavior for T037 and T041.
- [X] T024 [P] [US2] Embed `catalog/catalog.json` and its linked collections using `crates/zarrzuela-core/build.rs`. Implement local STAC 1.1 resolution and offline listing in `crates/zarrzuela-core/src/catalog.rs`, validating actual collection IDs, asset roles and safe origins. Parse the trusted optional `zarrzuela:primary_asset` declaration from the SQL contract without granting equivalence.
- [X] T025 [P] [US2] Extract version-pinned read behavior into `crates/zarrzuela-core/src/store/gcs.rs`. Support public access, explicit retained generations and conditional live reads. Enforce TLS, identity encoding, no redirects, billing policy, exact 206 ranges, length and generation checks.
- [X] T026 [P] [US2] Implement validated coordinate lookup in `crates/zarrzuela-core/src/products/grid.rs` for longitude-first pairs, descending axes, lowest-index ties, full longitude spans and seam-crossing boxes. Add shared trusted-profile and publication interfaces in `crates/zarrzuela-core/src/products/mod.rs`.
- [X] T027 [US2] Implement per-origin bounded scheduling and authorized cache reuse in `crates/zarrzuela-core/src/scheduler.rs` and `crates/zarrzuela-core/src/cache.rs`. Start at eight requests, reduce on throttling, cap transient retries at three within 120 seconds, retain active permits until return and bound idle cache at 64 MiB per database. Apply T008 before all cache lookups. Invalidate revoked scopes, cancel their pending admissions and track per-layer counts. In `crates/zarrzuela-core/src/planner/profile.rs` implement the frozen bootstrap and per-domain calibration contract from plan.md, with deterministic clock and profile injection for tests only.
- [X] T028 [US2] Connect `zarrzuela_catalog`, URI and collection resolution, pinned assets, product argument forwarding and execution revalidation in `src/catalog.cpp`, `src/scan.cpp`, `src/zarrzuela_extension.cpp`, `sql/install.sql` and `crates/zarrzuela-ffi/src/catalog.rs`. Route scans through the shared scheduler in `crates/zarrzuela-core/src/scan.rs`. Run T022–T023 offline and verify no remote opens on listing. Forward the objective and implement metadata-only warmup via index and coordinate projection without opening measurement objects. In `test/integration/cache_protocol.py` provide process isolation, cache evidence checks and a test-build-only bridge to T009 counters for M3. Require controlled identity tests to pass without ADC.

**Checkpoint M2** — Freeze shared call signatures. US3 can begin here independently of the remaining ERA5 work. Use separate product modules and serialize registration edits.

### ERA5 product and Blosc reads

- [X] T029 [P] [US2] Add final versus provisional dates, pressure labels, descending latitudes, longitude seam and two-location reference cases to `test/integration/era5.py`. Include the exact pinned object generations, point offsets, full fields and separate body-byte totals from the validation guide. Test warm-cache rejection by the cold-run harness and the contrasting fixed latency examples from quickstart.md.
- [X] T030 [P] [US2] Add independent full-decode comparisons in `crates/zarrzuela-core/tests/blosc.rs` for raw splits, shuffled LZ4, non-monotonic physical starts, short final blocks of 482944 and 43136 bytes, overlapping offsets, invalid lengths and unsupported valid variants.
- [X] T031 [P] [US2] Implement ERA5 v2 dimension resolution, UTC labels, final and provisional validity dates, exact pressure levels, surface validation and preliminary output in `crates/zarrzuela-core/src/products/era5.rs`. Enforce availability on recognized direct stores as well as catalog calls.
- [X] T032 [P] [US2] Implement validated Blosc 1 directory parsing and bounded LZ4 decode in `crates/zarrzuela-core/src/codecs/blosc.rs`. Verify physical intervals and exact split consumption, unshuffle and handle single-split tails. Reject corrupt frames and preserve full decode for valid unsupported pipelines.
- [X] T033 [US2] Connect ERA5 and Blosc dispatch in `crates/zarrzuela-core/src/products/mod.rs`, `crates/zarrzuela-core/src/codecs/mod.rs` and `crates/zarrzuela-core/src/planner/era5.rs`. Group offsets per hour and block, reuse prefix bytes, choose full GET for dense fields and respect integrity requirements. Use T027 profiles to compare full versus partial time for `auto` and transferred bytes for `bandwidth`.
- [X] T034 [US2] Run `test/integration/era5.py` for both patches. Verify exact point truth at time index 600000, latitude 360, longitude 720 and pressure index 0 where applicable. Under `bandwidth` require fresh-process cold transfers ≤20% for each point and ≤110% per complete field. Record sanitized counters separately from truth reads. Repeat cold under `auto` and compare values, bytes, elapsed time and strategy separately. Use T028 evidence until release validation.

**Checkpoint M3A** — ERA5 works without forecast credentials or any WN3 processing.

## Phase 5 — US3 Compare WeatherNext 3 forecasts (P1)

**Goal** — Retrieve only published forecast windows, sharing reads across stations and frames.

**Independent test** — Compare all 18,000 positions, leads 48 and 49, and the lead-24 map with independent truth. A controlled interim run rejects lead 49. An unpublished sibling stays unavailable.

- [X] T035 [P] [US3] Create published, interim and unpublished group fixtures with real encoded shards in `test/fixtures/forecast.py`. Include start and end indices, CRC failures, empty inner slots, absent target shards and padded edges.
- [X] T036 [P] [US3] Define run, statistic, requested lead, map parity and station performance checks in `test/integration/weathernext3.py`. Reproduce the quickstart seed-42 station draws in order and exclude the additional anchor from the timed request. Verify cold first use and fresh-process metadata-only warmup using T028. Reject missing evidence, prewarmed measurements or warmup index reads. Cover one refresh, 403 denial and identity change with controlled ADC responses.
- [X] T037 [P] [US3] Isolate OmO authorized-user ADC handling in `crates/zarrzuela-core/src/store/auth.rs`. Limit credential transmission to trusted endpoints, refresh once on 401, revoke reuse on identity change or denial and sanitize errors. Map the verified ADC identity into the shared T008 scope. Reuse M2 revocation and cache isolation.
- [X] T038 [P] [US3] Implement WN3 group selection, actual initialization and lead labels, per-group `is_processed` and `max_lead_hours`, statistic and UTC valid time in `crates/zarrzuela-core/src/products/weathernext3.rs`. Reject silent substitution or truncation, including index selections.
- [X] T039 [P] [US3] Decode indexed-shard directories at their declared location in `crates/zarrzuela-core/src/codecs/shard.rs`. Validate CRC, offsets, sizes and missing-slot pairs, and distinguish absent expected WN3 shards from legitimate inner fill.
- [X] T040 [US3] Build unique run, lead and spatial tile jobs in `crates/zarrzuela-core/src/planner/forecast.rs`. Share versioned directories, order payloads by physical offset, pipeline shards and retain authorized tiles across adjacent frames without duplicate decodes.
- [X] T041 [US3] Register WN3 and shard dispatch in `crates/zarrzuela-core/src/products/mod.rs`, `crates/zarrzuela-core/src/codecs/mod.rs` and `crates/zarrzuela-core/src/store/gcs.rs`. Verify controlled lead-49 rejection, 48–49 full-run boundaries and per-cell map parity in `test/integration/weathernext3.py`. Run the provider-specific identity and credential redaction checks from T036.
- [X] T042 [US3] Run the authorized 20-attempt `auto` WN3 gate in `test/integration/weathernext3.py` on both patches. Verify 6,461 map cells and 50 × 360 station truth, at least 19 correct completions, nearest-rank median ≤8 s and ≤8,000,000 measurement and index bytes per success including over-read and failed transfers. Separate first use from warm metadata and cold data. Apply the T028 cache protocol to every attempt. Invalidate the benchmark if residency or hit evidence is missing or inconsistent.

**Checkpoint M3B** — Forecast correctness is testable offline. Missing access or unavailable reference revisions leave live acceptance outstanding.

## Phase 6 — US4 Explain and control read costs (P2)

**Goal** — Choose a feasible equivalent asset and strategy, explain exclusions and compare estimates with isolated actual results.

**Independent test** — Use two equivalent layouts and a cheaper incompatible revision. Opposite workloads must favor opposite layouts. Pinning overrides cost. Preview reads zero measurement bytes and concurrent connections retain distinct terminal reports.

- [X] T043 [P] [US4] Generate equivalent time-oriented and spatial assets and a conflicting revision in `test/fixtures/layouts.py`. Define fixed cost inputs for an aligned 8,736-hour point request and a single global map.
- [X] T044 [P] [US4] Define candidate rejection, tie, unknown cost, inaccessible pin, projection, budget and zero-measurement preview assertions in `test/integration/plans.py`. Check actual transport traces including speculative prefixes. Exercise eligible, missing and ineligible primaries, sole assets, unresolved choices, explicit pins, reversed catalog order and both objectives. In `crates/zarrzuela-core/tests/calibration.rs` check cold inputs, fourth observation, smoothing, invalid samples, profile isolation and preview immutability with fixed timings.
- [X] T045 [P] [US4] Exercise two concurrent connections, timing nullability, failure, interruption, LIMIT, retention of 16 reports and credential redaction in `test/integration/reports.py`. Reconcile disjoint bytes with observed response bodies. Add round-trip export, retained generations for every dependency role, changed metadata, missing old generations, local mutation, missing fill, revoked credentials, projection mismatch, malformed or escaping keys and ineligible scan checks in `test/integration/replay.py`.
- [X] T046 [P] [US4] Implement operator-controlled equivalence evidence and eligibility in `crates/zarrzuela-core/src/planner/candidates.rs`. Enforce revision, units, coordinates, grid, coverage, missing rules, authorization, billing, schema and explicit pins before cost comparisons. Require a unique eligible primary or explicit pin for incomparable alternatives as specified in data-model.md.
- [X] T047 [P] [US4] Implement the plan's wave, bandwidth, cache, decode, gather and peak-memory estimates in `crates/zarrzuela-core/src/planner/cost.rs`. Compare exact, merged and full strategies, reject infeasible work and preserve unknowns with deterministic fallback and tie rules. Use the T027 snapshot and strict objective-specific ordering. Ignore secondary unknowns when deciding whether primary scores are comparable.
- [X] T048 [US4] Integrate candidate ranking after projection in `crates/zarrzuela-core/src/planner/mod.rs` and `crates/zarrzuela-core/src/scan.rs`. Permit only metadata, coordinate, readiness and exact index reads during preview. Refine physical spans at execution without switching the selected asset. Implement `crates/zarrzuela-core/src/manifest.rs` and wire `version_manifest` through `src/scan.cpp`, `sql/install.sql` and `crates/zarrzuela-ffi/src/scan.rs`. Validate before binding metadata, pin all object reads including cache hits, check absence and reject latest fallback.
- [X] T049 [P] [US4] Expose the projection-aware candidate rows of `zarrzuela_plan` in `crates/zarrzuela-ffi/src/preview.rs` and `src/preview.cpp`, including exclusion reasons, selected and uncertain flags, nullable costs and separate preview traffic. Expose the frozen objective, profile, uncertainty and `pin_required` reason. Respect the manifest during preview.
- [X] T050 [P] [US4] Finalize terminal metrics and sanitized version records in `crates/zarrzuela-ffi/src/reports.rs` and `src/reports.cpp`. Bound version storage, retain the last 16 scans per connection, isolate concurrent executions and exclude preview and report reads from history. Export the versioned envelope payload for complete scans only. Include T009 cache evidence, measurement bytes, profile inputs, objective and decision reason.
- [X] T051 [US4] Register both functions in `src/zarrzuela_extension.cpp`, connect lifecycle completion in `src/scan.cpp` and run `test/integration/plans.py` and `test/integration/reports.py`. Verify opposite winners, exclusions, pinned failure, zero preview payload and exact traffic attribution. Run `test/integration/replay.py` including a real DuckDB COPY and replay. Switch `test/integration/cache_protocol.py` to the public report fields on release binaries and cross-check the test bridge.

**Checkpoint M4** — Operators can compare candidate decisions with actual work for each execution.

## Phase 7 — Polish and cross-cutting release checks

- [X] T052 [P] Automate exact-version Linux arm64 and amd64 builds in `.github/workflows/release.yml` using `scripts/duckdb-runtimes.json`. Verify loader metadata, dynamic dependencies, exported entry point, absent test controls, checksum manifest and both extension load orders on the staged artifacts.
- [X] T053 [P] Add matched-selection comparisons in `test/integration/compare.py` against independent full reads and the community reader with equivalent bounds, projection and station joins. Record versions, host, retries, latency distribution, peak memory, unique decodes and wire traffic. Separate unsupported comparisons and cold, metadata-warm and data-warm cases.
- [X] T054 [P] Update `README.md` and `docs/design.md` for the delivered SQL surface, exact CPP ABI versions, optional macro, credential policy, unsupported cases and verified measurements. Align `specs/001-query-zarr-catalog/quickstart.md` with actual build and test commands.
- [X] T055 Re-run the staged release matrix through `test/integration/run.py` and `specs/001-query-zarr-catalog/quickstart.md`, including both product gates after optimizer integration. Check SC-001 through SC-006 and remove restricted data, secrets and test inputs from packaged artifacts before marking release readiness. Require positive cache protocol evidence on release binaries and paired ERA5 objective reports. Reject test control exports and invalid warmup records.

## Dependencies and execution order

Each row begins after the indicated checkpoint. An arrow separates waves. Comma-separated IDs within a wave can run together. A live gate need not block unrelated offline development. Release requires all gates.

| Phase | Prerequisite | Execution waves |
| --- | --- | --- |
| Setup | None | T001 → T002, T003 → T004 → T005 |
| Foundation | T005 | T006 → T007, T008, T009, T010 → T011 |
| US1 | T011 | T012, T013, T014 → T015, T016, T017 → T018 → T019 → T020 → T021 |
| US2 shared M2 | T021 | T022, T023 → T024, T025, T026 → T027 → T028 |
| US2 ERA5 | T028 | T029, T030 → T031, T032 → T033 → T034 |
| US3 WN3 | T028 | T035, T036 → T037, T038, T039 → T040 → T041 → T042 |
| US4 | T033 and T041 | T043, T044, T045 → T046, T047 → T048 → T049, T050 → T051 |
| Release | T051 | T052, T053, T054 → T055 after T034 and T042 |

Assign one integration owner to T033 and T041. Run those registrations one at a time in either order, preserving both dispatches. Serialize timed online runs on the same host. Independent test files share fixture contracts from the quickstart, with fixture generation complete before execution.

## Parallel examples by story

- **US1** — Split the local reader, selection compiler and full decoder across T015–T017. T018 owns their composition.
- **US2** — After M2, develop coverage and pressure semantics in T031 while T032 validates and decodes physical Blosc blocks.
- **US3** — After M2, assign credentials, publication checks and index parsing to T037–T039 independently of ERA5.
- **US4** — After T048, separate the preview surface in T049 from connection-scoped reports in T050. T051 owns registration.

## Implementation strategy and coverage

Deliver T001–T021 as the first independently demonstrable local MVP. Add the shared catalog and storage checkpoint once, then run the two weather paths in parallel. Integrate ranking only after both readers return correct values. Compare staged builds against the same pinned data after ranking lands. No story requires OmO at runtime.

| Requirements | Evidence tasks | Outcome |
| --- | --- | --- |
| FR-001, FR-002, FR-004, FR-005, FR-010 | T012–T021, T033, T040–T041 | SC-002 direct, duplicate and edge results |
| FR-003 | T022, T024, T028 | SC-001 offline catalog |
| FR-006 | T029–T034 | SC-002 historical truth and SC-003 byte limits |
| FR-007 | T035–T042 | SC-002 forecast truth and SC-004 live performance |
| FR-008, FR-009, FR-011 | T006, T009, T022, T024, T027–T029, T033–T034, T043–T051 | SC-005 calibrated selection, fallback and replay |
| FR-012, FR-013 | T008–T011, T014, T019–T020, T023, T025, T027–T028, T036–T037, T041, T045, T048–T051 | SC-006 error isolation, cancellation and recovery |
