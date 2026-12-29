# Feature Specification: Query Zarr weather data by catalog or location

**Feature Branch**: `main` (feature `001-query-zarr-catalog`)

**Created**: 2026-12-27

**Status**: Draft

**Input**: Provide a standalone DuckDB 2.0 extension with a familiar read_zarr-style experience, STAC discovery and source-specific query planning. Prioritize ERA5 and WeatherNext 3 for applications such as OmO.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Retrieve observations from a known store (Priority: P1)

An analyst with a Zarr location wants to retrieve station histories and map windows in DuckDB without installing OmO, converting the data or publishing a catalog.

**Why this priority**: Direct reads let any application use the extension and give catalog users a way to reproduce a result against a particular source.

**Independent Test**: Open a local array with known values and missing cells. Query three station positions across 24 hours, then a rectangular window at one hour. Repeat with both supported Zarr generations.

**Acceptance Scenarios**:

1. **Given** three ordered station requests with the first and third on the same cell, **When** the analyst requests 24 hours, **Then** the result contains 72 rows with separate station identities, equal values for the repeated cell and no extra coordinate pairs.
2. **Given** an array whose final block extends past the grid, **When** the analyst requests the last two rows and three columns at one time, **Then** exactly six cells are returned with their source indices and correct missingness.
3. **Given** the community Zarr reader is installed, **When** the analyst loads both readers in either order, **Then** each remains callable by its documented name and the existing reader retains its behavior.

### User Story 2 - Discover and query ERA5 history (Priority: P1)

An application user selects ERA5 by name, chooses a date range and retrieves temperature for locations or a pressure level without knowing the storage path or layout.

**Why this priority**: Historical point requests can otherwise transfer a global field containing many unused levels for each hour.

**Independent Test**: Browse the bundled catalog offline, then query a fixed published ERA5 day and compare matched cells and times with a trusted full read.

**Acceptance Scenarios**:

1. **Given** no network connection, **When** the user browses the bundled catalog, **Then** both initial products, their asset identifiers, locations and access descriptions are available without signing in.
2. **Given** two locations and a published UTC day, **When** the user selects hourly two-metre temperature, **Then** 48 rows identify the matched cells, valid times, units and values. The next midnight is excluded.
3. **Given** a request for one available pressure level, **When** the user selects air temperature, **Then** the result includes only that level. A request outside final coverage reports the coverage limit unless the user explicitly permits preliminary data, which must be identified as such.

### User Story 3 - Compare forecasts across stations and map frames (Priority: P1)

A forecaster selects a WeatherNext 3 run, resolution, statistic and forecast window. The forecaster can compare the same forecast at stations and across a region.

**Why this priority**: Publication differs by run and resolution. A plausible forecast from the wrong run can mislead a decision.

**Independent Test**: Use a published 360-hour run, a 48-hour interim run and a group awaiting publication. Compare station values with their corresponding map cells.

**Acceptance Scenarios**:

1. **Given** a published 0.1° run and 50 stations, **When** the forecaster requests mean two-metre temperature for leads 1 through 360, **Then** all 18,000 positions identify the station, initialization, lead, valid time and requested statistic, including positions with missing values.
2. **Given** a station on a map cell, **When** the user compares leads 48 and 49 from a full run, **Then** both frames match their respective station values and valid time equals initialization plus lead.
3. **Given** an unpublished group or a 48-hour run, **When** the user requests an unpublished forecast or lead 49 respectively, **Then** the request reports the specific availability problem without changing group, run or horizon.

### User Story 4 - Understand and control read costs (Priority: P2)

An application operator wants to understand why a station query and a global map use different read strategies, and to pin the exact source for replay.

**Why this priority**: Operators need to distinguish unavoidable data costs from avoidable transfers and detect changes in source selection.

**Independent Test**: Provide equivalent spatial and time-oriented copies plus a third copy with a different revision. Compare plans for a year of hourly samples at one point and a single global map under equal access conditions.

**Acceptance Scenarios**:

1. **Given** equivalent layouts and the same cost assumptions, **When** the operator previews a request, **Then** the preview identifies the lowest comparable eligible cost for the chosen objective or explains the fallback when costs are incomplete. Show exclusions and unknown estimates without fetching measurements.
2. **Given** an explicitly pinned asset, **When** a cheaper copy exists, **Then** the request stays pinned. If the pinned asset becomes inaccessible the user sees an access error.
3. **Given** a completed query, **When** the operator reviews its report, **Then** the selected source and versions, actual transfer volume, request counts, time to first result and total duration are distinguishable from estimates.
4. **Given** an exported version manifest from a complete scan, **When** the operator repeats the same selection after publication changes, **Then** the original values and version identities are returned if still authorized and available. Otherwise the scan fails explicitly without switching revisions.
5. **Given** two eligible assets with incomplete estimates, **When** the operator previews without a pin, **Then** only an eligible declared primary may be selected. Without one, the preview requests a pin and execution fails before reading measurements.

### Edge Cases

- An empty selection returns zero rows without reading measurement values. Reject unknown axes, conflicting selectors and out-of-range positions before fetching measurements.
- Resolve paired longitude and latitude against the actual grid, including descending axes. Normalize equivalent longitudes, choose the lower source index on an exact nearest-cell tie and include each cell once in a window crossing the longitude seam.
- Distinguish an absent block defined as fill from denied access, truncated responses, corrupt data and source changes. Fail affected queries explicitly and never present incomplete results as complete.
- If two assets disagree on revision, units, grid, statistic or publication status, exclude the incompatible asset even when cheaper. Report why no match exists if all candidates are excluded.
- Cancellation stops new reads and leaves subsequent queries usable. A request that cannot fit the configured working budget reports the limiting resource.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Users MUST be able to query read-only Zarr data in DuckDB 2.0.x independently of OmO, alongside the existing community reader, without an intermediate export.
- **FR-002**: A common reading experience MUST accept a local path, a supported cloud location or a catalog collection with an optional pinned asset. It MUST support the Zarr v2 and v3 layouts of the initial products and report unsupported encodings explicitly.
- **FR-003**: Users MUST be able to discover the two bundled products from a static STAC catalog offline and distinguish collection identity, asset location, declared coverage and access requirements from current publication status.
- **FR-004**: Users MUST be able to select a numeric array by path and request paired points, rectangular windows and half-open ranges. Index selections are zero-based. Geographic points use longitude then latitude. Preserve duplicate request identities and expose actual matched positions.
- **FR-005**: Results MUST preserve source values, units, missingness and selected dimensions. Coordinate-based weather queries MUST identify UTC valid time and distinguish source indices from coordinate labels.
- **FR-006**: ERA5 queries MUST distinguish surface and pressure-level fields, enforce published coverage and distinguish final from explicitly requested preliminary data.
- **FR-007**: WeatherNext 3 queries MUST verify publication and horizon for the requested group and run, retain the selected statistic and expose initialization, lead and valid time separately.
- **FR-008**: Automatic selection MUST consider only authorized, equivalent assets covering the request under the caller's billing policy. A pinned source MUST remain fixed. Unknown equivalence MUST exclude automatic substitution. When several proven equivalents have incomparable costs, use the single eligible declared primary or require an explicit asset. A sole eligible asset needs no primary. Never override a pin.
- **FR-009**: For each eligible source the system MUST compare feasible partial and whole reads using the selection, layout, transfer, request overhead and memory limits. Default to minimum estimated completion time or allow a minimum-transfer objective. Use the same frozen cost inputs throughout a decision and disclose assumptions, unknowns and fallback reasons. Break equal objective scores by asset ID. If a required estimate is unavailable, apply FR-008 and choose a bounded strategy on that source.
- **FR-010**: A scan MUST share reads and decoding for duplicate selections of the same independently readable unit, including across result batches. A dense request MUST remain possible when partial decoding is unavailable and a full read fits the budget.
- **FR-011**: Users MUST be able to preview the plan without fetching measurement values and compare estimates with the completed query report described in Story 4. Report unknown costs separately from zero cost. Expose the objective, calibration provenance and separate per-layer reuse counts so operators can verify the starting conditions of a measurement.
- **FR-012**: A query MUST preserve the version of each object across its reads and prevent reuse across unauthorized identities or changed versions. Fail on conflicting versions, invalid responses or corrupt data. Reports MUST exclude credentials. Users MUST be able to export and replay a complete scan’s version manifest for the same request. Cover metadata, coordinates, publication and measurement objects. Recheck access and fail closed on changed local inputs, missing evidence or unavailable revisions.
- **FR-013**: Users MUST be able to cancel a query and set a working-memory limit. Stop scheduling new work on cancellation and reject a read that cannot fit the limit.

### Key Entities

- **Collection** groups a logical weather product and its declared coverage, access terms and discoverable assets.
- **Asset** identifies a concrete store, its layout, available variables and revision evidence. Membership alone does not establish equivalence.
- **Selection** describes requested array, positions, time or forecast window, and any level, statistic or source constraints.
- **Sample** associates one requested position with its matched source coordinates, time, value, units and missingness.
- **Query plan and report** record candidate eligibility, the chosen source and read strategy, estimated costs and separately observed outcomes.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An offline user can identify both initial products and their concrete locations in one catalog query with zero remote requests.
- **SC-002**: All requested positions in the 72-row duplicate-point case, six-cell edge window, 48-row historical case and 18,000-position forecast match reference identities, times, values and missingness. No unintended positions appear.
- **SC-003**: On each of the two [pinned ERA5 point samples](../../docs/design.md#direct-byte-range-probe), under the minimum-transfer objective a cold point read transfers at most 20% of the complete measurement object, including any directory reads within that object, with identical selected values. Under that same objective a cold complete field read transfers at most 110% of that object's size under fault-free conditions. Record default-mode latency, bytes and strategy separately on identical cold inputs. The percentage gates apply only to minimum-transfer runs.
- **SC-004**: For the [reference 50-station forecast workload](../../docs/design.md#prior-evidence-from-omo), at least 19 of 20 attempts complete correctly, with median completion within eight seconds and at most 8,000,000 measurement and index bytes per successful attempt. Report first-use timing separately. Use the default time objective. Start every measured attempt with metadata and coordinates warm, shard indices and measurements cold. Require per-attempt evidence of this state. Count over-read and failed measurement-object transfers, and separate metadata traffic.
- **SC-005**: Across the two contrasting layout cases, the operator can identify the chosen source, cost rationale and excluded revision from each preview. No preview retrieves measurement values. No pinned or unauthorized case silently substitutes a source. With fixed costs the same request yields the same decision. Replay reproduces all referenced versions or returns a specific failure without retrieving newer measurements.
- **SC-006**: All invalid publication, permission, corruption, version-change, cancellation and insufficient-budget cases produce distinct actionable outcomes. No failed case is reported as successful or exposes a credential. The next valid request succeeds.

## Assumptions

- First release targets DuckDB 2.0.0 and the latest 2.0 patch. Earlier series, writes, a hosted catalog service and changes to OmO's interface are outside this feature.
- Initial cloud sources are Google ARCO ERA5 hourly global fields and authorized WeatherNext 3 canonical statistics. Callers supply the necessary access. Raw ensemble products, additional providers and automatic creation of alternative layouts are outside the initial scope.
- The bundled collections each contain one asset. Controlled equivalent copies exercise multi-asset choice without treating independent providers as interchangeable.
- Performance thresholds are proposed acceptance targets. The forecast comparison uses the same 0.1° run initialized 2026-12-22 at 00:00 UTC, station list, comparable network location and resource limits as OmO's benchmark, with metadata and coordinates ready and measurement values cold before each attempt. Measure from submission through the final row. Record location, limits, versions, failures and retries. Unavailable authorization or a missing reference version leaves live validation outstanding.
