# DuckDB 2.0 SQL contract

All names below are planned. Loading the extension registers four native table functions. An optional installation script creates the forwarding table macro `zarrzuela.read_zarr` in a writable schema without replacing existing objects. The native functions work without installing the macro. Never register bare `read_zarr` or intercept `.zarr` paths.

## Discovery

`zarrzuela_catalog(catalog := path)` lists one row per data asset. The default is the embedded catalog. A supplied path points to a local STAC 1.1 root with direct Collection children. Resolve relative links against each document. Read local files subject to host policy. Never open a remote asset for listing.

Return `collection_id`, `title`, `description`, `asset_id`, `href`, `media_type`, `access_description` and `extent_json` as VARCHAR. The access description conveys declared requirements only. Return credentials in no field. Reject duplicate keys and remote catalog traversal. Resolve collection and asset IDs case-sensitively.

A trusted local collection may declare one optional `zarrzuela:primary_asset` string at collection level. It must name a data asset in the same collection. Reject duplicate declarations and missing targets. It grants no trust, permissions, billing authority or equivalence. An ineligible primary cannot win. A single eligible asset needs no declaration. For multiple proven equivalents apply the [candidate rules](../data-model.md#planning-and-resource-rules). Preview with unresolved choice returns `selected = false`, `uncertain = true` and `reason = 'pin_required'` on eligible rows. Execution raises `pin_required` before payload access.

## Reading

`zarrzuela_scan(source VARCHAR, array_path VARCHAR, …)` and `zarrzuela.read_zarr` share arguments and results. `source` is a local store root, a `gs://` root or `collection:<id>`. The array path is relative, including resolution group where applicable. Reject traversal. Inputs are constant per execution.

| Optional named argument | Type | Rule |
| --- | --- | --- |
| `catalog`, `asset` | VARCHAR | Collection mode only. Default to the bundled catalog and eligible asset selection. An explicit asset is binding. |
| `slices` | MAP(VARCHAR, BIGINT[]) | Each value is a zero-based half-open pair. Named axes come from metadata or `dim_0`, `dim_1` in order for unnamed dimensions. |
| `point_axes`, `points` | VARCHAR[], BIGINT[][] | Supply together. Each tuple corresponds to the same ordered distinct axes. Empty points produce zero rows. |
| `locations` | DOUBLE[][] | Paired longitude, latitude in degrees. Preserve order as zero-based `point_id`. Reject nonfinite inputs and latitude outside ±90°. |
| `bbox` | DOUBLE[] | West, south, east, north. Include grid centers on boundaries. West greater than east crosses the seam in the supplied longitude convention. Full 360° span covers every longitude once. |
| `time_range` | VARCHAR[] | ERA5 pair of UTC timestamps with `Z`, start inclusive, stop exclusive. |
| `level` | DOUBLE | Exact pressure label in source units. Required for pressure fields in coordinate mode. |
| `allow_preliminary` | BOOLEAN | ERA5 only, default false. Allow ERA5T inside declared provisional coverage. |
| `init_time`, `lead_range` | VARCHAR, BIGINT[] | WN3 UTC initialization with `Z` and half-open integer lead hours. `[1,361)` requests leads 1 through 360. |
| `memory_bytes` | UBIGINT | Positive extension working limit per scan, default 268435456. DuckDB result storage is accounted by the host. |
| `objective` | VARCHAR | `auto` (default) minimizes estimated completion time. `bandwidth` minimizes estimated transfer. Reject any other value. |
| `version_manifest` | VARCHAR | Local path to one exported JSON manifest. Apply host file restrictions. Replay is an exact source and revision pin. |

Index mode requires complete axis coverage when any selector is given. Omitting every selector requests the full logical array on a direct generic store. Product coordinate mode requires exactly one of `locations` and `bbox` plus the relevant time arguments. Reject mixed modes. Known products enforce readiness and publication even for index requests. Require explicit selections on those products. An empty interval yields zero rows. A reversed non-spatial interval is invalid. A direct URI matching a trusted product uses the same checks as its catalog asset.

Map longitudes periodically to actual source labels. Choose nearest labels independently per axis with ties resolved by lowest source index. Preserve duplicates for requested points. Return a rectangular selection once per cell. WN3 statistic comes from the selected array. Missing publication flags or an unavailable requested window are errors. Never silently truncate.

Return one BIGINT `<axis>_idx` per source axis, `point_id BIGINT` for point selections, `value` in the corresponding DuckDB numeric type and `units VARCHAR` nullable. Reject ambiguous column names. Decode packed values to DOUBLE after masking declared missing values. Preserve valid fills. Coordinate mode adds `longitude DOUBLE`, `latitude DOUBLE`, `valid_time TIMESTAMPTZ`. ERA5 adds `preliminary BOOLEAN` and `level DOUBLE` for pressure fields. WN3 adds `init_time TIMESTAMPTZ`, `lead_hours BIGINT`, `statistic VARCHAR`. No implicit ordering. Projection excluding measurements may skip payloads when selection defines cardinality. Ordinary SQL predicates and LIMIT carry no pruning guarantee.

## Preview and completed results

`zarrzuela_plan` accepts the scan arguments plus `projection VARCHAR[]` defaulting to all result columns. Return one row per candidate and feasible strategy, or one rejection row when excluded. Columns are `asset_id`, `strategy`, `reason` (VARCHAR), `eligible`, `selected`, `uncertain` (BOOLEAN), `estimated_ms` (DOUBLE), `requests`, `wire_bytes`, `decoded_bytes`, `peak_bytes`, `preview_requests`, `preview_bytes` (UBIGINT). Unknown estimates are NULL. The best strategy per asset participates in final ranking. Preview may inspect metadata, coordinates, readiness and exact index ranges. Never fetch measurement bytes. No eligible source gives rejection rows in preview and an error on scan. Add `objective`, `profile_json`, `decision_reason` (VARCHAR). Profile evidence includes a revision, transport and CPU rates, latency, slots and origin of each estimate per the [calibration contract](../plan.md#calibration-contract). A missing non-objective metric alone does not force fallback.

`zarrzuela_reports()` returns the executing connection's most recent 16 terminal scans, newest first. Starting another scan cannot erase another connection's results. Return `execution_id UBIGINT`, `status`, `asset_id`, `strategy`, `versions_json`, `error_code` (VARCHAR), `requests`, `retries`, `metadata_bytes`, `index_bytes`, `payload_bytes`, `extra_bytes`, `failed_bytes`, `decoded_bytes`, `unique_decodes`, `peak_bytes` (UBIGINT), `first_batch_ms`, `elapsed_ms` (DOUBLE). `versions_json` maps sanitized object keys to versions. Report authorized versions only. Preview and report queries do not create scan records. Times run from scan initialization to first emitted batch and terminal outcome. No batch means NULL first-batch time. Client timing separately includes bind and result consumption. Add `objective`, `profile_json`, `decision_reason`, `manifest_json` (VARCHAR). For each prefix `metadata`, `coordinate`, `index`, `compressed`, `decoded` return UBIGINT columns `<prefix>_hits`, `<prefix>_misses`, `<prefix>_resident_before` and BOOLEAN `<prefix>_enabled`. Count entries for this authorized source at admission, before bind reads. Include bind lookups in counters. Group publication with coordinates. Separate intra-scan sharing from pre-existing hits. A disabled layer reports false and zero counts. Additional `measurement_wire_bytes UBIGINT` sums all response bodies for measurement objects including indices, failed attempts, gaps and unused prefixes. This subtotal overlaps byte categories and must never be added to them.

Byte categories are disjoint response body counts. Charge over-read gaps and unused prefix bytes to extra, failed transfers to failed, retries to their actual categories. Include all attempts. Omit tokens, signed queries, private credential paths and raw provider errors. Distinguish `invalid_selection`, `unknown_source`, `unsupported_layout`, `unavailable`, `access_denied`, `source_changed`, `corrupt_data`, `transport`, `budget_exceeded` and `cancelled`. Preserve DuckDB's native interrupt. A legitimate format-defined absent block uses declared fill semantics.

## Version replay

For a successful, fully drained scan return `manifest_json` as one JSON object. All other outcomes return NULL. Export the desired connection-local row before eviction. Use a private path with normal host permissions. The following example assumes execution 17 completed with all columns projected for the selection shown.

```sql
COPY (SELECT manifest_json::JSON AS manifest FROM zarrzuela_reports()
      WHERE execution_id = 17 AND status = 'complete' AND manifest_json IS NOT NULL)
TO 'era5-replay.json' (FORMAT JSON, ARRAY false);

SELECT * FROM zarrzuela_scan('collection:era5', '2m_temperature',
    time_range := ['2025-01-01T00:00:00Z','2025-01-02T00:00:00Z'],
    locations := [[108.9,34.3]], version_manifest := 'era5-replay.json');
```

Accept exactly one envelope with a `manifest` object. Require `schema_version` 1, `source` (canonical store root), `collection_id` and `asset_id` (nullable for direct reads), `array_path`, `selection` (normalized selectors, ordered duplicates and publication flags), `projection` (canonical column set) and `objects` (unique store-relative keys). Each object records `role` (metadata, coordinate, publication or measurement), `state` (present or fill-absent) and for present objects `size_bytes` plus a decimal-string GCS `generation` or local `file_identity` (device, inode, length, mtime and ctime). A shard index inherits its object's version. Record every dependency, including cache hits. Never serialize secret material. An empty export is invalid.

Validate structure, source authorization and selectors before reading referenced objects. Treat the manifest as untrusted data. Reject absolute object keys, traversal, duplicate or conflicting versions, incompatible explicit pins, changed projection, unsupported schemas and missing dependencies as `invalid_manifest`. Check projection at execution before payload I/O. Resolve from the caller's authorized source, never an arbitrary destination from the file. Bind against recorded metadata generations, then read only those recorded coordinates, publication and measurement generations. A missing or changed retained version, changed local identity, or changed absence fails with `source_changed`. Denial remains `access_denied`. Never retry against latest. A different objective or budget is allowed if the same logical request and object set can be served. The same checks apply to preview without reading measurement values. Defer measurement content checks to execution.
