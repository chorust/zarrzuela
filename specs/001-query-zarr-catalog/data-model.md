# Data model

One request addresses one array. Catalog entries describe where it might live. Measurements and coordinates are read from the selected version. These objects are execution state unless explicitly retained for reporting or reuse.

| Entity | Identity and fields | Invariants |
| --- | --- | --- |
| Collection | Catalog origin, content digest, STAC ID, description, extent, access links | IDs unique within a root. Open temporal ends convey no publication guarantee. |
| Asset | Collection key, asset key, resolved URI, media type, roles, trusted profile and revision proof | Resolve relative to the owning document. Reject conflicting duplicate IDs, credential-bearing links and unsupported schemes. An explicit URI produces one pinned candidate. |
| Array descriptor | Asset, path, ordered axes, shape, dtype, storage order, physical grid, codec chain, fill and missing rules, units, metadata digest | Check positive block dimensions, rank, edge padding, representable products, codecs and declared axis names before planning. A group path alone cannot bind a numeric value. |
| Coordinate version | Array, axis, object versions, labels, units, calendar and direction | Weather mode requires unambiguous UTC time, compatible spatial axes and actual labels. Resolve level by coordinate. Forecast readiness is keyed by group and initialization. |
| Selection | Array, axis intervals, ordered paired tuples or window, optional publication constraints, projection, byte limit | An axis is assigned once. Convert paired points to source indices retaining every ordinal. Split wrapped windows before intersecting blocks. |
| Candidate | Asset, eligibility, revision and semantic checks, strategy estimates, exclusion reason | Require compatible dimensions, value meaning, grid, coverage, units, missing rules, access and billing. Alternative layouts require trusted evidence of the same logical revision. Index mode also requires identical coordinate order. |
| Object version | Store namespace, object key, length, generation or local file identity | First use pins identity. Recheck a local open file and path using device, inode, length and change timestamps before and after reads. Require immutable local inputs during a scan. No global snapshot claim. |
| Decode unit | Object version, array descriptor digest, outer coordinates, inner coordinates or frame block, physical extent, byte spans | Group all consumers of each unit. Compute offsets using storage order and physical strides. Clip the emitted extent separately. |
| Sample | Request ordinal if present, source indices, matched coordinates, time labels, units, value and validity | Row identity is the tuple of ordinal and complete source indices within an execution. Null measurement retains its row. |
| Execution | Connection-local ID, request, chosen asset, observed versions, work queue, budget, terminal state and counters | Each execution owns its cancellation token, accounting and report. A new execution rechecks access and publication. |

## Planning and resource rules

1. Resolve catalog or direct location, validate arguments and authorize metadata access. Bind output names and types. At execution revalidate permissions and the schema fingerprint, then obtain projected columns. A stale prepared schema requires rebinding.
2. Retain a manifest pin, literal URI or explicit asset exactly. For an unpinned collection, accept one eligible asset directly. For multiple eligible assets require proof of equivalence. When all feasible strategies have known primary scores, rank per the [cost rules](plan.md#planning-rules). If any feasible primary score is unknown, choose only the eligible primary. If that fallback is unavailable for multiple eligible assets, mark `pin_required` without selecting a winner. Report uncertainty and decision reason. No eligible source is an error. Never treat an unknown cost as zero.

   Within the selected asset, if scores remain unknown, prefer a full read for full coverage and exact addressable spans for sparse selections. If unavailable use a feasible whole read. Recheck reservations after resolving directories and fail if no strategy fits. Never switch assets while refining a plan.
3. Generate lazy time runs and clipped spans. Build sparse point groups once. Within an object group all consumers before assigning a decode unit to one worker. A unit spanning output vectors stays live until its last consumer. Duplicate selections multiply rows only. Reuse any prefix bytes when refining a range plan.
4. Reserve bytes before issuing work. Charge selection state, directories, input buffers, codec workspace, padded output blocks, queue and report construction. Use checked arithmetic. Stream version records to bounded host-approved temporary storage when necessary, or fail within budget. Deduct resident cache pins once. Release credits on last use. Bound idle cache storage separately and evict unpinned entries first.
5. Scope cache keys by authorization domain, account epoch, canonical source, version and descriptor digest. Include exact range for indices and unit identity for decoded data. Revalidate access on hits. Unknown identity disables reuse across executions. Publish only validated entries. Never cache a failed response as fill.

## Authorization and version evidence

Before a cache lookup issue a store access scope containing provider, origin, verified principal or explicit public scope, billing context and authorization epoch. Separate public and authenticated namespaces. An unverified private scope cannot reuse prior work. Denial, revocation or identity change invalidates that scope and cancels pending work under it. The shared policy is independently testable with controlled principals before adding ADC.

A manifest records the exact request identity, chosen asset and every contributing object, including validated cache hits. Record absence only when it is legitimate fill. An absence must be revalidated on replay. The evidence describes observed objects, not a globally atomic snapshot. See [version replay](contracts/sql.md#version-replay).

## Execution lifecycle

`bound → authorized → planned → reading → drained → complete`. A zero-row request can drain directly after planning. Preview stops after planning. A bind failure returns an error before creating a scan. A failure after admission closes the queue, records `failed` and returns an error even after earlier batches. Callers must discard partial results.

An interrupt transitions to `cancelled`. Consumer close before exhaustion transitions to `stopped`. Both prevent new dispatch, wake blocked producers and consumers, drop unread output and release outstanding leases as work finishes. Keep in-flight allocations charged until actual release. Finalize one report per execution. A subsequent operation on the connection receives a fresh ID.
