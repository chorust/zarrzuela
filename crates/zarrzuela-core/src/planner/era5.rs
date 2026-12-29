//! ERA5 Blosc 1 partial vs full-object range planning (T033).
//!
//! Groups required logical byte/element offsets per outer chunk (typically one hour)
//! and per physical Blosc 1 block, plans speculative prefix reads with exact byte reuse,
//! and compares exact ranges, merged ranges, and full-object GETs using the frozen
//! [`CostProfileSnapshot`] and [`crate::planner::cost`] rules.
//!
//! Valid unsupported codec pipelines, whole-object integrity requirements, non-range stores,
//! and full-coverage dense fields fall back cleanly to [`ReadStrategy::FullRead`].

use std::collections::{BTreeMap, BTreeSet};

use crate::codecs::blosc::{
    BloscDirectory, BloscParseOutcome, LogicalBlockSelection, required_blocks_for_byte_ranges,
};
use crate::layout::ArrayDescriptor;
use crate::model::{Objective, ZarrzuelaError};
use crate::planner::cost::{
    PhaseWork, ReadStrategy, StrategyEstimate, StrategyInput, estimate_strategy,
    should_merge_ranges,
};
use crate::planner::profile::CostProfileSnapshot;
use crate::selection::{CompiledSelection, DecodeUnitPlan, LocalRange};
use crate::store::ByteRange;

/// Default speculative initial prefix size (4 KiB) for Blosc 1 header + `bstarts` directory.
/// Covers both ARCO ERA5 surface (48 B directory) and pressure-level (1,192 B directory) objects
/// in a single round trip while keeping over-read minimal.
pub const DEFAULT_BLOSC_PREFIX_BYTES: usize = 4096;

/// Default upper bound on inter-range gap bytes eligible for coalescing under `auto`.
pub const DEFAULT_ERA5_MERGE_GAP_LIMIT_BYTES: u64 = 128 * 1024;

/// Configuration governing ERA5 prefix probing, range coalescing, and full-GET switching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Era5PlanConfig {
    pub objective: Objective,
    pub initial_prefix_bytes: usize,
    pub merge_gap_limit_bytes: u64,
    /// Forces full-object GET when whole-object checksum/integrity verification is required.
    pub require_whole_object_integrity: bool,
    /// Whether the backing store supports exact server-side byte-range reads (HTTP 206).
    pub supports_range_reads: bool,
    pub memory_budget_bytes: u64,
}

impl Default for Era5PlanConfig {
    fn default() -> Self {
        Self {
            objective: Objective::Auto,
            initial_prefix_bytes: DEFAULT_BLOSC_PREFIX_BYTES,
            merge_gap_limit_bytes: DEFAULT_ERA5_MERGE_GAP_LIMIT_BYTES,
            require_whole_object_integrity: false,
            supports_range_reads: true,
            memory_budget_bytes: crate::model::DEFAULT_MEMORY_BUDGET_BYTES,
        }
    }
}

/// Explanation code describing why an ERA5 object selected a probe or read strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Era5DecisionReason {
    EmptySelection,
    IneligiblePipeline,
    WholeObjectIntegrityRequired,
    RangeReadsUnsupported,
    FullCoverage,
    PartialEligibleProbeRequired,
    AllBlocksSatisfiedByPrefix,
    ExactRangesOptimal,
    MergedRangesOptimal,
    FullReadOptimal,
    UnknownSizeFallback,
}

impl Era5DecisionReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptySelection => "empty_selection",
            Self::IneligiblePipeline => "ineligible_pipeline",
            Self::WholeObjectIntegrityRequired => "whole_object_integrity_required",
            Self::RangeReadsUnsupported => "range_reads_unsupported",
            Self::FullCoverage => "full_coverage",
            Self::PartialEligibleProbeRequired => "partial_eligible_probe_required",
            Self::AllBlocksSatisfiedByPrefix => "all_blocks_satisfied_by_prefix",
            Self::ExactRangesOptimal => "exact_ranges_optimal",
            Self::MergedRangesOptimal => "merged_ranges_optimal",
            Self::FullReadOptimal => "full_read_optimal",
            Self::UnknownSizeFallback => "unknown_size_fallback",
        }
    }
}

/// All unique logical byte offsets and decode-unit consumers targeting one outer ERA5 chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5ChunkJob {
    pub outer_coords: Vec<u64>,
    pub object_key: String,
    /// Sorted, disjoint, coalesced half-open logical byte ranges inside the decoded chunk buffer.
    pub logical_byte_ranges: Vec<ByteRange>,
    /// Number of unique logical elements covered by `logical_byte_ranges`.
    pub selected_elements: u64,
    /// Total unique logical bytes covered by `logical_byte_ranges`.
    pub selected_logical_bytes: u64,
    /// `true` when the selection covers every byte of the outer chunk.
    pub full_coverage: bool,
    pub plans: Vec<DecodeUnitPlan>,
}

/// Per-chunk grouped ERA5 execution plan compiled from a [`CompiledSelection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5ChunkPlan {
    pub jobs: Vec<Era5ChunkJob>,
    pub total_chunks: usize,
    pub total_logical_ranges: usize,
}

impl Era5ChunkPlan {
    /// Groups all unique decode units in `selection` by outer chunk (typically one hour in ERA5)
    /// and compiles deduplicated, coalesced logical byte ranges for each chunk.
    ///
    /// Supports 3D surface `(time, latitude, longitude)` and 4D pressure-level
    /// `(time, level, latitude, longitude)` arrays, sparse point tuples (including duplicates),
    /// multi-point batches, seam-crossing bboxes, and full-field slices.
    pub fn from_selection(
        desc: &ArrayDescriptor,
        selection: &CompiledSelection,
    ) -> Result<Self, ZarrzuelaError> {
        if desc.sharding().is_some() {
            return Err(ZarrzuelaError::unsupported_layout(
                "Era5ChunkPlan does not support Zarr v3 sharding_indexed arrays",
            ));
        }
        if selection.is_empty() {
            return Ok(Self {
                jobs: Vec::new(),
                total_chunks: 0,
                total_logical_ranges: 0,
            });
        }

        let elem_width = desc.dtype.byte_width() as u64;
        let mut by_chunk: BTreeMap<Vec<u64>, (Vec<ByteRange>, Vec<DecodeUnitPlan>)> =
            BTreeMap::new();

        for plan in selection.iter_decode_units() {
            let chunk_ranges = logical_byte_ranges_for_unit(desc, selection, &plan)?;
            let entry = by_chunk
                .entry(plan.key.outer_chunk_coords.clone())
                .or_insert_with(|| (Vec::new(), Vec::new()));
            entry.0.extend(chunk_ranges);
            entry.1.push(plan);
        }

        let mut jobs = Vec::with_capacity(by_chunk.len());
        let mut total_logical_ranges = 0usize;

        for (outer_coords, (raw_ranges, plans)) in by_chunk {
            let object_key = desc.chunk_object_key(&outer_coords)?;
            let logical_byte_ranges = coalesce_byte_ranges(raw_ranges);
            let mut selected_logical_bytes = 0u64;
            for r in &logical_byte_ranges {
                selected_logical_bytes =
                    selected_logical_bytes.checked_add(r.len()).ok_or_else(|| {
                        ZarrzuelaError::invalid_selection("ERA5 logical byte coverage overflow")
                    })?;
            }
            let selected_elements = selected_logical_bytes / elem_width;
            let full_coverage = selected_logical_bytes == desc.chunk_byte_len;
            total_logical_ranges += logical_byte_ranges.len();

            jobs.push(Era5ChunkJob {
                outer_coords,
                object_key,
                logical_byte_ranges,
                selected_elements,
                selected_logical_bytes,
                full_coverage,
                plans,
            });
        }

        let total_chunks = jobs.len();
        Ok(Self {
            jobs,
            total_chunks,
            total_logical_ranges,
        })
    }
}

/// Initial speculative prefix read plan for a Blosc 1 chunk object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPlan {
    pub initial_range: ByteRange,
    pub object_size_bytes: u64,
}

/// Result of splitting a physical block range against an already-fetched prefix `[0, prefix_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixOverlap {
    /// Bytes already available in the prefix buffer.
    pub reused_prefix_range: Option<ByteRange>,
    /// Remaining bytes that still must be fetched from object storage.
    pub remaining_fetch_range: Option<ByteRange>,
}

/// Disjoint wire-byte attribution for a fetched Blosc prefix buffer `[0, prefix_len)`.
///
/// Guarantees `directory_bytes + reused_payload_bytes + unused_prefix_bytes == prefix_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Era5PrefixAccounting {
    /// Header + `bstarts` directory bytes (attribute to `WireByteCategory::Index`).
    pub directory_bytes: u64,
    /// Prefix bytes past the directory reused by selected Blosc blocks (`WireByteCategory::Payload`).
    pub reused_payload_bytes: u64,
    /// Remaining prefix bytes not used by directory or selected blocks (`WireByteCategory::Extra`).
    pub unused_prefix_bytes: u64,
}

impl Era5PrefixAccounting {
    #[must_use]
    pub const fn total_prefix_bytes(self) -> u64 {
        self.directory_bytes + self.reused_payload_bytes + self.unused_prefix_bytes
    }
}

/// Pre-directory decision indicating whether to skip the prefix probe and issue a full GET.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Era5ProbeDecision {
    pub skip_probe: bool,
    pub strategy: Option<ReadStrategy>,
    pub prefix_range: Option<ByteRange>,
    pub reason: Era5DecisionReason,
}

/// Selected logical Blosc block paired with its full physical interval and requested local slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5BlockSlice {
    pub logical_block_idx: usize,
    pub physical_range: ByteRange,
    pub expected_decoded_len: usize,
    pub is_leftover: bool,
    pub local_ranges: Vec<ByteRange>,
}

impl Era5BlockSlice {
    fn from_selection(sel: &LogicalBlockSelection, blocksize: u32) -> Self {
        Self {
            logical_block_idx: sel.logical_block_idx,
            physical_range: sel.physical_range,
            expected_decoded_len: sel.expected_decoded_len,
            is_leftover: sel.expected_decoded_len < blocksize as usize,
            local_ranges: sel.local_ranges.clone(),
        }
    }
}

/// One physical HTTP range fetch covering one or more un-fetched Blosc block tails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5PlannedRange {
    /// Un-fetched physical byte range to request via byte-range GET.
    pub fetch_range: ByteRange,
    /// Complete physical span covered across members (may start earlier inside a reused prefix).
    pub full_physical_span: ByteRange,
    pub members: Vec<Era5BlockSlice>,
    /// Bytes inside `fetch_range` belonging to selected Blosc blocks (`WireByteCategory::Payload`).
    pub payload_bytes: u64,
    /// Gap over-read bytes inside `fetch_range` not belonging to any selected block (`WireByteCategory::Extra`).
    pub extra_bytes: u64,
}

/// Resolved Blosc block read plan for one object after accounting for prefix reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Era5RangePlan {
    pub ranges: Vec<Era5PlannedRange>,
    /// Selected blocks completely contained inside the fetched prefix (zero additional I/O).
    pub prefix_satisfied_blocks: Vec<Era5BlockSlice>,
    /// Number of remaining byte-range requests required for un-fetched block bytes.
    pub total_requests: u64,
    /// Total bytes across `ranges` (`total_payload_bytes + total_extra_bytes`).
    pub total_fetch_bytes: u64,
    pub total_payload_bytes: u64,
    pub total_extra_bytes: u64,
    /// Bytes from selected blocks already satisfied by the prefix buffer.
    pub reused_prefix_bytes: u64,
    /// Total decoded bytes across all unique selected blocks.
    pub decoded_bytes: u64,
}

/// Final per-object ERA5 read decision with cost breakdown and candidate `StrategyEstimate`.
#[derive(Debug, Clone, PartialEq)]
pub struct Era5ObjectPlan {
    pub strategy: ReadStrategy,
    pub reason: Era5DecisionReason,
    pub object_size_bytes: u64,
    pub prefix_bytes: u64,
    pub prefix_accounting: Era5PrefixAccounting,
    pub range_plan: Option<Era5RangePlan>,
    pub estimated_requests: u64,
    /// Total expected wire bytes including `prefix_bytes` when applicable.
    pub estimated_wire_bytes: u64,
    pub estimated_ms: f64,
    pub decoded_bytes: u64,
    pub full_read_ms: f64,
    pub exact_ranges_ms: Option<f64>,
    pub merged_ranges_ms: Option<f64>,
    pub exact_wire_bytes: Option<u64>,
    pub merged_wire_bytes: Option<u64>,
    pub strategy_estimate: StrategyEstimate,
}

/// Outcome of connecting a [`BloscParseOutcome`] directly to ERA5 object planning.
#[derive(Debug, Clone, PartialEq)]
pub enum Era5DirectoryPlanOutcome {
    /// Prefix buffer is too short to hold the Blosc `bstarts` directory; fetch only the
    /// incremental `extension_range` and append it to the existing prefix bytes.
    NeedMorePrefix {
        extension_range: ByteRange,
        required_prefix_len: usize,
    },
    /// Ready to execute the planned read strategy.
    Planned(Era5ObjectPlan),
}

/// Computes the initial speculative prefix range capped at `object_size_bytes`.
pub fn plan_blosc_prefix_read(
    object_size_bytes: u64,
    initial_prefix_bytes: usize,
) -> Result<PrefixPlan, ZarrzuelaError> {
    if object_size_bytes == 0 {
        return Err(ZarrzuelaError::corrupt_data(
            "ERA5 Blosc chunk object cannot be empty",
        ));
    }
    let want = (initial_prefix_bytes.max(1) as u64).min(object_size_bytes);
    let initial_range = ByteRange::new(0, want)?;
    Ok(PrefixPlan {
        initial_range,
        object_size_bytes,
    })
}

/// Computes the incremental extension range needed to grow an already-fetched prefix
/// buffer from `fetched_len` up to `required_prefix_len` without re-reading prior bytes.
pub fn plan_prefix_extension(
    fetched_len: usize,
    required_prefix_len: usize,
    object_size_bytes: u64,
) -> Result<Option<ByteRange>, ZarrzuelaError> {
    let req_u64 = required_prefix_len as u64;
    if req_u64 > object_size_bytes {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc directory length ({required_prefix_len}) exceeds object size ({object_size_bytes})"
        )));
    }
    let fetched_u64 = fetched_len as u64;
    if fetched_u64 >= req_u64 {
        return Ok(None);
    }
    Ok(Some(ByteRange::new(fetched_u64, req_u64)?))
}

/// Splits a physical byte range against an already-fetched prefix `[0, prefix_len)`.
#[must_use]
pub fn split_range_against_prefix(range: ByteRange, prefix_len: u64) -> PrefixOverlap {
    if prefix_len == 0 || range.start >= prefix_len {
        return PrefixOverlap {
            reused_prefix_range: None,
            remaining_fetch_range: Some(range),
        };
    }
    if range.end <= prefix_len {
        return PrefixOverlap {
            reused_prefix_range: Some(range),
            remaining_fetch_range: None,
        };
    }
    PrefixOverlap {
        reused_prefix_range: Some(ByteRange {
            start: range.start,
            end: prefix_len,
        }),
        remaining_fetch_range: Some(ByteRange {
            start: prefix_len,
            end: range.end,
        }),
    }
}

/// Reassembles the exact bytes of `target` by reusing any overlapping slice of `prefix`
/// and appending `fetched_tail` for bytes at or after `prefix.len()`.
pub fn assemble_range_from_prefix(
    prefix: &[u8],
    fetched_tail: Option<&[u8]>,
    target: ByteRange,
) -> Result<Vec<u8>, ZarrzuelaError> {
    let prefix_len = prefix.len() as u64;
    let overlap = split_range_against_prefix(target, prefix_len);
    let target_len = usize::try_from(target.len()).map_err(|_| {
        ZarrzuelaError::budget_exceeded("target physical range size overflows usize")
    })?;

    let mut out = Vec::new();
    out.try_reserve_exact(target_len).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "unable to reserve {target_len} bytes for assembled Blosc block"
        ))
    })?;

    if let Some(p_range) = overlap.reused_prefix_range {
        out.extend_from_slice(&prefix[p_range.start as usize..p_range.end as usize]);
    }
    if let Some(rem) = overlap.remaining_fetch_range {
        let tail = fetched_tail.ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!(
                "missing fetched tail bytes for Blosc range {rem}"
            ))
        })?;
        let expected_tail = usize::try_from(rem.len()).map_err(|_| {
            ZarrzuelaError::budget_exceeded("remaining physical range size overflows usize")
        })?;
        if tail.len() != expected_tail {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "fetched tail length mismatch for {rem}: got {}, expected {expected_tail}",
                tail.len()
            )));
        }
        out.extend_from_slice(tail);
    }

    Ok(out)
}

/// Partitions `[0, prefix_len)` into disjoint `Index`, reused `Payload`, and unused `Extra` bytes.
#[must_use]
pub fn compute_prefix_accounting(
    directory_len: usize,
    prefix_len: usize,
    selected_blocks: &[LogicalBlockSelection],
) -> Era5PrefixAccounting {
    let prefix_u64 = prefix_len as u64;
    let dir_u64 = (directory_len as u64).min(prefix_u64);

    let mut payload_spans: Vec<ByteRange> = Vec::new();
    for sel in selected_blocks {
        let s = sel.physical_range.start.max(dir_u64);
        let e = sel.physical_range.end.min(prefix_u64);
        if s < e {
            payload_spans.push(ByteRange { start: s, end: e });
        }
    }
    let merged_payload = coalesce_byte_ranges(payload_spans);
    let reused_payload_bytes: u64 = merged_payload.iter().map(|r| r.len()).sum();
    let unused_prefix_bytes = prefix_u64
        .saturating_sub(dir_u64)
        .saturating_sub(reused_payload_bytes);

    Era5PrefixAccounting {
        directory_bytes: dir_u64,
        reused_payload_bytes,
        unused_prefix_bytes,
    }
}

/// Decides before reading any bytes whether an ERA5 chunk should skip the Blosc prefix probe
/// and issue a full-object GET immediately.
///
/// Honors integrity requirements, store range-read support, codec eligibility, and full coverage.
pub fn decide_era5_prefix_probe(
    desc: &ArrayDescriptor,
    job: &Era5ChunkJob,
    object_size_bytes: Option<u64>,
    config: &Era5PlanConfig,
) -> Result<Era5ProbeDecision, ZarrzuelaError> {
    if job.logical_byte_ranges.is_empty() {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::IndexOnly),
            prefix_range: None,
            reason: Era5DecisionReason::EmptySelection,
        });
    }
    if config.require_whole_object_integrity {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::FullRead),
            prefix_range: None,
            reason: Era5DecisionReason::WholeObjectIntegrityRequired,
        });
    }
    if !config.supports_range_reads {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::FullRead),
            prefix_range: None,
            reason: Era5DecisionReason::RangeReadsUnsupported,
        });
    }
    if !desc.is_blosc_lz4_partial_eligible() {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::FullRead),
            prefix_range: None,
            reason: Era5DecisionReason::IneligiblePipeline,
        });
    }
    if job.full_coverage {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::FullRead),
            prefix_range: None,
            reason: Era5DecisionReason::FullCoverage,
        });
    }
    let Some(obj_len) = object_size_bytes else {
        return Ok(Era5ProbeDecision {
            skip_probe: true,
            strategy: Some(ReadStrategy::FullRead),
            prefix_range: None,
            reason: Era5DecisionReason::UnknownSizeFallback,
        });
    };

    let prefix = plan_blosc_prefix_read(obj_len, config.initial_prefix_bytes)?;
    Ok(Era5ProbeDecision {
        skip_probe: false,
        strategy: None,
        prefix_range: Some(prefix.initial_range),
        reason: Era5DecisionReason::PartialEligibleProbeRequired,
    })
}

/// Maps logical chunk byte ranges to physical Blosc blocks sorted by physical offset,
/// subtracts any already-fetched prefix bytes `[0, prefix_len)`, and optionally coalesces
/// neighboring un-fetched ranges separated by at most `merge_gap_limit_bytes`.
pub fn plan_blosc_block_ranges(
    directory: &BloscDirectory,
    logical_byte_ranges: &[ByteRange],
    prefix_len: u64,
    merge_gap_limit_bytes: u64,
) -> Result<Era5RangePlan, ZarrzuelaError> {
    let selected = required_blocks_for_byte_ranges(directory, logical_byte_ranges)?;
    build_range_plan_from_blocks(
        &selected,
        directory.header.blocksize,
        prefix_len,
        Some(merge_gap_limit_bytes),
    )
}

/// Builds a fallback full-GET plan for ineligible pipelines, whole-object integrity rules,
/// unsupported range stores, or full coverage.
#[must_use]
pub fn plan_era5_ineligible_full_read(
    asset_id: &str,
    desc: &ArrayDescriptor,
    object_size_bytes: u64,
    gathered_bytes: u64,
    profile: &CostProfileSnapshot,
    config: &Era5PlanConfig,
    reason: Era5DecisionReason,
) -> Era5ObjectPlan {
    let decoded_bytes = desc.chunk_byte_len;
    let peak_bytes = object_size_bytes.checked_add(decoded_bytes);
    let estimate = estimate_strategy(
        config.objective,
        profile,
        &StrategyInput {
            asset_id: asset_id.to_owned(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(1, object_size_bytes)],
            decoded_bytes: Some(decoded_bytes),
            gathered_bytes: Some(gathered_bytes),
            peak_bytes,
            memory_budget_bytes: config.memory_budget_bytes,
            full_coverage: matches!(reason, Era5DecisionReason::FullCoverage),
            partial_addressable: false,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    let full_read_ms = estimate.estimated_ms.unwrap_or(f64::INFINITY);

    Era5ObjectPlan {
        strategy: ReadStrategy::FullRead,
        reason,
        object_size_bytes,
        prefix_bytes: 0,
        prefix_accounting: Era5PrefixAccounting {
            directory_bytes: 0,
            reused_payload_bytes: 0,
            unused_prefix_bytes: 0,
        },
        range_plan: None,
        estimated_requests: 1,
        estimated_wire_bytes: object_size_bytes,
        estimated_ms: full_read_ms,
        decoded_bytes,
        full_read_ms,
        exact_ranges_ms: None,
        merged_ranges_ms: None,
        exact_wire_bytes: None,
        merged_wire_bytes: None,
        strategy_estimate: estimate,
    }
}

/// Evaluates `ExactRanges`, `MergedRanges`, and `FullRead` for a validated ERA5 Blosc directory.
///
/// When `prefix_already_fetched` is `false`, partial strategies model two dependent phases:
/// the prefix directory read followed by the payload range wave. When `prefix_already_fetched`
/// is `true`, the prefix is treated as already paid and strategies compete on remaining work
/// (while `estimated_wire_bytes` still reports total transfer including `prefix_len`).
#[allow(clippy::too_many_arguments)]
pub fn plan_era5_object(
    asset_id: &str,
    desc: &ArrayDescriptor,
    job: &Era5ChunkJob,
    directory: &BloscDirectory,
    object_size_bytes: u64,
    prefix_len: u64,
    prefix_already_fetched: bool,
    gathered_bytes: u64,
    profile: &CostProfileSnapshot,
    config: &Era5PlanConfig,
) -> Result<Era5ObjectPlan, ZarrzuelaError> {
    if job.logical_byte_ranges.is_empty() {
        let estimate = estimate_strategy(
            config.objective,
            profile,
            &StrategyInput {
                asset_id: asset_id.to_owned(),
                strategy: ReadStrategy::IndexOnly,
                phases: Vec::new(),
                decoded_bytes: Some(0),
                gathered_bytes: Some(0),
                peak_bytes: Some(0),
                memory_budget_bytes: config.memory_budget_bytes,
                full_coverage: false,
                partial_addressable: true,
                preview_requests: 0,
                preview_bytes: 0,
            },
        );
        return Ok(Era5ObjectPlan {
            strategy: ReadStrategy::IndexOnly,
            reason: Era5DecisionReason::EmptySelection,
            object_size_bytes,
            prefix_bytes: 0,
            prefix_accounting: Era5PrefixAccounting {
                directory_bytes: 0,
                reused_payload_bytes: 0,
                unused_prefix_bytes: 0,
            },
            range_plan: None,
            estimated_requests: 0,
            estimated_wire_bytes: 0,
            estimated_ms: 0.0,
            decoded_bytes: 0,
            full_read_ms: profile.estimate_phase_ms(1, object_size_bytes)
                + profile.estimate_decode_ms(desc.chunk_byte_len)
                + profile.estimate_gather_ms(gathered_bytes),
            exact_ranges_ms: None,
            merged_ranges_ms: None,
            exact_wire_bytes: None,
            merged_wire_bytes: None,
            strategy_estimate: estimate,
        });
    }

    if config.require_whole_object_integrity {
        return Ok(plan_era5_ineligible_full_read(
            asset_id,
            desc,
            object_size_bytes,
            gathered_bytes,
            profile,
            config,
            Era5DecisionReason::WholeObjectIntegrityRequired,
        ));
    }
    if !config.supports_range_reads {
        return Ok(plan_era5_ineligible_full_read(
            asset_id,
            desc,
            object_size_bytes,
            gathered_bytes,
            profile,
            config,
            Era5DecisionReason::RangeReadsUnsupported,
        ));
    }
    if !desc.is_blosc_lz4_partial_eligible() {
        return Ok(plan_era5_ineligible_full_read(
            asset_id,
            desc,
            object_size_bytes,
            gathered_bytes,
            profile,
            config,
            Era5DecisionReason::IneligiblePipeline,
        ));
    }

    if u64::from(directory.header.cbytes) != object_size_bytes {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "Blosc header cbytes ({}) does not match object size ({object_size_bytes})",
            directory.header.cbytes
        )));
    }
    let dir_len = directory.header.directory_len()?;
    let effective_prefix = prefix_len.min(object_size_bytes);
    if !prefix_already_fetched && effective_prefix > 0 && effective_prefix < dir_len as u64 {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "prefix length ({effective_prefix}) is smaller than Blosc directory length ({dir_len})"
        )));
    }

    let selected = required_blocks_for_byte_ranges(directory, &job.logical_byte_ranges)?;
    let prefix_accounting =
        compute_prefix_accounting(dir_len, effective_prefix as usize, &selected);
    let exact_plan =
        build_range_plan_from_blocks(&selected, directory.header.blocksize, effective_prefix, None)?;

    // Candidate FullRead estimate (always fetches whole object).
    let full_decoded = desc.chunk_byte_len;
    let full_peak = object_size_bytes.checked_add(full_decoded);
    let full_est = estimate_strategy(
        config.objective,
        profile,
        &StrategyInput {
            asset_id: asset_id.to_owned(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(1, object_size_bytes)],
            decoded_bytes: Some(full_decoded),
            gathered_bytes: Some(gathered_bytes),
            peak_bytes: full_peak,
            memory_budget_bytes: config.memory_budget_bytes,
            full_coverage: job.full_coverage,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    let full_read_ms = full_est.estimated_ms.unwrap_or(f64::INFINITY);

    // If selection covers the entire chunk, choose FullRead immediately unless every block
    // was already downloaded inside the prefix buffer.
    if job.full_coverage && exact_plan.total_requests > 0 {
        let total_wire = if prefix_already_fetched {
            effective_prefix.saturating_add(object_size_bytes)
        } else {
            object_size_bytes
        };
        return Ok(Era5ObjectPlan {
            strategy: ReadStrategy::FullRead,
            reason: Era5DecisionReason::FullCoverage,
            object_size_bytes,
            prefix_bytes: if prefix_already_fetched {
                effective_prefix
            } else {
                0
            },
            prefix_accounting,
            range_plan: None,
            estimated_requests: if prefix_already_fetched { 2 } else { 1 },
            estimated_wire_bytes: total_wire,
            estimated_ms: full_read_ms,
            decoded_bytes: full_decoded,
            full_read_ms,
            exact_ranges_ms: None,
            merged_ranges_ms: None,
            exact_wire_bytes: None,
            merged_wire_bytes: None,
            strategy_estimate: full_est,
        });
    }

    // Build exact partial phases.
    let exact_phases = build_partial_phases(
        effective_prefix,
        prefix_already_fetched,
        exact_plan.total_requests,
        exact_plan.total_fetch_bytes,
    );
    let exact_peak = partial_peak_bytes(&exact_plan, effective_prefix);
    let exact_est = estimate_strategy(
        config.objective,
        profile,
        &StrategyInput {
            asset_id: asset_id.to_owned(),
            strategy: ReadStrategy::ExactRanges,
            phases: exact_phases,
            decoded_bytes: Some(exact_plan.decoded_bytes),
            gathered_bytes: Some(gathered_bytes),
            peak_bytes: exact_peak,
            memory_budget_bytes: config.memory_budget_bytes,
            full_coverage: job.full_coverage,
            partial_addressable: true,
            preview_requests: if prefix_already_fetched { 1 } else { 0 },
            preview_bytes: if prefix_already_fetched {
                effective_prefix
            } else {
                0
            },
        },
    );
    let exact_wire_total = effective_prefix.saturating_add(exact_plan.total_fetch_bytes);
    let exact_ms = exact_est.estimated_ms;

    // Evaluate merged ranges when coalescing (even zero-gap adjacent blocks) can reduce request count.
    let mut merged_plan_opt: Option<Era5RangePlan> = None;
    let mut merged_est_opt: Option<StrategyEstimate> = None;
    if exact_plan.ranges.len() > 1 {
        let candidate_merged = build_range_plan_from_blocks(
            &selected,
            directory.header.blocksize,
            effective_prefix,
            Some(config.merge_gap_limit_bytes),
        )?;
        if candidate_merged.ranges.len() < exact_plan.ranges.len() {
            let merged_phases = build_partial_phases(
                effective_prefix,
                prefix_already_fetched,
                candidate_merged.total_requests,
                candidate_merged.total_fetch_bytes,
            );
            let merged_peak = partial_peak_bytes(&candidate_merged, effective_prefix);
            let merged_est = estimate_strategy(
                config.objective,
                profile,
                &StrategyInput {
                    asset_id: asset_id.to_owned(),
                    strategy: ReadStrategy::MergedRanges,
                    phases: merged_phases,
                    decoded_bytes: Some(candidate_merged.decoded_bytes),
                    gathered_bytes: Some(gathered_bytes),
                    peak_bytes: merged_peak,
                    memory_budget_bytes: config.memory_budget_bytes,
                    full_coverage: job.full_coverage,
                    partial_addressable: true,
                    preview_requests: if prefix_already_fetched { 1 } else { 0 },
                    preview_bytes: if prefix_already_fetched {
                        effective_prefix
                    } else {
                        0
                    },
                },
            );
            merged_plan_opt = Some(candidate_merged);
            merged_est_opt = Some(merged_est);
        }
    }

    let merged_ms = merged_est_opt.as_ref().and_then(|e| e.estimated_ms);
    let merged_wire_total = merged_plan_opt
        .as_ref()
        .map(|p| effective_prefix.saturating_add(p.total_fetch_bytes));

    // All selected blocks already resident inside the fetched prefix -> zero additional payload I/O.
    if exact_plan.total_requests == 0 {
        let total_reqs = if effective_prefix > 0 { 1 } else { 0 };
        return Ok(Era5ObjectPlan {
            strategy: ReadStrategy::ExactRanges,
            reason: Era5DecisionReason::AllBlocksSatisfiedByPrefix,
            object_size_bytes,
            prefix_bytes: effective_prefix,
            prefix_accounting,
            range_plan: Some(exact_plan),
            estimated_requests: total_reqs,
            estimated_wire_bytes: effective_prefix,
            estimated_ms: exact_est.estimated_ms.unwrap_or(0.0),
            decoded_bytes: exact_est.decoded_bytes.unwrap_or(0),
            full_read_ms,
            exact_ranges_ms: exact_ms,
            merged_ranges_ms: None,
            exact_wire_bytes: Some(effective_prefix),
            merged_wire_bytes: None,
            strategy_estimate: exact_est,
        });
    }

    // Step 1: Compare exact vs merged partial ranges (respecting feasibility).
    let (mut best_strategy, mut best_reason, mut best_plan, mut best_est) = (
        ReadStrategy::ExactRanges,
        Era5DecisionReason::ExactRangesOptimal,
        exact_plan,
        exact_est,
    );

    if let (Some(merged_plan), Some(merged_est)) = (merged_plan_opt, merged_est_opt) {
        let exact_ok = best_est.feasible;
        let merged_ok = merged_est.feasible;
        let pick_merged = if merged_ok && !exact_ok {
            true
        } else if merged_ok && exact_ok {
            should_merge_ranges(
                config.objective,
                profile,
                best_plan.total_requests,
                best_plan.total_fetch_bytes,
                merged_plan.total_requests,
                merged_plan.total_fetch_bytes,
            )
        } else {
            false
        };
        if pick_merged {
            best_strategy = ReadStrategy::MergedRanges;
            best_reason = Era5DecisionReason::MergedRangesOptimal;
            best_plan = merged_plan;
            best_est = merged_est;
        }
    }

    // Step 2: Compare winning partial strategy against FullRead.
    let partial_ok = best_est.feasible;
    let full_ok = full_est.feasible;
    let full_wins = if full_ok && !partial_ok {
        true
    } else if full_ok && partial_ok {
        let partial_cmp_bytes = best_est.wire_bytes.unwrap_or(u64::MAX);
        let full_cmp_bytes = full_est.wire_bytes.unwrap_or(u64::MAX);
        match config.objective {
            Objective::Bandwidth => full_cmp_bytes <= partial_cmp_bytes,
            Objective::Auto => {
                let p_ms = best_est.estimated_ms.unwrap_or(f64::INFINITY);
                let f_ms = full_est.estimated_ms.unwrap_or(f64::INFINITY);
                f_ms < p_ms || ((f_ms - p_ms).abs() < f64::EPSILON && full_cmp_bytes <= partial_cmp_bytes)
            }
        }
    } else {
        false
    };

    if full_wins {
        let total_reqs = if prefix_already_fetched { 2 } else { 1 };
        let total_wire = if prefix_already_fetched {
            effective_prefix.saturating_add(object_size_bytes)
        } else {
            object_size_bytes
        };
        return Ok(Era5ObjectPlan {
            strategy: ReadStrategy::FullRead,
            reason: Era5DecisionReason::FullReadOptimal,
            object_size_bytes,
            prefix_bytes: if prefix_already_fetched {
                effective_prefix
            } else {
                0
            },
            prefix_accounting,
            range_plan: None,
            estimated_requests: total_reqs,
            estimated_wire_bytes: total_wire,
            estimated_ms: full_read_ms,
            decoded_bytes: full_decoded,
            full_read_ms,
            exact_ranges_ms: exact_ms,
            merged_ranges_ms: merged_ms,
            exact_wire_bytes: Some(exact_wire_total),
            merged_wire_bytes: merged_wire_total,
            strategy_estimate: full_est,
        });
    }

    let total_reqs = if effective_prefix > 0 {
        1u64.saturating_add(best_plan.total_requests)
    } else {
        best_plan.total_requests
    };
    let total_wire = effective_prefix.saturating_add(best_plan.total_fetch_bytes);
    let est_ms = best_est.estimated_ms.unwrap_or(f64::INFINITY);
    let decoded_bytes = best_plan.decoded_bytes;

    Ok(Era5ObjectPlan {
        strategy: best_strategy,
        reason: best_reason,
        object_size_bytes,
        prefix_bytes: effective_prefix,
        prefix_accounting,
        range_plan: Some(best_plan),
        estimated_requests: total_reqs,
        estimated_wire_bytes: total_wire,
        estimated_ms: est_ms,
        decoded_bytes,
        full_read_ms,
        exact_ranges_ms: exact_ms,
        merged_ranges_ms: merged_ms,
        exact_wire_bytes: Some(exact_wire_total),
        merged_wire_bytes: merged_wire_total,
        strategy_estimate: best_est,
    })
}

/// Bridges a [`BloscParseOutcome`] directly into either an incremental prefix-extension
/// request or a complete [`Era5ObjectPlan`].
#[allow(clippy::too_many_arguments)]
pub fn plan_era5_with_blosc_outcome(
    asset_id: &str,
    desc: &ArrayDescriptor,
    job: &Era5ChunkJob,
    outcome: &BloscParseOutcome,
    object_size_bytes: u64,
    fetched_prefix_len: usize,
    prefix_already_fetched: bool,
    gathered_bytes: u64,
    profile: &CostProfileSnapshot,
    config: &Era5PlanConfig,
) -> Result<Era5DirectoryPlanOutcome, ZarrzuelaError> {
    match outcome {
        BloscParseOutcome::NeedMoreDirectoryBytes {
            required_prefix_len,
            ..
        } => {
            let ext =
                plan_prefix_extension(fetched_prefix_len, *required_prefix_len, object_size_bytes)?
                    .ok_or_else(|| {
                        ZarrzuelaError::corrupt_data(
                            "Blosc parser requested more directory bytes despite sufficient prefix length",
                        )
                    })?;
            Ok(Era5DirectoryPlanOutcome::NeedMorePrefix {
                extension_range: ext,
                required_prefix_len: *required_prefix_len,
            })
        }
        BloscParseOutcome::FallbackToFullDecode { .. } => {
            let mut plan = plan_era5_ineligible_full_read(
                asset_id,
                desc,
                object_size_bytes,
                gathered_bytes,
                profile,
                config,
                Era5DecisionReason::IneligiblePipeline,
            );
            if prefix_already_fetched && fetched_prefix_len > 0 {
                let p = (fetched_prefix_len as u64).min(object_size_bytes);
                plan.prefix_bytes = p;
                plan.prefix_accounting = Era5PrefixAccounting {
                    directory_bytes: 0,
                    reused_payload_bytes: 0,
                    unused_prefix_bytes: p,
                };
                plan.estimated_requests = 2;
                plan.estimated_wire_bytes = p.saturating_add(object_size_bytes);
            }
            Ok(Era5DirectoryPlanOutcome::Planned(plan))
        }
        BloscParseOutcome::Ready(dir) => Ok(Era5DirectoryPlanOutcome::Planned(plan_era5_object(
            asset_id,
            desc,
            job,
            dir,
            object_size_bytes,
            fetched_prefix_len as u64,
            prefix_already_fetched,
            gathered_bytes,
            profile,
            config,
        )?)),
    }
}

fn build_partial_phases(
    prefix_len: u64,
    prefix_already_fetched: bool,
    payload_requests: u64,
    payload_wire_bytes: u64,
) -> Vec<PhaseWork> {
    let mut phases = Vec::with_capacity(2);
    if !prefix_already_fetched && prefix_len > 0 {
        phases.push(PhaseWork::known(1, prefix_len));
    }
    if payload_requests > 0 {
        phases.push(PhaseWork::known(payload_requests, payload_wire_bytes));
    }
    phases
}

fn partial_peak_bytes(plan: &Era5RangePlan, prefix_len: u64) -> Option<u64> {
    let max_fetch = plan
        .ranges
        .iter()
        .map(|r| r.fetch_range.len())
        .max()
        .unwrap_or(0);
    let max_decoded = plan
        .ranges
        .iter()
        .flat_map(|r| r.members.iter())
        .chain(plan.prefix_satisfied_blocks.iter())
        .map(|m| m.expected_decoded_len as u64)
        .max()
        .unwrap_or(0);
    prefix_len
        .checked_add(max_fetch)
        .and_then(|v| v.checked_add(max_decoded))
}

fn build_range_plan_from_blocks(
    selected: &[LogicalBlockSelection],
    blocksize: u32,
    prefix_len: u64,
    merge_gap_limit_bytes: Option<u64>,
) -> Result<Era5RangePlan, ZarrzuelaError> {
    let mut prefix_satisfied_blocks = Vec::new();
    let mut un_fetched: Vec<(ByteRange, Era5BlockSlice)> = Vec::new();
    let mut reused_prefix_bytes = 0u64;
    let mut decoded_bytes = 0u64;

    for sel in selected {
        let member = Era5BlockSlice::from_selection(sel, blocksize);
        decoded_bytes = decoded_bytes
            .checked_add(member.expected_decoded_len as u64)
            .ok_or_else(|| ZarrzuelaError::invalid_selection("Blosc decoded bytes overflow"))?;

        let overlap = split_range_against_prefix(sel.physical_range, prefix_len);
        if let Some(p_range) = overlap.reused_prefix_range {
            reused_prefix_bytes = reused_prefix_bytes.saturating_add(p_range.len());
        }
        match overlap.remaining_fetch_range {
            None => prefix_satisfied_blocks.push(member),
            Some(rem) => un_fetched.push((rem, member)),
        }
    }

    un_fetched.sort_unstable_by_key(|(rem, m)| (rem.start, rem.end, m.logical_block_idx));

    let mut ranges: Vec<Era5PlannedRange> = Vec::with_capacity(un_fetched.len());
    for (rem, member) in un_fetched {
        let can_merge = match (ranges.last(), merge_gap_limit_bytes) {
            (Some(last), Some(limit)) => {
                let gap = rem.start.saturating_sub(last.fetch_range.end);
                rem.start <= last.fetch_range.end || gap <= limit
            }
            _ => false,
        };

        if can_merge {
            let last = ranges.last_mut().expect("checked last exists");
            let gap = rem.start.saturating_sub(last.fetch_range.end);
            last.fetch_range.end = last.fetch_range.end.max(rem.end);
            last.full_physical_span.start = last
                .full_physical_span
                .start
                .min(member.physical_range.start);
            last.full_physical_span.end =
                last.full_physical_span.end.max(member.physical_range.end);
            last.payload_bytes = last.payload_bytes.saturating_add(rem.len());
            last.extra_bytes = last.extra_bytes.saturating_add(gap);
            last.members.push(member);
        } else {
            let full_span = member.physical_range;
            let payload_len = rem.len();
            ranges.push(Era5PlannedRange {
                fetch_range: rem,
                full_physical_span: full_span,
                members: vec![member],
                payload_bytes: payload_len,
                extra_bytes: 0,
            });
        }
    }

    let total_requests = ranges.len() as u64;
    let total_payload_bytes: u64 = ranges.iter().map(|r| r.payload_bytes).sum();
    let total_extra_bytes: u64 = ranges.iter().map(|r| r.extra_bytes).sum();
    let total_fetch_bytes: u64 = ranges.iter().map(|r| r.fetch_range.len()).sum();

    Ok(Era5RangePlan {
        ranges,
        prefix_satisfied_blocks,
        total_requests,
        total_fetch_bytes,
        total_payload_bytes,
        total_extra_bytes,
        reused_prefix_bytes,
        decoded_bytes,
    })
}

fn logical_byte_ranges_for_unit(
    desc: &ArrayDescriptor,
    selection: &CompiledSelection,
    plan: &DecodeUnitPlan,
) -> Result<Vec<ByteRange>, ZarrzuelaError> {
    let elem_width = desc.dtype.byte_width() as u64;
    let chunk_bytes = desc.chunk_byte_len;

    // Build per-axis LocalRange lists in physical order (outermost -> innermost).
    let mut slice_by_axis: BTreeMap<usize, &[LocalRange]> = BTreeMap::new();
    for span in &plan.slice_spans {
        slice_by_axis.insert(span.axis_idx, &span.ranges);
    }

    let point_offsets: Option<Vec<u64>> = if let Some(group_idx) = plan.point_group_idx {
        let group = selection.point_group(group_idx);
        let point_axes = selection.point_axes();
        let mut unique_offsets = BTreeSet::new();
        for entry in &group.entries {
            let local_coords = selection.entry_local_coords(entry);
            let mut off = 0u64;
            for (&axis_idx, &local_coord) in point_axes.iter().zip(local_coords.iter()) {
                let term = local_coord
                    .checked_mul(desc.physical_byte_strides[axis_idx])
                    .ok_or_else(|| ZarrzuelaError::invalid_selection("point byte offset overflow"))?;
                off = off
                    .checked_add(term)
                    .ok_or_else(|| ZarrzuelaError::invalid_selection("point byte offset overflow"))?;
            }
            if off.checked_add(elem_width).is_none_or(|e| e > chunk_bytes) {
                return Err(ZarrzuelaError::invalid_selection(
                    "point byte offset exceeds decoded chunk size",
                ));
            }
            unique_offsets.insert(off);
        }
        Some(unique_offsets.into_iter().collect())
    } else {
        None
    };

    if let Some(pt_offs) = point_offsets {
        // Combine slice-axis offsets with deduplicated point offsets.
        let ordered_slice_axes: Vec<(usize, &[LocalRange])> = desc
            .physical_order
            .iter()
            .copied()
            .filter_map(|ax| slice_by_axis.get(&ax).copied().map(|r| (ax, r)))
            .collect();

        let mut slice_base_offsets = Vec::new();
        collect_slice_element_offsets(
            desc,
            &ordered_slice_axes,
            0,
            0,
            &mut slice_base_offsets,
        )?;
        let mut out = Vec::with_capacity(slice_base_offsets.len().saturating_mul(pt_offs.len()));
        for base in slice_base_offsets {
            for &pt_off in &pt_offs {
                let start = base.checked_add(pt_off).ok_or_else(|| {
                    ZarrzuelaError::invalid_selection("combined byte offset overflow")
                })?;
                out.push(ByteRange::from_offset_len(start, elem_width)?);
            }
        }
        return Ok(out);
    }

    // Slice-only selection: collapse contiguous innermost physical axes into single runs
    // so full fields and latitude bands emit O(1) ranges instead of O(elements).
    let ordered_axes: Vec<(usize, &[LocalRange])> = desc
        .physical_order
        .iter()
        .copied()
        .filter_map(|ax| slice_by_axis.get(&ax).copied().map(|r| (ax, r)))
        .collect();

    let mut run_len_bytes = elem_width;
    let mut split_idx = ordered_axes.len();
    for i in (0..ordered_axes.len()).rev() {
        let (ax, ranges) = ordered_axes[i];
        if ranges.len() == 1
            && ranges[0].local_start == 0
            && ranges[0].len() == desc.chunk_shape[ax]
        {
            run_len_bytes = run_len_bytes
                .checked_mul(desc.chunk_shape[ax])
                .ok_or_else(|| ZarrzuelaError::invalid_selection("contiguous run length overflow"))?;
            split_idx = i;
        } else {
            break;
        }
    }

    let mut out = Vec::new();
    if split_idx == 0 {
        // Every axis covers its complete chunk extent.
        out.push(ByteRange::from_offset_len(0, run_len_bytes)?);
        return Ok(out);
    }

    // If the axis immediately outside the full suffix has single/multiple contiguous ranges,
    // each LocalRange on that axis expands to one contiguous byte run!
    let run_axis_idx = split_idx - 1;
    let (run_ax, run_ranges) = ordered_axes[run_axis_idx];
    let run_stride = desc.physical_byte_strides[run_ax];
    let outer_axes = &ordered_axes[..run_axis_idx];

    let mut outer_offsets = Vec::new();
    collect_slice_element_offsets(desc, outer_axes, 0, 0, &mut outer_offsets)?;

    for base in outer_offsets {
        for r in run_ranges {
            let start_off = r
                .local_start
                .checked_mul(run_stride)
                .and_then(|v| base.checked_add(v))
                .ok_or_else(|| ZarrzuelaError::invalid_selection("slice byte run offset overflow"))?;
            let span_bytes = r
                .len()
                .checked_mul(run_len_bytes)
                .ok_or_else(|| ZarrzuelaError::invalid_selection("slice byte run length overflow"))?;
            out.push(ByteRange::from_offset_len(start_off, span_bytes)?);
        }
    }

    Ok(out)
}

fn collect_slice_element_offsets(
    desc: &ArrayDescriptor,
    axes: &[(usize, &[LocalRange])],
    depth: usize,
    acc: u64,
    out: &mut Vec<u64>,
) -> Result<(), ZarrzuelaError> {
    if depth == axes.len() {
        out.push(acc);
        return Ok(());
    }
    let (ax, ranges) = axes[depth];
    let stride = desc.physical_byte_strides[ax];
    for r in ranges {
        for local_idx in r.local_start..r.local_stop {
            let next = local_idx
                .checked_mul(stride)
                .and_then(|v| acc.checked_add(v))
                .ok_or_else(|| ZarrzuelaError::invalid_selection("slice offset overflow"))?;
            collect_slice_element_offsets(desc, axes, depth + 1, next, out)?;
        }
    }
    Ok(())
}

fn coalesce_byte_ranges(mut ranges: Vec<ByteRange>) -> Vec<ByteRange> {
    if ranges.len() <= 1 {
        return ranges;
    }
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut merged: Vec<ByteRange> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
        } else {
            merged.push(r);
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::blosc::{
        BLOSC_COMPRESSOR_LZ4, BLOSC_DOSHUFFLE, BLOSC_HEADER_BYTES, BLOSC_MEMCPYED,
        BLOSC_VERSION_FORMAT, BloscBlockInfo, BloscHeader, parse_blosc_directory,
    };
    use crate::model::{ArrayPath, PointSelection, SliceRange};
    use crate::store::identity::StoreBackend;

    fn era5_surface_desc() -> ArrayDescriptor {
        let zarray = r#"{
            "zarr_format": 2,
            "shape": [700000, 721, 1440],
            "chunks": [1, 721, 1440],
            "dtype": "<f4",
            "order": "C",
            "fill_value": null,
            "filters": null,
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}
        }"#;
        let zattrs = r#"{"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"], "units": "K"}"#;
        ArrayDescriptor::from_v2(
            ArrayPath::parse("2m_temperature").unwrap(),
            zarray,
            Some(zattrs),
        )
        .unwrap()
    }

    fn era5_pressure_desc() -> ArrayDescriptor {
        let zarray = r#"{
            "zarr_format": 2,
            "shape": [700000, 37, 721, 1440],
            "chunks": [1, 37, 721, 1440],
            "dtype": "<f4",
            "order": "C",
            "fill_value": null,
            "filters": null,
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}
        }"#;
        let zattrs =
            r#"{"_ARRAY_DIMENSIONS": ["time", "level", "latitude", "longitude"], "units": "K"}"#;
        ArrayDescriptor::from_v2(
            ArrayPath::parse("temperature").unwrap(),
            zarray,
            Some(zattrs),
        )
        .unwrap()
    }

    fn era5_zstd_desc() -> ArrayDescriptor {
        let zarray = r#"{
            "zarr_format": 2,
            "shape": [700000, 721, 1440],
            "chunks": [1, 721, 1440],
            "dtype": "<f4",
            "order": "C",
            "fill_value": null,
            "filters": null,
            "compressor": {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 1, "blocksize": 0}
        }"#;
        let zattrs = r#"{"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"], "units": "K"}"#;
        ArrayDescriptor::from_v2(
            ArrayPath::parse("2m_temperature").unwrap(),
            zarray,
            Some(zattrs),
        )
        .unwrap()
    }

    /// Synthesizes a valid BloscDirectory with exact physical block lengths (no LZ4 compression needed).
    fn synthetic_directory(
        nbytes: u32,
        blocksize: u32,
        phys_ranges: &[(u64, u64)],
        object_size: u64,
    ) -> BloscDirectory {
        let header = BloscHeader {
            version: BLOSC_VERSION_FORMAT,
            versionlz: 1,
            flags: (BLOSC_COMPRESSOR_LZ4 << 5) | BLOSC_DOSHUFFLE,
            typesize: 4,
            nbytes,
            blocksize,
            cbytes: object_size as u32,
        };
        assert_eq!(header.nblocks(), phys_ranges.len());
        let mut blocks = Vec::with_capacity(phys_ranges.len());
        for (i, &(start, end)) in phys_ranges.iter().enumerate() {
            let decoded_len = header.block_decoded_len(i).unwrap();
            blocks.push(BloscBlockInfo {
                logical_idx: i,
                physical_range: ByteRange::new(start, end).unwrap(),
                decoded_len,
                is_leftover: decoded_len < blocksize as usize,
            });
        }
        BloscDirectory { header, blocks }
    }

    fn build_blosc_prefix(nbytes: u32, blocksize: u32, cbytes: u32, bstarts: &[u32], flags: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(BLOSC_HEADER_BYTES + bstarts.len() * 4);
        buf.push(BLOSC_VERSION_FORMAT);
        buf.push(1);
        buf.push(flags);
        buf.push(4);
        buf.extend_from_slice(&(nbytes as i32).to_le_bytes());
        buf.extend_from_slice(&(blocksize as i32).to_le_bytes());
        buf.extend_from_slice(&(cbytes as i32).to_le_bytes());
        for &s in bstarts {
            buf.extend_from_slice(&(s as i32).to_le_bytes());
        }
        buf
    }

    fn uniform_surface_dir(object_size: u64) -> BloscDirectory {
        let nbytes = 721u32 * 1440 * 4; // 4,152,960 B (8 blocks, last leftover = 482,944 B)
        let blocksize = 524_288u32;
        let dir_len = (BLOSC_HEADER_BYTES + 8 * 4) as u64; // 48 B
        let payload_total = object_size - dir_len;
        let per_block = payload_total / 8;
        let mut ranges = Vec::with_capacity(8);
        let mut cur = dir_len;
        for i in 0..8 {
            let end = if i == 7 {
                object_size
            } else {
                cur + per_block
            };
            ranges.push((cur, end));
            cur = end;
        }
        synthetic_directory(nbytes, blocksize, &ranges, object_size)
    }

    #[test]
    fn groups_surface_and_pressure_points_per_hour_and_deduplicates_duplicates() {
        // Surface: 2 hours, 3 points including duplicate (360, 720).
        let surf = era5_surface_desc();
        let mut surf_slices = BTreeMap::new();
        surf_slices.insert("time".into(), SliceRange::new(600_000, 600_002).unwrap());
        let surf_pts = PointSelection::new(
            vec!["latitude".into(), "longitude".into()],
            vec![vec![360, 720], vec![360, 721], vec![360, 720]],
        )
        .unwrap();
        let surf_sel = CompiledSelection::compile(&surf, &surf_slices, Some(&surf_pts), false).unwrap();
        let surf_plan = Era5ChunkPlan::from_selection(&surf, &surf_sel).unwrap();
        assert_eq!(surf_plan.total_chunks, 2);
        assert_eq!(surf_plan.jobs[0].object_key, "2m_temperature/600000.0.0");
        assert_eq!(surf_plan.jobs[1].object_key, "2m_temperature/600001.0.0");
        // (360, 720) and (360, 721) are adjacent float32 values -> coalesced into 1 range of 8 bytes!
        assert_eq!(surf_plan.jobs[0].logical_byte_ranges.len(), 1);
        let expected_off = (360u64 * 1440 + 720) * 4;
        assert_eq!(
            surf_plan.jobs[0].logical_byte_ranges[0],
            ByteRange::new(expected_off, expected_off + 8).unwrap()
        );
        assert_eq!(surf_plan.jobs[0].selected_elements, 2);
        assert!(!surf_plan.jobs[0].full_coverage);

        // Pressure-level: 1 hour, level 0, 2 distinct distant points.
        let pres = era5_pressure_desc();
        let mut pres_slices = BTreeMap::new();
        pres_slices.insert("time".into(), SliceRange::new(600_000, 600_001).unwrap());
        pres_slices.insert("level".into(), SliceRange::new(0, 1).unwrap());
        let pres_pts = PointSelection::new(
            vec!["latitude".into(), "longitude".into()],
            vec![vec![360, 720], vec![10, 10]],
        )
        .unwrap();
        let pres_sel = CompiledSelection::compile(&pres, &pres_slices, Some(&pres_pts), false).unwrap();
        let pres_plan = Era5ChunkPlan::from_selection(&pres, &pres_sel).unwrap();
        assert_eq!(pres_plan.total_chunks, 1);
        assert_eq!(pres_plan.jobs[0].object_key, "temperature/600000.0.0.0");
        assert_eq!(pres_plan.jobs[0].logical_byte_ranges.len(), 2);
        assert_eq!(pres_plan.jobs[0].selected_elements, 2);
    }

    #[test]
    fn full_field_collapses_to_one_range_and_skips_prefix_probe() {
        let surf = era5_surface_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(600_000, 600_001).unwrap());
        slices.insert("latitude".into(), SliceRange::new(0, 721).unwrap());
        slices.insert("longitude".into(), SliceRange::new(0, 1440).unwrap());
        let sel = CompiledSelection::compile(&surf, &slices, None, false).unwrap();
        let plan = Era5ChunkPlan::from_selection(&surf, &sel).unwrap();
        assert_eq!(plan.total_chunks, 1);
        assert_eq!(plan.jobs[0].logical_byte_ranges.len(), 1);
        assert_eq!(
            plan.jobs[0].logical_byte_ranges[0],
            ByteRange::new(0, surf.chunk_byte_len).unwrap()
        );
        assert!(plan.jobs[0].full_coverage);

        let cfg = Era5PlanConfig {
            objective: Objective::Bandwidth,
            ..Era5PlanConfig::default()
        };
        let probe = decide_era5_prefix_probe(&surf, &plan.jobs[0], Some(2_318_672), &cfg).unwrap();
        assert!(probe.skip_probe);
        assert_eq!(probe.strategy, Some(ReadStrategy::FullRead));
        assert_eq!(probe.reason, Era5DecisionReason::FullCoverage);

        let dir = uniform_surface_dir(2_318_672);
        let profile = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        let obj_plan = plan_era5_object(
            "arco-hourly",
            &surf,
            &plan.jobs[0],
            &dir,
            2_318_672,
            0,
            false,
            surf.chunk_byte_len,
            &profile,
            &cfg,
        )
        .unwrap();
        assert_eq!(obj_plan.strategy, ReadStrategy::FullRead);
        assert_eq!(obj_plan.reason, Era5DecisionReason::FullCoverage);
        assert_eq!(obj_plan.estimated_wire_bytes, 2_318_672);
        // SC-003 full-field ceiling: <= 110% of object size.
        assert!(obj_plan.estimated_wire_bytes as f64 <= 2_318_672.0 * 1.10);
    }

    #[test]
    fn pinned_arco_era5_sparse_point_ratios_under_bandwidth() {
        // Pinned surface object: 2m_temperature/600000.0.0 = 2,318,672 B, block 3 = [866717, 1160973)
        let surf = era5_surface_desc();
        let mut s_slices = BTreeMap::new();
        s_slices.insert("time".into(), SliceRange::new(600_000, 600_001).unwrap());
        let s_pts = PointSelection::new(
            vec!["latitude".into(), "longitude".into()],
            vec![vec![360, 720]],
        )
        .unwrap();
        let s_sel = CompiledSelection::compile(&surf, &s_slices, Some(&s_pts), false).unwrap();
        let s_job = &Era5ChunkPlan::from_selection(&surf, &s_sel).unwrap().jobs[0];

        let surf_obj_len = 2_318_672u64;
        let mut s_ranges = vec![(48u64, 288_900u64), (288_900, 577_800), (577_800, 866_717)];
        s_ranges.push((866_717, 1_160_973)); // exact pinned block 3
        s_ranges.extend([
            (1_160_973, 1_450_000),
            (1_450_000, 1_740_000),
            (1_740_000, 2_030_000),
            (2_030_000, surf_obj_len),
        ]);
        let s_dir = synthetic_directory(721 * 1440 * 4, 524_288, &s_ranges, surf_obj_len);
        let bw_cfg = Era5PlanConfig {
            objective: Objective::Bandwidth,
            ..Era5PlanConfig::default()
        };
        let profile = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        let s_plan = plan_era5_object(
            "arco-hourly",
            &surf,
            s_job,
            &s_dir,
            surf_obj_len,
            4096,
            false,
            4,
            &profile,
            &bw_cfg,
        )
        .unwrap();
        assert_eq!(s_plan.strategy, ReadStrategy::ExactRanges);
        assert_eq!(s_plan.estimated_wire_bytes, 298_352);
        assert!(s_plan.estimated_wire_bytes as f64 <= surf_obj_len as f64 * 0.20);
        assert_eq!(s_plan.prefix_accounting.directory_bytes, 48);
        assert_eq!(s_plan.prefix_accounting.reused_payload_bytes, 0);
        assert_eq!(s_plan.prefix_accounting.unused_prefix_bytes, 4048);

        // Pinned pressure-level object: temperature/600000.0.0.0 = 85,420,576 B, block 3 = [850846, 1144420)
        let pres = era5_pressure_desc();
        let mut p_slices = BTreeMap::new();
        p_slices.insert("time".into(), SliceRange::new(600_000, 600_001).unwrap());
        p_slices.insert("level".into(), SliceRange::new(0, 1).unwrap());
        let p_pts = PointSelection::new(
            vec!["latitude".into(), "longitude".into()],
            vec![vec![360, 720]],
        )
        .unwrap();
        let p_sel = CompiledSelection::compile(&pres, &p_slices, Some(&p_pts), false).unwrap();
        let p_job = &Era5ChunkPlan::from_selection(&pres, &p_sel).unwrap().jobs[0];

        let pres_obj_len = 85_420_576u64;
        let dir_len = (BLOSC_HEADER_BYTES + 294 * 4) as u64; // 1192 B
        let mut p_ranges = vec![
            (dir_len, 283_615),
            (283_615, 567_230),
            (567_230, 850_846),
            (850_846, 1_144_420), // exact pinned block 3
        ];
        let mut cur = 1_144_420u64;
        let rem_blocks = 290u64;
        let step = (pres_obj_len - cur) / rem_blocks;
        for i in 0..rem_blocks {
            let end = if i + 1 == rem_blocks {
                pres_obj_len
            } else {
                cur + step
            };
            p_ranges.push((cur, end));
            cur = end;
        }
        let p_dir = synthetic_directory(37 * 721 * 1440 * 4, 524_288, &p_ranges, pres_obj_len);
        let p_plan = plan_era5_object(
            "arco-hourly",
            &pres,
            p_job,
            &p_dir,
            pres_obj_len,
            4096,
            false,
            4,
            &profile,
            &bw_cfg,
        )
        .unwrap();
        assert_eq!(p_plan.strategy, ReadStrategy::ExactRanges);
        assert_eq!(p_plan.estimated_wire_bytes, 297_670);
        assert!(p_plan.estimated_wire_bytes as f64 <= pres_obj_len as f64 * 0.20);
        assert_eq!(p_plan.prefix_accounting.directory_bytes, 1192);
        assert_eq!(p_plan.range_plan.unwrap().ranges[0].members[0].logical_block_idx, 3);
    }

    #[test]
    fn prefix_reuse_extension_and_reassembly_avoid_refetching() {
        // Object where block 0 lies completely inside the 4096-byte prefix and block 1 straddles it.
        let nbytes = 721u32 * 1440 * 4;
        let blocksize = 524_288u32;
        let obj_len = 2_000_000u64;
        let ranges = [
            (48u64, 2000u64),    // block 0: completely inside 4096 B prefix
            (2000, 10_000),      // block 1: straddles 4096 B prefix
            (10_000, 300_000),
            (300_000, 600_000),
            (600_000, 900_000),
            (900_000, 1_200_000),
            (1_200_000, 1_500_000),
            (1_500_000, obj_len),
        ];
        let dir = synthetic_directory(nbytes, blocksize, &ranges, obj_len);
        let logical = vec![
            ByteRange::from_offset_len(0, 4).unwrap(),        // block 0
            ByteRange::from_offset_len(524_288, 4).unwrap(),  // block 1
        ];
        let rp = plan_blosc_block_ranges(&dir, &logical, 4096, 0).unwrap();
        assert_eq!(rp.prefix_satisfied_blocks.len(), 1);
        assert_eq!(rp.prefix_satisfied_blocks[0].logical_block_idx, 0);
        assert_eq!(rp.ranges.len(), 1);
        assert_eq!(rp.ranges[0].fetch_range, ByteRange::new(4096, 10_000).unwrap());
        assert_eq!(rp.ranges[0].full_physical_span, ByteRange::new(2000, 10_000).unwrap());
        assert_eq!(rp.reused_prefix_bytes, (2000 - 48) + (4096 - 2000));

        let acct = compute_prefix_accounting(
            48,
            4096,
            &required_blocks_for_byte_ranges(&dir, &logical).unwrap(),
        );
        assert_eq!(acct.directory_bytes, 48);
        assert_eq!(acct.reused_payload_bytes, 4048);
        assert_eq!(acct.unused_prefix_bytes, 0);
        assert_eq!(acct.total_prefix_bytes(), 4096);

        // Verify reassembly matches synthetic full buffer byte-for-byte.
        let full: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let prefix = &full[..4096];
        let tail = &full[4096..10_000];
        let b0 = assemble_range_from_prefix(prefix, None, ByteRange::new(48, 2000).unwrap()).unwrap();
        let b1 = assemble_range_from_prefix(prefix, Some(tail), ByteRange::new(2000, 10_000).unwrap()).unwrap();
        assert_eq!(b0, &full[48..2000]);
        assert_eq!(b1, &full[2000..10_000]);

        // Incremental prefix extension when initial read is shorter than directory length.
        let ext = plan_prefix_extension(16, 48, obj_len).unwrap();
        assert_eq!(ext, Some(ByteRange::new(16, 48).unwrap()));
        assert_eq!(plan_prefix_extension(48, 48, obj_len).unwrap(), None);
        assert!(plan_prefix_extension(16, (obj_len + 1) as usize, obj_len).is_err());

        // Bridge from BloscParseOutcome::NeedMoreDirectoryBytes.
        let surf = era5_surface_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let pts = PointSelection::new(vec!["latitude".into(), "longitude".into()], vec![vec![0, 0]]).unwrap();
        let sel = CompiledSelection::compile(&surf, &slices, Some(&pts), false).unwrap();
        let job = &Era5ChunkPlan::from_selection(&surf, &sel).unwrap().jobs[0];
        let short_prefix = build_blosc_prefix(
            nbytes,
            blocksize,
            obj_len as u32,
            &[],
            (BLOSC_COMPRESSOR_LZ4 << 5) | BLOSC_DOSHUFFLE,
        );
        let parsed = parse_blosc_directory(&short_prefix, Some(obj_len)).unwrap();
        let outcome = plan_era5_with_blosc_outcome(
            "arco",
            &surf,
            job,
            &parsed,
            obj_len,
            short_prefix.len(),
            true,
            4,
            &CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8),
            &Era5PlanConfig::default(),
        )
        .unwrap();
        assert_eq!(
            outcome,
            Era5DirectoryPlanOutcome::NeedMorePrefix {
                extension_range: ByteRange::new(16, 48).unwrap(),
                required_prefix_len: 48,
            }
        );
    }

    #[test]
    fn exact_vs_merged_ranges_respects_adjacent_bytes_and_objective() {
        let surf = era5_surface_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let pts = PointSelection::new(
            vec!["latitude".into(), "longitude".into()],
            vec![vec![0, 0], vec![120, 0]], // block 0 and block 1
        )
        .unwrap();
        let sel = CompiledSelection::compile(&surf, &slices, Some(&pts), false).unwrap();
        let job = &Era5ChunkPlan::from_selection(&surf, &sel).unwrap().jobs[0];

        // Case 1: Block 0 and block 1 are physically adjacent (gap = 0) -> ALWAYS merge to save 1 request!
        let obj_len = 2_318_672u64;
        let adj_dir = uniform_surface_dir(obj_len);
        let profile_low = CostProfileSnapshot::fixed(1, 1.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let bw_cfg = Era5PlanConfig {
            objective: Objective::Bandwidth,
            ..Era5PlanConfig::default()
        };
        let adj_plan = plan_era5_object("arco", &surf, job, &adj_dir, obj_len, 4096, false, 8, &profile_low, &bw_cfg).unwrap();
        assert_eq!(adj_plan.strategy, ReadStrategy::MergedRanges);
        assert_eq!(adj_plan.reason, Era5DecisionReason::MergedRangesOptimal);
        let rp = adj_plan.range_plan.unwrap();
        assert_eq!(rp.total_requests, 1);
        assert_eq!(rp.total_extra_bytes, 0);

        // Case 2: Non-adjacent with 64 KiB physical gap between block 0 and block 1.
        let gap_dir = synthetic_directory(
            721 * 1440 * 4,
            524_288,
            &[
                (48, 200_000),
                (200_000, 265_536),  // 64 KiB gap (unselected block 2 placed between 0 and 1!)
                (265_536, 465_536),  // wait: order blocks non-monotonically below!
                (465_536, 700_000),
                (700_000, 1_000_000),
                (1_000_000, 1_300_000),
                (1_300_000, 1_700_000),
                (1_700_000, obj_len),
            ],
            obj_len,
        );
        // Swap physical ranges of block 1 and block 2 so blocks 0 and 1 are separated by a 65,536 B gap.
        let mut non_mono = gap_dir;
        non_mono.blocks[1].physical_range = ByteRange::new(265_536, 465_536).unwrap();
        non_mono.blocks[2].physical_range = ByteRange::new(200_000, 265_536).unwrap();

        // Bandwidth never accepts the 65,536 B gap -> stays ExactRanges.
        let bw_plan = plan_era5_object("arco", &surf, job, &non_mono, obj_len, 4096, false, 8, &profile_low, &bw_cfg).unwrap();
        assert_eq!(bw_plan.strategy, ReadStrategy::ExactRanges);
        assert_eq!(bw_plan.range_plan.unwrap().total_extra_bytes, 0);

        // Auto with 5 ms latency & 1 slot (post-prefix refinement) merges because 64 KiB @ 100 MiB/s (0.625 ms) << 5 ms!
        let p5 = CostProfileSnapshot::fixed(2, 5.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let auto_cfg = Era5PlanConfig {
            objective: Objective::Auto,
            merge_gap_limit_bytes: 128 * 1024,
            ..Era5PlanConfig::default()
        };
        let auto_5 = plan_era5_object("arco", &surf, job, &non_mono, obj_len, 4096, true, 8, &p5, &auto_cfg).unwrap();
        assert_eq!(auto_5.strategy, ReadStrategy::MergedRanges);
        assert_eq!(auto_5.range_plan.unwrap().total_extra_bytes, 65_536);

        // Auto with 0.1 ms latency & 1 slot keeps ExactRanges because 0.625 ms > 0.1 ms!
        let p_tiny = CostProfileSnapshot::fixed(3, 0.1, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let auto_tiny = plan_era5_object("arco", &surf, job, &non_mono, obj_len, 4096, true, 8, &p_tiny, &auto_cfg).unwrap();
        assert_eq!(auto_tiny.strategy, ReadStrategy::ExactRanges);

        // Auto with 50 ms latency BEFORE fetching prefix favors FullRead (1 wave vs 2 sequential waves).
        let p50 = CostProfileSnapshot::fixed(4, 50.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let auto_50_pre = plan_era5_object("arco", &surf, job, &non_mono, obj_len, 4096, false, 8, &p50, &auto_cfg).unwrap();
        assert_eq!(auto_50_pre.strategy, ReadStrategy::FullRead);
        assert_eq!(auto_50_pre.reason, Era5DecisionReason::FullReadOptimal);

        // Auto with 50 ms latency AFTER prefix is already fetched favors MergedRanges (1 wave, 461 KiB vs 2.3 MiB).
        let auto_50_post = plan_era5_object("arco", &surf, job, &non_mono, obj_len, 4096, true, 8, &p50, &auto_cfg).unwrap();
        assert_eq!(auto_50_post.strategy, ReadStrategy::MergedRanges);
        assert_eq!(auto_50_post.range_plan.unwrap().total_extra_bytes, 65_536);
    }

    #[test]
    fn contrasting_fixed_latency_matches_quickstart_for_auto_vs_bandwidth() {
        // Quickstart example: 1 x 2 MiB whole object vs 2 sequential requests totaling 256 KiB
        // (4,096 B prefix + 258,048 B block) at 100 MiB/s with 1 available slot.
        let surf = era5_surface_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let pts = PointSelection::new(vec!["latitude".into(), "longitude".into()], vec![vec![0, 0]]).unwrap();
        let sel = CompiledSelection::compile(&surf, &slices, Some(&pts), false).unwrap();
        let job = &Era5ChunkPlan::from_selection(&surf, &sel).unwrap().jobs[0];

        let whole = 2u64 * 1024 * 1024;
        let block0_len = 256u64 * 1024 - 4096;
        let dir = synthetic_directory(
            721 * 1440 * 4,
            524_288,
            &[
                (4096, 4096 + block0_len),
                (4096 + block0_len, 520_000),
                (520_000, 780_000),
                (780_000, 1_040_000),
                (1_040_000, 1_300_000),
                (1_300_000, 1_560_000),
                (1_560_000, 1_820_000),
                (1_820_000, whole),
            ],
            whole,
        );
        let p50 = CostProfileSnapshot::fixed(1, 50.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let p1 = CostProfileSnapshot::fixed(2, 1.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let auto_cfg = Era5PlanConfig {
            objective: Objective::Auto,
            ..Era5PlanConfig::default()
        };
        let bw_cfg = Era5PlanConfig {
            objective: Objective::Bandwidth,
            ..Era5PlanConfig::default()
        };

        // At 50 ms latency: auto picks FullRead; bandwidth picks ExactRanges.
        let a50 = plan_era5_object("arco", &surf, job, &dir, whole, 4096, false, 4, &p50, &auto_cfg).unwrap();
        let b50 = plan_era5_object("arco", &surf, job, &dir, whole, 4096, false, 4, &p50, &bw_cfg).unwrap();
        assert_eq!(a50.strategy, ReadStrategy::FullRead);
        assert_eq!(a50.reason, Era5DecisionReason::FullReadOptimal);
        assert_eq!(b50.strategy, ReadStrategy::ExactRanges);
        assert_eq!(b50.estimated_wire_bytes, 256 * 1024);

        // At 1 ms latency: both auto and bandwidth pick ExactRanges.
        let a1 = plan_era5_object("arco", &surf, job, &dir, whole, 4096, false, 4, &p1, &auto_cfg).unwrap();
        let b1 = plan_era5_object("arco", &surf, job, &dir, whole, 4096, false, 4, &p1, &bw_cfg).unwrap();
        assert_eq!(a1.strategy, ReadStrategy::ExactRanges);
        assert_eq!(a1.estimated_wire_bytes, 256 * 1024);
        assert_eq!(b1.strategy, ReadStrategy::ExactRanges);
        assert_eq!(b1.estimated_wire_bytes, 256 * 1024);
    }

    #[test]
    fn falls_back_to_full_read_on_ineligible_pipelines_integrity_and_no_range() {
        let surf = era5_surface_desc();
        let zstd = era5_zstd_desc();
        let mut slices = BTreeMap::new();
        slices.insert("time".into(), SliceRange::new(0, 1).unwrap());
        let pts = PointSelection::new(vec!["latitude".into(), "longitude".into()], vec![vec![0, 0]]).unwrap();
        let sel = CompiledSelection::compile(&surf, &slices, Some(&pts), false).unwrap();
        let job = &Era5ChunkPlan::from_selection(&surf, &sel).unwrap().jobs[0];
        let profile = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);

        // Non-LZ4 Blosc pipeline -> FullRead.
        let cfg = Era5PlanConfig::default();
        let p_zstd = decide_era5_prefix_probe(&zstd, job, Some(1_000_000), &cfg).unwrap();
        assert!(p_zstd.skip_probe);
        assert_eq!(p_zstd.strategy, Some(ReadStrategy::FullRead));
        assert_eq!(p_zstd.reason, Era5DecisionReason::IneligiblePipeline);

        // Whole-object checksum / integrity requirement -> FullRead.
        let int_cfg = Era5PlanConfig {
            require_whole_object_integrity: true,
            ..cfg
        };
        let p_int = decide_era5_prefix_probe(&surf, job, Some(1_000_000), &int_cfg).unwrap();
        assert!(p_int.skip_probe);
        assert_eq!(p_int.reason, Era5DecisionReason::WholeObjectIntegrityRequired);

        // Store without range reads -> FullRead.
        let no_range_cfg = Era5PlanConfig {
            supports_range_reads: false,
            ..cfg
        };
        let p_nr = decide_era5_prefix_probe(&surf, job, Some(1_000_000), &no_range_cfg).unwrap();
        assert!(p_nr.skip_probe);
        assert_eq!(p_nr.reason, Era5DecisionReason::RangeReadsUnsupported);

        // Blosc memcpyed frame -> FallbackToFullDecode -> FullRead plan (accounting for fetched prefix).
        let memcpy_prefix = build_blosc_prefix(16, 16, 32, &[], BLOSC_MEMCPYED);
        let parsed = parse_blosc_directory(&memcpy_prefix, Some(32)).unwrap();
        let bridged = plan_era5_with_blosc_outcome(
            "arco",
            &surf,
            job,
            &parsed,
            32,
            memcpy_prefix.len(),
            true,
            4,
            &profile,
            &cfg,
        )
        .unwrap();
        match bridged {
            Era5DirectoryPlanOutcome::Planned(pl) => {
                assert_eq!(pl.strategy, ReadStrategy::FullRead);
                assert_eq!(pl.reason, Era5DecisionReason::IneligiblePipeline);
                assert_eq!(pl.prefix_bytes, 16);
                assert_eq!(pl.prefix_accounting.unused_prefix_bytes, 16);
                assert_eq!(pl.estimated_wire_bytes, 48);
            }
            other => panic!("expected Planned FullRead fallback, got {other:?}"),
        }
    }
}
