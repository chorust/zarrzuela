//! Cost calibration profiles, candidate ranking, preview orchestration, and product/strategy
//! planners (T027/T033/T040/T046/T047/T048).

pub mod candidates;
pub mod cost;
pub mod era5;
pub mod forecast;
pub mod profile;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::catalog::{Catalog, CatalogAsset, EquivalenceProof};
use crate::codecs::blosc::BloscParseOutcome;
use crate::codecs::shard::ShardIndex;
use crate::layout::{ArrayDescriptor, CodecSpec, ShardingSpec};
use crate::manifest::{
    ManifestPinSet, PinnedObjectStore, validate_against_request,
};
use crate::model::{
    ArrayPath, ColumnDef, ColumnType, ObjectRole, Objective, OutputSchema,
    PlanCandidateRow, ScanRequest, SourceIdentity, SourceSpec, VersionManifest, ZarrzuelaError,
};
use crate::products::{
    ProductKind, identify_product, load_product_coordinates_for_request, resolve_product_query,
};
use crate::runtime::MemoryPool;
use crate::planner::candidates::{
    CandidateAuthStatus, CandidateInput, CandidateSemantics, SelectionContext,
    StrategyCostSummary, evaluate_candidates,
};
use crate::planner::cost::{
    PhaseWork, ReadStrategy, StrategyEstimate, StrategyInput, estimate_strategy,
    select_best_strategy_for_asset,
};
use crate::planner::era5::{
    Era5ChunkJob, Era5DirectoryPlanOutcome, Era5PlanConfig, plan_era5_with_blosc_outcome,
};
use crate::planner::forecast::{ShardReadChoice, choose_shard_strategy};
use crate::planner::profile::{CostProfileSnapshot, ProfileRegistry};
use crate::selection::CompiledSelection;
use crate::store::identity::{AccessScope, StoreBackend};
use crate::store::{
    ByteRange, CancelToken, ObjectMeta, ObjectStore, ReadOutcome, ReadRequest, VersionPin,
};

/// ObjectStore adapter enforcing the preview invariant from `contracts/sql.md`:
/// permits ONLY metadata, coordinate, publication/readiness, and explicitly allow-listed
/// exact shard-index byte ranges. Never fetches measurement object payloads or speculative
/// Blosc prefixes.
#[derive(Debug)]
pub struct MetadataOnlyObjectStore<S> {
    inner: S,
    allowed_index_ranges: BTreeMap<String, ByteRange>,
    preview_requests: AtomicU64,
    preview_bytes: AtomicU64,
}

impl<S: ObjectStore> MetadataOnlyObjectStore<S> {
    /// Wraps `inner` with strict preview-only read enforcement.
    #[must_use]
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            allowed_index_ranges: BTreeMap::new(),
            preview_requests: AtomicU64::new(0),
            preview_bytes: AtomicU64::new(0),
        }
    }

    /// Allow-lists one exact shard-index byte range on a measurement object so preview
    /// can inspect directory metadata without fetching measurement payloads.
    pub fn allow_exact_index_range(
        &mut self,
        key: impl Into<String>,
        range: ByteRange,
    ) -> &mut Self {
        self.allowed_index_ranges.insert(key.into(), range);
        self
    }

    #[must_use]
    pub fn preview_requests(&self) -> u64 {
        self.preview_requests.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn preview_bytes(&self) -> u64 {
        self.preview_bytes.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn record_preview(&self, requests: u64, bytes: u64) {
        if requests > 0 {
            self.preview_requests.fetch_add(requests, Ordering::AcqRel);
        }
        if bytes > 0 {
            self.preview_bytes.fetch_add(bytes, Ordering::AcqRel);
        }
    }

    fn check_role_allowed(&self, req: &ReadRequest, range: Option<ByteRange>) -> Result<(), ZarrzuelaError> {
        match req.role {
            ObjectRole::Metadata | ObjectRole::Coordinate | ObjectRole::Publication => Ok(()),
            ObjectRole::Measurement => {
                if let Some(requested) = range
                    && let Some(&allowed) = self.allowed_index_ranges.get(&req.key)
                    && requested == allowed
                {
                    return Ok(());
                }
                Err(ZarrzuelaError::invalid_selection(
                    "preview must not fetch measurement object payloads or speculative prefixes",
                ))
            }
        }
    }
}

impl<S: ObjectStore> ObjectStore for MetadataOnlyObjectStore<S> {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        req.cancel.check()?;
        // HEAD never transfers measurement payload bytes; still count preview request overhead.
        let res = self.inner.head_object(req);
        self.record_preview(1, 0);
        res
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        req.cancel.check()?;
        self.check_role_allowed(req, None)?;
        let res = self.inner.get_object(req);
        match &res {
            Ok(ReadOutcome::Present { wire_bytes, attempts, .. }) => {
                self.record_preview(u64::from((*attempts).max(1)), *wire_bytes);
            }
            Ok(ReadOutcome::Absent) | Err(_) => {
                self.record_preview(1, 0);
            }
        }
        res
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        req.cancel.check()?;
        self.check_role_allowed(req, Some(range))?;
        let res = self.inner.get_range(req, range);
        match &res {
            Ok(ReadOutcome::Present { wire_bytes, attempts, .. }) => {
                self.record_preview(u64::from((*attempts).max(1)), *wire_bytes);
            }
            Ok(ReadOutcome::Absent) | Err(_) => {
                self.record_preview(1, 0);
            }
        }
        res
    }

    fn backend(&self) -> StoreBackend {
        self.inner.backend()
    }

    fn canonical_root(&self) -> &str {
        self.inner.canonical_root()
    }

    fn supports_range_reads(&self) -> bool {
        self.inner.supports_range_reads()
    }
}

/// Thin `Arc<dyn ObjectStore>` wrapper implementing `ObjectStore` for generic adapters.
struct SharedStore(Arc<dyn ObjectStore>);

impl ObjectStore for SharedStore {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.0.head_object(req)
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_object(req)
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_range(req, range)
    }

    fn backend(&self) -> StoreBackend {
        self.0.backend()
    }

    fn canonical_root(&self) -> &str {
        self.0.canonical_root()
    }

    fn supports_range_reads(&self) -> bool {
        self.0.supports_range_reads()
    }
}

/// Thin wrapper implementing `ObjectStore` for boxed trait objects inside preview.
struct DynObjectStore(Box<dyn ObjectStore>);

impl ObjectStore for DynObjectStore {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.0.head_object(req)
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_object(req)
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_range(req, range)
    }

    fn backend(&self) -> StoreBackend {
        self.0.backend()
    }

    fn canonical_root(&self) -> &str {
        self.0.canonical_root()
    }

    fn supports_range_reads(&self) -> bool {
        self.0.supports_range_reads()
    }
}

/// Thin `Arc<T>` wrapper implementing `ObjectStore` so preview can share a single
/// [`MetadataOnlyObjectStore`] meter across descriptor bind, group probe, and coordinate reads.
struct ArcStore<S>(Arc<S>);

impl<S: ObjectStore> ObjectStore for ArcStore<S> {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.0.head_object(req)
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_object(req)
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_range(req, range)
    }

    fn backend(&self) -> StoreBackend {
        self.0.backend()
    }

    fn canonical_root(&self) -> &str {
        self.0.canonical_root()
    }

    fn supports_range_reads(&self) -> bool {
        self.0.supports_range_reads()
    }
}

pub(crate) fn build_pinned_versions_map(
    pin_set: Option<&ManifestPinSet>,
) -> BTreeMap<String, VersionPin> {
    let mut map = BTreeMap::new();
    if let Some(pins) = pin_set {
        for (key, exp) in pins.iter() {
            if let crate::manifest::PinExpectation::Present { version, .. } = exp {
                map.insert(key.to_owned(), VersionPin::Exact(version.clone()));
            }
        }
    }
    map
}

/// Infers the trusted weather product kind for a bound descriptor using collection ID,
/// canonical URI, product-specific request arguments, and (for direct local sharded stores)
/// a parent-group product identifier. Publication flags alone are generic metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_product_for_array(
    request: &ScanRequest,
    collection_id: Option<&str>,
    canonical_source: &str,
    descriptor: &ArrayDescriptor,
    store: &dyn ObjectStore,
    scope: &AccessScope,
    pin_set: Option<&ManifestPinSet>,
    cancel: &CancelToken,
) -> ProductKind {
    let initial = match identify_product(&request.source, collection_id, Some(canonical_source)) {
        ProductKind::Generic if request.init_time.is_some() || request.lead_range.is_some() => {
            ProductKind::WeatherNext3
        }
        ProductKind::Generic
            if request.time_range.is_some()
                || request.level.is_some()
                || request.allow_preliminary =>
        {
            ProductKind::Era5
        }
        other => other,
    };
    if initial == ProductKind::Generic
        && scope.backend() == StoreBackend::Local
        && descriptor.sharding().is_some()
        && let Some((group_prefix, _)) = request.array_path.as_str().rsplit_once('/')
    {
        let group_meta_key = format!("{group_prefix}/zarr.json");
        let allow_probe = pin_set.is_none_or(|pins| pins.is_pinned(&group_meta_key));
        if allow_probe
            && let Ok(greq) = ReadRequest::new(
                scope.clone(),
                group_meta_key,
                ObjectRole::Metadata,
                VersionPin::Any,
                cancel.clone(),
            )
            && let Ok(ReadOutcome::Present { data, .. }) = store.get_object(&greq)
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&data)
            && let Some(attrs) = val.get("attributes").and_then(serde_json::Value::as_object)
            && matches!(
                attrs.get("source").and_then(serde_json::Value::as_str),
                Some("weathernext3" | "synthetic-wn3")
            )
        {
            return ProductKind::WeatherNext3;
        }
    }
    initial
}

/// Candidate asset passed into [`plan_preview`].
#[derive(Clone)]
pub struct PreviewCandidateAsset {
    pub asset_id: String,
    pub canonical_source: String,
    pub collection_id: Option<String>,
    pub equivalence: Option<EquivalenceProof>,
    pub auth: CandidateAuthStatus,
    pub billing_key: String,
    pub store: Option<Arc<dyn ObjectStore>>,
    pub scope: Option<AccessScope>,
    pub supports_range_reads: bool,
    pub available_slots: usize,
    pub publication_available: bool,
    pub publication_error: Option<String>,
    pub coordinate_signature: Option<String>,
    pub coverage_digest: Option<String>,
    pub known_object_sizes: Option<BTreeMap<String, u64>>,
}

impl std::fmt::Debug for PreviewCandidateAsset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewCandidateAsset")
            .field("asset_id", &self.asset_id)
            .field("canonical_source", &self.canonical_source)
            .field("collection_id", &self.collection_id)
            .field("auth", &self.auth)
            .field("billing_key", &self.billing_key)
            .field("has_store", &self.store.is_some())
            .field("publication_available", &self.publication_available)
            .finish()
    }
}

/// Input parameters for projection-aware [`plan_preview`].
#[derive(Debug, Clone)]
pub struct PreviewRequest {
    pub request: ScanRequest,
    /// Projected output columns (`None` means all columns of each candidate schema).
    pub projection_columns: Option<Vec<String>>,
    pub candidates: Vec<PreviewCandidateAsset>,
    pub primary_asset: Option<String>,
    pub required_billing_key: Option<String>,
    /// Pre-parsed replay manifest, validated BEFORE any metadata read occurs.
    pub version_manifest: Option<VersionManifest>,
    pub cancel: CancelToken,
    pub require_whole_object_integrity: bool,
}

/// Output of [`plan_preview`], containing `zarrzuela_plan` rows, the winning asset metadata
/// (when uniquely selected), frozen calibration profile provenance, and separate preview traffic.
#[derive(Debug, Clone)]
pub struct PlanPreviewResult {
    pub rows: Vec<PlanCandidateRow>,
    pub selected_asset_id: Option<String>,
    pub selected_strategy: Option<ReadStrategy>,
    pub selected_descriptor: Option<ArrayDescriptor>,
    pub selected_schema: Option<OutputSchema>,
    pub selected_selection: Option<CompiledSelection>,
    pub decision_reason: String,
    pub uncertain: bool,
    pub objective: Objective,
    pub profile: CostProfileSnapshot,
    pub profile_json: String,
    pub pin_set: Option<Arc<ManifestPinSet>>,
    pub preview_requests: u64,
    pub preview_bytes: u64,
    pub error: Option<ZarrzuelaError>,
}

impl PlanPreviewResult {
    /// Converts a successful unique selection into an immutable [`ExecutionPlanPin`] so
    /// execution-time refinement uses the exact same asset and frozen profile snapshot.
    pub fn into_execution_pin(
        &self,
        canonical_source: impl Into<String>,
        memory_budget_bytes: u64,
    ) -> Result<ExecutionPlanPin, ZarrzuelaError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        let asset_id = self.selected_asset_id.clone().ok_or_else(|| {
            ZarrzuelaError::pin_required("no uniquely selected asset available for execution")
        })?;
        let initial_strategy = self.selected_strategy.ok_or_else(|| {
            ZarrzuelaError::unavailable("no feasible strategy selected for execution")
        })?;
        let desc = self.selected_descriptor.as_ref().ok_or_else(|| {
            ZarrzuelaError::unavailable("selected asset descriptor missing")
        })?;
        let schema = self.selected_schema.as_ref().ok_or_else(|| {
            ZarrzuelaError::unavailable("selected asset schema missing")
        })?;
        Ok(ExecutionPlanPin {
            asset_id,
            canonical_source: canonical_source.into(),
            metadata_digest: desc.metadata_digest.clone(),
            objective: self.objective,
            frozen_profile: self.profile.clone(),
            memory_budget_bytes,
            initial_strategy,
            pin_set: self.pin_set.clone(),
            output_schema_fingerprint: schema.fingerprint().to_owned(),
        })
    }
}

/// Immutable asset and profile pin carried from preview/bind into execution-time refinement.
///
/// Prevents switching assets during in-object directory/index refinement and enforces the
/// frozen calibration profile snapshot throughout the execution.
#[derive(Debug, Clone)]
pub struct ExecutionPlanPin {
    pub asset_id: String,
    pub canonical_source: String,
    pub metadata_digest: String,
    pub objective: Objective,
    pub frozen_profile: CostProfileSnapshot,
    pub memory_budget_bytes: u64,
    pub initial_strategy: ReadStrategy,
    pub pin_set: Option<Arc<ManifestPinSet>>,
    pub output_schema_fingerprint: String,
}

impl ExecutionPlanPin {
    /// Refines the physical read strategy on the SAME pinned asset using the frozen profile.
    ///
    /// Rejects any attempt to switch assets with [`ErrorCode::InvalidSelection`] and returns
    /// [`ErrorCode::BudgetExceeded`] if no candidate strategy fits `memory_budget_bytes`.
    pub fn refine_strategy(
        &self,
        candidates: &[StrategyEstimate],
    ) -> Result<StrategyEstimate, ZarrzuelaError> {
        if candidates.is_empty() {
            return Err(ZarrzuelaError::unavailable(format!(
                "no strategy estimates available for pinned asset '{}'",
                self.asset_id
            )));
        }
        for est in candidates {
            if est.asset_id != self.asset_id {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "cannot switch asset from '{}' to '{}' during execution refinement",
                    self.asset_id, est.asset_id
                )));
            }
        }
        select_best_strategy_for_asset(self.objective, candidates).ok_or_else(|| {
            ZarrzuelaError::budget_exceeded(format!(
                "no feasible read strategy for pinned asset '{}' fits memory budget {} bytes",
                self.asset_id, self.memory_budget_bytes
            ))
        })
    }

    /// Refines an ERA5 Blosc object plan after reading its prefix/directory using the frozen
    /// profile snapshot without switching assets.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_era5_blosc(
        &self,
        desc: &ArrayDescriptor,
        job: &Era5ChunkJob,
        outcome: &BloscParseOutcome,
        object_size_bytes: u64,
        fetched_prefix_len: usize,
        prefix_already_fetched: bool,
        gathered_bytes: u64,
        config: &Era5PlanConfig,
    ) -> Result<Era5DirectoryPlanOutcome, ZarrzuelaError> {
        let mut locked = *config;
        locked.objective = self.objective;
        locked.memory_budget_bytes = self.memory_budget_bytes;
        plan_era5_with_blosc_outcome(
            &self.asset_id,
            desc,
            job,
            outcome,
            object_size_bytes,
            fetched_prefix_len,
            prefix_already_fetched,
            gathered_bytes,
            &self.frozen_profile,
            &locked,
        )
    }

    /// Refines a WN3 shard read strategy after parsing its directory using the frozen profile
    /// snapshot without switching assets.
    pub fn refine_forecast_shard(
        &self,
        _sharding: &ShardingSpec,
        index: &ShardIndex,
        inner_coords_list: &[Vec<u64>],
        merge_gap_limit_bytes: u64,
    ) -> Result<ShardReadChoice, ZarrzuelaError> {
        choose_shard_strategy(
            index,
            inner_coords_list,
            self.objective,
            &self.frozen_profile,
            merge_gap_limit_bytes,
        )
    }
}

/// Resolves collection candidates (and optional `zarrzuela:primary_asset`) from a loaded
/// STAC 1.1 [`Catalog`] without opening any remote or data objects.
pub fn resolve_candidates_from_catalog(
    catalog: &Catalog,
    collection_id: &str,
    explicit_asset: Option<&str>,
) -> Result<(Option<String>, Vec<CatalogAsset>), ZarrzuelaError> {
    let col = catalog.resolve_collection(collection_id)?;
    if let Some(asset_id) = explicit_asset {
        let asset = catalog.resolve_asset(collection_id, asset_id)?;
        return Ok((col.primary_asset.clone(), vec![asset.clone()]));
    }
    let assets: Vec<CatalogAsset> = col.assets.values().cloned().collect();
    Ok((col.primary_asset.clone(), assets))
}

/// Binds a Zarr v3 (`zarr.json`) or v2 (`.zarray` + optional `.zattrs`) array descriptor
/// through an authorized [`ObjectStore`] using `ObjectRole::Metadata`.
///
/// Propagates `AccessDenied`, `SourceChanged`, `Cancelled`, and `CorruptData` directly.
pub fn bind_array_descriptor(
    store: &dyn ObjectStore,
    scope: &AccessScope,
    array_path: &ArrayPath,
    cancel: &CancelToken,
) -> Result<ArrayDescriptor, ZarrzuelaError> {
    bind_array_descriptor_pinned(store, scope, array_path, None, cancel)
}

/// Like [`bind_array_descriptor`], consulting an optional [`ManifestPinSet`] so a Zarr v2
/// replay manifest never probes an unpinned `zarr.json` (and vice versa).
pub fn bind_array_descriptor_pinned(
    store: &dyn ObjectStore,
    scope: &AccessScope,
    array_path: &ArrayPath,
    pin_set: Option<&ManifestPinSet>,
    cancel: &CancelToken,
) -> Result<ArrayDescriptor, ZarrzuelaError> {
    bind_array_descriptor_with_hint(store, scope, array_path, pin_set, true, cancel)
}

fn bind_array_descriptor_with_hint(
    store: &dyn ObjectStore,
    scope: &AccessScope,
    array_path: &ArrayPath,
    pin_set: Option<&ManifestPinSet>,
    probe_v3_first: bool,
    cancel: &CancelToken,
) -> Result<ArrayDescriptor, ZarrzuelaError> {
    let v3_key = format!("{}/zarr.json", array_path.as_str());
    let zarray_key = format!("{}/.zarray", array_path.as_str());
    let zattrs_key = format!("{}/.zattrs", array_path.as_str());

    let try_v3 = match pin_set {
        Some(pins) => pins.is_pinned(&v3_key),
        None => probe_v3_first,
    };

    if try_v3 {
        let v3_req = ReadRequest::new(
            scope.clone(),
            v3_key,
            ObjectRole::Metadata,
            VersionPin::Any,
            cancel.clone(),
        )?;
        match store.get_object(&v3_req)? {
            ReadOutcome::Present { data, .. } => {
                let text = std::str::from_utf8(&data).map_err(|_| {
                    ZarrzuelaError::corrupt_data("zarr.json metadata is not valid UTF-8")
                })?;
                return ArrayDescriptor::from_v3(array_path.clone(), text);
            }
            ReadOutcome::Absent => {}
        }
    }

    let zarray_req = ReadRequest::new(
        scope.clone(),
        zarray_key,
        ObjectRole::Metadata,
        VersionPin::Any,
        cancel.clone(),
    )?;
    let zarray_bytes = match store.get_object(&zarray_req)? {
        ReadOutcome::Present { data, .. } => data,
        ReadOutcome::Absent => {
            return Err(ZarrzuelaError::unavailable(format!(
                "array metadata not found at '{}'",
                array_path.as_str()
            )));
        }
    };
    let zarray_text = std::str::from_utf8(&zarray_bytes).map_err(|_| {
        ZarrzuelaError::corrupt_data(".zarray metadata is not valid UTF-8")
    })?;

    let try_zattrs = match pin_set {
        Some(pins) => pins.is_pinned(&zattrs_key),
        None => true,
    };
    let zattrs_text = if try_zattrs {
        let zattrs_req = ReadRequest::new(
            scope.clone(),
            zattrs_key,
            ObjectRole::Metadata,
            VersionPin::Any,
            cancel.clone(),
        )?;
        match store.get_object(&zattrs_req)? {
            ReadOutcome::Present { data, .. } => {
                let s = String::from_utf8(data).map_err(|_| {
                    ZarrzuelaError::corrupt_data(".zattrs metadata is not valid UTF-8")
                })?;
                Some(s)
            }
            ReadOutcome::Absent => None,
        }
    } else {
        None
    };

    ArrayDescriptor::from_v2(array_path.clone(), zarray_text, zattrs_text.as_deref())
}

/// Builds the canonical SQL output schema for an index-mode scan matching `contracts/sql.md`.
pub fn build_index_output_schema(
    desc: &ArrayDescriptor,
    has_points: bool,
) -> Result<OutputSchema, ZarrzuelaError> {
    let mut cols = Vec::with_capacity(desc.rank() + usize::from(has_points) + 2);
    for axis in &desc.axes {
        cols.push(ColumnDef::new(
            format!("{}_idx", axis.name),
            ColumnType::BigInt,
            false,
        ));
    }
    if has_points {
        cols.push(ColumnDef::new("point_id", ColumnType::BigInt, false));
    }
    cols.push(ColumnDef::new("value", desc.value_column_type(), true));
    cols.push(ColumnDef::new("units", ColumnType::Varchar, true));
    OutputSchema::new(cols)
}

/// Returns a deterministic codec-pipeline identifier used to isolate CPU calibration profiles.
#[must_use]
pub fn codec_chain_label(desc: &ArrayDescriptor) -> String {
    if let Some(sharding) = desc.sharding() {
        let mut parts = vec!["sharding_indexed".to_owned()];
        for c in &sharding.inner_codecs {
            parts.push(codec_spec_label(c));
        }
        return parts.join("+");
    }
    if desc.codec_pipeline.codecs.is_empty() {
        return "raw".to_owned();
    }
    desc.codec_pipeline
        .codecs
        .iter()
        .map(codec_spec_label)
        .collect::<Vec<_>>()
        .join("+")
}

fn codec_spec_label(spec: &CodecSpec) -> String {
    match spec {
        CodecSpec::Bytes { endian } => format!("bytes:{endian:?}").to_ascii_lowercase(),
        CodecSpec::Transpose { order } => format!("transpose:{order:?}"),
        CodecSpec::Blosc(cfg) => {
            format!("blosc:{}:{}:{:?}", cfg.cname, cfg.clevel, cfg.shuffle).to_ascii_lowercase()
        }
        CodecSpec::Zstd(cfg) => format!("zstd:{}", cfg.level),
        CodecSpec::Gzip(cfg) => format!("gzip:{}", cfg.level),
        CodecSpec::Zlib(cfg) => format!("zlib:{}", cfg.level),
        CodecSpec::Crc32c => "crc32c".to_owned(),
    }
}

/// Computes a deterministic digest over fill value, missing markers, and linear packing rules
/// so candidate assets with different missingness semantics are never treated as equivalent.
#[must_use]
pub fn missing_rules_digest(desc: &ArrayDescriptor) -> String {
    let mut hasher = Sha256::new();
    let encoded_fill = serde_json::to_vec(&desc.fill_value).unwrap_or_default();
    hasher.update((encoded_fill.len() as u64).to_le_bytes());
    hasher.update(&encoded_fill);
    let encoded_missing = serde_json::to_vec(&desc.missing_values).unwrap_or_default();
    hasher.update((encoded_missing.len() as u64).to_le_bytes());
    hasher.update(&encoded_missing);
    let encoded_pack = serde_json::to_vec(&desc.packing).unwrap_or_default();
    hasher.update((encoded_pack.len() as u64).to_le_bytes());
    hasher.update(&encoded_pack);
    hex_encode(&hasher.finalize())
}

/// Computes a deterministic digest over axis shape and coordinate metadata available at preview.
#[must_use]
pub fn default_coordinate_signature(desc: &ArrayDescriptor) -> String {
    let mut hasher = Sha256::new();
    hasher.update((desc.rank() as u64).to_le_bytes());
    for axis in &desc.axes {
        hasher.update((axis.name.len() as u64).to_le_bytes());
        hasher.update(axis.name.as_bytes());
        hasher.update(axis.len.to_le_bytes());
    }
    hex_encode(&hasher.finalize())
}

/// Extracts semantic identity fields used by [`candidates::evaluate_candidates`].
#[must_use]
pub fn extract_candidate_semantics(
    desc: &ArrayDescriptor,
    schema: &OutputSchema,
    coordinate_signature: Option<String>,
    coverage_digest: Option<String>,
    publication_available: bool,
    publication_error: Option<String>,
) -> CandidateSemantics {
    let var_id = desc
        .array_path
        .as_str()
        .rsplit('/')
        .next()
        .unwrap_or(desc.array_path.as_str())
        .to_owned();
    CandidateSemantics {
        variable_identity: var_id,
        units: desc.units.clone(),
        axis_order: desc.axes.iter().map(|a| a.name.clone()).collect(),
        grid_shape: desc.shape.clone(),
        coordinate_signature: coordinate_signature
            .unwrap_or_else(|| default_coordinate_signature(desc)),
        coverage_digest: coverage_digest
            .unwrap_or_else(|| format!("shape:{:?}", desc.shape)),
        publication_available,
        publication_error,
        missing_rules_digest: missing_rules_digest(desc),
        output_schema_fingerprint: schema.fingerprint().to_owned(),
    }
}

/// Computes projection-aware strategy estimates for one candidate asset using only metadata
/// (and optional already-known object sizes), never extrapolating unknown compressed sizes as 0.
#[allow(clippy::too_many_arguments)]
pub fn estimate_candidate_strategies(
    asset_id: &str,
    desc: &ArrayDescriptor,
    selection: &CompiledSelection,
    projection_columns: &[String],
    objective: Objective,
    profile: &CostProfileSnapshot,
    memory_budget_bytes: u64,
    supports_range_reads: bool,
    require_whole_object_integrity: bool,
    preview_requests: u64,
    preview_bytes: u64,
    known_object_sizes: Option<&BTreeMap<String, u64>>,
) -> Vec<StrategyEstimate> {
    let value_projected = projection_columns.iter().any(|c| c == "value");

    // Empty selection or projection excluding measurements skips all payload I/O.
    if selection.is_empty() || !value_projected {
        let peak = selection.estimated_memory_bytes();
        return vec![estimate_strategy(
            objective,
            profile,
            &StrategyInput {
                asset_id: asset_id.to_owned(),
                strategy: ReadStrategy::IndexOnly,
                phases: vec![PhaseWork::known(0, 0)],
                decoded_bytes: Some(0),
                gathered_bytes: Some(0),
                peak_bytes: Some(peak),
                memory_budget_bytes,
                full_coverage: selection.is_empty(),
                partial_addressable: false,
                preview_requests,
                preview_bytes,
            },
        )];
    }

    let sel_mem = selection.estimated_memory_bytes();
    let elem_bytes = desc.dtype.byte_width() as u64;
    let gathered_bytes = selection
        .total_rows()
        .try_into()
        .ok()
        .and_then(|rows: u64| rows.checked_mul(elem_bytes));
    let total_units = selection.total_decode_units();
    let touched_chunks = u64::try_from(total_units).ok();
    let is_full_coverage =
        selection.total_rows() >= u128::from(desc.element_count) && desc.element_count > 0;

    // Uncompressed non-sharded arrays have statically known exact chunk wire sizes.
    let has_compression = desc.codec_pipeline.codecs.iter().any(|c| {
        matches!(
            c,
            CodecSpec::Blosc(_) | CodecSpec::Zstd(_) | CodecSpec::Gzip(_) | CodecSpec::Zlib(_)
        )
    });
    let is_sharded = desc.sharding().is_some();

    if !is_sharded && !has_compression {
        let wire_bytes = touched_chunks.and_then(|n| n.checked_mul(desc.chunk_byte_len));
        let decoded_bytes = wire_bytes;
        let peak_bytes = sel_mem.checked_add(desc.chunk_byte_len);
        let reqs = touched_chunks.unwrap_or(u64::MAX);
        return vec![estimate_strategy(
            objective,
            profile,
            &StrategyInput {
                asset_id: asset_id.to_owned(),
                strategy: ReadStrategy::FullRead,
                phases: vec![match wire_bytes {
                    Some(b) => PhaseWork::known(reqs, b),
                    None => PhaseWork::unknown_bytes(reqs),
                }],
                decoded_bytes,
                gathered_bytes,
                peak_bytes,
                memory_budget_bytes,
                full_coverage: is_full_coverage,
                partial_addressable: false,
                preview_requests,
                preview_bytes,
            },
        )];
    }

    // Compressed or sharded arrays: only claim known wire bytes when every touched object's
    // exact byte size is already known; partial spans remain unknown (`None`) until directory
    // or shard-index inspection at execution.
    let partial_addressable =
        supports_range_reads && !require_whole_object_integrity && (is_sharded || desc.is_blosc_lz4_partial_eligible());

    let full_wire_bytes = if is_sharded {
        // For sharded arrays, total_decode_units counts inner tiles, not outer shards.
        // Only treat full size as known if caller supplied outer shard sizes and all cover.
        None
    } else if let (Some(sizes), Some(unit_count)) = (known_object_sizes, touched_chunks) {
        if unit_count <= 4096 {
            let mut sum = 0_u64;
            let mut all_known = true;
            for plan in selection.iter_decode_units() {
                if let Ok(key) = desc.chunk_object_key(&plan.key.outer_chunk_coords)
                    && let Some(&sz) = sizes.get(&key)
                {
                    match sum.checked_add(sz) {
                        Some(next) => sum = next,
                        None => {
                            all_known = false;
                            break;
                        }
                    }
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known { Some(sum) } else { None }
        } else {
            None
        }
    } else {
        None
    };

    let full_decoded = touched_chunks.and_then(|n| n.checked_mul(desc.decode_unit_byte_len));
    let full_peak = sel_mem.checked_add(desc.chunk_byte_len);
    let full_reqs = touched_chunks.unwrap_or(1).max(1);

    let mut out = Vec::with_capacity(2);
    out.push(estimate_strategy(
        objective,
        profile,
        &StrategyInput {
            asset_id: asset_id.to_owned(),
            strategy: ReadStrategy::FullRead,
            phases: vec![match full_wire_bytes {
                Some(b) => PhaseWork::known(full_reqs, b),
                None => PhaseWork::unknown_bytes(full_reqs),
            }],
            decoded_bytes: full_decoded,
            gathered_bytes,
            peak_bytes: full_peak,
            memory_budget_bytes,
            full_coverage: is_full_coverage,
            partial_addressable,
            preview_requests,
            preview_bytes,
        },
    ));

    if partial_addressable && !is_full_coverage {
        // Two dependent phases (directory/index probe + range payload); compressed span unknown.
        out.push(estimate_strategy(
            objective,
            profile,
            &StrategyInput {
                asset_id: asset_id.to_owned(),
                strategy: ReadStrategy::ExactRanges,
                phases: vec![
                    PhaseWork::unknown_bytes(full_reqs),
                    PhaseWork::unknown_bytes(full_reqs),
                ],
                decoded_bytes: full_decoded,
                gathered_bytes,
                peak_bytes: sel_mem.checked_add(desc.decode_unit_byte_len),
                memory_budget_bytes,
                full_coverage: false,
                partial_addressable: true,
                preview_requests,
                preview_bytes,
            },
        ));
    }

    out
}

struct BoundCandidate<'a> {
    asset: &'a PreviewCandidateAsset,
    scope: &'a AccessScope,
    codec: String,
    descriptor: ArrayDescriptor,
    schema: OutputSchema,
    selection: CompiledSelection,
    projection: Vec<String>,
    preview_requests: u64,
    preview_bytes: u64,
}

struct PricedCandidate {
    descriptor: ArrayDescriptor,
    schema: OutputSchema,
    selection: CompiledSelection,
    strategy: ReadStrategy,
    strategies: Vec<StrategyEstimate>,
    profile: CostProfileSnapshot,
}

/// Runs projection-aware candidate ranking and preview planning.
///
/// Guarantees:
/// - Never reads measurement object payloads or speculative prefixes ([`MetadataOnlyObjectStore`]).
/// - Never mutates `profiles` (reads one frozen snapshot only — preview immutability).
/// - Validates any supplied `version_manifest` strictly BEFORE reading metadata, and pins
///   every preview read to its exact recorded object version.
pub fn plan_preview(
    input: &PreviewRequest,
    profiles: &ProfileRegistry,
) -> Result<PlanPreviewResult, ZarrzuelaError> {
    input.cancel.check()?;
    input.request.validate()?;

    let objective = input.request.objective;
    let budget_bytes = input.request.memory_budget.bytes();

    // Step 1: Validate any supplied replay manifest BEFORE touching any metadata store.
    let mut explicit_pin = input.request.asset.clone();
    let pin_set = match &input.version_manifest {
        Some(manifest) => {
            let pins = Arc::new(ManifestPinSet::from_manifest(manifest)?);
            pins.verify_metadata_present()?;

            // If manifest names an asset inside a collection, treat it as an explicit pin
            // and reject any conflicting caller pin before metadata reads.
            if let Some(m_asset) = manifest.asset_id.as_deref() {
                if let Some(caller_pin) = explicit_pin.as_deref()
                    && caller_pin != m_asset
                {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "manifest asset_id is incompatible with explicit asset pin",
                    ));
                }
                if matches!(input.request.source, SourceSpec::Collection { .. }) {
                    explicit_pin = Some(m_asset.to_owned());
                }
            }

            // Locate matching target candidate and validate source, collection, array_path,
            // selection, and projection BEFORE any metadata I/O.
            let target_cand = match explicit_pin.as_deref() {
                Some(pid) => input.candidates.iter().find(|c| c.asset_id == pid),
                None if input.candidates.len() == 1 => input.candidates.first(),
                None => input
                    .candidates
                    .iter()
                    .find(|c| normalize_cmp(&c.canonical_source) == pins.canonical_source()),
            };
            let Some(cand) = target_cand else {
                return Err(ZarrzuelaError::invalid_manifest(
                    "manifest does not match any authorized candidate source",
                ));
            };
            let resolved_src = SourceIdentity::new(
                cand.collection_id.clone(),
                Some(cand.asset_id.clone()),
                cand.canonical_source.clone(),
            )?;
            let check_proj = input
                .projection_columns
                .as_deref()
                .unwrap_or(&manifest.projection);
            validate_against_request(manifest, &input.request, &resolved_src, check_proj)?;
            Some(pins)
        }
        None => None,
    };

    let mut total_preview_requests = 0_u64;
    let mut total_preview_bytes = 0_u64;
    let mut cand_inputs: Vec<CandidateInput> = Vec::with_capacity(input.candidates.len());
    let mut bound = Vec::with_capacity(input.candidates.len());

    for cand in &input.candidates {
        input.cancel.check()?;

        // Skip touching unpinned assets when an explicit or manifest pin is active.
        if let Some(pid) = explicit_pin.as_deref()
            && cand.asset_id != pid
        {
            cand_inputs.push(CandidateInput {
                asset_id: cand.asset_id.clone(),
                equivalence: cand.equivalence.clone(),
                auth: cand.auth.clone(),
                billing_key: cand.billing_key.clone(),
                semantics: None,
                metadata_error: None,
                best_strategy: None,
            });
            continue;
        }

        // Gate authorization/billing before touching store.
        if !matches!(cand.auth, CandidateAuthStatus::Authorized) {
            cand_inputs.push(CandidateInput {
                asset_id: cand.asset_id.clone(),
                equivalence: cand.equivalence.clone(),
                auth: cand.auth.clone(),
                billing_key: cand.billing_key.clone(),
                semantics: None,
                metadata_error: None,
                best_strategy: None,
            });
            continue;
        }

        let (Some(store_arc), Some(scope)) = (&cand.store, &cand.scope) else {
            cand_inputs.push(CandidateInput {
                asset_id: cand.asset_id.clone(),
                equivalence: cand.equivalence.clone(),
                auth: cand.auth.clone(),
                billing_key: cand.billing_key.clone(),
                semantics: None,
                metadata_error: Some(ZarrzuelaError::unavailable(format!(
                    "asset '{}' store is unavailable for preview",
                    cand.asset_id
                ))),
                best_strategy: None,
            });
            continue;
        };

        // Wrap store in MetadataOnlyObjectStore (and PinnedObjectStore if manifest active).
        let meta_store_arc: Arc<MetadataOnlyObjectStore<DynObjectStore>> = match &pin_set {
            Some(pins) => {
                let pinned = match PinnedObjectStore::new(
                    SharedStore(Arc::clone(store_arc)),
                    Arc::clone(pins),
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        cand_inputs.push(CandidateInput {
                            asset_id: cand.asset_id.clone(),
                            equivalence: cand.equivalence.clone(),
                            auth: cand.auth.clone(),
                            billing_key: cand.billing_key.clone(),
                            semantics: None,
                            metadata_error: Some(err),
                            best_strategy: None,
                        });
                        continue;
                    }
                };
                Arc::new(MetadataOnlyObjectStore::new(DynObjectStore(Box::new(pinned))))
            }
            None => Arc::new(MetadataOnlyObjectStore::new(DynObjectStore(Box::new(
                SharedStore(Arc::clone(store_arc)),
            )))),
        };

        let initial_product = identify_product(
            &input.request.source,
            cand.collection_id.as_deref(),
            Some(&cand.canonical_source),
        );
        let desc = match bind_array_descriptor_with_hint(
            meta_store_arc.as_ref(),
            scope,
            &input.request.array_path,
            pin_set.as_deref(),
            initial_product != ProductKind::Era5,
            &input.cancel,
        ) {
            Ok(d) => d,
            Err(err) => {
                total_preview_requests =
                    total_preview_requests.saturating_add(meta_store_arc.preview_requests());
                total_preview_bytes =
                    total_preview_bytes.saturating_add(meta_store_arc.preview_bytes());
                cand_inputs.push(CandidateInput {
                    asset_id: cand.asset_id.clone(),
                    equivalence: cand.equivalence.clone(),
                    auth: cand.auth.clone(),
                    billing_key: cand.billing_key.clone(),
                    semantics: None,
                    metadata_error: Some(err),
                    best_strategy: None,
                });
                continue;
            }
        };

        // Resolve product rules (ERA5 / WeatherNext 3) via metadata/coordinate-only reads so
        // preview enforces publication, readiness, level, and coordinate schema parity.
        let product = detect_product_for_array(
            &input.request,
            cand.collection_id.as_deref(),
            &cand.canonical_source,
            &desc,
            meta_store_arc.as_ref(),
            scope,
            pin_set.as_deref(),
            &input.cancel,
        );

        let (schema, selection) = if product != ProductKind::Generic {
            let pinned_versions = build_pinned_versions_map(pin_set.as_deref());
            let mem = MemoryPool::new(input.request.memory_budget);
            let coord_store: Arc<dyn ObjectStore> = Arc::new(ArcStore(Arc::clone(&meta_store_arc)));
            let coords = match load_product_coordinates_for_request(
                product,
                &desc,
                coord_store,
                scope,
                &input.cancel,
                &mem,
                &pinned_versions,
                Some(&input.request),
            ) {
                Ok(c) => c,
                Err(err) => {
                    let p_reqs = meta_store_arc.preview_requests();
                    let p_bytes = meta_store_arc.preview_bytes();
                    total_preview_requests = total_preview_requests.saturating_add(p_reqs);
                    total_preview_bytes = total_preview_bytes.saturating_add(p_bytes);
                    cand_inputs.push(CandidateInput {
                        asset_id: cand.asset_id.clone(),
                        equivalence: cand.equivalence.clone(),
                        auth: cand.auth.clone(),
                        billing_key: cand.billing_key.clone(),
                        semantics: None,
                        metadata_error: Some(err),
                        best_strategy: Some(StrategyCostSummary {
                            strategy: "none".to_owned(),
                            estimated_ms: None,
                            requests: None,
                            wire_bytes: None,
                            decoded_bytes: None,
                            peak_bytes: None,
                            preview_requests: p_reqs,
                            preview_bytes: p_bytes,
                            feasible: false,
                        }),
                    });
                    continue;
                }
            };
            match resolve_product_query(product, &desc, &coords, &input.request) {
                Ok(dispatched) => (dispatched.schema().clone(), dispatched.selection().clone()),
                Err(err) => {
                    let p_reqs = meta_store_arc.preview_requests();
                    let p_bytes = meta_store_arc.preview_bytes();
                    total_preview_requests = total_preview_requests.saturating_add(p_reqs);
                    total_preview_bytes = total_preview_bytes.saturating_add(p_bytes);
                    cand_inputs.push(CandidateInput {
                        asset_id: cand.asset_id.clone(),
                        equivalence: cand.equivalence.clone(),
                        auth: cand.auth.clone(),
                        billing_key: cand.billing_key.clone(),
                        semantics: None,
                        metadata_error: Some(err),
                        best_strategy: Some(StrategyCostSummary {
                            strategy: "none".to_owned(),
                            estimated_ms: None,
                            requests: None,
                            wire_bytes: None,
                            decoded_bytes: None,
                            peak_bytes: None,
                            preview_requests: p_reqs,
                            preview_bytes: p_bytes,
                            feasible: false,
                        }),
                    });
                    continue;
                }
            }
        } else {
            let schema =
                match build_index_output_schema(&desc, input.request.point_selection.is_some()) {
                    Ok(s) => s,
                    Err(err) => {
                        let p_reqs = meta_store_arc.preview_requests();
                        let p_bytes = meta_store_arc.preview_bytes();
                        total_preview_requests = total_preview_requests.saturating_add(p_reqs);
                        total_preview_bytes = total_preview_bytes.saturating_add(p_bytes);
                        cand_inputs.push(CandidateInput {
                            asset_id: cand.asset_id.clone(),
                            equivalence: cand.equivalence.clone(),
                            auth: cand.auth.clone(),
                            billing_key: cand.billing_key.clone(),
                            semantics: None,
                            metadata_error: Some(err),
                            best_strategy: None,
                        });
                        continue;
                    }
                };
            let allow_full = matches!(
                input.request.source,
                SourceSpec::LocalPath { .. }
                    | SourceSpec::GcsUri { .. }
                    | SourceSpec::Collection { .. }
            );
            let selection =
                match CompiledSelection::from_request(&desc, &input.request, allow_full) {
                    Ok(s) => s,
                    Err(err) => {
                        let p_reqs = meta_store_arc.preview_requests();
                        let p_bytes = meta_store_arc.preview_bytes();
                        total_preview_requests = total_preview_requests.saturating_add(p_reqs);
                        total_preview_bytes = total_preview_bytes.saturating_add(p_bytes);
                        cand_inputs.push(CandidateInput {
                            asset_id: cand.asset_id.clone(),
                            equivalence: cand.equivalence.clone(),
                            auth: cand.auth.clone(),
                            billing_key: cand.billing_key.clone(),
                            semantics: None,
                            metadata_error: Some(err),
                            best_strategy: Some(StrategyCostSummary {
                                strategy: "none".to_owned(),
                                estimated_ms: None,
                                requests: None,
                                wire_bytes: None,
                                decoded_bytes: None,
                                peak_bytes: None,
                                preview_requests: p_reqs,
                                preview_bytes: p_bytes,
                                feasible: false,
                            }),
                        });
                        continue;
                    }
                };
            (schema, selection)
        };

        let p_reqs = meta_store_arc.preview_requests();
        let p_bytes = meta_store_arc.preview_bytes();
        total_preview_requests = total_preview_requests.saturating_add(p_reqs);
        total_preview_bytes = total_preview_bytes.saturating_add(p_bytes);

        let effective_proj: Vec<String> = match &input.projection_columns {
            Some(cols) => cols.clone(),
            None => schema.column_names(),
        };

        // Re-check manifest projection against the actual bound schema columns when caller
        // omitted explicit projection (Projection::All).
        if let Some(pins) = &pin_set
            && let Err(err) = pins.verify_projection_match(&effective_proj)
        {
            cand_inputs.push(CandidateInput {
                asset_id: cand.asset_id.clone(),
                equivalence: cand.equivalence.clone(),
                auth: cand.auth.clone(),
                billing_key: cand.billing_key.clone(),
                semantics: None,
                metadata_error: Some(err),
                best_strategy: Some(StrategyCostSummary {
                    strategy: "none".to_owned(),
                    estimated_ms: None,
                    requests: None,
                    wire_bytes: None,
                    decoded_bytes: None,
                    peak_bytes: None,
                    preview_requests: p_reqs,
                    preview_bytes: p_bytes,
                    feasible: false,
                }),
            });
            continue;
        }

        bound.push(BoundCandidate {
            asset: cand,
            scope,
            codec: codec_chain_label(&desc),
            descriptor: desc,
            schema,
            selection,
            projection: effective_proj,
            preview_requests: p_reqs,
            preview_bytes: p_bytes,
        });
    }

    let snapshots = profiles.snapshot_many(bound.iter().map(|b| {
        (b.scope, b.codec.as_str(), b.descriptor.dtype, b.asset.available_slots)
    }));
    let mut priced = BTreeMap::new();
    for (bound, profile) in bound.into_iter().zip(snapshots) {
        input.cancel.check()?;
        let cand = bound.asset;
        let p_reqs = bound.preview_requests;
        let p_bytes = bound.preview_bytes;
        let strategies = estimate_candidate_strategies(
            &cand.asset_id,
            &bound.descriptor,
            &bound.selection,
            &bound.projection,
            objective,
            &profile,
            budget_bytes,
            cand.supports_range_reads,
            input.require_whole_object_integrity,
            p_reqs,
            p_bytes,
            cand.known_object_sizes.as_ref(),
        );

        let best = select_best_strategy_for_asset(objective, &strategies)
            .or_else(|| strategies.first().cloned());

        let (summary, chosen_strat) = match &best {
            Some(est) => (
                Some(StrategyCostSummary {
                    strategy: est.strategy.as_str().to_owned(),
                    estimated_ms: est.estimated_ms,
                    requests: est.requests,
                    wire_bytes: est.wire_bytes,
                    decoded_bytes: est.decoded_bytes,
                    peak_bytes: est.peak_bytes,
                    preview_requests: est.preview_requests,
                    preview_bytes: est.preview_bytes,
                    feasible: est.feasible,
                }),
                est.strategy,
            ),
            None => (None, ReadStrategy::FullRead),
        };

        let semantics = extract_candidate_semantics(
            &bound.descriptor,
            &bound.schema,
            cand.coordinate_signature.clone(),
            cand.coverage_digest.clone(),
            cand.publication_available,
            cand.publication_error.clone(),
        );

        priced.insert(cand.asset_id.as_str(), PricedCandidate {
            descriptor: bound.descriptor,
            schema: bound.schema,
            selection: bound.selection,
            strategy: chosen_strat,
            strategies,
            profile,
        });

        cand_inputs.push(CandidateInput {
            asset_id: cand.asset_id.clone(),
            equivalence: cand.equivalence.clone(),
            auth: cand.auth.clone(),
            billing_key: cand.billing_key.clone(),
            semantics: Some(semantics),
            metadata_error: None,
            best_strategy: summary,
        });
    }

    let sel_ctx = SelectionContext {
        objective,
        index_mode: input.request.is_index_mode()
            || (!input.request.is_coordinate_mode() && input.request.slices.is_empty()),
        explicit_pin,
        primary_asset: input.primary_asset.clone(),
        required_billing_key: input.required_billing_key.clone(),
    };

    let outcome = evaluate_candidates(cand_inputs, &sel_ctx);
    let mut rows: Vec<PlanCandidateRow> = Vec::with_capacity(outcome.rows.len());
    for eval in &outcome.rows {
        let Some(candidate) = priced.get(eval.asset_id.as_str()) else {
            rows.push(eval.to_plan_row(objective, "{}".to_owned()));
            continue;
        };
        let profile_json = candidate.profile.to_json()?;
        let feasible_strats: Vec<_> = candidate.strategies.iter().filter(|s| s.feasible).collect();
        if eval.eligible && feasible_strats.len() > 1 {
            let best_strat_name = eval
                .best_strategy
                .as_ref()
                .map(|s| s.strategy.as_str());
            for est in feasible_strats {
                let is_best = best_strat_name == Some(est.strategy.as_str());
                let is_selected = eval.selected && is_best;
                let row_reason = if eval.reason == "pin_required" {
                    "pin_required".to_owned()
                } else if is_best {
                    eval.reason.clone()
                } else {
                    "alternative_feasible".to_owned()
                };
                rows.push(PlanCandidateRow {
                    asset_id: eval.asset_id.clone(),
                    strategy: est.strategy.as_str().to_owned(),
                    reason: row_reason,
                    eligible: true,
                    selected: is_selected,
                    uncertain: eval.uncertain || est.uncertain,
                    estimated_ms: est.estimated_ms,
                    requests: est.requests,
                    wire_bytes: est.wire_bytes,
                    decoded_bytes: est.decoded_bytes,
                    peak_bytes: est.peak_bytes,
                    preview_requests: est.preview_requests,
                    preview_bytes: est.preview_bytes,
                    objective,
                    profile_json: profile_json.clone(),
                    decision_reason: eval.decision_reason.clone(),
                });
            }
        } else {
            rows.push(eval.to_plan_row(objective, profile_json));
        }
    }

    let winner = outcome.selected_asset_id.as_deref().and_then(|id| priced.remove(id));
    let (selected_descriptor, selected_schema, selected_selection, selected_strategy, frozen_profile) =
        match winner {
            Some(candidate) => (
                Some(candidate.descriptor),
                Some(candidate.schema),
                Some(candidate.selection),
                Some(candidate.strategy),
                candidate.profile,
            ),
            // No execution pin can be issued without a winner. Avoid exposing any
            // candidate's private calibration as the summary for a failed decision.
            None => (None, None, None, None, CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 1)),
        };
    let profile_json = frozen_profile.to_json()?;

    Ok(PlanPreviewResult {
        rows,
        selected_asset_id: outcome.selected_asset_id,
        selected_strategy,
        selected_descriptor,
        selected_schema,
        selected_selection,
        decision_reason: outcome.decision_reason,
        uncertain: outcome.uncertain,
        objective,
        profile: frozen_profile,
        profile_json,
        pin_set,
        preview_requests: total_preview_requests,
        preview_bytes: total_preview_bytes,
        error: outcome.error,
    })
}

fn normalize_cmp(raw: &str) -> &str {
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() && raw.starts_with('/') {
        "/"
    } else {
        trimmed
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::ManifestBuilder;
    use crate::model::{
        ErrorCode, ManifestSelection, MemoryBudget, ObjectVersion, PointSelection, SliceRange,
        VersionManifest,
    };
    use crate::planner::profile::MetricProvenance;
    use crate::store::identity::BillingContext;
    use crate::store::local::LocalStore;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    fn fixtures_layouts_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("build")
            .join("fixtures")
            .join("layouts")
    }

    fn local_candidate(asset: &CatalogAsset, collection_id: Option<&str>) -> PreviewCandidateAsset {
        let store = LocalStore::open(&asset.href).unwrap();
        let root = store.canonical_root().to_owned();
        let scope = AccessScope::public(StoreBackend::Local, &root, BillingContext::None).unwrap();
        PreviewCandidateAsset {
            asset_id: asset.asset_id.clone(),
            canonical_source: root,
            collection_id: collection_id.map(str::to_owned),
            equivalence: asset.equivalence.clone(),
            auth: CandidateAuthStatus::Authorized,
            billing_key: "none".to_owned(),
            store: Some(Arc::new(store)),
            scope: Some(scope),
            supports_range_reads: true,
            available_slots: 8,
            publication_available: true,
            publication_error: None,
            coordinate_signature: Some("grid-v1".to_owned()),
            coverage_digest: Some("cov-2025".to_owned()),
            known_object_sizes: None,
        }
    }

    fn load_layout_candidates(catalog_file: &str) -> (Option<String>, Vec<PreviewCandidateAsset>) {
        let cat = Catalog::load_local(fixtures_layouts_dir().join(catalog_file)).unwrap();
        let (primary, assets) = resolve_candidates_from_catalog(&cat, "layouts", None).unwrap();
        let candidates = assets
            .iter()
            .map(|a| local_candidate(a, Some("layouts")))
            .collect();
        (primary, candidates)
    }

    fn point_8736h_request(asset: Option<&str>, objective: Objective) -> ScanRequest {
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:layouts").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.asset = asset.map(str::to_owned);
        req.slices
            .insert("time".to_owned(), SliceRange::new(0, 8736).unwrap());
        req.point_selection = Some(
            PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![0, 0]]).unwrap(),
        );
        req.objective = objective;
        req
    }

    fn global_map_1h_request(objective: Objective) -> ScanRequest {
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:layouts").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".to_owned(), SliceRange::new(0, 1).unwrap());
        req.slices
            .insert("lat".to_owned(), SliceRange::new(0, 18).unwrap());
        req.slices
            .insert("lon".to_owned(), SliceRange::new(0, 36).unwrap());
        req.objective = objective;
        req
    }

    #[test]
    fn opposite_layouts_favor_opposite_assets_and_exclude_conflicting_rev() {
        let profiles = ProfileRegistry::new();
        let (primary, candidates) = load_layout_candidates("catalog_with_primary.json");

        for objective in [Objective::Auto, Objective::Bandwidth] {
            // 8,736-hour single point -> temporal (1 chunk = 628,992 B vs 8,736 chunks = 22.6 MB).
            let pt_res = plan_preview(
                &PreviewRequest {
                    request: point_8736h_request(None, objective),
                    projection_columns: None,
                    candidates: candidates.clone(),
                    primary_asset: primary.clone(),
                    required_billing_key: None,
                    version_manifest: None,
                    cancel: CancelToken::new(),
                    require_whole_object_integrity: false,
                },
                &profiles,
            )
            .unwrap();
            assert!(pt_res.error.is_none());
            assert_eq!(pt_res.selected_asset_id.as_deref(), Some("temporal"));
            let conf = pt_res
                .rows
                .iter()
                .find(|r| r.asset_id == "conflicting_rev")
                .unwrap();
            assert!(!conf.eligible);
            assert!(!conf.selected);
            assert_eq!(pt_res.profile.revision, 0); // preview never trains

            // Single global map -> spatial (1 chunk = 2,592 B vs 36 chunks = 22.6 MB).
            let map_res = plan_preview(
                &PreviewRequest {
                    request: global_map_1h_request(objective),
                    projection_columns: None,
                    candidates: candidates.clone(),
                    primary_asset: primary.clone(),
                    required_billing_key: None,
                    version_manifest: None,
                    cancel: CancelToken::new(),
                    require_whole_object_integrity: false,
                },
                &profiles,
            )
            .unwrap();
            assert!(map_res.error.is_none());
            assert_eq!(map_res.selected_asset_id.as_deref(), Some("spatial"));
            let map_conf = map_res
                .rows
                .iter()
                .find(|r| r.asset_id == "conflicting_rev")
                .unwrap();
            assert!(!map_conf.eligible);
        }

        // Reversed catalog declaration order produces the exact same winners.
        let (rev_prim, rev_cands) = load_layout_candidates("catalog_reversed.json");
        let rev_pt = plan_preview(
            &PreviewRequest {
                request: point_8736h_request(None, Objective::Auto),
                projection_columns: None,
                candidates: rev_cands,
                primary_asset: rev_prim,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert_eq!(rev_pt.selected_asset_id.as_deref(), Some("temporal"));
    }

    #[test]
    fn explicit_pin_overrides_cost_and_inaccessible_pin_fails() {
        let profiles = ProfileRegistry::new();
        let (primary, mut candidates) = load_layout_candidates("catalog_with_primary.json");

        // Pin spatial even though temporal is much cheaper for point_8736h.
        let pinned = plan_preview(
            &PreviewRequest {
                request: point_8736h_request(Some("spatial"), Objective::Bandwidth),
                projection_columns: None,
                candidates: candidates.clone(),
                primary_asset: primary.clone(),
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(pinned.error.is_none());
        assert_eq!(pinned.selected_asset_id.as_deref(), Some("spatial"));
        assert_eq!(pinned.decision_reason, "explicit_pin");

        // Inaccessible pinned asset fails access_denied without falling back to temporal.
        for c in &mut candidates {
            if c.asset_id == "spatial" {
                c.auth = CandidateAuthStatus::AccessDenied {
                    detail: "HTTP 403 denied".to_owned(),
                };
            }
        }
        let denied = plan_preview(
            &PreviewRequest {
                request: point_8736h_request(Some("spatial"), Objective::Auto),
                projection_columns: None,
                candidates,
                primary_asset: primary,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(denied.selected_asset_id.is_none());
        assert_eq!(denied.error.unwrap().code(), ErrorCode::AccessDenied);
    }

    #[test]
    fn projection_excludes_measurement_bytes_and_budget_rejects_infeasible() {
        let profiles = ProfileRegistry::new();
        let (primary, candidates) = load_layout_candidates("catalog_sole_asset.json");

        // Index-only projection skips all payload reads & decoded bytes.
        let idx_only = plan_preview(
            &PreviewRequest {
                request: point_8736h_request(None, Objective::Auto),
                projection_columns: Some(vec!["time_idx".to_owned()]),
                candidates: candidates.clone(),
                primary_asset: primary.clone(),
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(idx_only.error.is_none());
        assert_eq!(idx_only.selected_strategy, Some(ReadStrategy::IndexOnly));
        assert_eq!(idx_only.rows[0].wire_bytes, Some(0));
        assert_eq!(idx_only.rows[0].decoded_bytes, Some(0));

        // Tiny budget rejects infeasible scan before measurement reads.
        let mut tiny_req = point_8736h_request(None, Objective::Auto);
        tiny_req.memory_budget = MemoryBudget::new(64).unwrap();
        let infeasible = plan_preview(
            &PreviewRequest {
                request: tiny_req,
                projection_columns: None,
                candidates,
                primary_asset: primary,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(infeasible.selected_asset_id.is_none());
        assert_eq!(infeasible.error.unwrap().code(), ErrorCode::BudgetExceeded);
    }

    struct SpyStore {
        backend: StoreBackend,
        root: String,
        objects: HashMap<String, (Vec<u8>, ObjectVersion)>,
        measurement_get_calls: AtomicUsize,
        measurement_range_calls: AtomicUsize,
        last_pins: Mutex<Vec<(String, VersionPin)>>,
    }

    impl SpyStore {
        fn new_v3_zstd(root: &str, generation: &str) -> Self {
            let meta = serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [24, 6, 6],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [12, 3, 3]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 273.15,
                "codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
                ],
                "dimension_names": ["time", "lat", "lon"],
                "attributes": {"units": "K"}
            })
            .to_string();
            let mut objects = HashMap::new();
            objects.insert(
                "temperature/zarr.json".to_owned(),
                (
                    meta.into_bytes(),
                    ObjectVersion::gcs_generation(generation).unwrap(),
                ),
            );
            objects.insert(
                "temperature/c/0/0/0".to_owned(),
                (
                    vec![0xAA; 1024],
                    ObjectVersion::gcs_generation("9999").unwrap(),
                ),
            );
            Self {
                backend: StoreBackend::Gcs,
                root: root.to_owned(),
                objects,
                measurement_get_calls: AtomicUsize::new(0),
                measurement_range_calls: AtomicUsize::new(0),
                last_pins: Mutex::new(Vec::new()),
            }
        }
    }

    impl ObjectStore for SpyStore {
        fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
            Ok(self.objects.get(&req.key).map(|(data, v)| ObjectMeta {
                key: req.key.clone(),
                size_bytes: data.len() as u64,
                version: v.clone(),
            }))
        }

        fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            if req.role == ObjectRole::Measurement {
                self.measurement_get_calls.fetch_add(1, Ordering::SeqCst);
            }
            self.last_pins
                .lock()
                .unwrap()
                .push((req.key.clone(), req.pin.clone()));
            match self.objects.get(&req.key) {
                None => Ok(ReadOutcome::Absent),
                Some((data, version)) => {
                    if let VersionPin::Exact(ref exp) = req.pin
                        && exp != version
                    {
                        return Err(ZarrzuelaError::source_changed("generation mismatch"));
                    }
                    let size = data.len() as u64;
                    Ok(ReadOutcome::Present {
                        data: data.clone(),
                        version: version.clone(),
                        size_bytes: size,
                        wire_bytes: size,
                        attempts: 1,
                    })
                }
            }
        }

        fn get_range(
            &self,
            req: &ReadRequest,
            range: ByteRange,
        ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            if req.role == ObjectRole::Measurement {
                self.measurement_range_calls.fetch_add(1, Ordering::SeqCst);
            }
            self.get_object(req).map(|o| {
                o.map(|d| d[range.start as usize..range.end as usize].to_vec())
            })
        }

        fn backend(&self) -> StoreBackend {
            self.backend
        }

        fn canonical_root(&self) -> &str {
            &self.root
        }

        fn supports_range_reads(&self) -> bool {
            true
        }
    }

    fn spy_candidate(id: &str, root: &str, spy: Arc<SpyStore>) -> PreviewCandidateAsset {
        let scope = AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();
        PreviewCandidateAsset {
            asset_id: id.to_owned(),
            canonical_source: root.to_owned(),
            collection_id: Some("unknown".to_owned()),
            equivalence: Some(EquivalenceProof {
                group: "g1".to_owned(),
                revision: "r1".to_owned(),
            }),
            auth: CandidateAuthStatus::Authorized,
            billing_key: "none".to_owned(),
            store: Some(spy),
            scope: Some(scope),
            supports_range_reads: true,
            available_slots: 8,
            publication_available: true,
            publication_error: None,
            coordinate_signature: Some("c1".to_owned()),
            coverage_digest: Some("cov1".to_owned()),
            known_object_sizes: None,
        }
    }

    #[test]
    fn preview_prices_each_domain_and_pins_the_winning_profile() {
        let profiles = ProfileRegistry::new();
        let mut candidates = Vec::new();
        for (id, slots) in [("alpha", 1), ("beta", 4)] {
            let root = format!("gs://bucket/{id}");
            let spy = Arc::new(SpyStore::new_v3_zstd(&root, "101"));
            let mut candidate = spy_candidate(id, &root, spy);
            candidate.scope = Some(AccessScope::verified_private(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                "google",
                id,
                BillingContext::None,
            ).unwrap());
            candidate.available_slots = slots;
            candidate.known_object_sizes = Some(BTreeMap::from([
                ("temperature/c/0/0/0".to_owned(), 128),
                ("temperature/c/1/0/0".to_owned(), 128),
            ]));
            candidates.push(candidate);
        }
        let beta = candidates[1].scope.as_ref().unwrap();
        for _ in 0..profile::CALIBRATION_REPLACE_COUNT {
            let flags = profile::SampleFlags::valid_execution();
            profiles.record_transport_sample(beta, Some(1.0), None, flags);
            profiles.record_cpu_sample(
                beta,
                "bytes:little+zstd:3",
                crate::model::DType::Float32,
                Some(1_000_000.0),
                None,
                flags,
            );
        }
        let mut request = ScanRequest::new(
            SourceSpec::parse("collection:unknown").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        for (axis, stop) in [("time", 24), ("lat", 1), ("lon", 1)] {
            request.slices.insert(axis.to_owned(), SliceRange::new(0, stop).unwrap());
        }
        let mut input = PreviewRequest {
            request,
            projection_columns: None,
            candidates,
            primary_asset: None,
            required_billing_key: None,
            version_manifest: None,
            cancel: CancelToken::new(),
            require_whole_object_integrity: false,
        };
        for _ in 0..2 {
            let preview = plan_preview(&input, &profiles).unwrap();
            assert_eq!(preview.selected_asset_id.as_deref(), Some("beta"));
            let pin = preview.into_execution_pin("gs://bucket/beta", 1 << 20).unwrap();
            assert_eq!(pin.frozen_profile.latency_ms, 1.0);
            assert_eq!(pin.frozen_profile.decode_bps, 1_000_000.0);
            assert_eq!(pin.frozen_profile.available_slots, 4);
            let winner = preview.rows.iter().find(|row| row.selected).unwrap();
            let other = preview.rows.iter().find(|row| row.asset_id == "alpha").unwrap();
            assert_eq!(winner.profile_json, pin.frozen_profile.to_json().unwrap());
            assert_eq!(preview.profile_json, winner.profile_json);
            assert!(winner.estimated_ms.unwrap() < other.estimated_ms.unwrap());
            let alpha: CostProfileSnapshot = serde_json::from_str(&other.profile_json).unwrap();
            assert_eq!(alpha.available_slots, 1);
            assert_eq!(alpha.latency_provenance, MetricProvenance::Default);
            assert_eq!(alpha.decode_provenance, MetricProvenance::Default);
            input.candidates.reverse();
        }
    }

    #[test]
    fn local_sharded_group_requires_product_identity_for_forecast_dispatch() {
        let mut store = SpyStore::new_v3_zstd("/local", "101");
        store.backend = StoreBackend::Local;
        let scope = AccessScope::public(StoreBackend::Local, "/local", BillingContext::None).unwrap();
        let request = ScanRequest::new(
            SourceSpec::parse("/local").unwrap(),
            ArrayPath::parse("group/temperature").unwrap(),
        );
        let descriptor = ArrayDescriptor::from_v3(request.array_path.clone(), r#"{
            "zarr_format":3, "node_type":"array", "shape":[8], "data_type":"float32",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":0, "codecs":[{"name":"sharding_indexed","configuration":{
                "chunk_shape":[4], "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "index_location":"end"
            }}]
        }"#).unwrap();
        for (attrs, expected) in [
            (serde_json::json!({"is_processed":true}), ProductKind::Generic),
            (serde_json::json!({"max_lead_hours":48}), ProductKind::Generic),
            (serde_json::json!({"is_processed":false,"max_lead_hours":0}), ProductKind::Generic),
            (serde_json::json!({"source":"synthetic-wn3","is_processed":false}), ProductKind::WeatherNext3),
        ] {
            store.objects.insert("group/zarr.json".to_owned(), (
                serde_json::to_vec(&serde_json::json!({"attributes":attrs})).unwrap(),
                ObjectVersion::gcs_generation("101").unwrap(),
            ));
            assert_eq!(detect_product_for_array(
                &request, None, "/local", &descriptor, &store, &scope, None, &CancelToken::new(),
            ), expected);
        }
    }

    #[test]
    fn unknown_cost_primary_fallback_pin_required_and_zero_measurement_reads() {
        let profiles = ProfileRegistry::new();
        let spy_a = Arc::new(SpyStore::new_v3_zstd("gs://bucket/alpha", "101"));
        let spy_b = Arc::new(SpyStore::new_v3_zstd("gs://bucket/beta", "102"));
        let candidates = vec![
            spy_candidate("beta", "gs://bucket/beta", Arc::clone(&spy_b)),
            spy_candidate("alpha", "gs://bucket/alpha", Arc::clone(&spy_a)),
        ];

        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:unknown").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".to_owned(), SliceRange::new(0, 1).unwrap());
        req.slices
            .insert("lat".to_owned(), SliceRange::new(0, 2).unwrap());
        req.slices
            .insert("lon".to_owned(), SliceRange::new(0, 2).unwrap());

        // Missing primary -> pin_required with uncertain=true and zero measurement reads.
        let no_prim = plan_preview(
            &PreviewRequest {
                request: req.clone(),
                projection_columns: None,
                candidates: candidates.clone(),
                primary_asset: None,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(no_prim.selected_asset_id.is_none());
        assert!(no_prim.uncertain);
        assert_eq!(no_prim.decision_reason, "pin_required");
        assert_eq!(no_prim.error.unwrap().code(), ErrorCode::PinRequired);
        assert!(no_prim.rows.iter().all(|r| r.eligible && !r.selected && r.uncertain && r.reason == "pin_required"));
        assert_eq!(spy_a.measurement_get_calls.load(Ordering::SeqCst), 0);
        assert_eq!(spy_b.measurement_get_calls.load(Ordering::SeqCst), 0);
        assert_eq!(spy_a.measurement_range_calls.load(Ordering::SeqCst), 0);
        assert_eq!(spy_b.measurement_range_calls.load(Ordering::SeqCst), 0);
        assert!(no_prim.preview_requests > 0);
        assert!(no_prim.preview_bytes > 0);

        // Eligible primary -> primary_fallback selects beta with uncertain=true.
        let with_prim = plan_preview(
            &PreviewRequest {
                request: req.clone(),
                projection_columns: None,
                candidates: candidates.clone(),
                primary_asset: Some("beta".to_owned()),
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(with_prim.error.is_none());
        assert_eq!(with_prim.selected_asset_id.as_deref(), Some("beta"));
        assert!(with_prim.uncertain);
        assert_eq!(with_prim.decision_reason, "primary_fallback");
        assert_eq!(with_prim.profile.latency_provenance, MetricProvenance::Default);

        // Direct guard test: MetadataOnlyObjectStore blocks measurement GET & unapproved range.
        let meta_only = MetadataOnlyObjectStore::new(SharedStore(spy_a));
        let scope = AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();
        let meas_req = ReadRequest::new(
            scope,
            "temperature/c/0/0/0",
            ObjectRole::Measurement,
            VersionPin::Any,
            CancelToken::new(),
        )
        .unwrap();
        assert_eq!(
            meta_only.get_object(&meas_req).unwrap_err().code(),
            ErrorCode::InvalidSelection
        );
        assert_eq!(
            meta_only
                .get_range(&meas_req, ByteRange::new(0, 16).unwrap())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );
    }

    #[test]
    fn ties_resolve_by_ascending_asset_id_independent_of_order() {
        let profiles = ProfileRegistry::new();
        let cat = Catalog::load_local(fixtures_layouts_dir().join("catalog_sole_asset.json")).unwrap();
        let (_, assets) = resolve_candidates_from_catalog(&cat, "layouts", None).unwrap();
        let tmpl = &assets[0];

        let mut c_zeta = local_candidate(tmpl, Some("ties"));
        c_zeta.asset_id = "zeta".to_owned();
        let mut c_alpha = local_candidate(tmpl, Some("ties"));
        c_alpha.asset_id = "alpha".to_owned();

        let mut req = point_8736h_request(None, Objective::Auto);
        req.source = SourceSpec::parse("collection:ties").unwrap();

        let r1 = plan_preview(
            &PreviewRequest {
                request: req.clone(),
                projection_columns: None,
                candidates: vec![c_zeta.clone(), c_alpha.clone()],
                primary_asset: None,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        let r2 = plan_preview(
            &PreviewRequest {
                request: req,
                projection_columns: None,
                candidates: vec![c_alpha, c_zeta],
                primary_asset: None,
                required_billing_key: None,
                version_manifest: None,
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert_eq!(r1.selected_asset_id.as_deref(), Some("alpha"));
        assert_eq!(r2.selected_asset_id.as_deref(), Some("alpha"));
        assert_eq!(r1.decision_reason, "tie_break_asset_id");
    }

    #[test]
    fn manifest_pinned_preview_pins_metadata_and_rejects_mismatch() {
        let profiles = ProfileRegistry::new();
        let spy = Arc::new(SpyStore::new_v3_zstd("gs://bucket/alpha", "777"));
        let meta_len = spy.objects.get("temperature/zarr.json").unwrap().0.len() as u64;
        let cand = spy_candidate("alpha", "gs://bucket/alpha", Arc::clone(&spy));

        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:unknown").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".to_owned(), SliceRange::new(0, 1).unwrap());
        req.slices
            .insert("lat".to_owned(), SliceRange::new(0, 2).unwrap());
        req.slices
            .insert("lon".to_owned(), SliceRange::new(0, 2).unwrap());

        let proj = vec![
            "time_idx".to_owned(),
            "lat_idx".to_owned(),
            "lon_idx".to_owned(),
            "value".to_owned(),
            "units".to_owned(),
        ];

        let mut builder = ManifestBuilder::new(
            SourceIdentity::new(
                Some("unknown".into()),
                Some("alpha".into()),
                "gs://bucket/alpha".into(),
            )
            .unwrap(),
            req.array_path.clone(),
            ManifestSelection::from_request(&req),
            proj.clone(),
            crate::manifest::ManifestLimits::default(),
        )
        .unwrap();
        builder
            .record_present(
                "temperature/zarr.json",
                ObjectRole::Metadata,
                meta_len,
                ObjectVersion::gcs_generation("777").unwrap(),
            )
            .unwrap();
        let manifest: VersionManifest = builder.build().unwrap();

        let ok = plan_preview(
            &PreviewRequest {
                request: req.clone(),
                projection_columns: Some(proj.clone()),
                candidates: vec![cand.clone()],
                primary_asset: None,
                required_billing_key: None,
                version_manifest: Some(manifest.clone()),
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(ok.error.is_none());
        assert_eq!(ok.selected_asset_id.as_deref(), Some("alpha"));
        assert_eq!(
            spy.last_pins.lock().unwrap().last().unwrap(),
            &(
                "temperature/zarr.json".to_owned(),
                VersionPin::Exact(ObjectVersion::gcs_generation("777").unwrap()),
            )
        );
        assert_eq!(spy.measurement_get_calls.load(Ordering::SeqCst), 0);

        // Projection mismatch rejected before metadata read.
        let bad_proj = plan_preview(
            &PreviewRequest {
                request: req.clone(),
                projection_columns: Some(vec!["value".to_owned()]),
                candidates: vec![cand.clone()],
                primary_asset: None,
                required_billing_key: None,
                version_manifest: Some(manifest.clone()),
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        );
        assert_eq!(bad_proj.unwrap_err().code(), ErrorCode::InvalidManifest);

        // ExecutionPlanPin prevents switching assets during refinement.
        let exec_pin = ok.into_execution_pin("gs://bucket/alpha", req.memory_budget.bytes()).unwrap();
        let switched = StrategyEstimate {
            asset_id: "other-asset".to_owned(),
            strategy: ReadStrategy::FullRead,
            feasible: true,
            reason: "feasible".to_owned(),
            uncertain: false,
            estimated_ms: Some(1.0),
            requests: Some(1),
            wire_bytes: Some(10),
            decoded_bytes: Some(10),
            peak_bytes: Some(10),
            preview_requests: 0,
            preview_bytes: 0,
            full_coverage: false,
            partial_addressable: false,
        };
        assert_eq!(
            exec_pin.refine_strategy(&[switched]).unwrap_err().code(),
            ErrorCode::InvalidSelection
        );
    }

    #[test]
    fn manifest_pinned_v2_preview_does_not_probe_unpinned_zarr_json() {
        let profiles = ProfileRegistry::new();
        let zarray = r#"{"zarr_format":2,"shape":[24,6,6],"chunks":[12,3,3],"dtype":"<f4","order":"C","fill_value":null,"filters":null,"compressor":{"id":"zstd","level":3}}"#;
        let zattrs = r#"{"_ARRAY_DIMENSIONS":["time","lat","lon"],"units":"K"}"#;
        let mut objects = HashMap::new();
        objects.insert(
            "temperature/.zarray".to_owned(),
            (
                zarray.as_bytes().to_vec(),
                ObjectVersion::gcs_generation("501").unwrap(),
            ),
        );
        objects.insert(
            "temperature/.zattrs".to_owned(),
            (
                zattrs.as_bytes().to_vec(),
                ObjectVersion::gcs_generation("502").unwrap(),
            ),
        );
        let spy = Arc::new(SpyStore {
            backend: StoreBackend::Gcs,
            root: "gs://bucket/v2store".to_owned(),
            objects,
            measurement_get_calls: AtomicUsize::new(0),
            measurement_range_calls: AtomicUsize::new(0),
            last_pins: Mutex::new(Vec::new()),
        });
        let cand = spy_candidate("v2", "gs://bucket/v2store", Arc::clone(&spy));

        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:unknown").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".to_owned(), SliceRange::new(0, 1).unwrap());
        req.slices
            .insert("lat".to_owned(), SliceRange::new(0, 2).unwrap());
        req.slices
            .insert("lon".to_owned(), SliceRange::new(0, 2).unwrap());
        let proj = vec![
            "time_idx".to_owned(),
            "lat_idx".to_owned(),
            "lon_idx".to_owned(),
            "value".to_owned(),
            "units".to_owned(),
        ];

        let mut builder = ManifestBuilder::new(
            SourceIdentity::new(
                Some("unknown".into()),
                Some("v2".into()),
                "gs://bucket/v2store".into(),
            )
            .unwrap(),
            req.array_path.clone(),
            ManifestSelection::from_request(&req),
            proj.clone(),
            crate::manifest::ManifestLimits::default(),
        )
        .unwrap();
        builder
            .record_present(
                "temperature/.zarray",
                ObjectRole::Metadata,
                zarray.len() as u64,
                ObjectVersion::gcs_generation("501").unwrap(),
            )
            .unwrap();
        builder
            .record_present(
                "temperature/.zattrs",
                ObjectRole::Metadata,
                zattrs.len() as u64,
                ObjectVersion::gcs_generation("502").unwrap(),
            )
            .unwrap();
        let manifest = builder.build().unwrap();

        let res = plan_preview(
            &PreviewRequest {
                request: req,
                projection_columns: Some(proj),
                candidates: vec![cand],
                primary_asset: None,
                required_billing_key: None,
                version_manifest: Some(manifest),
                cancel: CancelToken::new(),
                require_whole_object_integrity: false,
            },
            &profiles,
        )
        .unwrap();
        assert!(res.error.is_none());
        assert_eq!(res.selected_asset_id.as_deref(), Some("v2"));
        assert_eq!(spy.measurement_get_calls.load(Ordering::SeqCst), 0);
        // Must NEVER have probed temperature/zarr.json!
        assert!(
            spy.last_pins
                .lock()
                .unwrap()
                .iter()
                .all(|(k, _)| !k.ends_with("zarr.json"))
        );
    }
}
