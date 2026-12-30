//! Local and remote array metadata binding, product dispatch, replay manifest enforcement,
//! ERA5 Blosc & WN3 shard execution, projected unit scheduling, and bounded vector-sized
//! scan execution with cooperative cancellation and RAII memory accounting.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::cache::CacheLookup;
use crate::codecs::blosc::{BloscParseOutcome, parse_blosc_directory};
use crate::codecs::shard::ShardIndex;
use crate::codecs::{
    DecodedUnit, Era5DecodedChunk, TypedScalar, ZarrsDecoder,
    decode_era5_chunk_from_prefix_and_spans,
};
use crate::layout::ArrayDescriptor;
use crate::manifest::{
    ManifestLimits, ManifestPinSet, PinnedObjectStore,
    canonicalize_projection, export_report_manifest_json, parse_and_validate_file,
    validate_against_request,
};
use crate::model::{
    ColumnDef, ColumnType, DType, ErrorCode, ExecutionReport, ExecutionStatus,
    MANIFEST_SCHEMA_VERSION, ManifestObject, ManifestSelection, ObjectRole, ObjectState,
    ObjectVersion, OutputSchema, Projection, ScanRequest, SourceIdentity, SourceSpec,
    VersionManifest, ZarrzuelaError,
};
use crate::planner::candidates::CandidateAuthStatus;
use crate::planner::cost::ReadStrategy;
use crate::planner::era5::{
    DEFAULT_BLOSC_PREFIX_BYTES, DEFAULT_ERA5_MERGE_GAP_LIMIT_BYTES, Era5ChunkJob, Era5ChunkPlan,
    Era5DirectoryPlanOutcome, Era5ObjectPlan, Era5PlanConfig,
    decide_era5_prefix_probe, plan_era5_ineligible_full_read, plan_era5_with_blosc_outcome,
};
use crate::planner::forecast::{DEFAULT_MERGE_GAP_LIMIT_BYTES, choose_shard_strategy};
use crate::planner::profile::{CostProfileSnapshot, SampleFlags};
use crate::planner::{
    ExecutionPlanPin, PlanPreviewResult, PreviewCandidateAsset, PreviewRequest,
    build_pinned_versions_map, codec_chain_label, detect_product_for_array, plan_preview,
    resolve_candidates_from_catalog,
};
use crate::products::{
    DispatchedProductQuery, ProductCoordinates, ProductKind, identify_product,
    load_product_coordinates_for_request, product_adapter, resolve_product_query,
    validate_product_request,
};
use crate::runtime::{
    CacheAdmission, CacheLayer, ConnectionReportStore, ExecutionContext, ExecutionIdGenerator,
    ExecutionState, MemoryCategory, MemoryPool, MemoryReservation, ObservedObjectVersion,
    SharedRuntime, WireByteCategory,
};
use crate::selection::{CompiledSelection, DecodeUnitPlan, LocalAxisSpan};
use crate::store::gcs::{
    clear_last_failed_wire_bytes, clear_last_ttfb_nanos, take_last_failed_wire_bytes,
    take_last_ttfb_nanos,
};
use crate::store::identity::{AccessScope, BillingContext, HostAccessPolicy, StoreBackend};
use crate::store::local::LocalStore;
use crate::store::{ByteRange, CancelToken, ObjectMeta, ObjectStore, ReadOutcome, ReadRequest, VersionPin};

/// Default maximum rows emitted per columnar batch (matches DuckDB vector size).
pub const DEFAULT_MAX_BATCH_ROWS: usize = 2048;

/// Default maximum wait timeout per poll call on a scan execution (50 ms).
pub const DEFAULT_MAX_WAIT_TIMEOUT: Duration = Duration::from_millis(50);

/// Default bounded capacity of the producer-to-consumer batch queue.
pub const DEFAULT_QUEUE_CAPACITY: usize = 4;

/// Default process-local monotonic execution ID generator.
static DEFAULT_ID_GENERATOR: ExecutionIdGenerator = ExecutionIdGenerator::new();

#[derive(Default)]
struct CoordinateStats {
    cache: BindCacheEvents,
    requests: u64,
    bytes: u64,
    failed_bytes: Vec<(ObjectRole, u64)>,
    ttfb_nanos: Vec<u64>,
}

// A cache hint identifies the previous read, not necessarily the current file.
fn cache_version_current(
    store: &dyn ObjectStore,
    req: &ReadRequest,
    version: &ObjectVersion,
    refresh: bool,
) -> Result<bool, ZarrzuelaError> {
    if store.backend() == StoreBackend::Local {
        return Ok(store.head_object(req)?.is_some_and(|meta| &meta.version == version));
    }
    Ok(!refresh)
}

/// Store adapter caching `ObjectRole::Coordinate` and `ObjectRole::Publication` reads
/// under [`CacheLayer::Coordinate`] while strictly checking `AccessScope` and optional
/// [`ManifestPinSet`] on every hit.
struct CachedCoordinateStore {
    inner: Arc<dyn ObjectStore>,
    runtime: Arc<SharedRuntime>,
    pin_set: Option<Arc<ManifestPinSet>>,
    refresh: bool,
    stats: Mutex<CoordinateStats>,
}

impl CachedCoordinateStore {
    fn stats(&self) -> std::sync::MutexGuard<'_, CoordinateStats> {
        self.stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lookup_version_and_size(
        &self,
        req: &ReadRequest,
    ) -> Option<(u64, ObjectVersion)> {
        if let Some(pins) = &self.pin_set
            && let Some(crate::manifest::PinExpectation::Present {
                size_bytes,
                version,
                ..
            }) = pins.get(&req.key)
        {
            return Some((*size_bytes, version.clone()));
        }
        if let VersionPin::Exact(v) = &req.pin
            && let Some((sz, hv)) = self.runtime.lookup_cached_object_version(
                &req.scope,
                self.inner.canonical_root(),
                &req.key,
            )
            && &hv == v
        {
            return Some((sz, hv));
        }
        self.runtime.lookup_cached_object_version(
            &req.scope,
            self.inner.canonical_root(),
            &req.key,
        )
    }
}

impl ObjectStore for CachedCoordinateStore {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.inner.head_object(req)
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        let (layer, discriminator) = match req.role {
            ObjectRole::Metadata => (CacheLayer::Metadata, "meta"),
            ObjectRole::Coordinate | ObjectRole::Publication => (CacheLayer::Coordinate, "coord"),
            _ => return Err(ZarrzuelaError::invalid_selection("unexpected coordinate store read")),
        };
        let cacheable = self.runtime.cache.is_layer_enabled(layer);
        if cacheable
            && let Some((size_bytes, version)) = self.lookup_version_and_size(req)
        {
            let lookup = CacheLookup {
                layer,
                canonical_source: self.inner.canonical_root(),
                object_key: &req.key,
                object_version: &version,
                discriminator,
            };
            if let Some(bytes) = self.runtime.cache.get(&req.scope, lookup)
                && cache_version_current(self.inner.as_ref(), req, &version, self.refresh)?
            {
                if let Some(pins) = &self.pin_set {
                    pins.verify_cache_hit(&req.key, req.role, size_bytes, &version)?;
                }
                if let VersionPin::Exact(ref exp) = req.pin
                    && exp != &version
                {
                    return Err(ZarrzuelaError::source_changed(
                        "cached coordinate version mismatch",
                    ));
                }
                if layer == CacheLayer::Metadata {
                    self.stats().cache.metadata_hits += 1;
                } else {
                    self.stats().cache.coord_hits += 1;
                }
                return Ok(ReadOutcome::Present {
                    data: (*bytes).clone(),
                    version,
                    size_bytes,
                    wire_bytes: 0,
                    attempts: 0,
                });
            }
        }

        let run_attempt = || {
            clear_last_failed_wire_bytes();
            clear_last_ttfb_nanos();
            let res = self.inner.get_object(req);
            let failed = take_last_failed_wire_bytes();
            if failed > 0 {
                self.stats().failed_bytes.push((req.role, failed));
            }
            if let Some(ns) = take_last_ttfb_nanos() {
                self.stats().ttfb_nanos.push(ns);
            }
            res
        };
        let res = match self.inner.backend() {
            StoreBackend::Gcs => self
                .runtime
                .scheduler
                .execute_with_retry(&req.scope, &req.cancel, |_| run_attempt())
                .map(|(o, a)| (o, u64::from(a))),
            _ => run_attempt().map(|o| (o, 1_u64)),
        }?;
        self.stats().requests += res.1;
        if cacheable {
            if layer == CacheLayer::Metadata {
                self.stats().cache.metadata_misses += 1;
            } else {
                self.stats().cache.coord_misses += 1;
            }
        }
        if let ReadOutcome::Present {
            ref data,
            ref version,
            size_bytes,
            wire_bytes,
            ..
        } = res.0
        {
            self.stats().bytes += wire_bytes;
            if cacheable {
                let _ = self.runtime.cache.insert(
                    &req.scope,
                    CacheLookup {
                        layer,
                        canonical_source: self.inner.canonical_root(),
                        object_key: &req.key,
                        object_version: version,
                        discriminator,
                    },
                    Arc::new(data.clone()),
                );
                self.runtime.record_cached_object_version(
                    &req.scope,
                    self.inner.canonical_root(),
                    &req.key,
                    size_bytes,
                    version,
                );
            }
        }
        Ok(res.0)
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        let res = self.inner.get_range(req, range)?;
        let mut stats = self.stats();
        stats.requests += 1;
        if let ReadOutcome::Present { wire_bytes, .. } = &res {
            stats.bytes += *wire_bytes;
        }
        Ok(res)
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

/// Thin `Arc<dyn ObjectStore>` adapter so generic store wrappers accept trait objects.
struct DynStore(Arc<dyn ObjectStore>);

impl ObjectStore for DynStore {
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

    fn get_prefix(
        &self,
        req: &ReadRequest,
        max_bytes: u64,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.0.get_prefix(req, max_bytes)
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

/// Runtime tuning options for starting a [`ScanExecution`].
#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub execution_id: Option<u64>,
    pub max_batch_rows: usize,
    pub queue_capacity: usize,
    pub cache_admission: CacheAdmission,
    pub runtime: Option<Arc<SharedRuntime>>,
    pub pin_set: Option<Arc<ManifestPinSet>>,
    pub execution_plan: Option<ExecutionPlanPin>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            execution_id: None,
            max_batch_rows: DEFAULT_MAX_BATCH_ROWS,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            cache_admission: CacheAdmission::all_disabled(),
            runtime: None,
            pin_set: None,
            execution_plan: None,
        }
    }
}

/// Typed columnar buffer carried inside a [`ScanBatch`].
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnValues {
    Bool(Vec<bool>),
    Int8(Vec<i8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    UInt8(Vec<u8>),
    UInt16(Vec<u16>),
    UInt32(Vec<u32>),
    UInt64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Varchar(Vec<Option<String>>),
}

impl ColumnValues {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int8(v) => v.len(),
            Self::Int16(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt8(v) => v.len(),
            Self::UInt16(v) => v.len(),
            Self::UInt32(v) => v.len(),
            Self::UInt64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Varchar(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn estimated_bytes(&self) -> u64 {
        match self {
            Self::Bool(v) => v.len() as u64,
            Self::Int8(v) => v.len() as u64,
            Self::Int16(v) => (v.len() as u64).saturating_mul(2),
            Self::Int32(v) => (v.len() as u64).saturating_mul(4),
            Self::Int64(v) => (v.len() as u64).saturating_mul(8),
            Self::UInt8(v) => v.len() as u64,
            Self::UInt16(v) => (v.len() as u64).saturating_mul(2),
            Self::UInt32(v) => (v.len() as u64).saturating_mul(4),
            Self::UInt64(v) => (v.len() as u64).saturating_mul(8),
            Self::Float32(v) => (v.len() as u64).saturating_mul(4),
            Self::Float64(v) => (v.len() as u64).saturating_mul(8),
            Self::Varchar(v) => v
                .iter()
                .map(|opt| opt.as_ref().map_or(0, |s| s.len() as u64))
                .sum(),
        }
    }
}

/// One projected column vector inside a [`ScanBatch`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnData {
    pub name: String,
    pub col_type: ColumnType,
    /// `true` indicates a valid (non-NULL) element; `false` indicates SQL NULL.
    pub validity: Vec<bool>,
    pub values: ColumnValues,
}

impl ColumnData {
    #[must_use]
    pub fn len(&self) -> usize {
        self.validity.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.validity.is_empty()
    }

    fn estimated_bytes(&self) -> u64 {
        (self.validity.len() as u64).saturating_add(self.values.estimated_bytes())
    }
}

/// Leased columnar output batch retaining its `MemoryCategory::QueuedOutput` reservation
/// until dropped (or explicitly released by the caller).
#[derive(Debug)]
pub struct ScanBatch {
    pub row_count: usize,
    pub columns: Vec<ColumnData>,
    _reservation: MemoryReservation,
}

impl ScanBatch {
    #[must_use]
    pub fn column(&self, name: &str) -> Option<&ColumnData> {
        self.columns.iter().find(|c| c.name == name)
    }

    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self._reservation.bytes()
    }
}

/// Poll outcome returned by [`ScanExecution::next_batch`].
#[derive(Debug)]
pub enum NextBatch {
    Batch(ScanBatch),
    Pending,
    Exhausted,
    Error(ZarrzuelaError),
}

/// Metadata version record captured during binding.
#[derive(Debug, Clone)]
struct RecordedObject {
    key: String,
    observed: ObservedObjectVersion,
}

/// Bind-time cache telemetry forwarded into the started [`ExecutionContext`].
#[derive(Debug, Clone, Copy, Default)]
struct BindCacheEvents {
    metadata_hits: u64,
    metadata_misses: u64,
    coord_hits: u64,
    coord_misses: u64,
}

/// Product coordinate lookup context carried to row emission for ERA5 and WeatherNext 3.
#[derive(Debug, Clone)]
enum ProductEmitContext {
    Generic,
    Era5 {
        coords: crate::products::Era5Coordinates,
        resolved: crate::products::Era5ResolvedQuery,
        time_axis_idx: Option<usize>,
        lat_axis_idx: Option<usize>,
        lon_axis_idx: Option<usize>,
    },
    WeatherNext3 {
        coords: crate::products::Wn3GroupCoordinates,
        resolved: crate::products::Wn3ResolvedQuery,
        lead_axis_idx: Option<usize>,
        lat_axis_idx: Option<usize>,
        lon_axis_idx: Option<usize>,
    },
}

/// Immutable bound scan descriptor holding validated metadata, compiled lazy selection,
/// canonical output schema, product context, replay pin set, frozen cost profile, and
/// bind-time metadata provenance.
///
/// Zero measurement object reads occur during binding.
#[derive(Clone)]
pub struct BoundScan {
    store: Arc<dyn ObjectStore>,
    default_scope: AccessScope,
    request: ScanRequest,
    descriptor: ArrayDescriptor,
    selection: CompiledSelection,
    output_schema: OutputSchema,
    collection_id: Option<String>,
    asset_id: Option<String>,
    product: ProductKind,
    product_emit: ProductEmitContext,
    runtime: Option<Arc<SharedRuntime>>,
    cache_admission: CacheAdmission,
    initial_bind_used: Arc<AtomicBool>,
    bind_cache_events: BindCacheEvents,
    pin_set: Option<Arc<ManifestPinSet>>,
    execution_plan: Option<ExecutionPlanPin>,
    profile_json: String,
    decision_reason: String,
    bind_versions: Vec<RecordedObject>,
    bind_requests: u64,
    bind_metadata_bytes: u64,
    bind_failed_bytes: Vec<(ObjectRole, u64)>,
    bind_ttfb_nanos: Vec<u64>,
}

impl std::fmt::Debug for BoundScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundScan")
            .field("source", &self.store.canonical_root())
            .field("array_path", &self.descriptor.array_path)
            .field("product", &self.product)
            .field("total_rows", &self.selection.total_rows())
            .field("total_decode_units", &self.selection.total_decode_units())
            .field("schema_fingerprint", &self.output_schema.fingerprint())
            .finish()
    }
}

/// Convenience helper binding a direct local Zarr v2 or v3 store scan.
pub fn bind_local_scan(
    store_root: impl AsRef<Path>,
    request: ScanRequest,
    cancel: CancelToken,
) -> Result<BoundScan, ZarrzuelaError> {
    let store = Arc::new(LocalStore::open(store_root)?);
    let scope = AccessScope::public(
        StoreBackend::Local,
        store.canonical_root().to_owned(),
        BillingContext::None,
    )?;
    bind_scan(store, scope, request, cancel, None, None)
}

/// Unified runtime-aware preview planner used by `zarrzuela_plan` (T048/T049).
///
/// Resolves catalog/collection/direct-URI sources, validates `version_manifest` pre-bind,
/// executes `planner::plan_preview` with zero measurement reads, and never trains profiles.
pub fn plan_scan_with_runtime(
    runtime: &Arc<SharedRuntime>,
    request: ScanRequest,
    projection_columns: Option<Vec<String>>,
    cancel: CancelToken,
) -> Result<PlanPreviewResult, ZarrzuelaError> {
    plan_scan_with_runtime_and_access(
        runtime,
        request,
        projection_columns,
        &HostAccessPolicy::allow_all(),
        cancel,
    )
}

/// Like [`plan_scan_with_runtime`], enforcing `access` against every resolved asset href
/// (including collection members) before opening any store.
pub fn plan_scan_with_runtime_and_access(
    runtime: &Arc<SharedRuntime>,
    request: ScanRequest,
    projection_columns: Option<Vec<String>>,
    access: &HostAccessPolicy,
    cancel: CancelToken,
) -> Result<PlanPreviewResult, ZarrzuelaError> {
    cancel.check()?;
    request.validate()?;

    let manifest = match &request.version_manifest {
        Some(path) => Some(parse_and_validate_file(path, ManifestLimits::default())?),
        None => None,
    };

    let (primary_asset, candidates) = resolve_preview_candidates(runtime, &request, access)?;
    plan_preview(
        &PreviewRequest {
            request,
            projection_columns,
            candidates,
            primary_asset,
            required_billing_key: None,
            version_manifest: manifest,
            cancel,
            require_whole_object_integrity: false,
        },
        &runtime.profiles,
    )
}

/// Unified runtime-aware scan binder supporting catalogs, collections, direct local/GCS URIs,
/// explicit asset pins, `version_manifest` replay pinning, ERA5/WN3 product dispatch,
/// authorized metadata caching, and frozen cost-profile selection (T028/T033/T041/T048).
pub fn bind_scan_with_runtime(
    runtime: &Arc<SharedRuntime>,
    request: ScanRequest,
    cancel: CancelToken,
) -> Result<BoundScan, ZarrzuelaError> {
    bind_scan_with_runtime_and_access(runtime, request, &HostAccessPolicy::allow_all(), cancel)
}

/// Like [`bind_scan_with_runtime`], enforcing `access` against every resolved asset href
/// (including collection members) before opening any store.
pub fn bind_scan_with_runtime_and_access(
    runtime: &Arc<SharedRuntime>,
    request: ScanRequest,
    access: &HostAccessPolicy,
    cancel: CancelToken,
) -> Result<BoundScan, ZarrzuelaError> {
    cancel.check()?;
    request.validate()?;

    // Step 1: Parse and strictly validate version_manifest BEFORE any metadata read.
    let manifest_opt = match &request.version_manifest {
        Some(path) => {
            let m = parse_and_validate_file(path, ManifestLimits::default())?;
            let pins = ManifestPinSet::from_manifest(&m)?;
            pins.verify_metadata_present()?;
            Some(m)
        }
        None => None,
    };

    // Step 2: Resolve candidate store(s) from catalog/collection or direct URI.
    let (primary_asset, candidates) = resolve_preview_candidates(runtime, &request, access)?;

    // Step 3: Run candidate ranking via `plan_preview` only when multiple candidates exist.
    // Single-candidate collections (e.g. bundled ERA5 / WN3) bind directly once, avoiding
    // duplicate uncached metadata/coordinate round trips.
    let (selected_cand, execution_plan, pin_set, profile_json, decision_reason) =
        if candidates.len() > 1 {
            let preview_proj = match &request.projection {
                Projection::All => manifest_opt.as_ref().map(|m| m.projection.clone()),
                Projection::Columns(cols) => Some(cols.clone()),
            };
            let preview = plan_preview(
                &PreviewRequest {
                    request: request.clone(),
                    projection_columns: preview_proj,
                    candidates: candidates.clone(),
                    primary_asset,
                    required_billing_key: None,
                    version_manifest: manifest_opt.clone(),
                    cancel: cancel.clone(),
                    require_whole_object_integrity: false,
                },
                &runtime.profiles,
            )?;
            if let Some(err) = preview.error {
                return Err(err);
            }
            let winner_id = preview.selected_asset_id.clone().ok_or_else(|| {
                ZarrzuelaError::pin_required("no uniquely selected asset available")
            })?;
            let cand = candidates
                .into_iter()
                .find(|c| c.asset_id == winner_id)
                .ok_or_else(|| {
                    ZarrzuelaError::unknown_source(format!("selected asset '{winner_id}' missing"))
                })?;
            let exec_pin =
                preview.into_execution_pin(&cand.canonical_source, request.memory_budget.bytes())?;
            let p_json = exec_pin.frozen_profile.to_json()?;
            let d_reason = preview.decision_reason.clone();
            let ps = exec_pin.pin_set.clone();
            (cand, Some(exec_pin), ps, p_json, d_reason)
        } else {
            let cand = candidates.into_iter().next().ok_or_else(|| {
                ZarrzuelaError::unknown_source("no source candidate resolved for request")
            })?;
            if let CandidateAuthStatus::AccessDenied { detail } = &cand.auth {
                return Err(ZarrzuelaError::access_denied(detail.clone()));
            }
            let ps = match &manifest_opt {
                Some(m) => {
                    let pins = Arc::new(ManifestPinSet::from_manifest(m)?);
                    pins.verify_metadata_present()?;
                    let resolved_id = SourceIdentity::new(
                        cand.collection_id.clone(),
                        Some(cand.asset_id.clone()),
                        cand.canonical_source.clone(),
                    )?;
                    let check_proj = match &request.projection {
                        Projection::All => m.projection.as_slice(),
                        Projection::Columns(cols) => cols.as_slice(),
                    };
                    validate_against_request(m, &request, &resolved_id, check_proj)?;
                    Some(pins)
                }
                None => None,
            };
            let reason = if matches!(request.source, SourceSpec::Collection { .. }) {
                if request.asset.is_some() {
                    "explicit_asset".to_owned()
                } else {
                    "sole_eligible_asset".to_owned()
                }
            } else {
                "direct_source".to_owned()
            };
            (cand, None, ps, "{}".to_owned(), reason)
        };

    let raw_store = selected_cand.store.ok_or_else(|| {
        ZarrzuelaError::access_denied(format!(
            "asset '{}' store is unavailable",
            selected_cand.asset_id
        ))
    })?;
    let scope = selected_cand.scope.ok_or_else(|| {
        ZarrzuelaError::access_denied(format!(
            "asset '{}' scope is unavailable",
            selected_cand.asset_id
        ))
    })?;

    // Wrap the selected store in `PinnedObjectStore` whenever a manifest is active so EVERY
    // read (metadata, coordinate, publication, shard index, measurement) enforces exact pins.
    let store: Arc<dyn ObjectStore> = match &pin_set {
        Some(pins) => Arc::new(PinnedObjectStore::new(
            DynStore(Arc::clone(&raw_store)),
            Arc::clone(pins),
        )?),
        None => raw_store,
    };

    // Direct local fixture stores (e.g. `build/fixtures/wn3`) identify as Generic by URI alone;
    // infer the product when product-specific coordinate/publication arguments are present.
    let product = match identify_product(
        &request.source,
        selected_cand.collection_id.as_deref(),
        Some(&selected_cand.canonical_source),
    ) {
        ProductKind::Generic
            if request.init_time.is_some() || request.lead_range.is_some() =>
        {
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
    if product != ProductKind::Generic {
        validate_product_request(product, &request)?;
    }

    // Capture bind-time per-layer cache residency BEFORE any bind reads execute.
    let cache_admission = runtime.cache_admission_for(&scope, store.canonical_root());

    let mut bound = bind_scan_inner(
        store,
        scope,
        request,
        cancel,
        selected_cand.collection_id,
        Some(selected_cand.asset_id),
        product,
        Some(Arc::clone(runtime)),
        cache_admission,
        pin_set,
        execution_plan,
        profile_json,
        decision_reason,
        false,
    )?;

    // Capture frozen profile snapshot from actual bound descriptor if not already pinned by preview.
    if bound.execution_plan.is_none() {
        let snap = runtime.profiles.snapshot(
            &bound.default_scope,
            &codec_chain_label(&bound.descriptor),
            bound.descriptor.dtype,
            runtime.scheduler.available_slots(bound.default_scope.origin()).max(1),
        );
        bound.profile_json = snap.to_json()?;
    }

    // The host supplies the actual projection at execution start, before payload I/O.
    Ok(bound)
}

fn resolve_preview_candidates(
    runtime: &SharedRuntime,
    request: &ScanRequest,
    access: &HostAccessPolicy,
) -> Result<(Option<String>, Vec<PreviewCandidateAsset>), ZarrzuelaError> {
    match &request.source {
        SourceSpec::Collection { id } => {
            let catalog = runtime.resolve_catalog(request.catalog.as_deref())?;
            let (primary, assets) =
                resolve_candidates_from_catalog(&catalog, id, request.asset.as_deref())?;
            let mut out = Vec::with_capacity(assets.len());
            for asset in assets {
                let prod = identify_product(&request.source, Some(id), Some(&asset.href));
                let requires_auth = product_adapter(prod).is_some_and(|a| a.profile().requires_auth);
                let (store, scope, auth, canonical_source, billing_key) =
                    if let Err(err) = access.check_target(&asset.href, true, "collection resolution") {
                        (
                            None,
                            None,
                            CandidateAuthStatus::AccessDenied {
                                detail: err.message().to_owned(),
                            },
                            asset.href.clone(),
                            "none".to_owned(),
                        )
                    } else if asset.href.starts_with("gs://") {
                        match runtime.open_gcs_store(&asset.href, requires_auth) {
                            Ok((s, sc)) => {
                                let root = s.canonical_root().to_owned();
                                let b = sc.billing().canonical_label();
                                (Some(s), Some(sc), CandidateAuthStatus::Authorized, root, b)
                            }
                            Err(err) if err.code() == ErrorCode::AccessDenied => (
                                None,
                                None,
                                CandidateAuthStatus::AccessDenied {
                                    detail: err.message().to_owned(),
                                },
                                asset.href.clone(),
                                "none".to_owned(),
                            ),
                            Err(err) => return Err(err),
                        }
                    } else {
                        match runtime.open_local_store(Path::new(&asset.href)) {
                            Ok((s, sc)) => {
                                let root = s.canonical_root().to_owned();
                                let b = sc.billing().canonical_label();
                                (Some(s), Some(sc), CandidateAuthStatus::Authorized, root, b)
                            }
                            Err(err) if err.code() == ErrorCode::AccessDenied => (
                                None,
                                None,
                                CandidateAuthStatus::AccessDenied {
                                    detail: err.message().to_owned(),
                                },
                                asset.href.clone(),
                                "none".to_owned(),
                            ),
                            Err(err) => return Err(err),
                        }
                    };
                let slots = scope
                    .as_ref()
                    .map_or(8, |sc| runtime.scheduler.available_slots(sc.origin()).max(1));
                out.push(PreviewCandidateAsset {
                    asset_id: asset.asset_id,
                    canonical_source,
                    collection_id: Some(id.clone()),
                    equivalence: asset.equivalence,
                    auth,
                    billing_key,
                    store,
                    scope,
                    supports_range_reads: true,
                    available_slots: slots,
                    publication_available: true,
                    publication_error: None,
                    coordinate_signature: None,
                    coverage_digest: None,
                    known_object_sizes: None,
                });
            }
            Ok((primary, out))
        }
        SourceSpec::LocalPath { path } => {
            access.check_local_path(path, true, "local resolution")?;
            let (store, scope) = runtime.open_local_store(Path::new(path))?;
            let root = store.canonical_root().to_owned();
            let slots = runtime.scheduler.available_slots(scope.origin()).max(1);
            let billing_key = scope.billing().canonical_label();
            Ok((
                None,
                vec![PreviewCandidateAsset {
                    asset_id: "direct".to_owned(),
                    canonical_source: root,
                    collection_id: None,
                    equivalence: None,
                    auth: CandidateAuthStatus::Authorized,
                    billing_key,
                    store: Some(store),
                    scope: Some(scope),
                    supports_range_reads: true,
                    available_slots: slots,
                    publication_available: true,
                    publication_error: None,
                    coordinate_signature: None,
                    coverage_digest: None,
                    known_object_sizes: None,
                }],
            ))
        }
        SourceSpec::GcsUri { .. } => {
            let uri = request.source.canonical_string();
            access.check_gcs_uri(&uri, "GCS resolution")?;
            let prod = identify_product(&request.source, None, Some(&uri));
            let requires_auth = product_adapter(prod).is_some_and(|a| a.profile().requires_auth);
            let (store, scope) = runtime.open_gcs_store(&uri, requires_auth)?;
            let root = store.canonical_root().to_owned();
            let slots = runtime.scheduler.available_slots(scope.origin()).max(1);
            let billing_key = scope.billing().canonical_label();
            Ok((
                None,
                vec![PreviewCandidateAsset {
                    asset_id: "direct".to_owned(),
                    canonical_source: root,
                    collection_id: None,
                    equivalence: None,
                    auth: CandidateAuthStatus::Authorized,
                    billing_key,
                    store: Some(store),
                    scope: Some(scope),
                    supports_range_reads: true,
                    available_slots: slots,
                    publication_available: true,
                    publication_error: None,
                    coordinate_signature: None,
                    coverage_digest: None,
                    known_object_sizes: None,
                }],
            ))
        }
    }
}

/// Binds a scan request against an authorized [`ObjectStore`] by reading only metadata
/// (never measurement payloads), validating layout/selection/schema, and compiling lazy
/// decode-unit schedules.
pub fn bind_scan(
    store: Arc<dyn ObjectStore>,
    scope: AccessScope,
    request: ScanRequest,
    cancel: CancelToken,
    collection_id: Option<String>,
    asset_id: Option<String>,
) -> Result<BoundScan, ZarrzuelaError> {
    let product = identify_product(
        &request.source,
        collection_id.as_deref(),
        Some(store.canonical_root()),
    );
    bind_scan_inner(
        store,
        scope,
        request,
        cancel,
        collection_id,
        asset_id,
        product,
        None,
        CacheAdmission::all_disabled(),
        None,
        None,
        "{}".to_owned(),
        "direct_source".to_owned(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn bind_scan_inner(
    store: Arc<dyn ObjectStore>,
    scope: AccessScope,
    request: ScanRequest,
    cancel: CancelToken,
    collection_id: Option<String>,
    asset_id: Option<String>,
    product: ProductKind,
    runtime: Option<Arc<SharedRuntime>>,
    cache_admission: CacheAdmission,
    pin_set: Option<Arc<ManifestPinSet>>,
    execution_plan: Option<ExecutionPlanPin>,
    profile_json: String,
    decision_reason: String,
    refresh: bool,
) -> Result<BoundScan, ZarrzuelaError> {
    cancel.check()?;
    request.validate()?;

    let prefix = request.array_path.as_str();
    let mut bind_versions = Vec::new();
    let mut bind_requests = 0_u64;
    let mut bind_metadata_bytes = 0_u64;
    let mut bind_failed_bytes: Vec<(ObjectRole, u64)> = Vec::new();
    let mut bind_ttfb_nanos: Vec<u64> = Vec::new();
    let mut bind_cache = BindCacheEvents::default();

    // Helper reading metadata with optional AuthorizedCache (and manifest pin verification!).
    let mut read_meta = |key: &str| -> Result<Option<Vec<u8>>, ZarrzuelaError> {
        let req = ReadRequest::new(
            scope.clone(),
            key.to_owned(),
            ObjectRole::Metadata,
            VersionPin::Any,
            cancel.clone(),
        )?;

        if let Some(rt) = &runtime
            && rt.cache.is_layer_enabled(CacheLayer::Metadata)
        {
            let hint: Option<(u64, ObjectVersion)> = pin_set
                .as_ref()
                .and_then(|pins| pins.get(key))
                .and_then(|exp| match exp {
                    crate::manifest::PinExpectation::Present {
                        version,
                        size_bytes,
                        ..
                    } => Some((*size_bytes, version.clone())),
                    crate::manifest::PinExpectation::FillAbsent { .. } => None,
                })
                .or_else(|| {
                    rt.lookup_cached_object_version(&scope, store.canonical_root(), key)
                });
            if let Some((size_bytes, version)) = hint {
                let lookup = CacheLookup {
                    layer: CacheLayer::Metadata,
                    canonical_source: store.canonical_root(),
                    object_key: key,
                    object_version: &version,
                    discriminator: "meta",
                };
                if let Some(cached) = rt.cache.get(&scope, lookup)
                    && cache_version_current(store.as_ref(), &req, &version, refresh)?
                {
                    if let Some(pins) = &pin_set {
                        pins.verify_cache_hit(key, ObjectRole::Metadata, size_bytes, &version)?;
                    }
                    bind_cache.metadata_hits = bind_cache.metadata_hits.saturating_add(1);
                    bind_versions.push(RecordedObject {
                        key: key.to_owned(),
                        observed: ObservedObjectVersion::present(
                            ObjectRole::Metadata,
                            Some(size_bytes),
                            version,
                        ),
                    });
                    return Ok(Some((*cached).clone()));
                }
            }
        }

        let mut run_meta_attempt = || {
            clear_last_failed_wire_bytes();
            clear_last_ttfb_nanos();
            let res = store.get_object(&req);
            let failed = take_last_failed_wire_bytes();
            if failed > 0 {
                bind_failed_bytes.push((ObjectRole::Metadata, failed));
            }
            if let Some(ns) = take_last_ttfb_nanos() {
                bind_ttfb_nanos.push(ns);
            }
            res
        };
        let res = match (&runtime, store.backend()) {
            (Some(rt), StoreBackend::Gcs) => {
                rt.scheduler
                    .execute_with_retry(&scope, &cancel, |_attempt| run_meta_attempt())
                    .map(|(outcome, attempts)| (outcome, u64::from(attempts)))
            }
            _ => run_meta_attempt().map(|o| (o, 1_u64)),
        }?;
        bind_requests = bind_requests.saturating_add(res.1);
        match res.0 {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                ..
            } => {
                bind_metadata_bytes = bind_metadata_bytes.saturating_add(wire_bytes);
                if runtime
                    .as_ref()
                    .is_some_and(|rt| rt.cache.is_layer_enabled(CacheLayer::Metadata))
                {
                    bind_cache.metadata_misses = bind_cache.metadata_misses.saturating_add(1);
                    if let Some(rt) = &runtime {
                        let _ = rt.cache.insert(
                            &scope,
                            CacheLookup {
                                layer: CacheLayer::Metadata,
                                canonical_source: store.canonical_root(),
                                object_key: key,
                                object_version: &version,
                                discriminator: "meta",
                            },
                            Arc::new(data.clone()),
                        );
                        rt.record_cached_object_version(
                            &scope,
                            store.canonical_root(),
                            key,
                            size_bytes,
                            &version,
                        );
                    }
                }
                bind_versions.push(RecordedObject {
                    key: key.to_owned(),
                    observed: ObservedObjectVersion::present(
                        ObjectRole::Metadata,
                        Some(size_bytes),
                        version,
                    ),
                });
                Ok(Some(data))
            }
            ReadOutcome::Absent => {
                if runtime
                    .as_ref()
                    .is_some_and(|rt| rt.cache.is_layer_enabled(CacheLayer::Metadata))
                {
                    bind_cache.metadata_misses = bind_cache.metadata_misses.saturating_add(1);
                }
                Ok(None)
            }
        }
    };

    // Probe Zarr v3 metadata first except for known Zarr v2 products (ERA5) or v2 replay manifests,
    // avoiding a guaranteed 404 round trip on every cold ERA5 bind.
    let v3_key = format!("{prefix}/zarr.json");
    let v2_key = format!("{prefix}/.zarray");
    let zattrs_key = format!("{prefix}/.zattrs");

    let try_v3 = match &pin_set {
        Some(pins) => pins.is_pinned(&v3_key),
        None => product != ProductKind::Era5,
    };

    let v3_bytes = if try_v3 { read_meta(&v3_key)? } else { None };
    let descriptor = if let Some(data) = v3_bytes {
        let json = std::str::from_utf8(&data)
            .map_err(|_| ZarrzuelaError::corrupt_data("zarr.json is not valid UTF-8"))?;
        ArrayDescriptor::from_v3(request.array_path.clone(), json)?
    } else {
        let Some(zarray_data) = read_meta(&v2_key)? else {
            return Err(ZarrzuelaError::unknown_source(format!(
                "no Zarr v2 (.zarray) or v3 (zarr.json) metadata found at '{prefix}'"
            )));
        };
        let zarray_json = std::str::from_utf8(&zarray_data)
            .map_err(|_| ZarrzuelaError::corrupt_data(".zarray is not valid UTF-8"))?;

        let try_zattrs = match &pin_set {
            Some(pins) => pins.is_pinned(&zattrs_key),
            None => true,
        };
        let zattrs_owned = if try_zattrs {
            match read_meta(&zattrs_key)? {
                Some(data) => Some(
                    String::from_utf8(data)
                        .map_err(|_| ZarrzuelaError::corrupt_data(".zattrs is not valid UTF-8"))?,
                ),
                None => None,
            }
        } else {
            None
        };
        ArrayDescriptor::from_v2(
            request.array_path.clone(),
            zarray_json,
            zattrs_owned.as_deref(),
        )?
    };

    // Only explicitly identified forecast stores enforce publication on index reads.
    let product = if product == ProductKind::Generic {
        detect_product_for_array(
            &request,
            collection_id.as_deref(),
            store.canonical_root(),
            &descriptor,
            store.as_ref(),
            &scope,
            pin_set.as_deref(),
            &cancel,
        )
    } else {
        product
    };

    // Product dispatch (ERA5 / WeatherNext 3) vs generic v2/v3 binding.
    let (selection, output_schema, product_emit) = if product != ProductKind::Generic
        && (request.is_coordinate_mode() || product == ProductKind::WeatherNext3 || product == ProductKind::Era5)
    {
        let pinned_versions = build_pinned_versions_map(pin_set.as_deref());
        let mem = MemoryPool::new(request.memory_budget);
        let coord_cache_adapter = runtime.as_ref().map(|rt| {
            Arc::new(CachedCoordinateStore {
                inner: Arc::clone(&store),
                runtime: Arc::clone(rt),
                pin_set: pin_set.clone(),
                refresh,
                stats: Mutex::default(),
            })
        });
        let coord_store: Arc<dyn ObjectStore> = match &coord_cache_adapter {
            Some(a) => Arc::clone(a) as Arc<dyn ObjectStore>,
            None => Arc::clone(&store),
        };
        let coords = load_product_coordinates_for_request(
            product,
            &descriptor,
            coord_store,
            &scope,
            &cancel,
            &mem,
            &pinned_versions,
            Some(&request),
        )?;
        if let Some(a) = &coord_cache_adapter {
            let stats = std::mem::take(&mut *a.stats());
            bind_cache.metadata_hits += stats.cache.metadata_hits;
            bind_cache.metadata_misses += stats.cache.metadata_misses;
            bind_cache.coord_hits = stats.cache.coord_hits;
            bind_cache.coord_misses = stats.cache.coord_misses;
            bind_requests = bind_requests.saturating_add(stats.requests);
            bind_metadata_bytes = bind_metadata_bytes.saturating_add(stats.bytes);
            bind_failed_bytes.extend(stats.failed_bytes);
            bind_ttfb_nanos.extend(stats.ttfb_nanos);
        }
        // Record coordinate/publication dependencies (grouped with Coordinate cache layer).
        for dep in coords.dependencies() {
            if let Ok(obs) = manifest_object_to_observed(dep) {
                bind_versions.push(RecordedObject {
                    key: dep.key.clone(),
                    observed: obs,
                });
            }
        }
        let dispatched = resolve_product_query(product, &descriptor, &coords, &request)?;
        for dep in dispatched.dependencies() {
            if let Ok(obs) = manifest_object_to_observed(dep)
                && !bind_versions.iter().any(|r| r.key == dep.key)
            {
                bind_versions.push(RecordedObject {
                    key: dep.key.clone(),
                    observed: obs,
                });
            }
        }
        let sel = dispatched.selection().clone();
        let schema = dispatched.schema().clone();
        let emit_ctx = match (coords, dispatched) {
            (ProductCoordinates::Era5(c), DispatchedProductQuery::Era5(r)) => {
                ProductEmitContext::Era5 {
                    time_axis_idx: descriptor.axis_index("time"),
                    lat_axis_idx: descriptor.axis_index("latitude"),
                    lon_axis_idx: descriptor.axis_index("longitude"),
                    coords: c,
                    resolved: r,
                }
            }
            (ProductCoordinates::WeatherNext3(c), DispatchedProductQuery::WeatherNext3(r)) => {
                ProductEmitContext::WeatherNext3 {
                    lead_axis_idx: descriptor.axis_index(&c.lead_axis_name),
                    lat_axis_idx: descriptor.axis_index(&c.lat_axis_name),
                    lon_axis_idx: descriptor.axis_index(&c.lon_axis_name),
                    coords: c,
                    resolved: r,
                }
            }
            _ => unreachable!("product coordinates match dispatched query"),
        };
        (sel, schema, emit_ctx)
    } else {
        let selection = CompiledSelection::from_request(&descriptor, &request, true)?;
        let mut columns = Vec::with_capacity(descriptor.rank() + 3);
        for axis in &descriptor.axes {
            columns.push(ColumnDef::new(
                format!("{}_idx", axis.name),
                ColumnType::BigInt,
                false,
            ));
        }
        if selection.has_point_selection() {
            columns.push(ColumnDef::new("point_id", ColumnType::BigInt, false));
        }
        columns.push(ColumnDef::new(
            "value",
            descriptor.value_column_type(),
            true,
        ));
        columns.push(ColumnDef::new("units", ColumnType::Varchar, true));
        let output_schema = OutputSchema::new(columns)?;
        (selection, output_schema, ProductEmitContext::Generic)
    };

    validate_projection(&output_schema, &request.projection)?;

    Ok(BoundScan {
        store,
        default_scope: scope,
        request,
        descriptor,
        selection,
        output_schema,
        collection_id,
        asset_id,
        product,
        product_emit,
        runtime,
        cache_admission,
        initial_bind_used: Arc::new(AtomicBool::new(false)),
        bind_cache_events: bind_cache,
        pin_set,
        execution_plan,
        profile_json,
        decision_reason,
        bind_versions,
        bind_requests,
        bind_metadata_bytes,
        bind_failed_bytes,
        bind_ttfb_nanos,
    })
}

fn manifest_object_to_observed(obj: &ManifestObject) -> Result<ObservedObjectVersion, ZarrzuelaError> {
    match obj.state {
        ObjectState::Present => {
            let ver = match (&obj.generation, &obj.file_identity) {
                (Some(g), None) => ObjectVersion::gcs_generation(g.clone())?,
                (None, Some(id)) => ObjectVersion::Local(*id),
                _ => {
                    return Err(ZarrzuelaError::invalid_manifest(
                        "present manifest dependency missing version identity",
                    ));
                }
            };
            Ok(ObservedObjectVersion::present(
                obj.role,
                obj.size_bytes,
                ver,
            ))
        }
        ObjectState::FillAbsent => Ok(ObservedObjectVersion::fill_absent(obj.role)),
    }
}

fn validate_projection(
    schema: &OutputSchema,
    projection: &Projection,
) -> Result<(), ZarrzuelaError> {
    if let Projection::Columns(cols) = projection {
        for name in cols {
            if !schema.columns().iter().any(|c| &c.name == name) {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "unknown projection column '{name}'"
                )));
            }
        }
    }
    Ok(())
}

impl BoundScan {
    #[must_use]
    pub fn descriptor(&self) -> &ArrayDescriptor {
        &self.descriptor
    }

    #[must_use]
    pub fn selection(&self) -> &CompiledSelection {
        &self.selection
    }

    #[must_use]
    pub fn output_schema(&self) -> &OutputSchema {
        &self.output_schema
    }

    #[must_use]
    pub fn request(&self) -> &ScanRequest {
        &self.request
    }

    #[must_use]
    pub fn product(&self) -> ProductKind {
        self.product
    }

    #[must_use]
    pub fn execution_plan(&self) -> Option<&ExecutionPlanPin> {
        self.execution_plan.as_ref()
    }

    #[must_use]
    pub fn pin_set(&self) -> Option<&Arc<ManifestPinSet>> {
        self.pin_set.as_ref()
    }

    #[must_use]
    pub fn default_scope(&self) -> &AccessScope {
        &self.default_scope
    }

    /// Starts an independent scan execution using the bound metadata and selection.
    pub fn start(
        &self,
        projection: Projection,
        access_scope: AccessScope,
        cancel_token: CancelToken,
        options: ScanOptions,
    ) -> Result<ScanExecution, ZarrzuelaError> {
        self.start_with_access(
            projection,
            access_scope,
            &HostAccessPolicy::allow_all(),
            cancel_token,
            options,
        )
    }

    /// Starts an independent scan execution while enforcing `host_access` against the
    /// resolved asset location (closing collection bypass on prepared reuse) and revalidating
    /// schema, publication, versions, principal, and fresh calibration snapshot on subsequent runs.
    pub fn start_with_access(
        &self,
        projection: Projection,
        access_scope: AccessScope,
        host_access: &HostAccessPolicy,
        cancel_token: CancelToken,
        options: ScanOptions,
    ) -> Result<ScanExecution, ZarrzuelaError> {
        if options.max_batch_rows == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "max_batch_rows must be positive",
            ));
        }
        if options.queue_capacity == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "queue_capacity must be positive",
            ));
        }
        validate_projection(&self.output_schema, &projection)?;

        // Always enforce executing connection's HostAccessPolicy against the resolved asset root.
        host_access.check_target(self.store.canonical_root(), true, "execution start")?;

        let runtime = options.runtime.clone().or_else(|| self.runtime.clone());
        let pin_set = options.pin_set.clone().or_else(|| self.pin_set.clone());
        let execution_plan = options
            .execution_plan
            .clone()
            .or_else(|| self.execution_plan.clone());

        if let Some(rt) = &runtime {
            rt.scope_registry.validate_scope(&access_scope)?;
        }

        let is_initial_run = !self.initial_bind_used.swap(true, Ordering::AcqRel);

        // First execution uses pre-bind admission snapshot; subsequent prepared executions
        // capture fresh residency and revalidate metadata/publication without replaying bind counters.
        let admission = if is_initial_run {
            if self.runtime.is_some()
                && options.cache_admission == CacheAdmission::all_disabled()
            {
                self.cache_admission
            } else {
                options.cache_admission
            }
        } else if let Some(rt) = &runtime {
            rt.cache_admission_for(&access_scope, self.store.canonical_root())
        } else {
            options.cache_admission
        };

        let exec_id = options
            .execution_id
            .or_else(|| runtime.as_ref().map(|rt| rt.id_gen.next_id()))
            .unwrap_or_else(|| DEFAULT_ID_GENERATOR.next_id());
        let ctx = Arc::new(ExecutionContext::new(
            exec_id,
            self.request.memory_budget,
            self.request.objective,
            admission,
        )?);
        ctx.transition_to(ExecutionState::Authorized)?;

        let refreshed;
        let active = if !is_initial_run && !cancel_token.is_cancelled() {
            refreshed = bind_scan_inner(
                Arc::clone(&self.store),
                access_scope.clone(),
                self.request.clone(),
                cancel_token.clone(),
                self.collection_id.clone(),
                self.asset_id.clone(),
                self.product,
                runtime.clone(),
                admission,
                pin_set.clone(),
                None,
                "{}".to_owned(),
                self.decision_reason.clone(),
                true,
            )?;
            if refreshed.descriptor.metadata_digest != self.descriptor.metadata_digest
                || refreshed.output_schema.fingerprint() != self.output_schema.fingerprint()
            {
                return Err(ZarrzuelaError::source_changed(
                    "bound array metadata or output schema changed before prepared execution; rebind required",
                ));
            }
            &refreshed
        } else {
            self
        };

        // Resolve projected output column descriptors in canonical schema order.
        let projected_columns: Vec<ProjectedColumn> = self
            .output_schema
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, c)| projection.includes(&c.name))
            .map(|(schema_idx, c)| {
                ProjectedColumn::from_def(schema_idx, c, &self.descriptor, &active.product_emit)
            })
            .collect();
        let needs_value = projected_columns
            .iter()
            .any(|p| matches!(p.kind, ProjectedKind::Value));

        // Re-check manifest projection BEFORE payload I/O (contracts/sql.md).
        let manifest_projection: Vec<String> = canonicalize_projection(
            &Projection::Columns(projected_columns.iter().map(|c| c.name.clone()).collect()),
            &[],
        )?;
        if let Some(pins) = &pin_set {
            pins.verify_projection_match(&manifest_projection)?;
        }

        for _ in 0..active.bind_requests {
            ctx.counters().record_request()?;
        }
        if active.bind_metadata_bytes > 0 {
            ctx.counters().record_response(
                ObjectRole::Metadata,
                WireByteCategory::Metadata,
                active.bind_metadata_bytes,
            )?;
        }
        for &(role, bytes) in &active.bind_failed_bytes {
            ctx.counters()
                .record_response(role, WireByteCategory::Failed, bytes)?;
        }
        for &ns in &active.bind_ttfb_nanos {
            ctx.counters().record_ttfb_nanos(ns);
        }
        for _ in 0..active.bind_cache_events.metadata_hits {
            ctx.counters().record_cache_hit(CacheLayer::Metadata)?;
        }
        for _ in 0..active.bind_cache_events.metadata_misses {
            ctx.counters().record_cache_miss(CacheLayer::Metadata)?;
        }
        for _ in 0..active.bind_cache_events.coord_hits {
            ctx.counters().record_cache_hit(CacheLayer::Coordinate)?;
        }
        for _ in 0..active.bind_cache_events.coord_misses {
            ctx.counters().record_cache_miss(CacheLayer::Coordinate)?;
        }
        for rec in &active.bind_versions {
            ctx.record_object_version(&rec.key, rec.observed.clone())?;
        }
        let strategy = if active.selection.is_empty() {
            "empty_selection"
        } else if !needs_value {
            "index_only"
        } else if self.descriptor.sharding().is_some() {
            "sharded_range"
        } else if self.descriptor.is_blosc_lz4_partial_eligible()
            && self.store.supports_range_reads()
            && self.product == ProductKind::Era5
        {
            "era5_blosc_partial"
        } else {
            "full_chunk"
        };

        let profile_snapshot = if is_initial_run {
            execution_plan
                .as_ref()
                .map(|p| p.frozen_profile.clone())
                .or_else(|| {
                    runtime.as_ref().map(|rt| {
                        rt.profiles.snapshot(
                            &access_scope,
                            &codec_chain_label(&self.descriptor),
                            self.descriptor.dtype,
                            rt.scheduler.available_slots(access_scope.origin()).max(1),
                        )
                    })
                })
                .unwrap_or_else(|| CostProfileSnapshot::bootstrap(access_scope.backend(), 8))
        } else {
            runtime
                .as_ref()
                .map(|rt| {
                    rt.profiles.snapshot(
                        &access_scope,
                        &codec_chain_label(&self.descriptor),
                        self.descriptor.dtype,
                        rt.scheduler.available_slots(access_scope.origin()).max(1),
                    )
                })
                .unwrap_or_else(|| CostProfileSnapshot::bootstrap(access_scope.backend(), 8))
        };
        let profile_json = if is_initial_run && self.profile_json != "{}" {
            self.profile_json.clone()
        } else {
            profile_snapshot.to_json().unwrap_or_else(|_| "{}".to_owned())
        };
        ctx.set_plan_metadata(
            self.asset_id.clone(),
            Some(strategy.to_owned()),
            profile_json,
            self.decision_reason.clone(),
        );
        ctx.transition_to(ExecutionState::Planned)?;

        // Reserve compiled selection memory against the execution's MemoryPool.
        let selection_reservation = ctx
            .try_reserve(
                active.selection.estimated_memory_bytes(),
                MemoryCategory::Selection,
            )?;

        // Register cancel token with runtime scope registry so revocation cancels pending work.
        if let Some(rt) = &runtime {
            rt.scope_registry
                .register_cancel_token(&access_scope, &cancel_token)?;
        }

        let manifest_meta = ManifestMeta {
            source: self.store.canonical_root().to_owned(),
            collection_id: self.collection_id.clone(),
            asset_id: self.asset_id.clone(),
            array_path: self.descriptor.array_path.as_str().to_owned(),
            selection: ManifestSelection::from_request(&self.request),
            projection: manifest_projection,
        };

        // Check cancellation before spawning any work.
        if cancel_token.is_cancelled() {
            ctx.cancel();
            return Ok(ScanExecution {
                ctx,
                cancel_token,
                producer_cancel: CancelToken::new(),
                shared: Arc::new(SharedQueue::new_cancelled(options.queue_capacity)),
                worker: None,
                selection_reservation: Some(selection_reservation),
                manifest_meta,
                runtime,
                access_scope,
                codec_label: codec_chain_label(&self.descriptor),
                value_dtype: bound_value_dtype(self),
                exhausted: false,
                closed: false,
            });
        }

        // Zero-row fast path: drain immediately without spawning worker or reading payloads.
        if active.selection.is_empty() {
            ctx.transition_to(ExecutionState::Drained)?;
            let shared = Arc::new(SharedQueue::new_empty_drained(options.queue_capacity));
            return Ok(ScanExecution {
                ctx,
                cancel_token,
                producer_cancel: CancelToken::new(),
                shared,
                worker: None,
                selection_reservation: Some(selection_reservation),
                manifest_meta,
                runtime,
                access_scope,
                codec_label: codec_chain_label(&self.descriptor),
                value_dtype: bound_value_dtype(self),
                exhausted: true,
                closed: false,
            });
        }

        ctx.transition_to(ExecutionState::Reading)?;
        let shared = Arc::new(SharedQueue::new(options.queue_capacity));
        let producer_cancel = cancel_token.child();

        let worker_args = WorkerArgs {
            store: Arc::clone(&self.store),
            scope: access_scope.clone(),
            descriptor: self.descriptor.clone(),
            selection: active.selection.clone(),
            product: self.product,
            product_emit: active.product_emit.clone(),
            projected_columns,
            needs_value,
            max_batch_rows: options.max_batch_rows,
            ctx: Arc::clone(&ctx),
            producer_cancel: producer_cancel.clone(),
            shared: Arc::clone(&shared),
            runtime: runtime.clone(),
            pin_set,
            profile_snapshot,
            objective: self.request.objective,
        };

        let worker = thread::Builder::new()
            .name(format!("zarrzuela-scan-{exec_id}"))
            .spawn(move || run_producer(worker_args))
            .map_err(|e| ZarrzuelaError::transport(format!("failed to spawn scan worker: {e}")))?;

        Ok(ScanExecution {
            ctx,
            cancel_token,
            producer_cancel,
            shared,
            worker: Some(worker),
            selection_reservation: Some(selection_reservation),
            manifest_meta,
            runtime,
            access_scope,
            codec_label: codec_chain_label(&self.descriptor),
            value_dtype: bound_value_dtype(self),
            exhausted: false,
            closed: false,
        })
    }
}

#[derive(Debug, Clone)]
enum ProjectedKind {
    AxisIdx(usize),
    PointId,
    Value,
    Units,
    Longitude,
    Latitude,
    ValidTime,
    Preliminary,
    Level,
    InitTime,
    LeadHours,
    Statistic,
}

#[derive(Debug, Clone)]
struct ProjectedColumn {
    name: String,
    col_type: ColumnType,
    kind: ProjectedKind,
    units_value: Option<String>,
}

impl ProjectedColumn {
    fn from_def(
        _schema_idx: usize,
        def: &ColumnDef,
        desc: &ArrayDescriptor,
        product_emit: &ProductEmitContext,
    ) -> Self {
        let kind = if def.name == "point_id" {
            ProjectedKind::PointId
        } else if def.name == "value" {
            ProjectedKind::Value
        } else if def.name == "units" {
            ProjectedKind::Units
        } else if def.name == "longitude" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::Longitude
        } else if def.name == "latitude" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::Latitude
        } else if def.name == "valid_time" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::ValidTime
        } else if def.name == "preliminary" && !matches!(product_emit, ProductEmitContext::Generic)
        {
            ProjectedKind::Preliminary
        } else if def.name == "level" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::Level
        } else if def.name == "init_time" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::InitTime
        } else if def.name == "lead_hours" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::LeadHours
        } else if def.name == "statistic" && !matches!(product_emit, ProductEmitContext::Generic) {
            ProjectedKind::Statistic
        } else if let Some(axis_name) = def.name.strip_suffix("_idx") {
            let idx = desc
                .axis_index(axis_name)
                .expect("axis index column must match descriptor");
            ProjectedKind::AxisIdx(idx)
        } else {
            unreachable!("unexpected output schema column '{}'", def.name);
        };
        Self {
            name: def.name.clone(),
            col_type: def.col_type,
            kind,
            units_value: desc.units.clone(),
        }
    }
}

struct QueueState {
    queue: VecDeque<ScanBatch>,
    finished: bool,
    stop_early: bool,
    terminal_error: Option<ZarrzuelaError>,
}

struct SharedQueue {
    capacity: usize,
    state: Mutex<QueueState>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl SharedQueue {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(capacity),
                finished: false,
                stop_early: false,
                terminal_error: None,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn new_empty_drained(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(QueueState {
                queue: VecDeque::new(),
                finished: true,
                stop_early: false,
                terminal_error: None,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn new_cancelled(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(QueueState {
                queue: VecDeque::new(),
                finished: true,
                stop_early: false,
                terminal_error: Some(ZarrzuelaError::cancelled("scan cancelled before start")),
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn push_batch(&self, batch: ScanBatch, producer_cancel: &CancelToken) -> Result<(), ()> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while st.queue.len() >= self.capacity {
            if st.stop_early || st.terminal_error.is_some() || producer_cancel.is_cancelled() {
                drop(batch);
                return Err(());
            }
            let (guard, _) = self
                .not_full
                .wait_timeout(st, Duration::from_millis(10))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = guard;
        }
        if st.stop_early || st.terminal_error.is_some() || producer_cancel.is_cancelled() {
            drop(batch);
            return Err(());
        }
        st.queue.push_back(batch);
        self.not_empty.notify_one();
        Ok(())
    }

    fn finish_ok(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.finished = true;
        self.not_empty.notify_all();
    }

    fn finish_error(&self, err: ZarrzuelaError) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.terminal_error.is_none() {
            st.terminal_error = Some(err);
        }
        st.finished = true;
        st.queue.clear();
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

struct ManifestMeta {
    source: String,
    collection_id: Option<String>,
    asset_id: Option<String>,
    array_path: String,
    selection: ManifestSelection,
    projection: Vec<String>,
}

/// Active scan execution handle supporting bounded polling, cooperative cancellation,
/// early LIMIT stops, calibration updates, and finalized terminal reporting.
pub struct ScanExecution {
    ctx: Arc<ExecutionContext>,
    cancel_token: CancelToken,
    producer_cancel: CancelToken,
    shared: Arc<SharedQueue>,
    worker: Option<JoinHandle<()>>,
    selection_reservation: Option<MemoryReservation>,
    manifest_meta: ManifestMeta,
    runtime: Option<Arc<SharedRuntime>>,
    access_scope: AccessScope,
    codec_label: String,
    value_dtype: DType,
    exhausted: bool,
    closed: bool,
}

impl ScanExecution {
    #[must_use]
    pub fn execution_id(&self) -> u64 {
        self.ctx.execution_id()
    }

    #[must_use]
    pub fn context(&self) -> &Arc<ExecutionContext> {
        &self.ctx
    }

    #[must_use]
    pub fn current_memory_bytes(&self) -> u64 {
        self.ctx.memory_pool().snapshot().current_bytes
    }

    /// Cancels admission and wakes blocked producer/consumer threads immediately.
    /// Does not overwrite an already-recorded non-cancellation terminal error.
    pub fn cancel(&self) {
        self.producer_cancel.cancel();
        let has_non_cancel_err = {
            let mut st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.queue.clear();
            st.finished = true;
            st.terminal_error
                .as_ref()
                .is_some_and(|e| e.code() != ErrorCode::Cancelled)
        };
        if !has_non_cancel_err {
            self.cancel_token.cancel();
            self.ctx.cancel();
        }
        self.shared.not_empty.notify_all();
        self.shared.not_full.notify_all();
    }

    /// Polls for the next columnar batch, blocking at most `timeout`.
    /// Non-cancellation terminal errors (e.g., `access_denied` after a 403 triggers scope
    /// revocation) take precedence over the resulting cancellation signal.
    pub fn next_batch(&mut self, timeout: Duration) -> NextBatch {
        let deadline = Instant::now() + timeout;
        let mut st = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        loop {
            if let Some(err) = st.terminal_error.clone()
                && err.code() != ErrorCode::Cancelled
            {
                return NextBatch::Error(err);
            }
            if self.cancel_token.is_cancelled() {
                st.queue.clear();
                self.shared.not_full.notify_all();
                drop(st);
                self.ctx.cancel();
                return NextBatch::Error(ZarrzuelaError::cancelled("scan cancelled"));
            }
            if let Some(batch) = st.queue.pop_front() {
                self.shared.not_full.notify_one();
                drop(st);
                self.ctx.clock().record_first_batch();
                return NextBatch::Batch(batch);
            }
            if let Some(err) = st.terminal_error.clone() {
                return NextBatch::Error(err);
            }
            if st.finished {
                drop(st);
                self.exhausted = true;
                if self.ctx.state() == ExecutionState::Reading
                    || self.ctx.state() == ExecutionState::Planned
                {
                    let _ = self.ctx.transition_to(ExecutionState::Drained);
                }
                return NextBatch::Exhausted;
            }
            let now = Instant::now();
            if now >= deadline {
                return NextBatch::Pending;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, _) = self
                .shared
                .not_empty
                .wait_timeout(st, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = guard;
        }
    }

    /// Closes this execution, finalizes its terminal [`ExecutionReport`], and pushes it into
    /// the owning connection's bounded 16-entry report store.
    pub fn close_and_record(
        self,
        early_stop: bool,
        reports: &ConnectionReportStore,
    ) -> Result<ExecutionReport, ZarrzuelaError> {
        let report = self.close(early_stop)?;
        reports.push(report.clone());
        Ok(report)
    }

    /// Stops any active producer, drains unread output batches (releasing all memory
    /// reservations), updates calibration profiles ONLY on valid non-cache-only completed
    /// executions, and finalizes a contract-valid [`ExecutionReport`].
    pub fn close(mut self, early_stop: bool) -> Result<ExecutionReport, ZarrzuelaError> {
        self.closed = true;

        let was_cancelled = self.cancel_token.is_cancelled();
        let terminal_err_before = {
            let mut st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if early_stop && !was_cancelled && !self.exhausted && st.terminal_error.is_none() {
                st.stop_early = true;
            }
            st.queue.clear();
            let err = st.terminal_error.clone();
            self.shared.not_full.notify_all();
            self.shared.not_empty.notify_all();
            err
        };

        if early_stop && !was_cancelled && !self.exhausted && terminal_err_before.is_none() {
            self.producer_cancel.cancel();
        }
        if was_cancelled
            && terminal_err_before
                .as_ref()
                .is_none_or(|e| e.code() == ErrorCode::Cancelled)
        {
            self.ctx.cancel();
        }
        if was_cancelled {
            self.producer_cancel.cancel();
        }

        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }

        let (terminal_err, finished) = {
            let mut st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.queue.clear();
            (st.terminal_error.clone(), st.finished)
        };

        if let Some(res) = self.selection_reservation.take() {
            res.release();
        }

        let (status, error_code, manifest_json) = if let Some(err) = terminal_err {
            if err.code() == ErrorCode::Cancelled {
                (ExecutionStatus::Cancelled, Some(ErrorCode::Cancelled), None)
            } else {
                (ExecutionStatus::Failed, Some(err.code()), None)
            }
        } else if self.cancel_token.is_cancelled() || self.ctx.is_cancelled() {
            (ExecutionStatus::Cancelled, Some(ErrorCode::Cancelled), None)
        } else if early_stop && !self.exhausted {
            (ExecutionStatus::Stopped, None, None)
        } else if self.exhausted || finished {
            if self.ctx.state() == ExecutionState::Reading
                || self.ctx.state() == ExecutionState::Planned
            {
                let _ = self.ctx.transition_to(ExecutionState::Drained);
            }
            let manifest_json = self.build_manifest_json()?;
            (ExecutionStatus::Complete, None, manifest_json)
        } else {
            (ExecutionStatus::Stopped, None, None)
        };

        let report = self.ctx.finalize_report(status, error_code, manifest_json)?;

        // Update calibration profiles ONLY on valid, completed, non-cache-only, unthrottled scans,
        // using measured request TTFB, codec decode throughput, and gather throughput.
        if let Some(rt) = &self.runtime
            && report.status == ExecutionStatus::Complete
            && report.retries == 0
            && report.failed_bytes == 0
        {
            let wire_total = report
                .metadata_bytes
                .saturating_add(report.index_bytes)
                .saturating_add(report.payload_bytes)
                .saturating_add(report.extra_bytes);
            if wire_total > 0 {
                let agg_bw = self.ctx.clock().aggregate_bandwidth_bps(wire_total);
                let ttfb_ms = self.ctx.counters().mean_ttfb_ms();
                let flags = SampleFlags::valid_execution();
                let _ = rt.profiles.record_transport_sample(
                    &self.access_scope,
                    ttfb_ms,
                    agg_bw,
                    flags,
                );
                let dec_bps = self.ctx.counters().measured_decode_bps();
                let gather_bps = self.ctx.counters().measured_gather_bps();
                if dec_bps.is_some() || gather_bps.is_some() {
                    let _ = rt.profiles.record_cpu_sample(
                        &self.access_scope,
                        &self.codec_label,
                        self.value_dtype,
                        dec_bps,
                        gather_bps,
                        flags,
                    );
                }
            }
        }

        Ok(report)
    }

    fn build_manifest_json(&self) -> Result<Option<String>, ZarrzuelaError> {
        // Reuse the unique, budgeted observations. Repeated ranges never append copies.
        let recorded = self.ctx.observed_versions();
        let bytes = recorded.iter().try_fold(0_u64, |sum, (key, _)| {
            sum.checked_add(size_of::<ManifestObject>() as u64)
                .and_then(|n| n.checked_add(key.len() as u64))
                .ok_or_else(|| ZarrzuelaError::budget_exceeded("manifest size overflow"))
        })?;
        let _objects = self.ctx.try_reserve(bytes, MemoryCategory::Report)?;
        let mut objects = Vec::with_capacity(recorded.len());
        for (key, obs) in recorded.iter() {
            let obj = match obs.state {
                ObjectState::Present => {
                    let size = obs.size_bytes.ok_or_else(|| {
                        ZarrzuelaError::invalid_manifest(format!(
                            "missing size_bytes for present manifest object '{key}'"
                        ))
                    })?;
                    let version = obs.version.clone().ok_or_else(|| {
                        ZarrzuelaError::invalid_manifest(format!(
                            "missing version for present manifest object '{key}'"
                        ))
                    })?;
                    ManifestObject::present(key, obs.role, size, version)?
                }
                ObjectState::FillAbsent => ManifestObject::fill_absent(key, obs.role)?,
            };
            objects.push(obj);
        }
        let manifest = VersionManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            source: self.manifest_meta.source.clone(),
            collection_id: self.manifest_meta.collection_id.clone(),
            asset_id: self.manifest_meta.asset_id.clone(),
            array_path: self.manifest_meta.array_path.clone(),
            selection: self.manifest_meta.selection.clone(),
            projection: self.manifest_meta.projection.clone(),
            objects,
        };
        export_report_manifest_json(&manifest, &self.ctx).map(Some)
    }
}

impl Drop for ScanExecution {
    fn drop(&mut self) {
        if !self.closed {
            self.producer_cancel.cancel();
            {
                let mut st = self
                    .shared
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.stop_early = true;
                st.queue.clear();
                self.shared.not_full.notify_all();
                self.shared.not_empty.notify_all();
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
            if let Some(res) = self.selection_reservation.take() {
                res.release();
            }
        }
    }
}

struct WorkerArgs {
    store: Arc<dyn ObjectStore>,
    scope: AccessScope,
    descriptor: ArrayDescriptor,
    selection: CompiledSelection,
    product: ProductKind,
    product_emit: ProductEmitContext,
    projected_columns: Vec<ProjectedColumn>,
    needs_value: bool,
    max_batch_rows: usize,
    ctx: Arc<ExecutionContext>,
    producer_cancel: CancelToken,
    shared: Arc<SharedQueue>,
    runtime: Option<Arc<SharedRuntime>>,
    pin_set: Option<Arc<ManifestPinSet>>,
    profile_snapshot: CostProfileSnapshot,
    objective: crate::model::Objective,
}

fn should_stop(shared: &SharedQueue, cancel: &CancelToken) -> bool {
    if cancel.is_cancelled() {
        return true;
    }
    let st = shared
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.stop_early || st.terminal_error.is_some()
}

fn run_store_op<T>(
    args: &WorkerArgs,
    role: ObjectRole,
    mut op: impl FnMut() -> Result<T, ZarrzuelaError>,
) -> Result<T, ZarrzuelaError> {
    let mut invoke = || {
        clear_last_failed_wire_bytes();
        clear_last_ttfb_nanos();
        let _t = args.ctx.clock().start_transfer();
        let res = op();
        let failed = take_last_failed_wire_bytes();
        if failed > 0 {
            let _ = args
                .ctx
                .counters()
                .record_response(role, WireByteCategory::Failed, failed);
        }
        if let Some(ns) = take_last_ttfb_nanos() {
            args.ctx.counters().record_ttfb_nanos(ns);
        }
        res
    };
    match (&args.runtime, args.store.backend()) {
        (Some(rt), StoreBackend::Gcs) => {
            let (outcome, _total) =
                rt.scheduler
                    .execute_with_retry(&args.scope, &args.producer_cancel, |attempt| {
                        if attempt > 1 {
                            let _ = args.ctx.counters().record_retry();
                        } else {
                            let _ = args.ctx.counters().record_request();
                        }
                        invoke()
                    })?;
            Ok(outcome)
        }
        _ => {
            args.ctx.counters().record_request()?;
            invoke()
        }
    }
}

fn run_store_get(
    args: &WorkerArgs,
    req: &ReadRequest,
) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
    run_store_op(args, req.role, || args.store.get_object(req))
}

fn run_store_range(
    args: &WorkerArgs,
    req: &ReadRequest,
    range: ByteRange,
) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
    run_store_op(args, req.role, || args.store.get_range(req, range))
}

fn run_store_head(
    args: &WorkerArgs,
    req: &ReadRequest,
) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
    run_store_op(args, req.role, || args.store.head_object(req))
}

fn run_store_prefix(
    args: &WorkerArgs,
    req: &ReadRequest,
    max_bytes: u64,
) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
    run_store_op(args, req.role, || args.store.get_prefix(req, max_bytes))
}

/// Runs independent fetch+decode jobs concurrently across bounded worker threads,
/// feeding decoded items through a bounded queue to `emit` on the producer thread.
/// Preserves cooperative cancellation and never loses non-cancellation errors.
fn run_pipelined<J, O>(
    jobs: Vec<J>,
    max_workers: usize,
    cancel: &CancelToken,
    shared: &SharedQueue,
    work: impl Fn(&J, &CancelToken) -> Result<O, ZarrzuelaError> + Sync,
    mut emit: impl FnMut(O) -> Result<(), ZarrzuelaError>,
) -> Result<(), ZarrzuelaError>
where
    J: Sync,
    O: Send,
{
    if jobs.is_empty() {
        return Ok(());
    }
    let worker_count = jobs.len().min(max_workers.max(1));
    if worker_count <= 1 {
        for job in &jobs {
            if should_stop(shared, cancel) {
                return Ok(());
            }
            let out = work(job, cancel)?;
            emit(out)?;
        }
        return Ok(());
    }

    let cap = worker_count.max(2);
    let next_idx = Mutex::new(0_usize);
    let ready: Mutex<(VecDeque<O>, usize, Option<ZarrzuelaError>)> =
        Mutex::new((VecDeque::with_capacity(cap), worker_count, None));
    let not_empty = Condvar::new();
    let not_full = Condvar::new();
    let pipe_cancel = cancel.child();

    let result = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let jobs_ref = &jobs;
            let next_ref = &next_idx;
            let ready_ref = &ready;
            let ne_ref = &not_empty;
            let nf_ref = &not_full;
            let work_ref = &work;
            let wc = pipe_cancel.clone();
            handles.push(scope.spawn(move || {
                loop {
                    if should_stop(shared, &wc) {
                        break;
                    }
                    let idx = {
                        let mut g = next_ref
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if *g >= jobs_ref.len() {
                            break;
                        }
                        let i = *g;
                        *g += 1;
                        i
                    };
                    match work_ref(&jobs_ref[idx], &wc) {
                        Ok(out) => {
                            let mut st = ready_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            while st.0.len() >= cap && st.2.is_none() && !should_stop(shared, &wc) {
                                let (g, _) = nf_ref
                                    .wait_timeout(st, Duration::from_millis(10))
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                st = g;
                            }
                            if st.2.is_some() || should_stop(shared, &wc) {
                                break;
                            }
                            st.0.push_back(out);
                            ne_ref.notify_one();
                        }
                        Err(err) => {
                            let mut st = ready_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if st.2.is_none() {
                                st.2 = Some(err);
                            }
                            wc.cancel();
                            ne_ref.notify_all();
                            nf_ref.notify_all();
                            break;
                        }
                    }
                }
                let mut st = ready_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.1 = st.1.saturating_sub(1);
                ne_ref.notify_all();
                nf_ref.notify_all();
            }));
        }

        let mut emit_res: Result<(), ZarrzuelaError> = Ok(());
        loop {
            let item = {
                let mut st = ready
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if should_stop(shared, &pipe_cancel) {
                        break None;
                    }
                    if let Some(err) = st.2.take() {
                        pipe_cancel.cancel();
                        nf_ref_notify(&not_full);
                        emit_res = Err(err);
                        break None;
                    }
                    if let Some(val) = st.0.pop_front() {
                        not_full.notify_one();
                        break Some(val);
                    }
                    if st.1 == 0 {
                        break None;
                    }
                    let (g, _) = not_empty
                        .wait_timeout(st, Duration::from_millis(10))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st = g;
                }
            };
            let Some(out) = item else {
                break;
            };
            if let Err(err) = emit(out) {
                let mut st = ready
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if st.2.is_none() {
                    st.2 = Some(err.clone());
                }
                pipe_cancel.cancel();
                not_full.notify_all();
                emit_res = Err(err);
                break;
            }
        }
        // Drain remaining items so reservations drop promptly while workers finish.
        {
            let mut st = ready
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.0.clear();
            not_full.notify_all();
        }
        for h in handles {
            let _ = h.join();
        }
        if emit_res.is_ok()
            && let Some(err) = ready
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .2
                .take()
        {
            emit_res = Err(err);
        }
        emit_res
    });
    result
}

fn nf_ref_notify(cv: &Condvar) {
    cv.notify_all();
}

fn run_producer(args: WorkerArgs) {
    let result = run_producer_inner(&args);
    match result {
        Ok(()) => args.shared.finish_ok(),
        Err(err) => {
            if should_stop(&args.shared, &args.producer_cancel)
                && err.code() == ErrorCode::Cancelled
            {
                args.shared.finish_ok();
            } else {
                args.shared.finish_error(err);
            }
        }
    }
}

fn run_producer_inner(args: &WorkerArgs) -> Result<(), ZarrzuelaError> {
    let decoder = if args.needs_value {
        Some(ZarrsDecoder::new(&args.descriptor)?)
    } else {
        None
    };

    let pool = args.ctx.memory_pool();
    let is_sharded = args.descriptor.sharding().is_some();
    let use_era5_blosc = args.needs_value
        && !is_sharded
        && args.product == ProductKind::Era5
        && args.descriptor.is_blosc_lz4_partial_eligible()
        && args.store.supports_range_reads();

    let max_workers = args.runtime.as_ref().map_or(1, |rt| {
        rt.scheduler
            .available_slots(args.scope.origin())
            .max(1)
            .min(8)
    });

    let mut builder = BatchBuilder::new(
        &args.projected_columns,
        &args.product_emit,
        args.max_batch_rows,
        matches!(
            args.descriptor.fill_value,
            Some(crate::layout::FillValue::Float(f)) if f.is_nan()
        ),
    );

    if use_era5_blosc {
        let dec = decoder.as_ref().expect("decoder present when needs_value");
        let chunk_plan = Era5ChunkPlan::from_selection(&args.descriptor, &args.selection)?;
        run_pipelined(
            chunk_plan.jobs,
            max_workers,
            &args.producer_cancel,
            &args.shared,
            |job, wc| {
                let mut wargs = args.clone_with_cancel(wc.clone());
                let decoded_chunk = fetch_and_decode_era5_job(&wargs, dec, job, pool)?;
                let _ = &mut wargs;
                Ok((job.plans.clone(), decoded_chunk))
            },
            |(plans, decoded_chunk)| {
                for unit_plan in &plans {
                    if should_stop(&args.shared, &args.producer_cancel) {
                        return Ok(());
                    }
                    emit_unit_rows_era5(
                        &args.descriptor,
                        &args.selection,
                        unit_plan,
                        &decoded_chunk,
                        &mut builder,
                        pool,
                        &args.shared,
                        &args.producer_cancel,
                        args.ctx.counters(),
                    )?;
                }
                Ok(())
            },
        )?;
        if !should_stop(&args.shared, &args.producer_cancel) && builder.row_count > 0 {
            let batch = builder.flush(pool)?;
            let _ = args.shared.push_batch(batch, &args.producer_cancel);
        }
        return Ok(());
    }

    if !args.needs_value {
        for unit_plan in args.selection.iter_decode_units() {
            if should_stop(&args.shared, &args.producer_cancel) {
                return Ok(());
            }
            emit_unit_rows(
                &args.descriptor,
                &args.selection,
                &unit_plan,
                None,
                &mut builder,
                pool,
                &args.shared,
                &args.producer_cancel,
                args.ctx.counters(),
            )?;
        }
        if !should_stop(&args.shared, &args.producer_cancel) && builder.row_count > 0 {
            let batch = builder.flush(pool)?;
            let _ = args.shared.push_batch(batch, &args.producer_cancel);
        }
        return Ok(());
    }

    let dec = decoder.as_ref().expect("decoder present when needs_value");
    if is_sharded {
        // Group all requested inner tiles sharing the same outer shard so the shard index is
        // parsed once and `choose_shard_strategy` optimizes/merges ALL inner ranges per shard.
        let mut grouped: BTreeMap<Vec<u64>, Vec<DecodeUnitPlan>> = BTreeMap::new();
        for unit_plan in args.selection.iter_decode_units() {
            grouped
                .entry(unit_plan.key.outer_chunk_coords.clone())
                .or_default()
                .push(unit_plan);
        }
        let shard_groups: Vec<(Vec<u64>, Vec<DecodeUnitPlan>)> = grouped.into_iter().collect();
        run_pipelined(
            shard_groups,
            max_workers,
            &args.producer_cancel,
            &args.shared,
            |(outer_coords, units), wc| {
                let wargs = args.clone_with_cancel(wc.clone());
                fetch_and_decode_shard_group(&wargs, dec, outer_coords, units, pool)
            },
            |decoded_units| {
                for (unit_plan, unit) in decoded_units {
                    if should_stop(&args.shared, &args.producer_cancel) {
                        return Ok(());
                    }
                    emit_unit_rows(
                        &args.descriptor,
                        &args.selection,
                        &unit_plan,
                        Some(&unit),
                        &mut builder,
                        pool,
                        &args.shared,
                        &args.producer_cancel,
                        args.ctx.counters(),
                    )?;
                }
                Ok(())
            },
        )?;
    } else {
        let units: Vec<DecodeUnitPlan> = args.selection.iter_decode_units().collect();
        run_pipelined(
            units,
            max_workers,
            &args.producer_cancel,
            &args.shared,
            |unit_plan, wc| {
                let wargs = args.clone_with_cancel(wc.clone());
                let unit = fetch_and_decode_non_sharded_unit(&wargs, dec, unit_plan, pool)?;
                Ok((unit_plan.clone(), unit))
            },
            |(unit_plan, unit)| {
                emit_unit_rows(
                    &args.descriptor,
                    &args.selection,
                    &unit_plan,
                    Some(&unit),
                    &mut builder,
                    pool,
                    &args.shared,
                    &args.producer_cancel,
                    args.ctx.counters(),
                )
            },
        )?;
    }

    if !should_stop(&args.shared, &args.producer_cancel) && builder.row_count > 0 {
        let batch = builder.flush(pool)?;
        let _ = args.shared.push_batch(batch, &args.producer_cancel);
    }
    Ok(())
}

impl WorkerArgs {
    fn clone_with_cancel(&self, producer_cancel: CancelToken) -> Self {
        Self {
            store: Arc::clone(&self.store),
            scope: self.scope.clone(),
            descriptor: self.descriptor.clone(),
            selection: self.selection.clone(),
            product: self.product,
            product_emit: self.product_emit.clone(),
            projected_columns: self.projected_columns.clone(),
            needs_value: self.needs_value,
            max_batch_rows: self.max_batch_rows,
            ctx: Arc::clone(&self.ctx),
            producer_cancel,
            shared: Arc::clone(&self.shared),
            runtime: self.runtime.clone(),
            pin_set: self.pin_set.clone(),
            profile_snapshot: self.profile_snapshot.clone(),
            objective: self.objective,
        }
    }
}

fn fetch_and_decode_era5_job(
    args: &WorkerArgs,
    decoder: &ZarrsDecoder,
    job: &Era5ChunkJob,
    pool: &MemoryPool,
) -> Result<Era5DecodedChunk, ZarrzuelaError> {
    args.producer_cancel.check()?;
    let key = &job.object_key;
    let config = Era5PlanConfig {
        objective: args.objective,
        initial_prefix_bytes: DEFAULT_BLOSC_PREFIX_BYTES,
        merge_gap_limit_bytes: DEFAULT_ERA5_MERGE_GAP_LIMIT_BYTES,
        require_whole_object_integrity: false,
        supports_range_reads: args.store.supports_range_reads(),
        memory_budget_bytes: pool.limit_bytes(),
    };

    // Pre-check whether partial Blosc probing should be skipped BEFORE issuing any network request.
    // For full-field slices or ineligible pipelines, issue a single full GET instead of HEAD + GET.
    let pre_probe = decide_era5_prefix_probe(&args.descriptor, job, Some(1), &config)?;
    if pre_probe.skip_probe {
        let _input_res = pool.try_reserve(args.descriptor.chunk_byte_len, MemoryCategory::InputBuffer)?;
        let full_req = ReadRequest::new(
            args.scope.clone(),
            key.clone(),
            ObjectRole::Measurement,
            VersionPin::Any,
            args.producer_cancel.clone(),
        )?;
        match run_store_get(args, &full_req)? {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                ..
            } => {
                args.ctx.counters().record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Payload,
                    wire_bytes,
                )?;
                args.ctx.record_object_version(
                    key,
                    ObservedObjectVersion::present(ObjectRole::Measurement, Some(size_bytes), version),
                )?;
                let full_plan = plan_era5_ineligible_full_read(
                    "era5",
                    &args.descriptor,
                    size_bytes,
                    job.selected_logical_bytes,
                    &args.profile_snapshot,
                    &config,
                    pre_probe.reason,
                );
                let dec_t0 = Instant::now();
                let decoded = decode_era5_chunk_from_prefix_and_spans(
                    decoder,
                    &args.descriptor,
                    &full_plan,
                    None,
                    &[],
                    &[data],
                    pool,
                )?;
                args.ctx
                    .counters()
                    .record_decode_with_duration(args.descriptor.chunk_byte_len, dec_t0.elapsed())?;
                return Ok(decoded);
            }
            ReadOutcome::Absent => {
                args.ctx.record_object_version(
                    key,
                    ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
                )?;
                let unit = decoder.fill_full_chunk(&args.descriptor, pool)?;
                return Ok(Era5DecodedChunk::Full(unit));
            }
        }
    }

    // Reserve initial prefix buffer and fetch [0, initial_prefix_bytes) in a single round trip
    // (obtaining object size and generation directly from the 206 Content-Range / x-goog-generation
    // headers, avoiding an extra HEAD RTT per chunk).
    let max_prefix = config.initial_prefix_bytes.max(16) as u64;
    let mut prefix_res = pool.try_reserve(max_prefix, MemoryCategory::Directory)?;
    let (pinned_ver, obj_size, mut prefix_bytes, mut prefix_wire_bytes) = match run_store_prefix(
        args,
        &ReadRequest::new(
            args.scope.clone(),
            key.clone(),
            ObjectRole::Measurement,
            VersionPin::Any,
            args.producer_cancel.clone(),
        )?,
        max_prefix,
    )? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            wire_bytes,
            ..
        } => {
            args.ctx.record_object_version(
                key,
                ObservedObjectVersion::present(
                    ObjectRole::Measurement,
                    Some(size_bytes),
                    version.clone(),
                ),
            )?;
            (version, size_bytes, data, wire_bytes)
        }
        ReadOutcome::Absent => {
            args.ctx.record_object_version(
                key,
                ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
            )?;
            let unit = decoder.fill_full_chunk(&args.descriptor, pool)?;
            return Ok(Era5DecodedChunk::Full(unit));
        }
    };

    let (dir, object_plan): (Option<crate::codecs::blosc::BloscDirectory>, Era5ObjectPlan) = loop {
        let outcome = parse_blosc_directory(&prefix_bytes, Some(obj_size))?;
        match plan_era5_with_blosc_outcome(
            "era5",
            &args.descriptor,
            job,
            &outcome,
            obj_size,
            prefix_bytes.len(),
            true,
            job.selected_logical_bytes,
            &args.profile_snapshot,
            &config,
        )? {
            Era5DirectoryPlanOutcome::NeedMorePrefix { extension_range, .. } => {
                prefix_res.try_grow(extension_range.len())?;
                let ext = run_store_range(
                    args,
                    &ReadRequest::new(
                        args.scope.clone(),
                        key.clone(),
                        ObjectRole::Measurement,
                        VersionPin::Exact(pinned_ver.clone()),
                        args.producer_cancel.clone(),
                    )?,
                    extension_range,
                )?;
                match ext {
                    ReadOutcome::Present { data, wire_bytes, .. } => {
                        prefix_wire_bytes = prefix_wire_bytes.saturating_add(wire_bytes);
                        prefix_bytes.extend_from_slice(&data);
                    }
                    ReadOutcome::Absent => {
                        return Err(ZarrzuelaError::source_changed(
                            "ERA5 object disappeared during prefix extension",
                        ));
                    }
                }
            }
            Era5DirectoryPlanOutcome::Planned(plan) => {
                let dir = match outcome {
                    BloscParseOutcome::Ready(d) => Some(d),
                    _ => None,
                };
                break (dir, plan);
            }
        }
    };

    // Charge disjoint prefix bytes (directory -> Index, reused -> Payload, unused/excess -> Extra).
    let acct = object_plan.prefix_accounting;
    if acct.directory_bytes > 0 {
        args.ctx.counters().record_response(
            ObjectRole::Measurement,
            WireByteCategory::Index,
            acct.directory_bytes,
        )?;
    }
    if acct.reused_payload_bytes > 0 {
        args.ctx.counters().record_response(
            ObjectRole::Measurement,
            WireByteCategory::Payload,
            acct.reused_payload_bytes,
        )?;
    }
    let accounted_prefix = acct
        .directory_bytes
        .saturating_add(acct.reused_payload_bytes)
        .saturating_add(acct.unused_prefix_bytes);
    let excess_prefix_wire = prefix_wire_bytes.saturating_sub(accounted_prefix);
    let total_extra_prefix = acct.unused_prefix_bytes.saturating_add(excess_prefix_wire);
    if total_extra_prefix > 0 {
        args.ctx.counters().record_response(
            ObjectRole::Measurement,
            WireByteCategory::Extra,
            total_extra_prefix,
        )?;
    }

    if object_plan.strategy == ReadStrategy::FullRead {
        // Fetch remaining bytes after the already-fetched prefix (pre-reserving tail buffer).
        let (full_bytes, _tail_res) = if (prefix_bytes.len() as u64) >= obj_size {
            (prefix_bytes, None)
        } else {
            let rem = ByteRange::new(prefix_bytes.len() as u64, obj_size)?;
            let tail_res = pool.try_reserve(rem.len(), MemoryCategory::InputBuffer)?;
            let tail = run_store_range(
                args,
                &ReadRequest::new(
                    args.scope.clone(),
                    key.clone(),
                    ObjectRole::Measurement,
                    VersionPin::Exact(pinned_ver),
                    args.producer_cancel.clone(),
                )?,
                rem,
            )?;
            match tail {
                ReadOutcome::Present { data, wire_bytes, .. } => {
                    args.ctx.counters().record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Payload,
                        wire_bytes,
                    )?;
                    let mut combined = prefix_bytes;
                    combined.extend_from_slice(&data);
                    (combined, Some(tail_res))
                }
                ReadOutcome::Absent => {
                    return Err(ZarrzuelaError::source_changed(
                        "ERA5 object disappeared during full-object tail fetch",
                    ));
                }
            }
        };
        let dec_t0 = Instant::now();
        let decoded = decode_era5_chunk_from_prefix_and_spans(
            decoder,
            &args.descriptor,
            &object_plan,
            dir.as_ref(),
            &[],
            &[full_bytes],
            pool,
        )?;
        args.ctx
            .counters()
            .record_decode_with_duration(args.descriptor.chunk_byte_len, dec_t0.elapsed())?;
        return Ok(decoded);
    }

    // Fetch exact/merged non-prefix payload ranges aligned 1:1 with `object_plan.range_plan.ranges`.
    // Reserve span bytes up front and issue multi-range fetches concurrently when multiple ranges
    // exist for this chunk (bounded by scheduler slots).
    let planned_ranges: &[crate::planner::era5::Era5PlannedRange] = object_plan
        .range_plan
        .as_ref()
        .map_or(&[], |rp| rp.ranges.as_slice());
    let mut span_reservations: Vec<MemoryReservation> = Vec::with_capacity(planned_ranges.len());
    for planned_range in planned_ranges {
        span_reservations.push(
            pool.try_reserve(planned_range.fetch_range.len(), MemoryCategory::InputBuffer)?,
        );
    }
    let range_outcomes: Vec<ReadOutcome<Vec<u8>>> = if planned_ranges.len() <= 1
        || args.store.backend() != StoreBackend::Gcs
    {
        let mut outs = Vec::with_capacity(planned_ranges.len());
        for planned_range in planned_ranges {
            let out = run_store_range(
                args,
                &ReadRequest::new(
                    args.scope.clone(),
                    key.clone(),
                    ObjectRole::Measurement,
                    VersionPin::Exact(pinned_ver.clone()),
                    args.producer_cancel.clone(),
                )?,
                planned_range.fetch_range,
            )?;
            outs.push(out);
        }
        outs
    } else {
        let worker_count = planned_ranges.len().min(4);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let results: Mutex<Vec<Option<Result<ReadOutcome<Vec<u8>>, ZarrzuelaError>>>> =
            Mutex::new((0..planned_ranges.len()).map(|_| None).collect());
        thread::scope(|s| {
            for _ in 0..worker_count {
                s.spawn(|| {
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::AcqRel);
                        if i >= planned_ranges.len() {
                            break;
                        }
                        let pr = &planned_ranges[i];
                        let res = ReadRequest::new(
                            args.scope.clone(),
                            key.clone(),
                            ObjectRole::Measurement,
                            VersionPin::Exact(pinned_ver.clone()),
                            args.producer_cancel.clone(),
                        )
                        .and_then(|req| run_store_range(args, &req, pr.fetch_range));
                        let mut guard = results
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard[i] = Some(res);
                    }
                });
            }
        });
        let mut guard = results
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut outs = Vec::with_capacity(planned_ranges.len());
        for slot in guard.drain(..) {
            outs.push(slot.expect("every range fetch produced a result")?);
        }
        outs
    };

    let mut fetched_spans: Vec<Vec<u8>> = Vec::with_capacity(planned_ranges.len());
    for (planned_range, out) in planned_ranges.iter().zip(range_outcomes) {
        match out {
            ReadOutcome::Present { data, wire_bytes, .. } => {
                let payload_part = planned_range.payload_bytes.min(wire_bytes);
                let extra_part = wire_bytes.saturating_sub(payload_part);
                args.ctx.counters().record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Payload,
                    payload_part,
                )?;
                if extra_part > 0 {
                    args.ctx.counters().record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Extra,
                        extra_part,
                    )?;
                }
                fetched_spans.push(data);
            }
            ReadOutcome::Absent => {
                return Err(ZarrzuelaError::source_changed(
                    "ERA5 object disappeared during range fetch",
                ));
            }
        }
    }

    let dec_t0 = Instant::now();
    let decoded = decode_era5_chunk_from_prefix_and_spans(
        decoder,
        &args.descriptor,
        &object_plan,
        dir.as_ref(),
        &prefix_bytes,
        &fetched_spans,
        pool,
    )?;
    let dec_elapsed = dec_t0.elapsed();
    drop(span_reservations);
    drop(prefix_res);
    let n_decodes = decoded.unique_decodes();
    if n_decodes > 0 {
        let total_decoded = object_plan.decoded_bytes;
        let per = total_decoded / (n_decodes as u64);
        let rem = total_decoded % (n_decodes as u64);
        for i in 0..n_decodes {
            let b = if i == 0 { per + rem } else { per };
            let d = if i == 0 { dec_elapsed } else { Duration::ZERO };
            args.ctx.counters().record_decode_with_duration(b, d)?;
        }
    }
    Ok(decoded)
}

fn fetch_and_decode_shard_group(
    args: &WorkerArgs,
    decoder: &ZarrsDecoder,
    outer_coords: &[u64],
    units: &[DecodeUnitPlan],
    pool: &MemoryPool,
) -> Result<Vec<(DecodeUnitPlan, DecodedUnit)>, ZarrzuelaError> {
    args.producer_cancel.check()?;
    let key = args.descriptor.chunk_object_key(outer_coords)?;
    let is_wn3 = args.product == ProductKind::WeatherNext3;
    let mut inner_coords_list: Vec<Vec<u64>> = Vec::with_capacity(units.len());
    for u in units {
        let ic = u.key.inner_chunk_coords.as_deref().ok_or_else(|| {
            ZarrzuelaError::invalid_selection("missing inner chunk coordinates for sharded unit")
        })?;
        inner_coords_list.push(ic.to_vec());
    }

    if args.store.supports_range_reads() && args.descriptor.sharding().is_some() {
        let head_meta = run_store_head(
            args,
            &ReadRequest::new(
                args.scope.clone(),
                key.clone(),
                ObjectRole::Measurement,
                VersionPin::Any,
                args.producer_cancel.clone(),
            )?,
        )?;
        let Some(head_meta) = head_meta else {
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
            )?;
            let mut out = Vec::with_capacity(units.len());
            for u in units {
                out.push((
                    u.clone(),
                    decoder.handle_absent_shard_object(&args.descriptor, is_wn3, pool)?,
                ));
            }
            return Ok(out);
        };
        let pinned_ver = head_meta.version.clone();
        let obj_size = head_meta.size_bytes;
        let index_range = ZarrsDecoder::shard_index_range(&args.descriptor, obj_size)?;

        // Reserve shard index buffer BEFORE reading index bytes.
        let _dir_res = pool.try_reserve(index_range.len(), MemoryCategory::Directory)?;

        let mut cached_idx: Option<Arc<ShardIndex>> = None;
        if let Some(rt) = &args.runtime
            && rt.cache.is_layer_enabled(CacheLayer::Index)
        {
            let disc = format!("shard_idx:{}:{}", index_range.start, index_range.end);
            let lookup = CacheLookup {
                layer: CacheLayer::Index,
                canonical_source: args.store.canonical_root(),
                object_key: &key,
                object_version: &pinned_ver,
                discriminator: &disc,
            };
            if let Some(bytes) = rt.cache.get(&args.scope, lookup) {
                if let Some(pins) = &args.pin_set {
                    pins.verify_cache_hit(&key, ObjectRole::Measurement, obj_size, &pinned_ver)?;
                }
                args.ctx.counters().record_cache_hit(CacheLayer::Index)?;
                let parsed = ZarrsDecoder::decode_validated_shard_index(
                    &args.descriptor,
                    &bytes,
                    obj_size,
                )?;
                args.ctx.record_object_version(
                    &key,
                    ObservedObjectVersion::present(
                        ObjectRole::Measurement,
                        Some(obj_size),
                        pinned_ver.clone(),
                    ),
                )?;
                cached_idx = Some(Arc::new(parsed));
            } else {
                args.ctx.counters().record_cache_miss(CacheLayer::Index)?;
            }
        }

        let shard_idx = if let Some(hit) = cached_idx {
            hit
        } else {
            let idx_req = ReadRequest::new(
                args.scope.clone(),
                key.clone(),
                ObjectRole::Measurement,
                VersionPin::Exact(pinned_ver.clone()),
                args.producer_cancel.clone(),
            )?;
            let ReadOutcome::Present {
                data: idx_bytes,
                version,
                size_bytes,
                wire_bytes,
                ..
            } = run_store_range(args, &idx_req, index_range)?
            else {
                let mut out = Vec::with_capacity(units.len());
                for u in units {
                    out.push((
                        u.clone(),
                        decoder.handle_absent_shard_object(&args.descriptor, is_wn3, pool)?,
                    ));
                }
                return Ok(out);
            };
            args.ctx.counters().record_response(
                ObjectRole::Measurement,
                WireByteCategory::Index,
                wire_bytes,
            )?;
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::present(
                    ObjectRole::Measurement,
                    Some(size_bytes),
                    version.clone(),
                ),
            )?;
            if let Some(rt) = &args.runtime
                && rt.cache.is_layer_enabled(CacheLayer::Index)
            {
                let disc = format!("shard_idx:{}:{}", index_range.start, index_range.end);
                let _ = rt.cache.insert(
                    &args.scope,
                    CacheLookup {
                        layer: CacheLayer::Index,
                        canonical_source: args.store.canonical_root(),
                        object_key: &key,
                        object_version: &version,
                        discriminator: &disc,
                    },
                    Arc::new(idx_bytes.clone()),
                );
            }
            Arc::new(ZarrsDecoder::decode_validated_shard_index(
                &args.descriptor,
                &idx_bytes,
                obj_size,
            )?)
        };

        // Plan ALL requested inner tiles of this shard together (enabling range merging and
        // ascending physical-offset ordering across tiles).
        let choice = choose_shard_strategy(
            &shard_idx,
            &inner_coords_list,
            args.objective,
            &args.profile_snapshot,
            DEFAULT_MERGE_GAP_LIMIT_BYTES,
        )?;

        if choice.strategy == ReadStrategy::FullRead {
            let _in_res = pool.try_reserve(obj_size, MemoryCategory::InputBuffer)?;
            let full_req = ReadRequest::new(
                args.scope.clone(),
                key.clone(),
                ObjectRole::Measurement,
                VersionPin::Exact(pinned_ver),
                args.producer_cancel.clone(),
            )?;
            let ReadOutcome::Present {
                data, wire_bytes, ..
            } = run_store_get(args, &full_req)?
            else {
                return Err(ZarrzuelaError::source_changed(
                    "shard disappeared during full-shard read",
                ));
            };
            args.ctx.counters().record_response(
                ObjectRole::Measurement,
                WireByteCategory::Payload,
                wire_bytes,
            )?;
            let data_arc = Arc::new(data);
            let mut out = Vec::with_capacity(units.len());
            for (u, ic) in units.iter().zip(inner_coords_list.iter()) {
                let dec_t0 = Instant::now();
                let unit = decoder.decode_shard_inner_chunk(&args.descriptor, &data_arc, ic, pool)?;
                args.ctx
                    .counters()
                    .record_decode_with_duration(unit.byte_len(), dec_t0.elapsed())?;
                out.push((u.clone(), unit));
            }
            return Ok(out);
        }

        let mut ord_to_units: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, ic) in inner_coords_list.iter().enumerate() {
            let ord = shard_idx.inner_coords_to_ordinal(ic)?;
            ord_to_units.entry(ord).or_default().push(i);
        }

        let mut decoded_slots: Vec<Option<DecodedUnit>> = (0..units.len()).map(|_| None).collect();
        for &ord in &choice.range_plan.empty_ordinals {
            if let Some(unit_idxs) = ord_to_units.get(&ord) {
                for &i in unit_idxs {
                    decoded_slots[i] = Some(decoder.fill_unit(&args.descriptor, pool)?);
                }
            }
        }
        for planned in &choice.range_plan.ranges {
            let _in_res =
                pool.try_reserve(planned.physical_range.len(), MemoryCategory::InputBuffer)?;
            let range_req = ReadRequest::new(
                args.scope.clone(),
                key.clone(),
                ObjectRole::Measurement,
                VersionPin::Exact(pinned_ver.clone()),
                args.producer_cancel.clone(),
            )?;
            let ReadOutcome::Present {
                data, wire_bytes, ..
            } = run_store_range(args, &range_req, planned.physical_range)?
            else {
                return Err(ZarrzuelaError::source_changed(
                    "shard disappeared during inner chunk range read",
                ));
            };
            let payload_part = planned.payload_bytes.min(wire_bytes);
            let extra_part = wire_bytes.saturating_sub(payload_part);
            args.ctx.counters().record_response(
                ObjectRole::Measurement,
                WireByteCategory::Payload,
                payload_part,
            )?;
            if extra_part > 0 {
                args.ctx.counters().record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Extra,
                    extra_part,
                )?;
            }
            for member in &planned.members {
                let ord = member.ordinal;
                let Some(unit_idxs) = ord_to_units.get(&ord) else {
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "shard plan ordinal {ord} does not match any requested inner tile"
                    )));
                };
                let first_idx = unit_idxs[0];
                let dec_t0 = Instant::now();
                let unit = decoder.decode_shard_slot_from_range(
                    &args.descriptor,
                    &shard_idx,
                    &inner_coords_list[first_idx],
                    planned,
                    &data,
                    pool,
                )?;
                args.ctx
                    .counters()
                    .record_decode_with_duration(unit.byte_len(), dec_t0.elapsed())?;
                if unit_idxs.len() > 1 {
                    let cached_bytes = unit.buffer().to_ne_bytes();
                    let unit_shape = unit.shape().to_vec();
                    let is_sharded_full = unit.is_sharded_full();
                    for &dup_idx in &unit_idxs[1..] {
                        let dup_res = pool.try_reserve(
                            cached_bytes.len() as u64,
                            MemoryCategory::DecodedBlock,
                        )?;
                        decoded_slots[dup_idx] = Some(DecodedUnit::from_cached_ne_bytes(
                            args.descriptor.dtype,
                            &cached_bytes,
                            unit_shape.clone(),
                            is_sharded_full,
                            dup_res,
                        )?);
                    }
                }
                decoded_slots[first_idx] = Some(unit);
            }
        }
        let mut out = Vec::with_capacity(units.len());
        for (i, u) in units.iter().enumerate() {
            let unit = match decoded_slots[i].take() {
                Some(d) => d,
                None => decoder.fill_unit(&args.descriptor, pool)?,
            };
            out.push((u.clone(), unit));
        }
        return Ok(out);
    }

    // Fallback full-shard read (stores without range support).
    let req = ReadRequest::new(
        args.scope.clone(),
        key.clone(),
        ObjectRole::Measurement,
        VersionPin::Any,
        args.producer_cancel.clone(),
    )?;
    match run_store_get(args, &req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            wire_bytes,
            ..
        } => {
            args.ctx.counters().record_response(
                ObjectRole::Measurement,
                WireByteCategory::Payload,
                wire_bytes,
            )?;
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::present(ObjectRole::Measurement, Some(size_bytes), version),
            )?;
            let _input_res = pool.try_reserve(data.len() as u64, MemoryCategory::InputBuffer)?;
            let data_arc = Arc::new(data);
            let mut out = Vec::with_capacity(units.len());
            for (u, ic) in units.iter().zip(inner_coords_list.iter()) {
                let dec_t0 = Instant::now();
                let unit = decoder.decode_shard_inner_chunk(&args.descriptor, &data_arc, ic, pool)?;
                args.ctx
                    .counters()
                    .record_decode_with_duration(unit.byte_len(), dec_t0.elapsed())?;
                out.push((u.clone(), unit));
            }
            Ok(out)
        }
        ReadOutcome::Absent => {
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
            )?;
            let mut out = Vec::with_capacity(units.len());
            for u in units {
                out.push((
                    u.clone(),
                    decoder.handle_absent_shard_object(&args.descriptor, is_wn3, pool)?,
                ));
            }
            Ok(out)
        }
    }
}

fn verify_local_replay_version(
    args: &WorkerArgs,
    key: &str,
    version: &ObjectVersion,
) -> Result<bool, ZarrzuelaError> {
    if args.pin_set.is_none() || args.store.backend() != StoreBackend::Local {
        return Ok(true);
    }
    let head_req = ReadRequest::new(
        args.scope.clone(),
        key.to_owned(),
        ObjectRole::Measurement,
        VersionPin::Exact(version.clone()),
        args.producer_cancel.clone(),
    )?;
    let meta = run_store_head(args, &head_req)?;
    match meta {
        Some(m) => {
            if let Some(pins) = &args.pin_set {
                pins.verify_observed_present(key, ObjectRole::Measurement, m.size_bytes, &m.version)?;
            }
            Ok(true)
        }
        None => {
            if let Some(pins) = &args.pin_set {
                pins.verify_observed_absent(key, ObjectRole::Measurement)?;
            }
            Ok(false)
        }
    }
}

fn fetch_and_decode_non_sharded_unit(
    args: &WorkerArgs,
    decoder: &ZarrsDecoder,
    unit_plan: &DecodeUnitPlan,
    pool: &MemoryPool,
) -> Result<DecodedUnit, ZarrzuelaError> {
    args.producer_cancel.check()?;
    let outer_coords = &unit_plan.key.outer_chunk_coords;
    let key = args.descriptor.chunk_object_key(outer_coords)?;
    let unit_shape = args.descriptor.chunk_shape.clone();
    let unit_byte_len = args.descriptor.chunk_byte_len;

    // 1. Check CacheLayer::Decoded FIRST (true zero-decode hit).
    if let Some(rt) = &args.runtime {
        let hint: Option<(u64, ObjectVersion)> = args
            .pin_set
            .as_ref()
            .and_then(|pins| pins.get(&key))
            .and_then(|exp| match exp {
                crate::manifest::PinExpectation::Present {
                    size_bytes,
                    version,
                    ..
                } => Some((*size_bytes, version.clone())),
                crate::manifest::PinExpectation::FillAbsent { .. } => None,
            })
            .or_else(|| {
                rt.lookup_cached_object_version(&args.scope, args.store.canonical_root(), &key)
            });

        if let Some((size_bytes, version)) = hint {
            if rt.cache.is_layer_enabled(CacheLayer::Decoded) {
                let dec_lookup = CacheLookup {
                    layer: CacheLayer::Decoded,
                    canonical_source: args.store.canonical_root(),
                    object_key: &key,
                    object_version: &version,
                    discriminator: &args.descriptor.metadata_digest,
                };
                if let Some(cached_dec) = rt.cache.get(&args.scope, dec_lookup)
                    && verify_local_replay_version(args, &key, &version)?
                {
                    if let Some(pins) = &args.pin_set {
                        pins.verify_cache_hit(&key, ObjectRole::Measurement, size_bytes, &version)?;
                    }
                    let dec_res = pool.try_reserve(
                        cached_dec.len() as u64,
                        MemoryCategory::DecodedBlock,
                    )?;
                    let unit = DecodedUnit::from_cached_ne_bytes(
                        args.descriptor.dtype,
                        &cached_dec,
                        unit_shape,
                        false,
                        dec_res,
                    )?;
                    args.ctx.counters().record_cache_hit(CacheLayer::Decoded)?;
                    args.ctx.record_object_version(
                        &key,
                        ObservedObjectVersion::present(
                            ObjectRole::Measurement,
                            Some(size_bytes),
                            version,
                        ),
                    )?;
                    return Ok(unit);
                }
            }

            // 2. Check CacheLayer::Compressed SECOND (skip store I/O, decode once).
            if rt.cache.is_layer_enabled(CacheLayer::Compressed) {
                let comp_lookup = CacheLookup {
                    layer: CacheLayer::Compressed,
                    canonical_source: args.store.canonical_root(),
                    object_key: &key,
                    object_version: &version,
                    discriminator: &args.descriptor.metadata_digest,
                };
                if let Some(cached_raw) = rt.cache.get(&args.scope, comp_lookup)
                    && verify_local_replay_version(args, &key, &version)?
                {
                    if let Some(pins) = &args.pin_set {
                        pins.verify_cache_hit(&key, ObjectRole::Measurement, size_bytes, &version)?;
                    }
                    args.ctx.counters().record_cache_hit(CacheLayer::Compressed)?;
                    args.ctx.record_object_version(
                        &key,
                        ObservedObjectVersion::present(
                            ObjectRole::Measurement,
                            Some(size_bytes),
                            version.clone(),
                        ),
                    )?;
                    let _input_res =
                        pool.try_reserve(cached_raw.len() as u64, MemoryCategory::InputBuffer)?;
                    let dec_t0 = Instant::now();
                    let unit = decoder.decode_full_chunk(&args.descriptor, &cached_raw, pool)?;
                    args.ctx
                        .counters()
                        .record_decode_with_duration(unit.byte_len(), dec_t0.elapsed())?;
                    if rt.cache.is_layer_enabled(CacheLayer::Decoded) {
                        let _ = rt.cache.insert(
                            &args.scope,
                            CacheLookup {
                                layer: CacheLayer::Decoded,
                                canonical_source: args.store.canonical_root(),
                                object_key: &key,
                                object_version: &version,
                                discriminator: &args.descriptor.metadata_digest,
                            },
                            Arc::new(unit.buffer().to_ne_bytes()),
                        );
                    }
                    return Ok(unit);
                }
            }
        }
    }

    // Reserve input buffer estimate BEFORE dispatching store read.
    let _pre_res = pool.try_reserve(unit_byte_len.min(pool.limit_bytes()), MemoryCategory::InputBuffer)?;
    let req = ReadRequest::new(
        args.scope.clone(),
        key.clone(),
        ObjectRole::Measurement,
        VersionPin::Any,
        args.producer_cancel.clone(),
    )?;
    match run_store_get(args, &req)? {
        ReadOutcome::Present {
            data,
            version,
            size_bytes,
            wire_bytes,
            ..
        } => {
            args.ctx.counters().record_response(
                ObjectRole::Measurement,
                WireByteCategory::Payload,
                wire_bytes,
            )?;
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::present(
                    ObjectRole::Measurement,
                    Some(size_bytes),
                    version.clone(),
                ),
            )?;
            if let Some(rt) = &args.runtime {
                if rt.cache.is_layer_enabled(CacheLayer::Compressed) {
                    args.ctx.counters().record_cache_miss(CacheLayer::Compressed)?;
                    let _ = rt.cache.insert(
                        &args.scope,
                        CacheLookup {
                            layer: CacheLayer::Compressed,
                            canonical_source: args.store.canonical_root(),
                            object_key: &key,
                            object_version: &version,
                            discriminator: &args.descriptor.metadata_digest,
                        },
                        Arc::new(data.clone()),
                    );
                }
                rt.record_cached_object_version(
                    &args.scope,
                    args.store.canonical_root(),
                    &key,
                    size_bytes,
                    &version,
                );
            }
            let dec_t0 = Instant::now();
            let unit = decoder.decode_full_chunk(&args.descriptor, &data, pool)?;
            args.ctx
                .counters()
                .record_decode_with_duration(unit.byte_len(), dec_t0.elapsed())?;
            if let Some(rt) = &args.runtime
                && rt.cache.is_layer_enabled(CacheLayer::Decoded)
            {
                args.ctx.counters().record_cache_miss(CacheLayer::Decoded)?;
                let _ = rt.cache.insert(
                    &args.scope,
                    CacheLookup {
                        layer: CacheLayer::Decoded,
                        canonical_source: args.store.canonical_root(),
                        object_key: &key,
                        object_version: &version,
                        discriminator: &args.descriptor.metadata_digest,
                    },
                    Arc::new(unit.buffer().to_ne_bytes()),
                );
            }
            Ok(unit)
        }
        ReadOutcome::Absent => {
            args.ctx.record_object_version(
                &key,
                ObservedObjectVersion::fill_absent(ObjectRole::Measurement),
            )?;
            decoder.fill_unit(&args.descriptor, pool)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_unit_rows_era5(
    descriptor: &ArrayDescriptor,
    selection: &CompiledSelection,
    unit_plan: &DecodeUnitPlan,
    decoded_chunk: &Era5DecodedChunk,
    builder: &mut BatchBuilder<'_>,
    pool: &MemoryPool,
    shared: &SharedQueue,
    producer_cancel: &CancelToken,
    counters: &crate::runtime::ExecutionCounters,
) -> Result<(), ZarrzuelaError> {
    let gather_t0 = Instant::now();
    let mut emitted_rows = 0_u64;
    let rank = descriptor.rank();
    let mut global_coords = vec![0_u64; rank];
    let mut local_coords = vec![0_u64; rank];
    let slice_spans: &[LocalAxisSpan] = &unit_plan.slice_spans;
    let slice_rank = slice_spans.len();
    let mut axis_cursors: Vec<(usize, u64)> = vec![(0, 0); slice_rank];
    for span in slice_spans {
        let r = span.ranges[0];
        global_coords[span.axis_idx] = r.global_start;
        local_coords[span.axis_idx] = r.local_start;
    }
    let point_group = unit_plan.point_group_idx.map(|i| selection.point_group(i));
    let point_axes = selection.point_axes();

    loop {
        if let Some(group) = point_group {
            for entry in &group.entries {
                if should_stop(shared, producer_cancel) {
                    return Ok(());
                }
                let g_pts = selection.entry_global_coords(entry);
                let l_pts = selection.entry_local_coords(entry);
                for (col, &axis_idx) in point_axes.iter().enumerate() {
                    global_coords[axis_idx] = g_pts[col];
                    local_coords[axis_idx] = l_pts[col];
                }
                let scalar = decoded_chunk.extract_value(descriptor, &local_coords)?;
                builder.push_row(&global_coords, Some(entry.point_id), scalar);
                emitted_rows = emitted_rows.saturating_add(1);
                if builder.is_full() {
                    let batch = builder.flush(pool)?;
                    if shared.push_batch(batch, producer_cancel).is_err() {
                        return Ok(());
                    }
                }
            }
        } else {
            if should_stop(shared, producer_cancel) {
                return Ok(());
            }
            let scalar = decoded_chunk.extract_value(descriptor, &local_coords)?;
            builder.push_row(&global_coords, None, scalar);
            emitted_rows = emitted_rows.saturating_add(1);
            if builder.is_full() {
                let batch = builder.flush(pool)?;
                if shared.push_batch(batch, producer_cancel).is_err() {
                    return Ok(());
                }
            }
        }
        if !advance_odometer(slice_spans, &mut axis_cursors, &mut global_coords, &mut local_coords) {
            break;
        }
    }
    let gathered_bytes = emitted_rows.saturating_mul(descriptor.dtype.byte_width() as u64);
    counters.record_gather_with_duration(gathered_bytes, gather_t0.elapsed());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_unit_rows(
    descriptor: &ArrayDescriptor,
    selection: &CompiledSelection,
    unit_plan: &DecodeUnitPlan,
    decoded_unit: Option<&DecodedUnit>,
    builder: &mut BatchBuilder<'_>,
    pool: &MemoryPool,
    shared: &SharedQueue,
    producer_cancel: &CancelToken,
    counters: &crate::runtime::ExecutionCounters,
) -> Result<(), ZarrzuelaError> {
    let gather_t0 = Instant::now();
    let mut emitted_rows = 0_u64;
    let rank = descriptor.rank();
    let mut global_coords = vec![0_u64; rank];
    let mut local_coords = vec![0_u64; rank];

    let slice_spans: &[LocalAxisSpan] = &unit_plan.slice_spans;
    let slice_rank = slice_spans.len();
    let mut axis_cursors: Vec<(usize, u64)> = vec![(0, 0); slice_rank];

    for span in slice_spans {
        let r = span.ranges[0];
        global_coords[span.axis_idx] = r.global_start;
        local_coords[span.axis_idx] = r.local_start;
    }

    let point_group = unit_plan
        .point_group_idx
        .map(|idx| selection.point_group(idx));
    let point_axes = selection.point_axes();

    loop {
        if let Some(group) = point_group {
            for entry in &group.entries {
                if should_stop(shared, producer_cancel) {
                    return Ok(());
                }
                let g_pts = selection.entry_global_coords(entry);
                let l_pts = selection.entry_local_coords(entry);
                for (col, &axis_idx) in point_axes.iter().enumerate() {
                    global_coords[axis_idx] = g_pts[col];
                    local_coords[axis_idx] = l_pts[col];
                }
                let scalar = match decoded_unit {
                    Some(u) => u.extract_value(descriptor, &local_coords)?,
                    None => TypedScalar::Null,
                };
                builder.push_row(&global_coords, Some(entry.point_id), scalar);
                emitted_rows = emitted_rows.saturating_add(1);
                if builder.is_full() {
                    let batch = builder.flush(pool)?;
                    if shared.push_batch(batch, producer_cancel).is_err() {
                        return Ok(());
                    }
                }
            }
        } else {
            if should_stop(shared, producer_cancel) {
                return Ok(());
            }
            let scalar = match decoded_unit {
                Some(u) => u.extract_value(descriptor, &local_coords)?,
                None => TypedScalar::Null,
            };
            builder.push_row(&global_coords, None, scalar);
            emitted_rows = emitted_rows.saturating_add(1);
            if builder.is_full() {
                let batch = builder.flush(pool)?;
                if shared.push_batch(batch, producer_cancel).is_err() {
                    return Ok(());
                }
            }
        }

        if !advance_odometer(slice_spans, &mut axis_cursors, &mut global_coords, &mut local_coords) {
            break;
        }
    }

    let gathered_bytes = emitted_rows.saturating_mul(descriptor.dtype.byte_width() as u64);
    counters.record_gather_with_duration(gathered_bytes, gather_t0.elapsed());
    Ok(())
}

fn advance_odometer(
    slice_spans: &[LocalAxisSpan],
    axis_cursors: &mut [(usize, u64)],
    global_coords: &mut [u64],
    local_coords: &mut [u64],
) -> bool {
    if slice_spans.is_empty() {
        return false;
    }
    for i in (0..slice_spans.len()).rev() {
        let span = &slice_spans[i];
        let (range_idx, offset_in_range) = &mut axis_cursors[i];
        let cur_range = span.ranges[*range_idx];
        if *offset_in_range + 1 < cur_range.len() {
            *offset_in_range += 1;
            global_coords[span.axis_idx] = cur_range.global_start + *offset_in_range;
            local_coords[span.axis_idx] = cur_range.local_start + *offset_in_range;
            return true;
        }
        if *range_idx + 1 < span.ranges.len() {
            *range_idx += 1;
            *offset_in_range = 0;
            let next_range = span.ranges[*range_idx];
            global_coords[span.axis_idx] = next_range.global_start;
            local_coords[span.axis_idx] = next_range.local_start;
            return true;
        }
        *range_idx = 0;
        *offset_in_range = 0;
        let first = span.ranges[0];
        global_coords[span.axis_idx] = first.global_start;
        local_coords[span.axis_idx] = first.local_start;
    }
    false
}

struct BatchBuilder<'a> {
    projected: &'a [ProjectedColumn],
    product_emit: &'a ProductEmitContext,
    max_rows: usize,
    mask_nan_fill: bool,
    row_count: usize,
    columns: Vec<ColumnData>,
}

impl<'a> BatchBuilder<'a> {
    fn new(
        projected: &'a [ProjectedColumn],
        product_emit: &'a ProductEmitContext,
        max_rows: usize,
        mask_nan_fill: bool,
    ) -> Self {
        let columns = projected
            .iter()
            .map(|col| ColumnData {
                name: col.name.clone(),
                col_type: col.col_type,
                validity: Vec::with_capacity(max_rows.min(2048)),
                values: empty_column_values(col.col_type, max_rows.min(2048)),
            })
            .collect();
        Self {
            projected,
            product_emit,
            max_rows,
            mask_nan_fill,
            row_count: 0,
            columns,
        }
    }

    fn is_full(&self) -> bool {
        self.row_count >= self.max_rows
    }

    fn push_row(&mut self, global_coords: &[u64], point_id: Option<i64>, value: TypedScalar) {
        self.row_count += 1;
        for (spec, col) in self.projected.iter().zip(self.columns.iter_mut()) {
            match &spec.kind {
                ProjectedKind::AxisIdx(axis_idx) => {
                    col.validity.push(true);
                    if let ColumnValues::Int64(v) = &mut col.values {
                        v.push(global_coords[*axis_idx] as i64);
                    }
                }
                ProjectedKind::PointId => {
                    col.validity.push(true);
                    if let ColumnValues::Int64(v) = &mut col.values {
                        v.push(point_id.unwrap_or(0));
                    }
                }
                ProjectedKind::Units => {
                    col.validity.push(spec.units_value.is_some());
                    if let ColumnValues::Varchar(v) = &mut col.values {
                        v.push(spec.units_value.clone());
                    }
                }
                ProjectedKind::Value => {
                    push_typed_scalar(col, value, self.mask_nan_fill);
                }
                ProjectedKind::Longitude => {
                    let lon = lookup_longitude(self.product_emit, global_coords, point_id);
                    col.validity.push(lon.is_some());
                    if let ColumnValues::Float64(v) = &mut col.values {
                        v.push(lon.unwrap_or(0.0));
                    }
                }
                ProjectedKind::Latitude => {
                    let lat = lookup_latitude(self.product_emit, global_coords, point_id);
                    col.validity.push(lat.is_some());
                    if let ColumnValues::Float64(v) = &mut col.values {
                        v.push(lat.unwrap_or(0.0));
                    }
                }
                ProjectedKind::ValidTime => {
                    let ts = lookup_valid_time_micros(self.product_emit, global_coords);
                    col.validity.push(ts.is_some());
                    if let ColumnValues::Int64(v) = &mut col.values {
                        v.push(ts.unwrap_or(0));
                    }
                }
                ProjectedKind::Preliminary => {
                    let prelim = lookup_preliminary(self.product_emit, global_coords);
                    col.validity.push(prelim.is_some());
                    if let ColumnValues::Bool(v) = &mut col.values {
                        v.push(prelim.unwrap_or(false));
                    }
                }
                ProjectedKind::Level => {
                    let lvl = match self.product_emit {
                        ProductEmitContext::Era5 { resolved, .. } => resolved.query.level,
                        _ => None,
                    };
                    col.validity.push(lvl.is_some());
                    if let ColumnValues::Float64(v) = &mut col.values {
                        v.push(lvl.unwrap_or(0.0));
                    }
                }
                ProjectedKind::InitTime => {
                    let ts = match self.product_emit {
                        ProductEmitContext::WeatherNext3 { resolved, .. } => {
                            Some(resolved.init_time.timestamp_micros())
                        }
                        _ => None,
                    };
                    col.validity.push(ts.is_some());
                    if let ColumnValues::Int64(v) = &mut col.values {
                        v.push(ts.unwrap_or(0));
                    }
                }
                ProjectedKind::LeadHours => {
                    let lead = match self.product_emit {
                        ProductEmitContext::WeatherNext3 {
                            coords,
                            lead_axis_idx: Some(idx),
                            ..
                        } => coords.lead_hours.get(global_coords[*idx] as usize).copied(),
                        _ => None,
                    };
                    col.validity.push(lead.is_some());
                    if let ColumnValues::Int64(v) = &mut col.values {
                        v.push(lead.unwrap_or(0));
                    }
                }
                ProjectedKind::Statistic => {
                    let stat = match self.product_emit {
                        ProductEmitContext::WeatherNext3 { resolved, .. } => {
                            Some(resolved.statistic.clone())
                        }
                        _ => None,
                    };
                    col.validity.push(stat.is_some());
                    if let ColumnValues::Varchar(v) = &mut col.values {
                        v.push(stat);
                    }
                }
            }
        }
    }

    fn flush(&mut self, pool: &MemoryPool) -> Result<ScanBatch, ZarrzuelaError> {
        let mut out_cols = Vec::with_capacity(self.projected.len());
        let mut bytes = 0_u64;
        for (spec, col) in self.projected.iter().zip(self.columns.iter_mut()) {
            let fresh = ColumnData {
                name: spec.name.clone(),
                col_type: spec.col_type,
                validity: Vec::with_capacity(self.max_rows.min(2048)),
                values: empty_column_values(spec.col_type, self.max_rows.min(2048)),
            };
            let finished = std::mem::replace(col, fresh);
            bytes = bytes.saturating_add(finished.estimated_bytes());
            out_cols.push(finished);
        }
        let row_count = self.row_count;
        self.row_count = 0;
        let reservation = pool.try_reserve(bytes, MemoryCategory::QueuedOutput)?;
        Ok(ScanBatch {
            row_count,
            columns: out_cols,
            _reservation: reservation,
        })
    }
}

fn lookup_longitude(
    ctx: &ProductEmitContext,
    global_coords: &[u64],
    point_id: Option<i64>,
) -> Option<f64> {
    match ctx {
        ProductEmitContext::Era5 {
            coords,
            resolved,
            lon_axis_idx,
            ..
        } => {
            if let (Some(pid), Some(locs)) = (point_id, &resolved.query.matched_locations)
                && let Some(m) = locs.get(pid as usize)
            {
                return Some(m.matched_lon);
            }
            lon_axis_idx.and_then(|i| coords.longitude.values().get(global_coords[i] as usize).copied())
        }
        ProductEmitContext::WeatherNext3 {
            coords,
            resolved,
            lon_axis_idx,
            ..
        } => {
            if let (Some(pid), Some(locs)) = (point_id, &resolved.query.matched_locations)
                && let Some(m) = locs.get(pid as usize)
            {
                return Some(m.matched_lon);
            }
            lon_axis_idx.and_then(|i| coords.longitude.values().get(global_coords[i] as usize).copied())
        }
        ProductEmitContext::Generic => None,
    }
}

fn lookup_latitude(
    ctx: &ProductEmitContext,
    global_coords: &[u64],
    point_id: Option<i64>,
) -> Option<f64> {
    match ctx {
        ProductEmitContext::Era5 {
            coords,
            resolved,
            lat_axis_idx,
            ..
        } => {
            if let (Some(pid), Some(locs)) = (point_id, &resolved.query.matched_locations)
                && let Some(m) = locs.get(pid as usize)
            {
                return Some(m.matched_lat);
            }
            lat_axis_idx.and_then(|i| coords.latitude.values().get(global_coords[i] as usize).copied())
        }
        ProductEmitContext::WeatherNext3 {
            coords,
            resolved,
            lat_axis_idx,
            ..
        } => {
            if let (Some(pid), Some(locs)) = (point_id, &resolved.query.matched_locations)
                && let Some(m) = locs.get(pid as usize)
            {
                return Some(m.matched_lat);
            }
            lat_axis_idx.and_then(|i| coords.latitude.values().get(global_coords[i] as usize).copied())
        }
        ProductEmitContext::Generic => None,
    }
}

fn lookup_valid_time_micros(ctx: &ProductEmitContext, global_coords: &[u64]) -> Option<i64> {
    match ctx {
        ProductEmitContext::Era5 {
            coords,
            time_axis_idx: Some(idx),
            ..
        } => coords
            .time
            .time_at_index(global_coords[*idx])
            .ok()
            .map(|dt| dt.timestamp_micros()),
        ProductEmitContext::WeatherNext3 {
            coords,
            resolved,
            lead_axis_idx: Some(idx),
            ..
        } => coords
            .lead_hours
            .get(global_coords[*idx] as usize)
            .map(|&h| (resolved.init_time + chrono::Duration::hours(h)).timestamp_micros()),
        _ => None,
    }
}

fn lookup_preliminary(ctx: &ProductEmitContext, global_coords: &[u64]) -> Option<bool> {
    match ctx {
        ProductEmitContext::Era5 {
            coords,
            time_axis_idx: Some(idx),
            ..
        } => {
            let dt = coords.time.time_at_index(global_coords[*idx]).ok()?;
            coords.limits.classify_time(dt, true).ok()
        }
        _ => None,
    }
}

fn empty_column_values(col_type: ColumnType, capacity: usize) -> ColumnValues {
    match col_type {
        ColumnType::Boolean => ColumnValues::Bool(Vec::with_capacity(capacity)),
        ColumnType::TinyInt => ColumnValues::Int8(Vec::with_capacity(capacity)),
        ColumnType::SmallInt => ColumnValues::Int16(Vec::with_capacity(capacity)),
        ColumnType::Integer => ColumnValues::Int32(Vec::with_capacity(capacity)),
        ColumnType::BigInt | ColumnType::TimestampTz => {
            ColumnValues::Int64(Vec::with_capacity(capacity))
        }
        ColumnType::UTinyInt => ColumnValues::UInt8(Vec::with_capacity(capacity)),
        ColumnType::USmallInt => ColumnValues::UInt16(Vec::with_capacity(capacity)),
        ColumnType::UInteger => ColumnValues::UInt32(Vec::with_capacity(capacity)),
        ColumnType::UBigInt => ColumnValues::UInt64(Vec::with_capacity(capacity)),
        ColumnType::Float => ColumnValues::Float32(Vec::with_capacity(capacity)),
        ColumnType::Double => ColumnValues::Float64(Vec::with_capacity(capacity)),
        ColumnType::Varchar => ColumnValues::Varchar(Vec::with_capacity(capacity)),
    }
}

fn push_typed_scalar(col: &mut ColumnData, value: TypedScalar, mask_nan_fill: bool) {
    let is_nan_fill = mask_nan_fill
        && match value {
            TypedScalar::Float32(x) => x.is_nan(),
            TypedScalar::Float64(x) => x.is_nan(),
            _ => false,
        };
    let valid = !value.is_null() && !is_nan_fill;
    col.validity.push(valid);
    match &mut col.values {
        ColumnValues::Bool(v) => v.push(match value {
            TypedScalar::Bool(b) => b,
            _ => false,
        }),
        ColumnValues::Int8(v) => v.push(match value {
            TypedScalar::Int8(x) => x,
            _ => 0,
        }),
        ColumnValues::Int16(v) => v.push(match value {
            TypedScalar::Int16(x) => x,
            _ => 0,
        }),
        ColumnValues::Int32(v) => v.push(match value {
            TypedScalar::Int32(x) => x,
            _ => 0,
        }),
        ColumnValues::Int64(v) => v.push(match value {
            TypedScalar::Int64(x) => x,
            _ => 0,
        }),
        ColumnValues::UInt8(v) => v.push(match value {
            TypedScalar::UInt8(x) => x,
            _ => 0,
        }),
        ColumnValues::UInt16(v) => v.push(match value {
            TypedScalar::UInt16(x) => x,
            _ => 0,
        }),
        ColumnValues::UInt32(v) => v.push(match value {
            TypedScalar::UInt32(x) => x,
            _ => 0,
        }),
        ColumnValues::UInt64(v) => v.push(match value {
            TypedScalar::UInt64(x) => x,
            _ => 0,
        }),
        ColumnValues::Float32(v) => v.push(match value {
            TypedScalar::Float32(x) => x,
            _ => 0.0,
        }),
        ColumnValues::Float64(v) => v.push(match value {
            TypedScalar::Float64(x) => x,
            TypedScalar::Float32(x) => f64::from(x),
            _ => 0.0,
        }),
        ColumnValues::Varchar(_) => unreachable!("value column is always numeric"),
    }
}

/// Convenience helper returning the effective output dtype for a bound scan.
#[must_use]
pub fn bound_value_dtype(bound: &BoundScan) -> DType {
    if bound.descriptor().is_packed() {
        DType::Float64
    } else {
        bound.descriptor().dtype
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArrayPath, MemoryBudget, PointSelection, SliceRange, SourceSpec};
    use serde_json::Value;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
    }

    fn load_truth() -> Value {
        let p = repo_root().join("build/fixtures/grid_truth.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    fn local_scope(root: &Path) -> AccessScope {
        let store = LocalStore::open(root).unwrap();
        AccessScope::public(
            StoreBackend::Local,
            store.canonical_root().to_owned(),
            BillingContext::None,
        )
        .unwrap()
    }

    fn drain_all(exec: &mut ScanExecution) -> Vec<ScanBatch> {
        let mut batches = Vec::new();
        loop {
            match exec.next_batch(DEFAULT_MAX_WAIT_TIMEOUT) {
                NextBatch::Batch(b) => batches.push(b),
                NextBatch::Pending => continue,
                NextBatch::Exhausted => break,
                NextBatch::Error(e) => panic!("unexpected scan error: {e}"),
            }
        }
        batches
    }

    fn batch_sum_f64(batches: &[ScanBatch]) -> (usize, usize, f64) {
        let mut total = 0usize;
        let mut non_null = 0usize;
        let mut sum = 0.0_f64;
        for b in batches {
            total += b.row_count;
            let val = b.column("value").unwrap();
            for i in 0..b.row_count {
                if val.validity[i] {
                    non_null += 1;
                    match &val.values {
                        ColumnValues::Float32(v) => sum += f64::from(v[i]),
                        ColumnValues::Float64(v) => sum += v[i],
                        other => panic!("unexpected value buffer: {other:?}"),
                    }
                }
            }
        }
        (total, non_null, sum)
    }

    #[test]
    fn v2_and_v3_stations_72_and_edge_6_match_truth() {
        let root = repo_root();
        let truth = load_truth();

        for (store_rel, label) in [
            ("build/fixtures/grid.zarr", "v2"),
            ("build/fixtures/grid_v3.zarr", "v3"),
        ] {
            let store_dir = root.join(store_rel);
            let scope = local_scope(&store_dir);

            let mut req = ScanRequest::new(
                SourceSpec::LocalPath {
                    path: store_dir.to_string_lossy().into_owned(),
                },
                ArrayPath::parse("temperature").unwrap(),
            );
            req.slices
                .insert("time".into(), SliceRange::new(0, 24).unwrap());
            req.point_selection = Some(
                PointSelection::new(
                    vec!["lat".into(), "lon".into()],
                    vec![vec![1, 2], vec![3, 4], vec![1, 2]],
                )
                .unwrap(),
            );
            let bound = bind_local_scan(&store_dir, req, CancelToken::new()).unwrap();
            let mut exec = bound
                .start(Projection::All, scope.clone(), CancelToken::new(), ScanOptions::default())
                .unwrap();
            let exec_pool = exec.context().memory_pool().clone();
            let batches = drain_all(&mut exec);
            let report = exec.close(false).unwrap();
            assert!(report.validate_invariants().is_ok());
            assert_eq!(report.status, ExecutionStatus::Complete);
            assert!(report.manifest_json.is_some());
            assert!(report.first_batch_ms.is_some());
            assert!(report.peak_bytes > 0);

            let (total, non_null, sum) = batch_sum_f64(&batches);
            assert_eq!(total, 72, "{label} total");
            assert_eq!(non_null, 69, "{label} non_null");
            assert!((sum - 152_734.0).abs() < 1e-6, "{label} sum={sum}");

            let truth_rows = truth["cases"]["stations_72"]["rows"].as_array().unwrap();
            let mut observed_map = BTreeMap::new();
            for b in &batches {
                let pt = match &b.column("point_id").unwrap().values {
                    ColumnValues::Int64(v) => v,
                    _ => unreachable!(),
                };
                let t = match &b.column("time_idx").unwrap().values {
                    ColumnValues::Int64(v) => v,
                    _ => unreachable!(),
                };
                let lat = match &b.column("lat_idx").unwrap().values {
                    ColumnValues::Int64(v) => v,
                    _ => unreachable!(),
                };
                let lon = match &b.column("lon_idx").unwrap().values {
                    ColumnValues::Int64(v) => v,
                    _ => unreachable!(),
                };
                let val_col = b.column("value").unwrap();
                let val_f32 = match &val_col.values {
                    ColumnValues::Float32(v) => v,
                    _ => unreachable!(),
                };
                for i in 0..b.row_count {
                    observed_map.insert(
                        (pt[i], t[i], lat[i], lon[i]),
                        if val_col.validity[i] {
                            Some(f64::from(val_f32[i]))
                        } else {
                            None
                        },
                    );
                }
            }
            for tr in truth_rows {
                let key = (
                    tr["point_id"].as_i64().unwrap(),
                    tr["time_idx"].as_i64().unwrap(),
                    tr["lat_idx"].as_i64().unwrap(),
                    tr["lon_idx"].as_i64().unwrap(),
                );
                let got = observed_map.get(&key).expect("missing truth row");
                if tr["is_missing"].as_bool().unwrap() {
                    assert_eq!(*got, None);
                } else {
                    assert_eq!(*got, Some(tr["value"].as_f64().unwrap()));
                }
            }
            drop(batches);
            assert_eq!(exec_pool.snapshot().current_bytes, 0);

            let mut edge_req = ScanRequest::new(
                SourceSpec::LocalPath {
                    path: store_dir.to_string_lossy().into_owned(),
                },
                ArrayPath::parse("temperature").unwrap(),
            );
            edge_req
                .slices
                .insert("time".into(), SliceRange::new(0, 1).unwrap());
            edge_req
                .slices
                .insert("lat".into(), SliceRange::new(3, 5).unwrap());
            edge_req
                .slices
                .insert("lon".into(), SliceRange::new(4, 7).unwrap());
            let edge_bound = bind_local_scan(&store_dir, edge_req, CancelToken::new()).unwrap();
            let mut edge_exec = edge_bound
                .start(Projection::All, scope, CancelToken::new(), ScanOptions::default())
                .unwrap();
            let edge_batches = drain_all(&mut edge_exec);
            let edge_report = edge_exec.close(false).unwrap();
            assert_eq!(edge_report.status, ExecutionStatus::Complete);
            let (e_total, e_nn, e_sum) = batch_sum_f64(&edge_batches);
            assert_eq!(e_total, 6);
            assert_eq!(e_nn, 5);
            assert!((e_sum - 5206.0).abs() < 1e-6);
        }
    }

    #[test]
    fn duplicate_across_vectors_decodes_once_and_releases_memory() {
        let root = repo_root();
        let store_dir = root.join("build/fixtures/grid.zarr");
        let scope = local_scope(&store_dir);

        let mut req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".into(), SliceRange::new(0, 1).unwrap());
        req.point_selection = Some(
            PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![1, 2]; 2500]).unwrap(),
        );

        let bound = bind_local_scan(&store_dir, req, CancelToken::new()).unwrap();
        let mut exec = bound
            .start(
                Projection::All,
                scope,
                CancelToken::new(),
                ScanOptions {
                    max_batch_rows: 2048,
                    ..ScanOptions::default()
                },
            )
            .unwrap();
        let pool_handle = exec.context().memory_pool().clone();
        let batches = drain_all(&mut exec);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].row_count, 2048);
        assert_eq!(batches[1].row_count, 452);

        let (total, non_null, sum) = batch_sum_f64(&batches);
        assert_eq!(total, 2500);
        assert_eq!(non_null, 2500);
        assert!((sum - 2_530_000.0).abs() < 1e-3);
        drop(batches);
        let report = exec.close(false).unwrap();
        assert_eq!(report.unique_decodes, 1);
        assert_eq!(report.status, ExecutionStatus::Complete);
        assert!(report.peak_bytes > 0);
        assert_eq!(pool_handle.snapshot().current_bytes, 0);
    }

    #[test]
    fn packed_valid_fill_absent_missing_permuted_and_unnamed_work() {
        let root = repo_root();
        let store_dir = root.join("build/fixtures/grid.zarr");
        let scope = local_scope(&store_dir);

        let mut p_req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("packed_temp").unwrap(),
        );
        p_req
            .slices
            .insert("time".into(), SliceRange::new(0, 24).unwrap());
        p_req.point_selection = Some(
            PointSelection::new(
                vec!["lat".into(), "lon".into()],
                vec![vec![1, 2], vec![3, 4], vec![1, 2]],
            )
            .unwrap(),
        );
        let p_bound = bind_local_scan(&store_dir, p_req, CancelToken::new()).unwrap();
        assert_eq!(bound_value_dtype(&p_bound), DType::Float64);
        let mut p_exec = p_bound
            .start(Projection::All, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let p_batches = drain_all(&mut p_exec);
        let _ = p_exec.close(false).unwrap();
        let (pt, pnn, psum) = batch_sum_f64(&p_batches);
        assert_eq!(pt, 72);
        assert_eq!(pnn, 69);
        assert!((psum - 19_684.69).abs() < 1e-6);

        let mut vf_req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("valid_fill").unwrap(),
        );
        vf_req
            .slices
            .insert("time".into(), SliceRange::new(12, 14).unwrap());
        vf_req
            .slices
            .insert("lat".into(), SliceRange::new(0, 2).unwrap());
        vf_req
            .slices
            .insert("lon".into(), SliceRange::new(0, 2).unwrap());
        let vf_bound = bind_local_scan(&store_dir, vf_req, CancelToken::new()).unwrap();
        let mut vf_exec = vf_bound
            .start(Projection::All, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let vf_batches = drain_all(&mut vf_exec);
        let vf_report = vf_exec.close(false).unwrap();
        assert_eq!(vf_report.unique_decodes, 0);
        let (vt, vnn, vsum) = batch_sum_f64(&vf_batches);
        assert_eq!(vt, 8);
        assert_eq!(vnn, 8);
        assert!((vsum - 8.0 * 42.5).abs() < 1e-6);

        let mut am_req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("absent_missing").unwrap(),
        );
        am_req
            .slices
            .insert("time".into(), SliceRange::new(12, 14).unwrap());
        am_req
            .slices
            .insert("lat".into(), SliceRange::new(0, 2).unwrap());
        am_req
            .slices
            .insert("lon".into(), SliceRange::new(0, 2).unwrap());
        let am_bound = bind_local_scan(&store_dir, am_req, CancelToken::new()).unwrap();
        let mut am_exec = am_bound
            .start(Projection::All, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let am_batches = drain_all(&mut am_exec);
        let _ = am_exec.close(false).unwrap();
        let (at, ann, _) = batch_sum_f64(&am_batches);
        assert_eq!(at, 8);
        assert_eq!(ann, 0);

        let mut u_req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("unnamed").unwrap(),
        );
        u_req
            .slices
            .insert("dim_0".into(), SliceRange::new(0, 1).unwrap());
        u_req
            .slices
            .insert("dim_1".into(), SliceRange::new(0, 2).unwrap());
        u_req
            .slices
            .insert("dim_2".into(), SliceRange::new(0, 3).unwrap());
        let u_bound = bind_local_scan(&store_dir, u_req, CancelToken::new()).unwrap();
        assert_eq!(
            u_bound.output_schema().column_names(),
            vec!["dim_0_idx", "dim_1_idx", "dim_2_idx", "value", "units"]
        );
        let mut u_exec = u_bound
            .start(Projection::All, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let u_batches = drain_all(&mut u_exec);
        let _ = u_exec.close(false).unwrap();
        assert_eq!(u_batches.iter().map(|b| b.row_count).sum::<usize>(), 6);

        let mut perm_req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("permuted").unwrap(),
        );
        perm_req
            .slices
            .insert("time".into(), SliceRange::new(0, 24).unwrap());
        perm_req.point_selection = Some(
            PointSelection::new(
                vec!["lat".into(), "lon".into()],
                vec![vec![1, 2], vec![3, 4], vec![1, 2]],
            )
            .unwrap(),
        );
        let perm_bound = bind_local_scan(&store_dir, perm_req, CancelToken::new()).unwrap();
        assert_eq!(
            perm_bound.output_schema().column_names(),
            vec!["lon_idx", "time_idx", "lat_idx", "point_id", "value", "units"]
        );
        let mut perm_exec = perm_bound
            .start(Projection::All, scope, CancelToken::new(), ScanOptions::default())
            .unwrap();
        let perm_batches = drain_all(&mut perm_exec);
        let _ = perm_exec.close(false).unwrap();
        let (perm_t, perm_nn, perm_sum) = batch_sum_f64(&perm_batches);
        assert_eq!(perm_t, 72);
        assert_eq!(perm_nn, 69);
        assert!((perm_sum - 152_734.0).abs() < 1e-6);
    }

    #[test]
    fn index_only_count_only_and_empty_bypass_payloads() {
        let root = repo_root();
        let store_dir = root.join("build/fixtures/grid.zarr");
        let scope = local_scope(&store_dir);

        let mut req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".into(), SliceRange::new(0, 24).unwrap());
        req.point_selection = Some(
            PointSelection::new(
                vec!["lat".into(), "lon".into()],
                vec![vec![1, 2], vec![3, 4], vec![1, 2]],
            )
            .unwrap(),
        );
        let bound = bind_local_scan(&store_dir, req.clone(), CancelToken::new()).unwrap();

        let idx_proj = Projection::columns(vec!["point_id".into(), "time_idx".into()]).unwrap();
        let mut idx_exec = bound
            .start(idx_proj, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let idx_batches = drain_all(&mut idx_exec);
        let idx_report = idx_exec.close(false).unwrap();
        assert_eq!(idx_batches.iter().map(|b| b.row_count).sum::<usize>(), 72);
        assert_eq!(idx_report.payload_bytes, 0);
        assert_eq!(idx_report.measurement_wire_bytes, 0);
        assert_eq!(idx_report.unique_decodes, 0);

        let empty_proj = Projection::columns(vec![]).unwrap();
        let mut cnt_exec = bound
            .start(empty_proj, scope.clone(), CancelToken::new(), ScanOptions::default())
            .unwrap();
        let cnt_batches = drain_all(&mut cnt_exec);
        let cnt_report = cnt_exec.close(false).unwrap();
        assert_eq!(cnt_batches.iter().map(|b| b.row_count).sum::<usize>(), 72);
        assert!(cnt_batches.iter().all(|b| b.columns.is_empty()));
        assert_eq!(cnt_report.payload_bytes, 0);
        assert_eq!(cnt_report.unique_decodes, 0);

        let mut e_req = req;
        e_req
            .slices
            .insert("time".into(), SliceRange::new(5, 5).unwrap());
        let e_bound = bind_local_scan(&store_dir, e_req, CancelToken::new()).unwrap();
        let mut e_exec = e_bound
            .start(Projection::All, scope, CancelToken::new(), ScanOptions::default())
            .unwrap();
        let e_batches = drain_all(&mut e_exec);
        let e_report = e_exec.close(false).unwrap();
        assert!(e_batches.is_empty());
        assert_eq!(e_report.status, ExecutionStatus::Complete);
        assert_eq!(e_report.first_batch_ms, None);
        assert_eq!(e_report.payload_bytes, 0);
        assert_eq!(e_report.unique_decodes, 0);
    }

    #[test]
    fn early_stop_cancellation_and_budget_exceeded_release_all_memory() {
        let root = repo_root();
        let store_dir = root.join("build/fixtures/grid.zarr");
        let scope = local_scope(&store_dir);

        let mut req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_dir.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".into(), SliceRange::new(0, 1).unwrap());
        req.point_selection = Some(
            PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![1, 2]; 2500]).unwrap(),
        );
        let bound = bind_local_scan(&store_dir, req.clone(), CancelToken::new()).unwrap();
        let mut exec = bound
            .start(
                Projection::All,
                scope.clone(),
                CancelToken::new(),
                ScanOptions {
                    max_batch_rows: 2048,
                    ..ScanOptions::default()
                },
            )
            .unwrap();
        let pool = exec.context().memory_pool().clone();
        let first = loop {
            match exec.next_batch(DEFAULT_MAX_WAIT_TIMEOUT) {
                NextBatch::Batch(b) => break b,
                NextBatch::Pending => continue,
                other => panic!("expected first batch, got {other:?}"),
            }
        };
        assert_eq!(first.row_count, 2048);
        drop(first);
        let stopped_report = exec.close(true).unwrap();
        assert_eq!(stopped_report.status, ExecutionStatus::Stopped);
        assert_eq!(stopped_report.manifest_json, None);
        assert_eq!(pool.snapshot().current_bytes, 0);

        let token = CancelToken::new();
        token.cancel();
        let mut c_exec = bound
            .start(Projection::All, scope.clone(), token, ScanOptions::default())
            .unwrap();
        let c_pool = c_exec.context().memory_pool().clone();
        assert!(matches!(
            c_exec.next_batch(DEFAULT_MAX_WAIT_TIMEOUT),
            NextBatch::Error(e) if e.code() == ErrorCode::Cancelled
        ));
        let c_report = c_exec.close(false).unwrap();
        assert_eq!(c_report.status, ExecutionStatus::Cancelled);
        assert_eq!(c_report.error_code, Some(ErrorCode::Cancelled));
        assert_eq!(c_report.manifest_json, None);
        assert_eq!(c_report.payload_bytes, 0);
        assert_eq!(c_pool.snapshot().current_bytes, 0);

        let mut tiny_req = req;
        tiny_req.memory_budget = MemoryBudget::new(16).unwrap();
        let tiny_bound = bind_local_scan(&store_dir, tiny_req, CancelToken::new()).unwrap();
        let res = tiny_bound.start(Projection::All, scope, CancelToken::new(), ScanOptions::default());
        assert_eq!(res.err().unwrap().code(), ErrorCode::BudgetExceeded);
    }

    #[test]
    fn runtime_metadata_warmup_manifest_replay_mutation_and_report_retention() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("zarrzuela-scan-rt-{nanos}"));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let store_copy = tmp_dir.join("grid.zarr");
        copy_dir_all(&repo_root().join("build/fixtures/grid.zarr"), &store_copy);

        let rt = Arc::new(SharedRuntime::new());
        let reports = ConnectionReportStore::new();

        // 1. Metadata-only warmup populates metadata cache with 0 measurement bytes.
        let mut req = ScanRequest::new(
            SourceSpec::LocalPath {
                path: store_copy.to_string_lossy().into_owned(),
            },
            ArrayPath::parse("temperature").unwrap(),
        );
        req.slices
            .insert("time".into(), SliceRange::new(0, 1).unwrap());
        req.slices
            .insert("lat".into(), SliceRange::new(3, 5).unwrap());
        req.slices
            .insert("lon".into(), SliceRange::new(4, 7).unwrap());
        req.projection = Projection::columns(vec!["time_idx".into()]).unwrap();

        let warm_bound = bind_scan_with_runtime(&rt, req.clone(), CancelToken::new()).unwrap();
        let warm_scope = warm_bound.default_scope().clone();
        let mut warm_exec = warm_bound
            .start(
                req.projection.clone(),
                warm_scope,
                CancelToken::new(),
                ScanOptions::default(),
            )
            .unwrap();
        let _ = drain_all(&mut warm_exec);
        let warm_rep = warm_exec.close_and_record(false, &reports).unwrap();
        assert_eq!(warm_rep.status, ExecutionStatus::Complete);
        assert_eq!(warm_rep.measurement_wire_bytes, 0);
        assert!(warm_rep.cache.metadata.misses > 0);

        // 2. Full scan exports a replayable manifest envelope.
        let mut full_req = req.clone();
        full_req.projection = Projection::All;
        let full_bound = bind_scan_with_runtime(&rt, full_req.clone(), CancelToken::new()).unwrap();
        let mut full_exec = full_bound
            .start(
                Projection::All,
                full_bound.default_scope().clone(),
                CancelToken::new(),
                ScanOptions::default(),
            )
            .unwrap();
        let orig_batches = drain_all(&mut full_exec);
        let full_rep = full_exec.close_and_record(false, &reports).unwrap();
        let manifest_json = full_rep.manifest_json.expect("complete scan must export manifest");
        let manifest_path = tmp_dir.join("replay.json");
        // Wrap exactly as DuckDB `COPY (SELECT manifest_json::JSON AS manifest ...)` does.
        std::fs::write(&manifest_path, format!(r#"{{"manifest":{manifest_json}}}"#)).unwrap();

        // 3. Replay succeeds with identical values and hits warm metadata cache.
        let mut replay_req = full_req.clone();
        replay_req.version_manifest = Some(manifest_path.to_string_lossy().into_owned());
        replay_req.objective = crate::model::Objective::Bandwidth;
        let rep_bound = bind_scan_with_runtime(&rt, replay_req.clone(), CancelToken::new()).unwrap();
        let mut rep_exec = rep_bound
            .start(
                Projection::All,
                rep_bound.default_scope().clone(),
                CancelToken::new(),
                ScanOptions::default(),
            )
            .unwrap();
        let rep_batches = drain_all(&mut rep_exec);
        let rep_report = rep_exec.close_and_record(false, &reports).unwrap();
        assert_eq!(batch_sum_f64(&orig_batches), batch_sum_f64(&rep_batches));
        assert!(rep_report.cache.metadata.hits > 0);

        // 4. Projection mismatch fails with InvalidManifest before payload I/O.
        let mut bad_proj = replay_req.clone();
        bad_proj.projection = Projection::columns(vec!["value".into()]).unwrap();
        assert_eq!(
            bind_scan_with_runtime(&rt, bad_proj, CancelToken::new())
                .unwrap_err()
                .code(),
            ErrorCode::InvalidManifest
        );

        // 5. Mutating a pinned local chunk fails with SourceChanged during replay.
        let chunk_file = store_copy.join("temperature/0.1.1");
        let mut bytes = std::fs::read(&chunk_file).unwrap();
        bytes.push(0);
        std::fs::write(&chunk_file, bytes).unwrap();
        let mut_bound = bind_scan_with_runtime(&rt, replay_req, CancelToken::new()).unwrap();
        let mut mut_exec = mut_bound
            .start(
                Projection::All,
                mut_bound.default_scope().clone(),
                CancelToken::new(),
                ScanOptions::default(),
            )
            .unwrap();
        let mut got_err = None;
        loop {
            match mut_exec.next_batch(DEFAULT_MAX_WAIT_TIMEOUT) {
                NextBatch::Pending => continue,
                NextBatch::Batch(_) => {}
                NextBatch::Exhausted => break,
                NextBatch::Error(e) => {
                    got_err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(got_err.unwrap().code(), ErrorCode::SourceChanged);
        let fail_rep = mut_exec.close_and_record(false, &reports).unwrap();
        assert_eq!(fail_rep.status, ExecutionStatus::Failed);
        assert_eq!(fail_rep.manifest_json, None);

        // 6. Report store retains at most 16 newest-first.
        for _ in 0..16 {
            reports.push(warm_rep.clone());
        }
        assert_eq!(reports.len(), 16);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn runtime_plan_preview_favors_opposite_layouts_and_enforces_manifest() {
        let rt = Arc::new(SharedRuntime::new());
        let cat_path = repo_root()
            .join("build/fixtures/layouts/catalog_with_primary.json")
            .to_string_lossy()
            .into_owned();

        let mut pt_req = ScanRequest::new(
            SourceSpec::parse("collection:layouts").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        pt_req.catalog = Some(cat_path.clone());
        pt_req
            .slices
            .insert("time".into(), SliceRange::new(0, 8736).unwrap());
        pt_req.point_selection = Some(
            PointSelection::new(vec!["lat".into(), "lon".into()], vec![vec![0, 0]]).unwrap(),
        );
        let pt_plan =
            plan_scan_with_runtime(&rt, pt_req, None, CancelToken::new()).unwrap();
        assert_eq!(pt_plan.selected_asset_id.as_deref(), Some("temporal"));
        assert!(pt_plan.error.is_none());

        let mut map_req = ScanRequest::new(
            SourceSpec::parse("collection:layouts").unwrap(),
            ArrayPath::parse("temperature").unwrap(),
        );
        map_req.catalog = Some(cat_path);
        map_req
            .slices
            .insert("time".into(), SliceRange::new(0, 1).unwrap());
        map_req
            .slices
            .insert("lat".into(), SliceRange::new(0, 18).unwrap());
        map_req
            .slices
            .insert("lon".into(), SliceRange::new(0, 36).unwrap());
        let map_plan =
            plan_scan_with_runtime(&rt, map_req, None, CancelToken::new()).unwrap();
        assert_eq!(map_plan.selected_asset_id.as_deref(), Some("spatial"));
        assert!(map_plan.error.is_none());
    }

    #[cfg(feature = "test-controls")]
    #[test]
    fn test_controls_scope_revocation_and_adc_matrix() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let rt = Arc::new(SharedRuntime::new());
        let s1 = rt
            .set_scope_override("verified_private", Some("alice"))
            .unwrap();
        assert!(s1.allows_cross_query_reuse());
        let unv = rt.set_scope_override("unverified_private", None).unwrap();
        assert!(!unv.allows_cross_query_reuse());
        let rev = rt
            .revoke_test_scope("verified_private", Some("alice"), "https://storage.googleapis.com")
            .unwrap();
        assert_eq!(rev, 1);

        // Minimal loopback OAuth token + tokeninfo server for ADC matrix.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let resp = if req_str.starts_with("POST /token") {
                    let body = r#"{"access_token":"ya29.matrix-tok","expires_in":3600,"token_type":"Bearer"}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    let body = r#"{"sub":"matrix-user-1"}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        rt.set_adc_endpoints(
            &format!("http://{addr}/token"),
            None,
            Some(&format!("http://{addr}/tokeninfo")),
        )
        .unwrap();
        let summary = rt
            .run_adc_matrix_with_json(
                r#"{"type":"authorized_user","client_id":"cid","client_secret":"csec","refresh_token":"rtok"}"#,
            )
            .unwrap();
        assert!(summary.contains("\"refresh_after_401\":true"));
        assert!(summary.contains("\"denial_revoked_403\":true"));
        assert!(summary.contains("\"identity_change_revoked\":true"));
        assert!(!summary.contains("csec"));
        assert!(!summary.contains("rtok"));
        assert!(!summary.contains("ya29."));

        drop(srv);
    }

    fn copy_dir_all(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for entry in std::fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let ty = entry.file_type().unwrap();
            let target = dst.join(entry.file_name());
            if ty.is_dir() {
                copy_dir_all(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }
}
