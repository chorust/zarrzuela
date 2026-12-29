//! Opaque runtime, connection, descriptor, execution, and leased-batch FFI implementation.
//!
//! Every exported `extern "C"` function in `lib.rs` delegates into this module inside
//! `std::panic::catch_unwind`. No borrowed C pointer is retained beyond the call boundary.

use std::collections::BTreeMap;
use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zarrzuela_core::model::{
    ArrayPath, BBox, ColumnType, ExecutionReport, LeadRange, LonLat, MemoryBudget,
    OutputSchema, PointSelection, Projection, ScanRequest, SliceRange, SourceSpec, TimeRange, ZarrzuelaError,
    parse_utc_z,
};
use zarrzuela_core::runtime::{ConnectionReportStore, SharedRuntime};
use zarrzuela_core::scan::{
    BoundScan, ColumnData, ColumnValues, DEFAULT_MAX_BATCH_ROWS, NextBatch, ScanBatch,
    ScanExecution, ScanOptions, bind_scan_with_runtime_and_access, plan_scan_with_runtime_and_access,
};
use zarrzuela_core::store::CancelToken;
use zarrzuela_core::store::identity::HostAccessPolicy;

use crate::types::{
    ZARRZUELA_FFI_ABI_VERSION, ZzAccessPolicy, ZzBatchHandle, ZzBatchView, ZzCancelHandle,
    ZzColumnBuffer, ZzColumnSchema, ZzColumnType, ZzConnectionHandle, ZzDescriptorHandle, ZzError,
    ZzErrorCode, ZzExecutionHandle, ZzNextStatus, ZzObjective, ZzRuntimeHandle, ZzScanRequest,
    ZzStartRequest, ZzStringView, checked_mul_len, checked_u64_to_usize, validate_abi_header,
    validate_bool_u8, validate_slice_ptr, validate_string_view,
};

/// Maximum number of terminal execution reports retained per connection (SQL contract).
pub const MAX_REPORTS_PER_CONNECTION: usize = 16;

/// Upper bound on a single `zarrzuela_scan_next` poll wait (host contract: <= 50 ms).
const MAX_POLL_TIMEOUT_MS: u32 = 50;

const EXEC_IDLE: u8 = 0;
const EXEC_IN_NEXT: u8 = 1;
const EXEC_CLOSED: u8 = 2;

/// Per-database shared runtime state wrapping `zarrzuela_core::runtime::SharedRuntime`.
pub struct RuntimeState {
    pub shared: Arc<SharedRuntime>,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            shared: Arc::new(SharedRuntime::new()),
        }
    }
}

/// Per-connection isolated state owning the most recent 16 terminal reports.
pub struct ConnectionState {
    pub runtime: Arc<RuntimeState>,
    pub reports: ConnectionReportStore,
}

impl ConnectionState {
    fn new(runtime: Arc<RuntimeState>) -> Self {
        Self {
            runtime,
            reports: ConnectionReportStore::with_capacity(MAX_REPORTS_PER_CONNECTION),
        }
    }

    pub fn push_report(&self, report: ExecutionReport) {
        self.reports.push(report);
    }

    /// Returns a snapshot of this connection's retained reports, newest first.
    #[must_use]
    pub fn snapshot_reports(&self) -> Vec<ExecutionReport> {
        self.reports.snapshot()
    }

    /// Returns the single most recent terminal report for this connection, if any.
    #[must_use]
    pub fn latest_report(&self) -> Option<ExecutionReport> {
        self.reports.latest()
    }
}

// DuckDB binds result types before it knows which columns execution will consume.
// Keep only the compatible schema for an unpinned collection, never a provisional asset.
enum Binding {
    Resolved(Box<BoundScan>),
    Collection { request: ScanRequest, schema: OutputSchema },
}

impl Binding {
    fn output_schema(&self) -> &OutputSchema {
        match self {
            Self::Resolved(bound) => bound.output_schema(),
            Self::Collection { schema, .. } => schema,
        }
    }

    fn request(&self) -> &ScanRequest {
        match self {
            Self::Resolved(bound) => bound.request(),
            Self::Collection { request, .. } => request,
        }
    }
}

/// Immutable bound scan descriptor owning all retained inputs and schema metadata.
pub struct DescriptorState {
    bound: Binding,
    column_names: Vec<String>,
    column_indices_by_name: BTreeMap<String, usize>,
}

impl DescriptorState {
    fn new(bound: Binding) -> Self {
        let cols = bound.output_schema().columns();
        let mut column_names = Vec::with_capacity(cols.len());
        let mut column_indices_by_name = BTreeMap::new();
        for (idx, col) in cols.iter().enumerate() {
            column_names.push(col.name.clone());
            column_indices_by_name.insert(col.name.clone(), idx);
        }
        Self {
            bound,
            column_names,
            column_indices_by_name,
        }
    }
}

/// Packed owned column buffers referenced by `ZzColumnBuffer` pointers inside a leased batch.
struct PackedColumn {
    data: Vec<u8>,
    string_offsets: Vec<u64>,
    validity: Vec<u8>,
}

impl PackedColumn {
    fn from_column_data(col: &ColumnData) -> Self {
        let mut data = Vec::new();
        let mut string_offsets = Vec::new();

        match &col.values {
            ColumnValues::Bool(vals) => {
                data.reserve(vals.len());
                for &v in vals {
                    data.push(u8::from(v));
                }
            }
            ColumnValues::Int8(vals) => {
                data.reserve(vals.len());
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Int16(vals) => {
                data.reserve(vals.len() * 2);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Int32(vals) => {
                data.reserve(vals.len() * 4);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Int64(vals) => {
                data.reserve(vals.len() * 8);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::UInt8(vals) => {
                data.extend_from_slice(vals);
            }
            ColumnValues::UInt16(vals) => {
                data.reserve(vals.len() * 2);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::UInt32(vals) => {
                data.reserve(vals.len() * 4);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::UInt64(vals) => {
                data.reserve(vals.len() * 8);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Float32(vals) => {
                data.reserve(vals.len() * 4);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Float64(vals) => {
                data.reserve(vals.len() * 8);
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            ColumnValues::Varchar(vals) => {
                string_offsets.reserve(vals.len() + 1);
                string_offsets.push(0);
                for opt in vals {
                    if let Some(s) = opt {
                        data.extend_from_slice(s.as_bytes());
                    }
                    string_offsets.push(data.len() as u64);
                }
            }
        }

        let all_valid = col.validity.iter().all(|&v| v);
        let validity = if all_valid {
            Vec::new()
        } else {
            let byte_len = col.validity.len().div_ceil(8);
            let mut bits = vec![0_u8; byte_len];
            for (idx, &is_valid) in col.validity.iter().enumerate() {
                if is_valid {
                    bits[idx / 8] |= 1_u8 << (idx % 8);
                }
            }
            bits
        };

        Self {
            data,
            string_offsets,
            validity,
        }
    }
}

/// Owned leased batch keeping `ScanBatch` (and its `MemoryReservation`) alive until released.
struct BatchLease {
    _batch: ScanBatch,
    packed: Vec<PackedColumn>,
    ffi_columns: Vec<ZzColumnBuffer>,
}

impl BatchLease {
    fn from_scan_batch(batch: ScanBatch, col_indices: &BTreeMap<String, usize>) -> Self {
        let mut packed = Vec::with_capacity(batch.columns.len());
        for col in &batch.columns {
            packed.push(PackedColumn::from_column_data(col));
        }
        let mut ffi_columns = Vec::with_capacity(batch.columns.len());
        for (col, pk) in batch.columns.iter().zip(packed.iter()) {
            let schema_idx = col_indices.get(&col.name).copied().unwrap_or(0);
            ffi_columns.push(ZzColumnBuffer {
                col_type: ZzColumnType::from_column_type(col.col_type) as u32,
                col_index: u32::try_from(schema_idx).unwrap_or(u32::MAX),
                row_count: col.len(),
                data_ptr: if pk.data.is_empty() {
                    std::ptr::null()
                } else {
                    pk.data.as_ptr()
                },
                data_len: pk.data.len(),
                string_offsets_ptr: if pk.string_offsets.is_empty() {
                    std::ptr::null()
                } else {
                    pk.string_offsets.as_ptr()
                },
                string_offsets_len: pk.string_offsets.len(),
                validity_ptr: if pk.validity.is_empty() {
                    std::ptr::null()
                } else {
                    pk.validity.as_ptr()
                },
                validity_len: pk.validity.len(),
            });
        }
        Self {
            _batch: batch,
            packed,
            ffi_columns,
        }
    }

    fn as_view(&mut self, row_count: usize, lease_ptr: *mut ZzBatchHandle) -> ZzBatchView {
        // Keep `packed` referenced solely to guarantee heap buffers stay untouched.
        let _ = &self.packed;
        ZzBatchView {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzBatchView>()).unwrap_or(0),
            lease: lease_ptr,
            row_count,
            columns: if self.ffi_columns.is_empty() {
                std::ptr::null()
            } else {
                self.ffi_columns.as_ptr()
            },
            columns_len: self.ffi_columns.len(),
        }
    }
}

/// Active scan execution state guarded against concurrent `next` / `close` races.
pub struct ExecutionState {
    conn: Arc<ConnectionState>,
    col_indices: BTreeMap<String, usize>,
    cancel_token: CancelToken,
    active_state: AtomicU8,
    active_leases: AtomicUsize,
    exhausted: AtomicBool,
    execution: Mutex<Option<ScanExecution>>,
}

struct NextStateGuard<'a>(&'a AtomicU8);

impl Drop for NextStateGuard<'_> {
    fn drop(&mut self) {
        self.0.store(EXEC_IDLE, Ordering::Release);
    }
}

/// Writes a sanitized `ZzError` into `out_err` if non-null.
///
/// # Safety
/// `out_err` must be null or point to a writable, properly aligned `ZzError`.
pub(crate) unsafe fn write_error(out_err: *mut ZzError, err: &ZarrzuelaError) -> u32 {
    if !out_err.is_null() {
        // SAFETY: caller guarantees `out_err` is writable and aligned.
        unsafe {
            *out_err = ZzError::from_zarrzuela(err);
        }
    }
    ZzErrorCode::from_error_code(err.code()) as u32
}

/// Clears `out_err` to `ZZ_OK` if non-null.
///
/// # Safety
/// `out_err` must be null or point to a writable, properly aligned `ZzError`.
pub(crate) unsafe fn clear_error(out_err: *mut ZzError) {
    if !out_err.is_null() {
        // SAFETY: caller guarantees `out_err` is writable and aligned.
        unsafe {
            *out_err = ZzError::empty();
        }
    }
}

/// Contains any Rust panic across an `extern "C"` call returning a `u32` status code.
///
/// # Safety
/// `out_err` must be null or writable.
pub(crate) unsafe fn catch_u32<F>(out_err: *mut ZzError, f: F) -> u32
where
    F: FnOnce() -> Result<u32, ZarrzuelaError>,
{
    // SAFETY: caller guarantees `out_err` validity.
    unsafe { clear_error(out_err) };
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(code)) => code,
        Ok(Err(err)) => unsafe { write_error(out_err, &err) },
        Err(_) => {
            let err = ZarrzuelaError::transport("internal FFI panic contained");
            unsafe { write_error(out_err, &err) }
        }
    }
}

/// Contains any Rust panic across `zarrzuela_scan_next`.
///
/// # Safety
/// `out_err` must be null or writable.
pub(crate) unsafe fn catch_next<F>(out_err: *mut ZzError, f: F) -> u32
where
    F: FnOnce() -> Result<ZzNextStatus, ZarrzuelaError>,
{
    // SAFETY: caller guarantees `out_err` validity.
    unsafe { clear_error(out_err) };
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(status)) => status as u32,
        Ok(Err(err)) => {
            // SAFETY: caller guarantees `out_err` validity.
            let _ = unsafe { write_error(out_err, &err) };
            ZzNextStatus::Error as u32
        }
        Err(_) => {
            let err = ZarrzuelaError::transport("internal FFI panic contained");
            // SAFETY: caller guarantees `out_err` validity.
            let _ = unsafe { write_error(out_err, &err) };
            ZzNextStatus::Error as u32
        }
    }
}

pub(crate) fn cancel_create() -> *mut ZzCancelHandle {
    Box::into_raw(Box::new(CancelToken::new())).cast::<ZzCancelHandle>()
}

pub(crate) unsafe fn cancel_trigger(ptr: *mut ZzCancelHandle) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `ptr` is a live handle allocated by `cancel_create`.
    let token = unsafe { &*ptr.cast::<CancelToken>() };
    token.cancel();
}

pub(crate) unsafe fn cancel_free(ptr: *mut ZzCancelHandle) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees `ptr` is owned and freed exactly once.
    unsafe {
        drop(Box::from_raw(ptr.cast::<CancelToken>()));
    }
}

pub(crate) unsafe fn cancel_token_from_handle(ptr: *mut ZzCancelHandle) -> CancelToken {
    if ptr.is_null() {
        return CancelToken::new();
    }
    // SAFETY: caller guarantees `ptr` remains live for the duration of the FFI call.
    unsafe { (*ptr.cast::<CancelToken>()).clone() }
}

pub(crate) unsafe fn parse_access_policy(
    ptr: *const ZzAccessPolicy,
) -> Result<HostAccessPolicy, ZarrzuelaError> {
    if ptr.is_null() {
        return Err(ZarrzuelaError::access_denied("access policy pointer is null"));
    }
    // SAFETY: non-null checked; caller provides a valid ZzAccessPolicy.
    let policy = unsafe { &*ptr };
    validate_abi_header::<ZzAccessPolicy>(policy.abi_version, policy.struct_size, "ZzAccessPolicy")?;
    let enable_external_access = validate_bool_u8(policy.enable_external_access, "enable_external_access")?;
    let allow_local = validate_bool_u8(policy.allow_local_filesystem, "allow_local_filesystem")?;
    let allow_gcs = validate_bool_u8(policy.allow_gcs, "allow_gcs")?;
    let allowed_slice = unsafe {
        validate_slice_ptr(
            policy.allowed_paths,
            policy.allowed_paths_len,
            "access.allowed_paths",
        )?
    };
    let mut allowed_paths = Vec::with_capacity(allowed_slice.len());
    for (idx, view) in allowed_slice.iter().enumerate() {
        let s = unsafe { validate_string_view(*view, &format!("access.allowed_paths[{idx}]"))? };
        allowed_paths.push(s.to_owned());
    }
    let dir_slice = unsafe {
        validate_slice_ptr(
            policy.allowed_directories,
            policy.allowed_directories_len,
            "access.allowed_directories",
        )?
    };
    let mut allowed_directories = Vec::with_capacity(dir_slice.len());
    for (idx, view) in dir_slice.iter().enumerate() {
        let s =
            unsafe { validate_string_view(*view, &format!("access.allowed_directories[{idx}]"))? };
        allowed_directories.push(s.to_owned());
    }
    Ok(HostAccessPolicy {
        enable_external_access,
        allow_local,
        allow_gcs,
        allowed_paths,
        allowed_directories,
        access_epoch: policy.access_epoch,
    })
}

pub(crate) unsafe fn parse_scan_request(
    ptr: *const ZzScanRequest,
) -> Result<ScanRequest, ZarrzuelaError> {
    if ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection("scan request pointer is null"));
    }
    // SAFETY: non-null checked; caller provides a valid ZzScanRequest.
    let r = unsafe { &*ptr };
    validate_abi_header::<ZzScanRequest>(r.abi_version, r.struct_size, "ZzScanRequest")?;

    let source_str = unsafe { validate_string_view(r.source, "source")? };
    let array_path_str = unsafe { validate_string_view(r.array_path, "array_path")? };
    let source = SourceSpec::parse(source_str)?;
    let array_path = ArrayPath::parse(array_path_str)?;
    let mut req = ScanRequest::new(source, array_path);

    let has_catalog = validate_bool_u8(r.has_catalog, "has_catalog")?;
    let has_asset = validate_bool_u8(r.has_asset, "has_asset")?;
    let has_point_selection = validate_bool_u8(r.has_point_selection, "has_point_selection")?;
    let has_bbox = validate_bool_u8(r.has_bbox, "has_bbox")?;
    let has_time_range = validate_bool_u8(r.has_time_range, "has_time_range")?;
    let has_level = validate_bool_u8(r.has_level, "has_level")?;
    let allow_preliminary = validate_bool_u8(r.allow_preliminary, "allow_preliminary")?;
    let has_init_time = validate_bool_u8(r.has_init_time, "has_init_time")?;
    let has_lead_range = validate_bool_u8(r.has_lead_range, "has_lead_range")?;
    let has_memory_bytes = validate_bool_u8(r.has_memory_bytes, "has_memory_bytes")?;
    let has_version_manifest = validate_bool_u8(r.has_version_manifest, "has_version_manifest")?;
    let has_locations = validate_bool_u8(r.has_locations, "has_locations")?;

    if has_catalog {
        req.catalog = Some(unsafe { validate_string_view(r.catalog, "catalog")? }.to_owned());
    }
    if has_asset {
        req.asset = Some(unsafe { validate_string_view(r.asset, "asset")? }.to_owned());
    }

    let slices = unsafe { validate_slice_ptr(r.slices, r.slices_len, "slices")? };
    for (idx, sp) in slices.iter().enumerate() {
        let axis = unsafe { validate_string_view(sp.axis, &format!("slices[{idx}].axis"))? };
        if axis.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "slice axis name must not be empty",
            ));
        }
        let range = SliceRange::new(sp.start, sp.stop)?;
        if req.slices.insert(axis.to_owned(), range).is_some() {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "duplicate slice axis '{axis}'"
            )));
        }
    }

    if has_point_selection {
        let axes_views = unsafe {
            validate_slice_ptr(
                r.point_selection.axes,
                r.point_selection.axes_len,
                "point_selection.axes",
            )?
        };
        let mut axes = Vec::with_capacity(axes_views.len());
        for (idx, av) in axes_views.iter().enumerate() {
            let name =
                unsafe { validate_string_view(*av, &format!("point_selection.axes[{idx}]"))? };
            axes.push(name.to_owned());
        }
        let total_coords = checked_mul_len(
            r.point_selection.point_count,
            axes.len(),
            "point_selection.coords",
        )?;
        let flat = unsafe {
            validate_slice_ptr(
                r.point_selection.coords,
                total_coords,
                "point_selection.coords",
            )?
        };
        let mut points = Vec::with_capacity(r.point_selection.point_count);
        for chunk in flat.chunks_exact(axes.len().max(1)) {
            if axes.is_empty() {
                break;
            }
            points.push(chunk.to_vec());
        }
        req.point_selection = Some(PointSelection::new(axes, points)?);
    }

    if has_locations || r.locations_len > 0 || !r.locations.is_null() {
        let locs = unsafe { validate_slice_ptr(r.locations, r.locations_len, "locations")? };
        let mut out_locs = Vec::with_capacity(locs.len());
        for loc in locs {
            out_locs.push(LonLat::new(loc.lon, loc.lat)?);
        }
        req.locations = Some(out_locs);
    }

    if has_bbox {
        req.bbox = Some(BBox::new(r.bbox.west, r.bbox.south, r.bbox.east, r.bbox.north)?);
    }
    if has_time_range {
        let start = unsafe { validate_string_view(r.time_range.start_utc_z, "time_range.start")? };
        let stop = unsafe { validate_string_view(r.time_range.stop_utc_z, "time_range.stop")? };
        req.time_range = Some(TimeRange::parse_pair(start, stop)?);
    }
    if has_level {
        if !r.level.is_finite() {
            return Err(ZarrzuelaError::invalid_selection("level must be finite"));
        }
        req.level = Some(r.level);
    }
    req.allow_preliminary = allow_preliminary;
    if has_init_time {
        let raw = unsafe { validate_string_view(r.init_time_utc_z, "init_time")? };
        req.init_time = Some(parse_utc_z(raw)?);
    }
    if has_lead_range {
        req.lead_range = Some(LeadRange::new(r.lead_range.start, r.lead_range.stop)?);
    }
    if has_memory_bytes {
        req.memory_bytes_set(r.memory_bytes)?;
    }
    req.objective = ZzObjective::from_u32(r.objective)?;
    if has_version_manifest {
        let man = unsafe { validate_string_view(r.version_manifest, "version_manifest")? };
        req.version_manifest = Some(man.to_owned());
    }

    req.validate()?;
    Ok(req)
}

trait ScanRequestMemoryExt {
    fn memory_bytes_set(&mut self, bytes: u64) -> Result<(), ZarrzuelaError>;
}

impl ScanRequestMemoryExt for ScanRequest {
    fn memory_bytes_set(&mut self, bytes: u64) -> Result<(), ZarrzuelaError> {
        self.memory_budget = MemoryBudget::new(bytes)?;
        Ok(())
    }
}

// --- Internal implementations called from lib.rs ---

pub(crate) unsafe fn runtime_create(out_runtime: *mut *mut ZzRuntimeHandle) -> Result<u32, ZarrzuelaError> {
    if out_runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_runtime is null"));
    }
    let state = Arc::new(RuntimeState::new());
    // SAFETY: caller guarantees `out_runtime` is writable.
    unsafe {
        *out_runtime = Arc::into_raw(state).cast_mut().cast::<ZzRuntimeHandle>();
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn runtime_destroy(runtime: *mut ZzRuntimeHandle) {
    if runtime.is_null() {
        return;
    }
    // SAFETY: pointer originated from `Arc::into_raw` in `runtime_create`.
    let _ = unsafe { Arc::from_raw(runtime.cast_const().cast::<RuntimeState>()) };
}

pub(crate) unsafe fn connection_create(
    runtime: *mut ZzRuntimeHandle,
    out_conn: *mut *mut ZzConnectionHandle,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    if out_conn.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_conn is null"));
    }
    // SAFETY: borrow Arc without consuming the runtime's own strong reference.
    let rt_ptr = runtime.cast_const().cast::<RuntimeState>();
    let rt_arc = unsafe {
        Arc::increment_strong_count(rt_ptr);
        Arc::from_raw(rt_ptr)
    };
    let conn = Arc::new(ConnectionState::new(rt_arc));
    // SAFETY: caller guarantees `out_conn` is writable.
    unsafe {
        *out_conn = Arc::into_raw(conn).cast_mut().cast::<ZzConnectionHandle>();
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn connection_destroy(conn: *mut ZzConnectionHandle) {
    if conn.is_null() {
        return;
    }
    // SAFETY: pointer originated from `Arc::into_raw` in `connection_create`.
    let _ = unsafe { Arc::from_raw(conn.cast_const().cast::<ConnectionState>()) };
}

pub(crate) fn check_request_access(
    req: &ScanRequest,
    access: &HostAccessPolicy,
    stage: &str,
) -> Result<(), ZarrzuelaError> {
    if let Some(cat_path) = req.catalog.as_deref() {
        access.check_local_path(cat_path, false, stage)?;
    }
    if let Some(man_path) = req.version_manifest.as_deref() {
        access.check_local_path(man_path, false, stage)?;
    }
    match &req.source {
        SourceSpec::LocalPath { path } => access.check_local_path(path, true, stage),
        SourceSpec::GcsUri { .. } => access.check_gcs_uri(&req.source.canonical_string(), stage),
        SourceSpec::Collection { .. } => {
            // Resolved collection asset hrefs are enforced against `access` inside
            // `zarrzuela-core` (`resolve_preview_candidates` and `BoundScan::start_with_access`)
            // before opening any asset store.
            Ok(())
        }
    }
}

pub(crate) unsafe fn scan_bind(
    runtime: *mut ZzRuntimeHandle,
    req_ptr: *const ZzScanRequest,
    access_ptr: *const ZzAccessPolicy,
    cancel_ptr: *mut ZzCancelHandle,
    out_desc: *mut *mut ZzDescriptorHandle,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    if out_desc.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_desc is null"));
    }
    // SAFETY: non-null checked; borrow runtime state without consuming handle.
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let access = unsafe { parse_access_policy(access_ptr)? };
    let req = unsafe { parse_scan_request(req_ptr)? };
    check_request_access(&req, &access, "bind")?;

    let cancel = unsafe { cancel_token_from_handle(cancel_ptr) };
    let bound = if matches!(req.source, SourceSpec::Collection { .. })
        && req.version_manifest.is_none()
    {
        let preview = plan_scan_with_runtime_and_access(
            &rt.shared, req.clone(), Some(Vec::new()), &access, cancel,
        )?;
        if let Some(error) = preview.error {
            return Err(error);
        }
        let schema = preview.selected_schema.ok_or_else(|| {
            ZarrzuelaError::unavailable("no eligible collection schema")
        })?;
        Binding::Collection { request: req, schema }
    } else {
        Binding::Resolved(Box::new(bind_scan_with_runtime_and_access(
            &rt.shared, req, &access, cancel,
        )?))
    };

    let desc = Box::new(DescriptorState::new(bound));
    // SAFETY: caller guarantees `out_desc` is writable.
    unsafe {
        *out_desc = Box::into_raw(desc).cast::<ZzDescriptorHandle>();
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn descriptor_column_count(desc: *const ZzDescriptorHandle) -> usize {
    if desc.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `desc` is valid.
    let state = unsafe { &*desc.cast::<DescriptorState>() };
    state.bound.output_schema().columns().len()
}

pub(crate) unsafe fn descriptor_column(
    desc: *const ZzDescriptorHandle,
    col_index: usize,
    out_schema: *mut ZzColumnSchema,
) -> Result<u32, ZarrzuelaError> {
    if desc.is_null() {
        return Err(ZarrzuelaError::invalid_selection("descriptor handle is null"));
    }
    if out_schema.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_schema is null"));
    }
    // SAFETY: non-null checked.
    let state = unsafe { &*desc.cast::<DescriptorState>() };
    let cols = state.bound.output_schema().columns();
    let Some(col) = cols.get(col_index) else {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "column index {col_index} out of range (len {})",
            cols.len()
        )));
    };
    let name_ref = &state.column_names[col_index];
    // SAFETY: caller guarantees `out_schema` is writable.
    unsafe {
        *out_schema = ZzColumnSchema {
            col_type: ZzColumnType::from_column_type(col.col_type) as u32,
            nullable: u8::from(col.nullable),
            reserved0: [0; 3],
            name: ZzStringView {
                ptr: name_ref.as_ptr().cast::<c_char>(),
                len: name_ref.len(),
            },
        };
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn descriptor_free(desc: *mut ZzDescriptorHandle) {
    if desc.is_null() {
        return;
    }
    // SAFETY: pointer originated from `Box::into_raw` in `scan_bind`.
    let _ = unsafe { Box::from_raw(desc.cast::<DescriptorState>()) };
}

pub(crate) unsafe fn scan_start(
    conn: *mut ZzConnectionHandle,
    desc: *const ZzDescriptorHandle,
    start_ptr: *const ZzStartRequest,
    cancel_ptr: *mut ZzCancelHandle,
    out_exec: *mut *mut ZzExecutionHandle,
) -> Result<u32, ZarrzuelaError> {
    if conn.is_null() {
        return Err(ZarrzuelaError::invalid_selection("connection handle is null"));
    }
    if desc.is_null() {
        return Err(ZarrzuelaError::invalid_selection("descriptor handle is null"));
    }
    if start_ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection("start request pointer is null"));
    }
    if out_exec.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_exec is null"));
    }

    // SAFETY: non-null checked; borrow connection Arc without consuming it.
    let conn_ptr = conn.cast_const().cast::<ConnectionState>();
    let conn_arc = unsafe {
        Arc::increment_strong_count(conn_ptr);
        Arc::from_raw(conn_ptr)
    };
    let desc_state = unsafe { &*desc.cast::<DescriptorState>() };
    let sr = unsafe { &*start_ptr };
    validate_abi_header::<ZzStartRequest>(sr.abi_version, sr.struct_size, "ZzStartRequest")?;
    let has_projection = validate_bool_u8(sr.has_projection, "has_projection")?;
    let access = unsafe { parse_access_policy(&sr.access)? };

    check_request_access(desc_state.bound.request(), &access, "execution start")?;

    let schema_cols = desc_state.bound.output_schema().columns();
    let projection = if has_projection {
        let idxs = unsafe {
            validate_slice_ptr(
                sr.projection_col_indices,
                sr.projection_col_indices_len,
                "projection_col_indices",
            )?
        };
        let mut names = Vec::with_capacity(idxs.len());
        for &raw_idx in idxs {
            let idx = checked_u64_to_usize(u64::from(raw_idx), "projection_col_index")?;
            let Some(col) = schema_cols.get(idx) else {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "projection column index {idx} out of range (len {})",
                    schema_cols.len()
                )));
            };
            names.push(col.name.clone());
        }
        Projection::columns(names)?
    } else {
        Projection::All
    };

    let max_batch_rows = if sr.max_batch_rows == 0 {
        DEFAULT_MAX_BATCH_ROWS
    } else {
        checked_u64_to_usize(sr.max_batch_rows, "max_batch_rows")?
    };

    let exec_id = conn_arc.runtime.shared.id_gen.next_id();
    let cancel_token = CancelToken::new();
    let start_cancel = unsafe { cancel_token_from_handle(cancel_ptr) };
    start_cancel.link_to(&cancel_token);
    let selected;
    let bound = match &desc_state.bound {
        Binding::Resolved(bound) => bound.as_ref(),
        Binding::Collection { request, schema } => {
            let mut request = request.clone();
            request.projection = projection.clone();
            selected = bind_scan_with_runtime_and_access(
                &conn_arc.runtime.shared, request, &access, cancel_token.clone(),
            )?;
            if selected.output_schema().fingerprint() != schema.fingerprint() {
                return Err(ZarrzuelaError::source_changed(
                    "collection schema changed before execution; rebind required",
                ));
            }
            &selected
        }
    };
    let options = ScanOptions {
        execution_id: Some(exec_id),
        max_batch_rows,
        ..ScanOptions::default()
    };
    let execution = bound.start_with_access(
        projection, bound.default_scope().clone(), &access, cancel_token.clone(), options,
    )?;

    let exec_state = Arc::new(ExecutionState {
        conn: conn_arc,
        col_indices: desc_state.column_indices_by_name.clone(),
        cancel_token,
        active_state: AtomicU8::new(EXEC_IDLE),
        active_leases: AtomicUsize::new(0),
        exhausted: AtomicBool::new(false),
        execution: Mutex::new(Some(execution)),
    });

    // SAFETY: caller guarantees `out_exec` is writable.
    unsafe {
        *out_exec = Arc::into_raw(exec_state).cast_mut().cast::<ZzExecutionHandle>();
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn scan_next(
    exec: *mut ZzExecutionHandle,
    poll_timeout_ms: u32,
    out_batch: *mut ZzBatchView,
) -> Result<ZzNextStatus, ZarrzuelaError> {
    if exec.is_null() {
        return Err(ZarrzuelaError::invalid_selection("execution handle is null"));
    }
    if out_batch.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_batch is null"));
    }
    // SAFETY: caller guarantees `out_batch` is writable.
    unsafe {
        *out_batch = ZzBatchView {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzBatchView>()).unwrap_or(0),
            lease: std::ptr::null_mut(),
            row_count: 0,
            columns: std::ptr::null(),
            columns_len: 0,
        };
    }

    // SAFETY: `exec` is valid while caller owns it.
    let state = unsafe { &*exec.cast::<ExecutionState>() };
    match state.active_state.compare_exchange(
        EXEC_IDLE,
        EXEC_IN_NEXT,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => {}
        Err(EXEC_IN_NEXT) => {
            return Err(ZarrzuelaError::invalid_selection(
                "concurrent zarrzuela_scan_next call is forbidden",
            ));
        }
        Err(_) => {
            return Err(ZarrzuelaError::cancelled("scan execution already closed"));
        }
    }
    let _guard = NextStateGuard(&state.active_state);

    if state.active_leases.load(Ordering::Acquire) > 0 {
        return Err(ZarrzuelaError::invalid_selection(
            "previous leased batch must be released before calling zarrzuela_scan_next",
        ));
    }

    let timeout = Duration::from_millis(u64::from(poll_timeout_ms.min(MAX_POLL_TIMEOUT_MS)));
    let outcome = {
        let mut guard = state
            .execution
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ref mut scan_exec) = *guard else {
            return Err(ZarrzuelaError::cancelled("scan execution already closed"));
        };
        scan_exec.next_batch(timeout)
    };

    match outcome {
        NextBatch::Batch(batch) => {
            let row_count = batch.row_count;
            let lease = Box::new(BatchLease::from_scan_batch(batch, &state.col_indices));
            let lease_raw = Box::into_raw(lease);
            // SAFETY: freshly created Box pointer.
            let view = unsafe { (*lease_raw).as_view(row_count, lease_raw.cast::<ZzBatchHandle>()) };
            state.active_leases.fetch_add(1, Ordering::AcqRel);
            // SAFETY: caller guarantees `out_batch` is writable.
            unsafe {
                *out_batch = view;
            }
            Ok(ZzNextStatus::Batch)
        }
        NextBatch::Pending => Ok(ZzNextStatus::Pending),
        NextBatch::Exhausted => {
            state.exhausted.store(true, Ordering::Release);
            Ok(ZzNextStatus::Exhausted)
        }
        NextBatch::Error(err) => Err(err),
    }
}

pub(crate) unsafe fn scan_release_batch(exec: *mut ZzExecutionHandle, lease: *mut ZzBatchHandle) {
    if lease.is_null() {
        return;
    }
    // SAFETY: pointer originated from `Box::into_raw` in `scan_next`.
    let _ = unsafe { Box::from_raw(lease.cast::<BatchLease>()) };
    if !exec.is_null() {
        // SAFETY: `exec` is valid while caller owns it.
        let state = unsafe { &*exec.cast::<ExecutionState>() };
        let prev = state.active_leases.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "active_leases underflow");
    }
}

pub(crate) unsafe fn scan_cancel(exec: *mut ZzExecutionHandle) {
    if exec.is_null() {
        return;
    }
    // SAFETY: `exec` is valid while caller holds a handle reference; lock-free cancel token.
    let state = unsafe { &*exec.cast::<ExecutionState>() };
    state.cancel_token.cancel();
}

pub(crate) unsafe fn scan_close(exec: *mut ZzExecutionHandle) {
    if exec.is_null() {
        return;
    }
    // SAFETY: single-owner transfer of `Arc::into_raw` from `scan_start`.
    let state = unsafe { Arc::from_raw(exec.cast_const().cast::<ExecutionState>()) };

    // Prevent racing an active `next` call: transition IDLE -> CLOSED.
    // Only signal `cancel_token` if we actually need to wake a concurrent `next()`.
    loop {
        match state.active_state.compare_exchange(
            EXEC_IDLE,
            EXEC_CLOSED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(EXEC_CLOSED) => return,
            Err(EXEC_IN_NEXT) => {
                state.cancel_token.cancel();
                std::thread::yield_now();
            }
            Err(_) => break,
        }
    }

    let taken = {
        let mut guard = state
            .execution
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.take()
    };

    if let Some(scan_exec) = taken {
        let early_stop =
            !state.exhausted.load(Ordering::Acquire) && !state.cancel_token.is_cancelled();
        let _ = scan_exec.close_and_record(early_stop, &state.conn.reports);
    }
}

// --- Test-controls-only exports wired to SharedRuntime (never compiled in release builds) ---

#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_set_gcs_endpoint(
    runtime: *mut ZzRuntimeHandle,
    endpoint_url: ZzStringView,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let url = unsafe { validate_string_view(endpoint_url, "endpoint_url")? };
    let opt = if url.is_empty() {
        None
    } else {
        Some(url.to_owned())
    };
    rt.shared.set_gcs_endpoint_override(opt)?;
    Ok(ZzErrorCode::Ok as u32)
}

#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_set_scope(
    runtime: *mut ZzRuntimeHandle,
    kind: ZzStringView,
    principal: ZzStringView,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let k = unsafe { validate_string_view(kind, "kind")? };
    let p = unsafe { validate_string_view(principal, "principal")? };
    let p_opt = if p.is_empty() { None } else { Some(p) };
    let _ = rt.shared.set_scope_override(k, p_opt)?;
    Ok(ZzErrorCode::Ok as u32)
}

#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_revoke_scope(
    runtime: *mut ZzRuntimeHandle,
    kind: ZzStringView,
    principal: ZzStringView,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let k = unsafe { validate_string_view(kind, "kind")? };
    let p = unsafe { validate_string_view(principal, "principal")? };
    let p_opt = if p.is_empty() { None } else { Some(p) };
    let origin = rt
        .shared
        .gcs_endpoint_override()
        .or_else(|| std::env::var("ZARRZUELA_TEST_GCS_ENDPOINT").ok())
        .unwrap_or_else(|| zarrzuela_core::store::gcs::DEFAULT_GCS_ENDPOINT.to_owned());
    let _ = rt.shared.revoke_test_scope(k, p_opt, &origin)?;
    Ok(ZzErrorCode::Ok as u32)
}

#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_set_adc_endpoint(
    runtime: *mut ZzRuntimeHandle,
    token_url: ZzStringView,
    gcs_url: ZzStringView,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let t = unsafe { validate_string_view(token_url, "token_url")? };
    let g = unsafe { validate_string_view(gcs_url, "gcs_url")? };
    let g_opt = if g.is_empty() { None } else { Some(g) };
    rt.shared.set_adc_endpoints(t, g_opt, None)?;
    Ok(ZzErrorCode::Ok as u32)
}

#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_run_adc_matrix(
    runtime: *mut ZzRuntimeHandle,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let _ = rt.shared.run_adc_matrix()?;
    Ok(ZzErrorCode::Ok as u32)
}

/// Helper exposing a connection's retained report count for tests.
#[cfg(test)]
pub(crate) unsafe fn connection_reports_snapshot(
    conn: *mut ZzConnectionHandle,
) -> Vec<ExecutionReport> {
    let state = unsafe { &*conn.cast::<ConnectionState>() };
    state.snapshot_reports()
}

/// Helper confirming `ColumnType` matches expected enum mapping.
#[allow(dead_code)]
fn _check_col_type(c: ColumnType) -> ZzColumnType {
    ZzColumnType::from_column_type(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        zarrzuela_connection_create, zarrzuela_connection_destroy, zarrzuela_descriptor_column,
        zarrzuela_descriptor_column_count, zarrzuela_descriptor_free, zarrzuela_error_free,
        zarrzuela_runtime_create, zarrzuela_runtime_destroy, zarrzuela_scan_bind,
        zarrzuela_scan_cancel, zarrzuela_scan_close, zarrzuela_scan_next,
        zarrzuela_scan_release_batch, zarrzuela_scan_start,
    };
    use std::path::PathBuf;
    use zarrzuela_core::model::ExecutionStatus;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("build")
            .join("fixtures")
    }

    fn sv(s: &str) -> ZzStringView {
        ZzStringView {
            ptr: s.as_ptr().cast::<c_char>(),
            len: s.len(),
        }
    }

    fn allow_local_policy() -> ZzAccessPolicy {
        ZzAccessPolicy {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzAccessPolicy>()).unwrap(),
            enable_external_access: 1,
            allow_local_filesystem: 1,
            allow_gcs: 0,
            reserved0: [0; 5],
            allowed_paths: std::ptr::null(),
            allowed_paths_len: 0,
            allowed_directories: std::ptr::null(),
            allowed_directories_len: 0,
            access_epoch: 1,
        }
    }

    fn base_scan_req(source: &str, array_path: &str) -> ZzScanRequest {
        ZzScanRequest {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzScanRequest>()).unwrap(),
            source: sv(source),
            array_path: sv(array_path),
            has_catalog: 0,
            has_asset: 0,
            has_point_selection: 0,
            has_bbox: 0,
            has_time_range: 0,
            has_level: 0,
            allow_preliminary: 0,
            has_init_time: 0,
            has_lead_range: 0,
            has_memory_bytes: 0,
            has_version_manifest: 0,
            has_locations: 0,
            reserved0: [0; 4],
            catalog: ZzStringView::empty(),
            asset: ZzStringView::empty(),
            slices: std::ptr::null(),
            slices_len: 0,
            point_selection: crate::types::ZzPointSelection {
                axes: std::ptr::null(),
                axes_len: 0,
                coords: std::ptr::null(),
                point_count: 0,
            },
            locations: std::ptr::null(),
            locations_len: 0,
            bbox: crate::types::ZzBBox {
                west: 0.0,
                south: 0.0,
                east: 0.0,
                north: 0.0,
            },
            time_range: crate::types::ZzTimeRange {
                start_utc_z: ZzStringView::empty(),
                stop_utc_z: ZzStringView::empty(),
            },
            level: 0.0,
            init_time_utc_z: ZzStringView::empty(),
            lead_range: crate::types::ZzLeadRange { start: 0, stop: 0 },
            memory_bytes: 0,
            objective: ZzObjective::Auto as u32,
            reserved1: 0,
            version_manifest: ZzStringView::empty(),
        }
    }

    #[test]
    fn ffi_end_to_end_v2_and_v3_and_duplicate_across_vectors() {
        let dir = fixtures_dir();
        let v2_path = dir.join("grid.zarr");
        let v3_path = dir.join("grid_v3.zarr");
        if !v2_path.exists() || !v3_path.exists() {
            panic!("run test/fixtures/grid.py first; missing fixtures in {dir:?}");
        }

        unsafe {
            let mut err = ZzError::empty();
            let mut rt: *mut ZzRuntimeHandle = std::ptr::null_mut();
            let mut conn: *mut ZzConnectionHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_runtime_create(&mut rt, &mut err), 0);
            assert_eq!(zarrzuela_connection_create(rt, &mut conn, &mut err), 0);

            let policy = allow_local_policy();
            for store in [v2_path.to_str().unwrap(), v3_path.to_str().unwrap()] {
                // 3 stations x 24 hours = 72 rows.
                let slice_param = crate::types::ZzSliceParam {
                    axis: sv("time"),
                    start: 0,
                    stop: 24,
                };
                let pt_axes = [sv("lat"), sv("lon")];
                let pt_coords = [1_i64, 2, 3, 4, 1, 2];
                let mut req = base_scan_req(store, "temperature");
                req.slices = &slice_param;
                req.slices_len = 1;
                req.has_point_selection = 1;
                req.point_selection.axes = pt_axes.as_ptr();
                req.point_selection.axes_len = pt_axes.len();
                req.point_selection.coords = pt_coords.as_ptr();
                req.point_selection.point_count = 3;

                let mut desc: *mut ZzDescriptorHandle = std::ptr::null_mut();
                assert_eq!(
                    zarrzuela_scan_bind(rt, &req, &policy, std::ptr::null_mut(), &mut desc, &mut err),
                    0
                );
                let col_count = zarrzuela_descriptor_column_count(desc);
                assert_eq!(col_count, 6); // time_idx, lat_idx, lon_idx, point_id, value, units
                let mut schema = ZzColumnSchema {
                    col_type: 0,
                    nullable: 0,
                    reserved0: [0; 3],
                    name: ZzStringView::empty(),
                };
                assert_eq!(zarrzuela_descriptor_column(desc, 4, &mut schema, &mut err), 0);
                assert_eq!(schema.col_type, ZzColumnType::Float as u32);

                let start_req = ZzStartRequest {
                    abi_version: ZARRZUELA_FFI_ABI_VERSION,
                    struct_size: u32::try_from(std::mem::size_of::<ZzStartRequest>()).unwrap(),
                    has_projection: 0,
                    reserved0: [0; 7],
                    projection_col_indices: std::ptr::null(),
                    projection_col_indices_len: 0,
                    max_batch_rows: 2048,
                    access: policy,
                };
                let mut exec: *mut ZzExecutionHandle = std::ptr::null_mut();
                assert_eq!(
                    zarrzuela_scan_start(conn, desc, &start_req, std::ptr::null_mut(), &mut exec, &mut err),
                    0
                );

                let mut total_rows = 0usize;
                loop {
                    let mut view = std::mem::zeroed::<ZzBatchView>();
                    let st = zarrzuela_scan_next(exec, 50, &mut view, &mut err);
                    if st == ZzNextStatus::Batch as u32 {
                        assert!(view.row_count > 0);
                        assert_eq!(view.columns_len, 6);
                        total_rows += view.row_count;
                        zarrzuela_scan_release_batch(exec, view.lease);
                    } else if st == ZzNextStatus::Pending as u32 {
                        continue;
                    } else if st == ZzNextStatus::Exhausted as u32 {
                        break;
                    } else {
                        panic!("unexpected next status {st} code={}", err.code);
                    }
                }
                assert_eq!(total_rows, 72);
                zarrzuela_scan_close(exec);

                let reports = connection_reports_snapshot(conn);
                assert_eq!(reports[0].status, ExecutionStatus::Complete);
                assert!(reports[0].manifest_json.is_some());

                // 2500 duplicate points across vector boundary (max_batch_rows = 2048).
                let dup_slice = crate::types::ZzSliceParam {
                    axis: sv("time"),
                    start: 0,
                    stop: 1,
                };
                let dup_coords: Vec<i64> = std::iter::repeat_n([1_i64, 2], 2500)
                    .flatten()
                    .collect();
                let mut dup_req = base_scan_req(store, "temperature");
                dup_req.slices = &dup_slice;
                dup_req.slices_len = 1;
                dup_req.has_point_selection = 1;
                dup_req.point_selection.axes = pt_axes.as_ptr();
                dup_req.point_selection.axes_len = pt_axes.len();
                dup_req.point_selection.coords = dup_coords.as_ptr();
                dup_req.point_selection.point_count = 2500;

                let mut dup_desc: *mut ZzDescriptorHandle = std::ptr::null_mut();
                assert_eq!(
                    zarrzuela_scan_bind(rt, &dup_req, &policy, std::ptr::null_mut(), &mut dup_desc, &mut err),
                    0
                );
                let mut dup_exec: *mut ZzExecutionHandle = std::ptr::null_mut();
                assert_eq!(
                    zarrzuela_scan_start(conn, dup_desc, &start_req, std::ptr::null_mut(), &mut dup_exec, &mut err),
                    0
                );
                let mut dup_rows = 0usize;
                let mut batches = 0usize;
                loop {
                    let mut view = std::mem::zeroed::<ZzBatchView>();
                    let st = zarrzuela_scan_next(dup_exec, 50, &mut view, &mut err);
                    if st == ZzNextStatus::Batch as u32 {
                        batches += 1;
                        dup_rows += view.row_count;
                        zarrzuela_scan_release_batch(dup_exec, view.lease);
                    } else if st == ZzNextStatus::Pending as u32 {
                        continue;
                    } else if st == ZzNextStatus::Exhausted as u32 {
                        break;
                    } else {
                        panic!("unexpected dup status {st}");
                    }
                }
                assert_eq!(dup_rows, 2500);
                assert!(batches >= 2);
                zarrzuela_scan_close(dup_exec);
                let reports = connection_reports_snapshot(conn);
                // On a shared runtime, chunk 0.0.0 is already warm in `CacheLayer::Decoded`
                // from the preceding 72-row scan, yielding a zero-decode cache hit (`unique_decodes == 0,
                // decoded.hits == 1`). On a cold pass it decodes exactly once across batches.
                assert_eq!(reports[0].unique_decodes + reports[0].cache.decoded.hits, 1);
                assert!(reports[0].cache.decoded.resident_before >= reports[0].cache.decoded.hits);

                zarrzuela_descriptor_free(dup_desc);
                zarrzuela_descriptor_free(desc);
            }

            zarrzuela_connection_destroy(conn);
            zarrzuela_runtime_destroy(rt);
        }
    }

    #[test]
    fn ffi_rejects_bad_abi_and_null_ptrs() {
        unsafe {
            let mut err = ZzError::empty();
            let mut rt: *mut ZzRuntimeHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_runtime_create(&mut rt, &mut err), 0);
            let policy = allow_local_policy();
            let mut bad_req = base_scan_req("build/fixtures/grid.zarr", "temperature");
            bad_req.abi_version = 999;
            let mut desc: *mut ZzDescriptorHandle = std::ptr::null_mut();
            let rc = zarrzuela_scan_bind(
                rt,
                &bad_req,
                &policy,
                std::ptr::null_mut(),
                &mut desc,
                &mut err,
            );
            assert_eq!(rc, ZzErrorCode::InvalidSelection as u32);
            assert!(desc.is_null());
            assert!(err.message_len > 0);
            zarrzuela_error_free(&mut err);
            assert_eq!(err.code, ZzErrorCode::Ok as u32);

            let rc_null = zarrzuela_scan_bind(
                rt,
                std::ptr::null(),
                &policy,
                std::ptr::null_mut(),
                &mut desc,
                &mut err,
            );
            assert_eq!(rc_null, ZzErrorCode::InvalidSelection as u32);
            zarrzuela_error_free(&mut err);

            zarrzuela_runtime_destroy(rt);
        }
    }

    #[test]
    fn ffi_cancel_early_close_and_two_connection_isolation() {
        let v2_path = fixtures_dir().join("grid.zarr");
        unsafe {
            let mut err = ZzError::empty();
            let mut rt: *mut ZzRuntimeHandle = std::ptr::null_mut();
            let mut c1: *mut ZzConnectionHandle = std::ptr::null_mut();
            let mut c2: *mut ZzConnectionHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_runtime_create(&mut rt, &mut err), 0);
            assert_eq!(zarrzuela_connection_create(rt, &mut c1, &mut err), 0);
            assert_eq!(zarrzuela_connection_create(rt, &mut c2, &mut err), 0);

            let policy = allow_local_policy();
            let slice_param = crate::types::ZzSliceParam {
                axis: sv("time"),
                start: 0,
                stop: 1,
            };
            let pt_axes = [sv("lat"), sv("lon")];
            let dup_coords: Vec<i64> = std::iter::repeat_n([1_i64, 2], 2500)
                .flatten()
                .collect();
            let mut req = base_scan_req(v2_path.to_str().unwrap(), "temperature");
            req.slices = &slice_param;
            req.slices_len = 1;
            req.has_point_selection = 1;
            req.point_selection.axes = pt_axes.as_ptr();
            req.point_selection.axes_len = 2;
            req.point_selection.coords = dup_coords.as_ptr();
            req.point_selection.point_count = 2500;

            let mut desc: *mut ZzDescriptorHandle = std::ptr::null_mut();
            assert_eq!(
                zarrzuela_scan_bind(rt, &req, &policy, std::ptr::null_mut(), &mut desc, &mut err),
                0
            );

            let start_req = ZzStartRequest {
                abi_version: ZARRZUELA_FFI_ABI_VERSION,
                struct_size: u32::try_from(std::mem::size_of::<ZzStartRequest>()).unwrap(),
                has_projection: 0,
                reserved0: [0; 7],
                projection_col_indices: std::ptr::null(),
                projection_col_indices_len: 0,
                max_batch_rows: 100,
                access: policy,
            };

            // Connection 1: early close after 1 batch -> Stopped.
            let mut e1: *mut ZzExecutionHandle = std::ptr::null_mut();
            assert_eq!(
                zarrzuela_scan_start(c1, desc, &start_req, std::ptr::null_mut(), &mut e1, &mut err),
                0
            );
            loop {
                let mut view = std::mem::zeroed::<ZzBatchView>();
                let st = zarrzuela_scan_next(e1, 50, &mut view, &mut err);
                if st == ZzNextStatus::Batch as u32 {
                    zarrzuela_scan_release_batch(e1, view.lease);
                    break;
                }
                assert_eq!(st, ZzNextStatus::Pending as u32);
            }
            zarrzuela_scan_close(e1);

            // Connection 2: cancelled before completion -> Cancelled.
            let mut e2: *mut ZzExecutionHandle = std::ptr::null_mut();
            assert_eq!(
                zarrzuela_scan_start(c2, desc, &start_req, std::ptr::null_mut(), &mut e2, &mut err),
                0
            );
            zarrzuela_scan_cancel(e2);
            zarrzuela_scan_cancel(e2); // idempotent
            let mut view = std::mem::zeroed::<ZzBatchView>();
            let st = zarrzuela_scan_next(e2, 50, &mut view, &mut err);
            assert_eq!(st, ZzNextStatus::Error as u32);
            assert_eq!(err.code, ZzErrorCode::Cancelled as u32);
            zarrzuela_error_free(&mut err);
            zarrzuela_scan_close(e2);

            let r1 = connection_reports_snapshot(c1);
            let r2 = connection_reports_snapshot(c2);
            assert_eq!(r1.len(), 1);
            assert_eq!(r2.len(), 1);
            assert_ne!(r1[0].execution_id, r2[0].execution_id);
            assert_eq!(r1[0].status, ExecutionStatus::Stopped);
            assert_eq!(r2[0].status, ExecutionStatus::Cancelled);

            zarrzuela_descriptor_free(desc);
            zarrzuela_connection_destroy(c1);
            zarrzuela_connection_destroy(c2);
            zarrzuela_runtime_destroy(rt);
        }
    }
}
