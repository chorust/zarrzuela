//! Versioned `#[repr(C)]` FFI types, layout assertions, and strict boundary validation.
//!
//! These definitions mirror `src/include/zarrzuela_ffi.h` field-for-field.

use std::ffi::c_char;
use std::mem::{align_of, offset_of, size_of};
use std::slice;
use std::str;

use zarrzuela_core::model::{ColumnType, ErrorCode, Objective, ZarrzuelaError};

/// Current private C ABI revision shared with `src/include/zarrzuela_ffi.h`.
pub const ZARRZUELA_FFI_ABI_VERSION: u32 = 2;

/// Maximum UTF-8 byte length accepted for a single borrowed FFI string view (16 MiB).
pub const MAX_FFI_STRING_BYTES: usize = 16 * 1024 * 1024;

/// Maximum element count accepted for a single borrowed FFI slice pointer.
pub const MAX_FFI_SLICE_LEN: usize = 16 * 1024 * 1024;

// --- Opaque handle marker types ---

#[repr(C)]
pub struct ZzRuntimeHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzConnectionHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzDescriptorHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzExecutionHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzBatchHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzCancelHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ZzResultTableHandle {
    _private: [u8; 0],
}

// --- Enumerations (transmitted as u32 in #[repr(C)] structs) ---

/// Error codes matching `ZzErrorCode` in `zarrzuela_ffi.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZzErrorCode {
    Ok = 0,
    InvalidSelection = 1,
    UnknownSource = 2,
    UnsupportedLayout = 3,
    Unavailable = 4,
    AccessDenied = 5,
    SourceChanged = 6,
    CorruptData = 7,
    Transport = 8,
    BudgetExceeded = 9,
    Cancelled = 10,
    PinRequired = 11,
    InvalidManifest = 12,
}

impl ZzErrorCode {
    #[must_use]
    pub const fn from_error_code(code: ErrorCode) -> Self {
        match code {
            ErrorCode::InvalidSelection => Self::InvalidSelection,
            ErrorCode::UnknownSource => Self::UnknownSource,
            ErrorCode::UnsupportedLayout => Self::UnsupportedLayout,
            ErrorCode::Unavailable => Self::Unavailable,
            ErrorCode::AccessDenied => Self::AccessDenied,
            ErrorCode::SourceChanged => Self::SourceChanged,
            ErrorCode::CorruptData => Self::CorruptData,
            ErrorCode::Transport => Self::Transport,
            ErrorCode::BudgetExceeded => Self::BudgetExceeded,
            ErrorCode::Cancelled => Self::Cancelled,
            ErrorCode::PinRequired => Self::PinRequired,
            ErrorCode::InvalidManifest => Self::InvalidManifest,
        }
    }

    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Ok),
            1 => Some(Self::InvalidSelection),
            2 => Some(Self::UnknownSource),
            3 => Some(Self::UnsupportedLayout),
            4 => Some(Self::Unavailable),
            5 => Some(Self::AccessDenied),
            6 => Some(Self::SourceChanged),
            7 => Some(Self::CorruptData),
            8 => Some(Self::Transport),
            9 => Some(Self::BudgetExceeded),
            10 => Some(Self::Cancelled),
            11 => Some(Self::PinRequired),
            12 => Some(Self::InvalidManifest),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_error_code(self) -> Option<ErrorCode> {
        match self {
            Self::Ok => None,
            Self::InvalidSelection => Some(ErrorCode::InvalidSelection),
            Self::UnknownSource => Some(ErrorCode::UnknownSource),
            Self::UnsupportedLayout => Some(ErrorCode::UnsupportedLayout),
            Self::Unavailable => Some(ErrorCode::Unavailable),
            Self::AccessDenied => Some(ErrorCode::AccessDenied),
            Self::SourceChanged => Some(ErrorCode::SourceChanged),
            Self::CorruptData => Some(ErrorCode::CorruptData),
            Self::Transport => Some(ErrorCode::Transport),
            Self::BudgetExceeded => Some(ErrorCode::BudgetExceeded),
            Self::Cancelled => Some(ErrorCode::Cancelled),
            Self::PinRequired => Some(ErrorCode::PinRequired),
            Self::InvalidManifest => Some(ErrorCode::InvalidManifest),
        }
    }
}

/// Optimization objective matching `ZzObjective` in `zarrzuela_ffi.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZzObjective {
    Auto = 0,
    Bandwidth = 1,
}

impl ZzObjective {
    pub fn from_u32(raw: u32) -> Result<Objective, ZarrzuelaError> {
        match raw {
            0 => Ok(Objective::Auto),
            1 => Ok(Objective::Bandwidth),
            other => Err(ZarrzuelaError::invalid_selection(format!(
                "invalid FFI objective code {other}"
            ))),
        }
    }

    #[must_use]
    pub const fn from_objective(obj: Objective) -> Self {
        match obj {
            Objective::Auto => Self::Auto,
            Objective::Bandwidth => Self::Bandwidth,
        }
    }
}

/// Output column type matching `ZzColumnType` in `zarrzuela_ffi.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZzColumnType {
    Boolean = 0,
    TinyInt = 1,
    SmallInt = 2,
    Integer = 3,
    BigInt = 4,
    UTinyInt = 5,
    USmallInt = 6,
    UInteger = 7,
    UBigInt = 8,
    Float = 9,
    Double = 10,
    Varchar = 11,
    TimestampTz = 12,
}

impl ZzColumnType {
    #[must_use]
    pub const fn from_column_type(col: ColumnType) -> Self {
        match col {
            ColumnType::Boolean => Self::Boolean,
            ColumnType::TinyInt => Self::TinyInt,
            ColumnType::SmallInt => Self::SmallInt,
            ColumnType::Integer => Self::Integer,
            ColumnType::BigInt => Self::BigInt,
            ColumnType::UTinyInt => Self::UTinyInt,
            ColumnType::USmallInt => Self::USmallInt,
            ColumnType::UInteger => Self::UInteger,
            ColumnType::UBigInt => Self::UBigInt,
            ColumnType::Float => Self::Float,
            ColumnType::Double => Self::Double,
            ColumnType::Varchar => Self::Varchar,
            ColumnType::TimestampTz => Self::TimestampTz,
        }
    }

    pub fn from_u32(raw: u32) -> Result<ColumnType, ZarrzuelaError> {
        match raw {
            0 => Ok(ColumnType::Boolean),
            1 => Ok(ColumnType::TinyInt),
            2 => Ok(ColumnType::SmallInt),
            3 => Ok(ColumnType::Integer),
            4 => Ok(ColumnType::BigInt),
            5 => Ok(ColumnType::UTinyInt),
            6 => Ok(ColumnType::USmallInt),
            7 => Ok(ColumnType::UInteger),
            8 => Ok(ColumnType::UBigInt),
            9 => Ok(ColumnType::Float),
            10 => Ok(ColumnType::Double),
            11 => Ok(ColumnType::Varchar),
            12 => Ok(ColumnType::TimestampTz),
            other => Err(ZarrzuelaError::invalid_selection(format!(
                "invalid FFI column type code {other}"
            ))),
        }
    }
}

/// Poll outcome matching `ZzNextStatus` in `zarrzuela_ffi.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZzNextStatus {
    Batch = 0,
    Pending = 1,
    Exhausted = 2,
    Error = 3,
}

// --- #[repr(C)] data structures ---

/// Owned sanitized error record allocated by Rust and freed via `zarrzuela_error_free`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzError {
    pub code: u32,
    pub reserved0: u32,
    pub message_ptr: *const c_char,
    pub message_len: usize,
}

impl Default for ZzError {
    fn default() -> Self {
        Self::empty()
    }
}

impl ZzError {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            code: ZzErrorCode::Ok as u32,
            reserved0: 0,
            message_ptr: std::ptr::null(),
            message_len: 0,
        }
    }

    /// Allocates a boxed UTF-8 message buffer owned by this `ZzError`.
    /// Must be released via `free_in_place` / `zarrzuela_error_free`.
    #[must_use]
    pub fn from_zarrzuela(err: &ZarrzuelaError) -> Self {
        let mut bytes = err.message().as_bytes().to_vec();
        bytes.push(0); // NUL terminator for safe C printing alongside message_len.
        let message_len = err.message().len();
        let leaked = bytes.into_boxed_slice();
        let message_ptr = Box::into_raw(leaked).cast::<c_char>();
        Self {
            code: ZzErrorCode::from_error_code(err.code()) as u32,
            reserved0: 0,
            message_ptr,
            message_len,
        }
    }

    /// Releases the owned message buffer (if present) and resets `self` to `ZZ_OK`.
    ///
    /// # Safety
    /// `self.message_ptr` must either be null or have been produced by
    /// `ZzError::from_zarrzuela` and not yet freed.
    pub unsafe fn free_in_place(&mut self) {
        if !self.message_ptr.is_null() {
            let total_len = self.message_len.saturating_add(1);
            let slice_ptr =
                std::ptr::slice_from_raw_parts_mut(self.message_ptr.cast_mut().cast::<u8>(), total_len);
            // SAFETY: caller guarantees `message_ptr` was leaked from a boxed slice of `message_len + 1`.
            let _ = unsafe { Box::from_raw(slice_ptr) };
        }
        *self = Self::empty();
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzStringView {
    pub ptr: *const c_char,
    pub len: usize,
}

impl ZzStringView {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzSliceParam {
    pub axis: ZzStringView,
    pub start: i64,
    pub stop: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzPointSelection {
    pub axes: *const ZzStringView,
    pub axes_len: usize,
    pub coords: *const i64,
    pub point_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzLonLat {
    pub lon: f64,
    pub lat: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzBBox {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzTimeRange {
    pub start_utc_z: ZzStringView,
    pub stop_utc_z: ZzStringView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzLeadRange {
    pub start: i64,
    pub stop: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzAccessPolicy {
    pub abi_version: u32,
    pub struct_size: u32,
    pub enable_external_access: u8,
    pub allow_local_filesystem: u8,
    pub allow_gcs: u8,
    pub reserved0: [u8; 5],
    pub allowed_paths: *const ZzStringView,
    pub allowed_paths_len: usize,
    pub allowed_directories: *const ZzStringView,
    pub allowed_directories_len: usize,
    pub access_epoch: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzScanRequest {
    pub abi_version: u32,
    pub struct_size: u32,
    pub source: ZzStringView,
    pub array_path: ZzStringView,
    pub has_catalog: u8,
    pub has_asset: u8,
    pub has_point_selection: u8,
    pub has_bbox: u8,
    pub has_time_range: u8,
    pub has_level: u8,
    pub allow_preliminary: u8,
    pub has_init_time: u8,
    pub has_lead_range: u8,
    pub has_memory_bytes: u8,
    pub has_version_manifest: u8,
    pub has_locations: u8,
    pub reserved0: [u8; 4],
    pub catalog: ZzStringView,
    pub asset: ZzStringView,
    pub slices: *const ZzSliceParam,
    pub slices_len: usize,
    pub point_selection: ZzPointSelection,
    pub locations: *const ZzLonLat,
    pub locations_len: usize,
    pub bbox: ZzBBox,
    pub time_range: ZzTimeRange,
    pub level: f64,
    pub init_time_utc_z: ZzStringView,
    pub lead_range: ZzLeadRange,
    pub memory_bytes: u64,
    pub objective: u32,
    pub reserved1: u32,
    pub version_manifest: ZzStringView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzCatalogRequest {
    pub abi_version: u32,
    pub struct_size: u32,
    pub has_catalog: u8,
    pub reserved0: [u8; 7],
    pub catalog: ZzStringView,
    pub access: ZzAccessPolicy,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzPlanRequest {
    pub abi_version: u32,
    pub struct_size: u32,
    pub scan: ZzScanRequest,
    pub has_projection: u8,
    pub reserved0: [u8; 7],
    pub projection_cols: *const ZzStringView,
    pub projection_cols_len: usize,
    pub access: ZzAccessPolicy,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzStartRequest {
    pub abi_version: u32,
    pub struct_size: u32,
    pub has_projection: u8,
    pub reserved0: [u8; 7],
    pub projection_col_indices: *const u32,
    pub projection_col_indices_len: usize,
    pub max_batch_rows: u64,
    pub access: ZzAccessPolicy,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzColumnSchema {
    pub col_type: u32,
    pub nullable: u8,
    pub reserved0: [u8; 3],
    pub name: ZzStringView,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzColumnBuffer {
    pub col_type: u32,
    pub col_index: u32,
    pub row_count: usize,
    pub data_ptr: *const u8,
    pub data_len: usize,
    pub string_offsets_ptr: *const u64,
    pub string_offsets_len: usize,
    pub validity_ptr: *const u8,
    pub validity_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZzBatchView {
    pub abi_version: u32,
    pub struct_size: u32,
    pub lease: *mut ZzBatchHandle,
    pub row_count: usize,
    pub columns: *const ZzColumnBuffer,
    pub columns_len: usize,
}

// --- Compile-time layout assertions matching src/include/zarrzuela_ffi.h ---

const _: () = {
    assert!(size_of::<usize>() == 8, "Zarrzuela FFI expects 64-bit usize");

    assert!(size_of::<ZzError>() == 24);
    assert!(align_of::<ZzError>() == 8);
    assert!(offset_of!(ZzError, message_ptr) == 8);
    assert!(offset_of!(ZzError, message_len) == 16);

    assert!(size_of::<ZzStringView>() == 16);
    assert!(align_of::<ZzStringView>() == 8);

    assert!(size_of::<ZzSliceParam>() == 32);
    assert!(align_of::<ZzSliceParam>() == 8);
    assert!(offset_of!(ZzSliceParam, start) == 16);
    assert!(offset_of!(ZzSliceParam, stop) == 24);

    assert!(size_of::<ZzPointSelection>() == 32);
    assert!(offset_of!(ZzPointSelection, coords) == 16);
    assert!(offset_of!(ZzPointSelection, point_count) == 24);

    assert!(size_of::<ZzLonLat>() == 16);
    assert!(size_of::<ZzBBox>() == 32);
    assert!(size_of::<ZzTimeRange>() == 32);
    assert!(size_of::<ZzLeadRange>() == 16);

    assert!(size_of::<ZzAccessPolicy>() == 56);
    assert!(offset_of!(ZzAccessPolicy, allowed_paths) == 16);
    assert!(offset_of!(ZzAccessPolicy, allowed_directories) == 32);
    assert!(offset_of!(ZzAccessPolicy, access_epoch) == 48);

    assert!(size_of::<ZzScanRequest>() == 288);
    assert!(offset_of!(ZzScanRequest, source) == 8);
    assert!(offset_of!(ZzScanRequest, has_catalog) == 40);
    assert!(offset_of!(ZzScanRequest, has_locations) == 51);
    assert!(offset_of!(ZzScanRequest, catalog) == 56);
    assert!(offset_of!(ZzScanRequest, slices) == 88);
    assert!(offset_of!(ZzScanRequest, point_selection) == 104);
    assert!(offset_of!(ZzScanRequest, locations) == 136);
    assert!(offset_of!(ZzScanRequest, bbox) == 152);
    assert!(offset_of!(ZzScanRequest, time_range) == 184);
    assert!(offset_of!(ZzScanRequest, level) == 216);
    assert!(offset_of!(ZzScanRequest, init_time_utc_z) == 224);
    assert!(offset_of!(ZzScanRequest, lead_range) == 240);
    assert!(offset_of!(ZzScanRequest, memory_bytes) == 256);
    assert!(offset_of!(ZzScanRequest, objective) == 264);
    assert!(offset_of!(ZzScanRequest, version_manifest) == 272);

    assert!(size_of::<ZzCatalogRequest>() == 88);
    assert!(offset_of!(ZzCatalogRequest, catalog) == 16);
    assert!(offset_of!(ZzCatalogRequest, access) == 32);

    assert!(size_of::<ZzPlanRequest>() == 376);
    assert!(offset_of!(ZzPlanRequest, scan) == 8);
    assert!(offset_of!(ZzPlanRequest, has_projection) == 296);
    assert!(offset_of!(ZzPlanRequest, projection_cols) == 304);
    assert!(offset_of!(ZzPlanRequest, access) == 320);

    assert!(size_of::<ZzStartRequest>() == 96);
    assert!(offset_of!(ZzStartRequest, projection_col_indices) == 16);
    assert!(offset_of!(ZzStartRequest, max_batch_rows) == 32);
    assert!(offset_of!(ZzStartRequest, access) == 40);

    assert!(size_of::<ZzColumnSchema>() == 24);
    assert!(offset_of!(ZzColumnSchema, name) == 8);

    assert!(size_of::<ZzColumnBuffer>() == 64);
    assert!(offset_of!(ZzColumnBuffer, data_ptr) == 16);
    assert!(offset_of!(ZzColumnBuffer, string_offsets_ptr) == 32);
    assert!(offset_of!(ZzColumnBuffer, validity_ptr) == 48);

    assert!(size_of::<ZzBatchView>() == 40);
    assert!(offset_of!(ZzBatchView, lease) == 8);
    assert!(offset_of!(ZzBatchView, row_count) == 16);
    assert!(offset_of!(ZzBatchView, columns) == 24);
};

// --- Safe boundary validation helpers ---

/// Validates `abi_version` and `struct_size` for a versioned C ABI struct.
pub fn validate_abi_header<T>(
    abi_version: u32,
    struct_size: u32,
    type_name: &str,
) -> Result<(), ZarrzuelaError> {
    if abi_version != ZARRZUELA_FFI_ABI_VERSION {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "unsupported FFI ABI version {abi_version} for {type_name} (expected {ZARRZUELA_FFI_ABI_VERSION})"
        )));
    }
    let expected = u32::try_from(size_of::<T>()).map_err(|_| {
        ZarrzuelaError::invalid_selection(format!("struct {type_name} exceeds u32 size"))
    })?;
    if struct_size != expected {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "struct size mismatch for {type_name}: got {struct_size}, expected {expected}"
        )));
    }
    Ok(())
}

/// Validates a C `uint8_t` flag strictly contains `0` or `1`.
pub fn validate_bool_u8(raw: u8, field: &str) -> Result<bool, ZarrzuelaError> {
    match raw {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(ZarrzuelaError::invalid_selection(format!(
            "invalid boolean byte {other} for {field}; expected 0 or 1"
        ))),
    }
}

/// Checked conversion from `u64` to `usize`.
pub fn checked_u64_to_usize(value: u64, field: &str) -> Result<usize, ZarrzuelaError> {
    usize::try_from(value).map_err(|_| {
        ZarrzuelaError::invalid_selection(format!("integer overflow converting {field}={value} to usize"))
    })
}

/// Checked conversion from `usize` to `u64`.
pub fn checked_usize_to_u64(value: usize, field: &str) -> Result<u64, ZarrzuelaError> {
    u64::try_from(value).map_err(|_| {
        ZarrzuelaError::invalid_selection(format!("integer overflow converting {field}={value} to u64"))
    })
}

/// Checked multiplication for flat buffer lengths (e.g. `point_count * axes_len`).
pub fn checked_mul_len(a: usize, b: usize, field: &str) -> Result<usize, ZarrzuelaError> {
    let prod = a.checked_mul(b).ok_or_else(|| {
        ZarrzuelaError::invalid_selection(format!("length overflow computing {field}: {a} * {b}"))
    })?;
    if prod > MAX_FFI_SLICE_LEN {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "length {prod} for {field} exceeds maximum {MAX_FFI_SLICE_LEN}"
        )));
    }
    Ok(prod)
}

/// Validates a borrowed `ZzStringView` and returns a `&'a str`.
///
/// # Safety
/// If `view.len > 0`, `view.ptr` must be valid for reads of `view.len` bytes
/// for lifetime `'a`.
pub unsafe fn validate_string_view<'a>(
    view: ZzStringView,
    field: &str,
) -> Result<&'a str, ZarrzuelaError> {
    if view.len == 0 {
        return Ok("");
    }
    if view.ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "null pointer with non-zero length {} for {field}",
            view.len
        )));
    }
    if view.len > MAX_FFI_STRING_BYTES {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "string length {} for {field} exceeds maximum {MAX_FFI_STRING_BYTES}",
            view.len
        )));
    }
    // SAFETY: pointer nullness and length cap checked; caller ensures valid memory.
    let bytes = unsafe { slice::from_raw_parts(view.ptr.cast::<u8>(), view.len) };
    str::from_utf8(bytes).map_err(|_| {
        ZarrzuelaError::invalid_selection(format!("invalid UTF-8 in FFI string {field}"))
    })
}

/// Validates a borrowed pointer + element count slice and returns `&'a [T]`.
///
/// # Safety
/// If `len > 0`, `ptr` must be properly aligned and valid for reads of `len`
/// elements of `T` for lifetime `'a`.
pub unsafe fn validate_slice_ptr<'a, T>(
    ptr: *const T,
    len: usize,
    field: &str,
) -> Result<&'a [T], ZarrzuelaError> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "null pointer with non-zero length {len} for {field}"
        )));
    }
    if len > MAX_FFI_SLICE_LEN {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "slice length {len} for {field} exceeds maximum {MAX_FFI_SLICE_LEN}"
        )));
    }
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        ZarrzuelaError::invalid_selection(format!("byte length overflow for {field}"))
    })?;
    if byte_len > isize::MAX as usize {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "byte length {byte_len} exceeds isize::MAX for {field}"
        )));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "misaligned pointer for {field}"
        )));
    }
    // SAFETY: nullness, alignment, element count, and byte length overflow checked.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_code_round_trip() {
        let codes = [
            ErrorCode::InvalidSelection,
            ErrorCode::UnknownSource,
            ErrorCode::UnsupportedLayout,
            ErrorCode::Unavailable,
            ErrorCode::AccessDenied,
            ErrorCode::SourceChanged,
            ErrorCode::CorruptData,
            ErrorCode::Transport,
            ErrorCode::BudgetExceeded,
            ErrorCode::Cancelled,
            ErrorCode::PinRequired,
            ErrorCode::InvalidManifest,
        ];
        for code in codes {
            let zz = ZzErrorCode::from_error_code(code);
            assert_eq!(ZzErrorCode::from_u32(zz as u32), Some(zz));
            assert_eq!(zz.to_error_code(), Some(code));
        }
        assert_eq!(ZzErrorCode::Ok.to_error_code(), None);
        assert_eq!(ZzErrorCode::from_u32(99), None);
    }

    #[test]
    fn column_type_and_objective_round_trip() {
        let cols = [
            ColumnType::Boolean,
            ColumnType::TinyInt,
            ColumnType::SmallInt,
            ColumnType::Integer,
            ColumnType::BigInt,
            ColumnType::UTinyInt,
            ColumnType::USmallInt,
            ColumnType::UInteger,
            ColumnType::UBigInt,
            ColumnType::Float,
            ColumnType::Double,
            ColumnType::Varchar,
            ColumnType::TimestampTz,
        ];
        for col in cols {
            let zz = ZzColumnType::from_column_type(col);
            assert_eq!(ZzColumnType::from_u32(zz as u32).unwrap(), col);
        }
        assert!(ZzColumnType::from_u32(42).is_err());

        assert_eq!(ZzObjective::from_u32(0).unwrap(), Objective::Auto);
        assert_eq!(ZzObjective::from_u32(1).unwrap(), Objective::Bandwidth);
        assert_eq!(ZzObjective::from_objective(Objective::Auto) as u32, 0);
        assert_eq!(ZzObjective::from_objective(Objective::Bandwidth) as u32, 1);
        assert!(ZzObjective::from_u32(2).is_err());
    }

    #[test]
    fn owned_error_sanitizes_and_frees() {
        let raw = ZarrzuelaError::access_denied("Authorization: Bearer secret_tok_12345");
        let mut zz = ZzError::from_zarrzuela(&raw);
        assert_eq!(zz.code, ZzErrorCode::AccessDenied as u32);
        assert!(!zz.message_ptr.is_null());
        assert!(zz.message_len > 0);
        let msg = unsafe {
            let bytes = slice::from_raw_parts(zz.message_ptr.cast::<u8>(), zz.message_len);
            str::from_utf8(bytes).unwrap()
        };
        assert!(!msg.contains("secret_tok_12345"));
        unsafe { zz.free_in_place() };
        assert_eq!(zz.code, ZzErrorCode::Ok as u32);
        assert!(zz.message_ptr.is_null());
        assert_eq!(zz.message_len, 0);
        // Double free after reset must be a safe no-op.
        unsafe { zz.free_in_place() };
    }

    #[test]
    fn abi_header_and_bool_validation() {
        let sz = u32::try_from(size_of::<ZzScanRequest>()).unwrap();
        assert!(validate_abi_header::<ZzScanRequest>(ZARRZUELA_FFI_ABI_VERSION, sz, "ZzScanRequest").is_ok());
        assert!(validate_abi_header::<ZzScanRequest>(99, sz, "ZzScanRequest").is_err());
        assert!(validate_abi_header::<ZzScanRequest>(ZARRZUELA_FFI_ABI_VERSION, sz - 8, "ZzScanRequest").is_err());

        assert!(!validate_bool_u8(0, "flag").unwrap());
        assert!(validate_bool_u8(1, "flag").unwrap());
        assert!(validate_bool_u8(2, "flag").is_err());
    }

    #[test]
    fn string_slice_and_length_validation() {
        // Null + zero length is valid.
        assert_eq!(
            unsafe { validate_string_view(ZzStringView::empty(), "s") }.unwrap(),
            ""
        );
        // Null + non-zero length is rejected.
        assert!(
            unsafe {
                validate_string_view(
                    ZzStringView {
                        ptr: std::ptr::null(),
                        len: 4,
                    },
                    "s",
                )
            }
            .is_err()
        );
        // Invalid UTF-8 rejected.
        let bad = [0xffu8, 0xfeu8];
        assert!(
            unsafe {
                validate_string_view(
                    ZzStringView {
                        ptr: bad.as_ptr().cast::<c_char>(),
                        len: bad.len(),
                    },
                    "s",
                )
            }
            .is_err()
        );
        // Oversized string rejected.
        assert!(
            unsafe {
                validate_string_view(
                    ZzStringView {
                        ptr: bad.as_ptr().cast::<c_char>(),
                        len: MAX_FFI_STRING_BYTES + 1,
                    },
                    "s",
                )
            }
            .is_err()
        );
        // Valid UTF-8 accepted.
        let ok = "collection:era5";
        assert_eq!(
            unsafe {
                validate_string_view(
                    ZzStringView {
                        ptr: ok.as_ptr().cast::<c_char>(),
                        len: ok.len(),
                    },
                    "source",
                )
            }
            .unwrap(),
            ok
        );

        // Slice validation.
        assert_eq!(unsafe { validate_slice_ptr::<u64>(std::ptr::null(), 0, "xs") }.unwrap().len(), 0);
        assert!(unsafe { validate_slice_ptr::<u64>(std::ptr::null(), 1, "xs") }.is_err());
        assert!(checked_mul_len(usize::MAX, 2, "coords").is_err());
        assert!(checked_mul_len(MAX_FFI_SLICE_LEN, 2, "coords").is_err());
        assert_eq!(checked_mul_len(10, 3, "coords").unwrap(), 30);
    }
}
