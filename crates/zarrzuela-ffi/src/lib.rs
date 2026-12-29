//! Private C ABI bridge exposing `zarrzuela-core` to the DuckDB C++ host extension.

pub mod catalog;
pub mod preview;
pub mod reports;
pub mod scan;
pub mod types;

use crate::types::{
    ZARRZUELA_FFI_ABI_VERSION, ZzAccessPolicy, ZzBatchHandle, ZzBatchView, ZzCancelHandle,
    ZzCatalogRequest, ZzColumnSchema, ZzConnectionHandle, ZzDescriptorHandle, ZzError,
    ZzExecutionHandle, ZzPlanRequest, ZzResultTableHandle, ZzRuntimeHandle, ZzScanRequest,
    ZzStartRequest,
};

/// Returns the compiled private C ABI revision.
#[unsafe(no_mangle)]
pub extern "C" fn zarrzuela_ffi_abi_version() -> u32 {
    ZARRZUELA_FFI_ABI_VERSION
}

/// Releases an owned error message allocated by Rust and resets `err` to `ZZ_OK`.
///
/// # Safety
/// `err` must be null or point to a valid `ZzError` returned by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_error_free(err: *mut ZzError) {
    if err.is_null() {
        return;
    }
    // SAFETY: caller guarantees `err` is valid and owned by this ABI contract.
    unsafe { (*err).free_in_place() };
}

/// Allocates a cooperative cancel token shared across blocking bind/start/preview calls.
#[unsafe(no_mangle)]
pub extern "C" fn zarrzuela_cancel_create() -> *mut ZzCancelHandle {
    std::panic::catch_unwind(scan::cancel_create).unwrap_or(std::ptr::null_mut())
}

/// Triggers cancellation on a cancel handle created by `zarrzuela_cancel_create`.
///
/// # Safety
/// `cancel` must be null or a live handle not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_cancel_trigger(cancel: *mut ZzCancelHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::cancel_trigger(cancel);
    }));
}

/// Frees a cancel handle created by `zarrzuela_cancel_create`.
///
/// # Safety
/// `cancel` must be null or a live handle not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_cancel_free(cancel: *mut ZzCancelHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::cancel_free(cancel);
    }));
}

/// Creates a per-database runtime handle.
///
/// # Safety
/// `out_runtime` and `out_err` must be valid writable pointers (or `out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_runtime_create(
    out_runtime: *mut *mut ZzRuntimeHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::runtime_create(out_runtime)) }
}

/// Destroys a runtime handle created by `zarrzuela_runtime_create`.
///
/// # Safety
/// `runtime` must be null or a live handle not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_runtime_destroy(runtime: *mut ZzRuntimeHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::runtime_destroy(runtime);
    }));
}

/// Creates a per-connection handle owning the last 16 terminal reports.
///
/// # Safety
/// `runtime`, `out_conn`, and `out_err` must be valid pointers (`out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_connection_create(
    runtime: *mut ZzRuntimeHandle,
    out_conn: *mut *mut ZzConnectionHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::connection_create(runtime, out_conn)) }
}

/// Destroys a connection handle and drops its private report history.
///
/// # Safety
/// `conn` must be null or a live handle not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_connection_destroy(conn: *mut ZzConnectionHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::connection_destroy(conn);
    }));
}

/// Binds a scan request without reading measurement payloads.
///
/// # Safety
/// All non-null pointers must remain valid for the duration of this call only;
/// retained inputs are copied into owned Rust storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_bind(
    runtime: *mut ZzRuntimeHandle,
    req: *const ZzScanRequest,
    access: *const ZzAccessPolicy,
    cancel: *mut ZzCancelHandle,
    out_desc: *mut *mut ZzDescriptorHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::scan_bind(runtime, req, access, cancel, out_desc)) }
}

/// Returns the number of output columns in a bound scan descriptor.
///
/// # Safety
/// `desc` must be null or a live descriptor handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_descriptor_column_count(desc: *const ZzDescriptorHandle) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::descriptor_column_count(desc)
    }))
    .unwrap_or(0)
}

/// Retrieves metadata for one output column of a bound descriptor.
///
/// # Safety
/// `desc` and `out_schema` must be valid pointers (`out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_descriptor_column(
    desc: *const ZzDescriptorHandle,
    col_index: usize,
    out_schema: *mut ZzColumnSchema,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::descriptor_column(desc, col_index, out_schema)) }
}

/// Frees a bound scan descriptor.
///
/// # Safety
/// `desc` must be null or a live descriptor handle not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_descriptor_free(desc: *mut ZzDescriptorHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::descriptor_free(desc);
    }));
}

/// Starts an independent scan execution from a bound descriptor.
///
/// # Safety
/// All pointers must be valid for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_start(
    conn: *mut ZzConnectionHandle,
    desc: *const ZzDescriptorHandle,
    start_req: *const ZzStartRequest,
    cancel: *mut ZzCancelHandle,
    out_exec: *mut *mut ZzExecutionHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe {
        scan::catch_u32(out_err, || {
            scan::scan_start(conn, desc, start_req, cancel, out_exec)
        })
    }
}

/// Polls a scan execution for the next leased batch (wait capped at 50 ms).
///
/// # Safety
/// `exec` and `out_batch` must be valid pointers (`out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_next(
    exec: *mut ZzExecutionHandle,
    poll_timeout_ms: u32,
    out_batch: *mut ZzBatchView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_next(out_err, || scan::scan_next(exec, poll_timeout_ms, out_batch)) }
}

/// Releases a leased batch returned by `zarrzuela_scan_next`.
///
/// # Safety
/// `lease` must be null or returned by `zarrzuela_scan_next` for `exec` and released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_release_batch(
    exec: *mut ZzExecutionHandle,
    lease: *mut ZzBatchHandle,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::scan_release_batch(exec, lease);
    }));
}

/// Cooperatively cancels a scan execution (idempotent, lock-free relative to `next`).
///
/// # Safety
/// `exec` must be null or a live execution handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_cancel(exec: *mut ZzExecutionHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::scan_cancel(exec);
    }));
}

/// Closes a scan execution, finalizes its terminal report on the owning connection,
/// and frees the handle.
///
/// # Safety
/// `exec` must be null or a live execution handle not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_scan_close(exec: *mut ZzExecutionHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        scan::scan_close(exec);
    }));
}

/// Queries the local or embedded STAC 1.1 catalog (T028).
///
/// # Safety
/// All non-null pointers must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_catalog_query(
    runtime: *mut ZzRuntimeHandle,
    req: *const ZzCatalogRequest,
    out_table: *mut *mut ZzResultTableHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || catalog::catalog_query(runtime, req, out_table)) }
}

/// Preview planner query (T049).
///
/// # Safety
/// All non-null pointers must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_plan_query(
    runtime: *mut ZzRuntimeHandle,
    req: *const ZzPlanRequest,
    cancel: *mut ZzCancelHandle,
    out_table: *mut *mut ZzResultTableHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || preview::plan_query(runtime, req, cancel, out_table)) }
}

/// Connection-local reports query (T050).
///
/// # Safety
/// All non-null pointers must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_reports_query(
    conn: *mut ZzConnectionHandle,
    out_table: *mut *mut ZzResultTableHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || reports::reports_query(conn, out_table)) }
}

/// Returns the number of columns in a result table handle.
///
/// # Safety
/// `table` must be null or a live `ZzResultTableHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_table_column_count(table: *const ZzResultTableHandle) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        catalog::table_column_count(table)
    }))
    .unwrap_or(0)
}

/// Retrieves column schema metadata from a result table handle.
///
/// # Safety
/// `table` and `out_schema` must be valid pointers (`out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_table_column(
    table: *const ZzResultTableHandle,
    col_index: usize,
    out_schema: *mut ZzColumnSchema,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || catalog::table_column(table, col_index, out_schema)) }
}

/// Returns the number of rows in a result table handle.
///
/// # Safety
/// `table` must be null or a live `ZzResultTableHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_table_row_count(table: *const ZzResultTableHandle) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        catalog::table_row_count(table)
    }))
    .unwrap_or(0)
}

/// Returns a borrowed columnar view over the entire result table (`lease == NULL`).
///
/// # Safety
/// `table` and `out_batch` must be valid pointers (`out_err` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_table_batch(
    table: *const ZzResultTableHandle,
    out_batch: *mut ZzBatchView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || catalog::table_batch(table, out_batch)) }
}

/// Frees a result table handle returned by catalog, plan, or reports queries.
///
/// # Safety
/// `table` must be null or a live handle not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_table_free(table: *mut ZzResultTableHandle) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        catalog::table_free(table);
    }));
}

// --- Test-controls-only exports (never compiled into release builds) ---

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_set_gcs_endpoint_ffi(
    runtime: *mut ZzRuntimeHandle,
    endpoint_url: crate::types::ZzStringView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::test_set_gcs_endpoint(runtime, endpoint_url)) }
}

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_set_scope_ffi(
    runtime: *mut ZzRuntimeHandle,
    kind: crate::types::ZzStringView,
    principal: crate::types::ZzStringView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::test_set_scope(runtime, kind, principal)) }
}

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_revoke_scope_ffi(
    runtime: *mut ZzRuntimeHandle,
    kind: crate::types::ZzStringView,
    principal: crate::types::ZzStringView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::test_revoke_scope(runtime, kind, principal)) }
}

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_set_adc_endpoint_ffi(
    runtime: *mut ZzRuntimeHandle,
    token_url: crate::types::ZzStringView,
    gcs_url: crate::types::ZzStringView,
    out_err: *mut ZzError,
) -> u32 {
    unsafe {
        scan::catch_u32(out_err, || {
            scan::test_set_adc_endpoint(runtime, token_url, gcs_url)
        })
    }
}

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_run_adc_matrix_ffi(
    runtime: *mut ZzRuntimeHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || scan::test_run_adc_matrix(runtime)) }
}

#[cfg(feature = "test-controls")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zarrzuela_test_last_report_ffi(
    conn: *mut ZzConnectionHandle,
    out_table: *mut *mut ZzResultTableHandle,
    out_err: *mut ZzError,
) -> u32 {
    unsafe { scan::catch_u32(out_err, || reports::test_last_report(conn, out_table)) }
}
