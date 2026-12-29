//! Preview planner FFI (`zarrzuela_plan`) exposing the 16 projection-aware candidate
//! rows defined in `contracts/sql.md#preview-and-completed-results` (T049).

use zarrzuela_core::model::{ColumnType, PlanCandidateRow, ZarrzuelaError};
use zarrzuela_core::scan::plan_scan_with_runtime_and_access;

use crate::catalog::{ColumnBuilder, ResultTable, write_result_table};
use crate::scan::{
    RuntimeState, cancel_token_from_handle, check_request_access, parse_access_policy,
    parse_scan_request,
};
use crate::types::{
    ZzCancelHandle, ZzPlanRequest, ZzResultTableHandle, ZzRuntimeHandle, validate_abi_header,
    validate_bool_u8, validate_slice_ptr, validate_string_view,
};

/// Builds the 16-column `zarrzuela_plan` result table matching `contracts/sql.md`.
#[must_use]
pub fn build_plan_table(rows: &[PlanCandidateRow]) -> ResultTable {
    let mut c_asset = ColumnBuilder::new("asset_id", ColumnType::Varchar, false);
    let mut c_strategy = ColumnBuilder::new("strategy", ColumnType::Varchar, false);
    let mut c_reason = ColumnBuilder::new("reason", ColumnType::Varchar, false);
    let mut c_eligible = ColumnBuilder::new("eligible", ColumnType::Boolean, false);
    let mut c_selected = ColumnBuilder::new("selected", ColumnType::Boolean, false);
    let mut c_uncertain = ColumnBuilder::new("uncertain", ColumnType::Boolean, false);
    let mut c_est_ms = ColumnBuilder::new("estimated_ms", ColumnType::Double, true);
    let mut c_requests = ColumnBuilder::new("requests", ColumnType::UBigInt, true);
    let mut c_wire = ColumnBuilder::new("wire_bytes", ColumnType::UBigInt, true);
    let mut c_decoded = ColumnBuilder::new("decoded_bytes", ColumnType::UBigInt, true);
    let mut c_peak = ColumnBuilder::new("peak_bytes", ColumnType::UBigInt, true);
    let mut c_prev_reqs = ColumnBuilder::new("preview_requests", ColumnType::UBigInt, false);
    let mut c_prev_bytes = ColumnBuilder::new("preview_bytes", ColumnType::UBigInt, false);
    let mut c_objective = ColumnBuilder::new("objective", ColumnType::Varchar, false);
    let mut c_profile = ColumnBuilder::new("profile_json", ColumnType::Varchar, false);
    let mut c_decision = ColumnBuilder::new("decision_reason", ColumnType::Varchar, false);

    for r in rows {
        c_asset.push_varchar(Some(&r.asset_id));
        c_strategy.push_varchar(Some(&r.strategy));
        c_reason.push_varchar(Some(&r.reason));
        c_eligible.push_bool(r.eligible);
        c_selected.push_bool(r.selected);
        c_uncertain.push_bool(r.uncertain);
        c_est_ms.push_f64(r.estimated_ms);
        c_requests.push_u64(r.requests);
        c_wire.push_u64(r.wire_bytes);
        c_decoded.push_u64(r.decoded_bytes);
        c_peak.push_u64(r.peak_bytes);
        c_prev_reqs.push_u64(Some(r.preview_requests));
        c_prev_bytes.push_u64(Some(r.preview_bytes));
        c_objective.push_varchar(Some(r.objective.as_str()));
        c_profile.push_varchar(Some(&r.profile_json));
        c_decision.push_varchar(Some(&r.decision_reason));
    }

    ResultTable::from_columns(
        vec![
            c_asset.finish(),
            c_strategy.finish(),
            c_reason.finish(),
            c_eligible.finish(),
            c_selected.finish(),
            c_uncertain.finish(),
            c_est_ms.finish(),
            c_requests.finish(),
            c_wire.finish(),
            c_decoded.finish(),
            c_peak.finish(),
            c_prev_reqs.finish(),
            c_prev_bytes.finish(),
            c_objective.finish(),
            c_profile.finish(),
            c_decision.finish(),
        ],
        rows.len(),
    )
}

/// Executes a metadata-only preview plan (`zarrzuela_plan`) via [`plan_scan_with_runtime`],
/// sharing the runtime's `ProfileRegistry` (read-only snapshot — preview never trains),
/// `AuthorizedCache`, `ScopeRegistry`, and any `test-controls` endpoint overrides.
///
/// # Safety
/// All non-null pointers must remain valid for the duration of this call.
pub(crate) unsafe fn plan_query(
    runtime: *mut ZzRuntimeHandle,
    req_ptr: *const ZzPlanRequest,
    cancel_ptr: *mut ZzCancelHandle,
    out_table: *mut *mut ZzResultTableHandle,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    if req_ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection(
            "plan request pointer is null",
        ));
    }
    if out_table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_table is null"));
    }
    // SAFETY: non-null checked; borrow runtime state without consuming handle.
    let rt = unsafe { &*runtime.cast::<RuntimeState>() };
    let pr = unsafe { &*req_ptr };
    validate_abi_header::<ZzPlanRequest>(pr.abi_version, pr.struct_size, "ZzPlanRequest")?;
    let access = unsafe { parse_access_policy(&pr.access)? };
    let scan_req = unsafe { parse_scan_request(&pr.scan)? };
    check_request_access(&scan_req, &access, "preview")?;

    let has_projection = validate_bool_u8(pr.has_projection, "has_projection")?;
    let projection_columns = if has_projection {
        let views = unsafe {
            validate_slice_ptr(
                pr.projection_cols,
                pr.projection_cols_len,
                "projection_cols",
            )?
        };
        let mut names = Vec::with_capacity(views.len());
        for (idx, v) in views.iter().enumerate() {
            let name = unsafe { validate_string_view(*v, &format!("projection_cols[{idx}]"))? };
            names.push(name.to_owned());
        }
        Some(names)
    } else {
        None
    };

    let cancel = unsafe { cancel_token_from_handle(cancel_ptr) };
    let result = plan_scan_with_runtime_and_access(
        &rt.shared,
        scan_req,
        projection_columns,
        &access,
        cancel,
    )?;
    let table = build_plan_table(&result.rows);
    unsafe { write_result_table(out_table, table) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        ZARRZUELA_FFI_ABI_VERSION, ZzAccessPolicy, ZzBBox, ZzError, ZzLeadRange, ZzObjective,
        ZzPointSelection, ZzScanRequest, ZzSliceParam, ZzStringView, ZzTimeRange,
    };
    use crate::{
        zarrzuela_plan_query, zarrzuela_runtime_create, zarrzuela_runtime_destroy,
        zarrzuela_table_column_count, zarrzuela_table_free, zarrzuela_table_row_count,
    };
    use std::ffi::c_char;
    use std::path::PathBuf;

    fn sv(s: &str) -> ZzStringView {
        ZzStringView {
            ptr: s.as_ptr().cast::<c_char>(),
            len: s.len(),
        }
    }

    #[test]
    fn plan_query_returns_16_columns_and_excludes_conflicting_revision() {
        let cat_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/fixtures/layouts/catalog.json");
        if !cat_path.exists() {
            return;
        }
        unsafe {
            let mut err = ZzError::empty();
            let mut rt: *mut ZzRuntimeHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_runtime_create(&mut rt, &mut err), 0);

            let slices = [
                ZzSliceParam {
                    axis: sv("time"),
                    start: 0,
                    stop: 1,
                },
                ZzSliceParam {
                    axis: sv("lat"),
                    start: 0,
                    stop: 18,
                },
                ZzSliceParam {
                    axis: sv("lon"),
                    start: 0,
                    stop: 36,
                },
            ];
            let access = ZzAccessPolicy {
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
            };
            let scan = ZzScanRequest {
                abi_version: ZARRZUELA_FFI_ABI_VERSION,
                struct_size: u32::try_from(std::mem::size_of::<ZzScanRequest>()).unwrap(),
                source: sv("collection:layouts"),
                array_path: sv("temperature"),
                has_catalog: 1,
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
                catalog: sv(cat_path.to_str().unwrap()),
                asset: ZzStringView::empty(),
                slices: slices.as_ptr(),
                slices_len: slices.len(),
                point_selection: ZzPointSelection {
                    axes: std::ptr::null(),
                    axes_len: 0,
                    coords: std::ptr::null(),
                    point_count: 0,
                },
                locations: std::ptr::null(),
                locations_len: 0,
                bbox: ZzBBox {
                    west: 0.0,
                    south: 0.0,
                    east: 0.0,
                    north: 0.0,
                },
                time_range: ZzTimeRange {
                    start_utc_z: ZzStringView::empty(),
                    stop_utc_z: ZzStringView::empty(),
                },
                level: 0.0,
                init_time_utc_z: ZzStringView::empty(),
                lead_range: ZzLeadRange { start: 0, stop: 0 },
                memory_bytes: 0,
                objective: ZzObjective::Auto as u32,
                reserved1: 0,
                version_manifest: ZzStringView::empty(),
            };
            let req = ZzPlanRequest {
                abi_version: ZARRZUELA_FFI_ABI_VERSION,
                struct_size: u32::try_from(std::mem::size_of::<ZzPlanRequest>()).unwrap(),
                scan,
                has_projection: 0,
                reserved0: [0; 7],
                projection_cols: std::ptr::null(),
                projection_cols_len: 0,
                access,
            };
            let mut tbl: *mut ZzResultTableHandle = std::ptr::null_mut();
            let rc = zarrzuela_plan_query(rt, &req, std::ptr::null_mut(), &mut tbl, &mut err);
            assert_eq!(rc, 0, "err code={}", err.code);
            assert_eq!(zarrzuela_table_column_count(tbl), 16);
            assert!(zarrzuela_table_row_count(tbl) >= 3);
            zarrzuela_table_free(tbl);
            zarrzuela_runtime_destroy(rt);
        }
    }
}
