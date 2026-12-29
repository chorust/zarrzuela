//! Connection-scoped execution report formatter (`zarrzuela_reports()`) exposing
//! all 43 columns defined in `contracts/sql.md#preview-and-completed-results` (T050).

use zarrzuela_core::model::{ColumnType, ExecutionReport, ZarrzuelaError};

use crate::catalog::{ColumnBuilder, ResultTable, write_result_table};
use crate::scan::ConnectionState;
use crate::types::{ZzConnectionHandle, ZzResultTableHandle};

/// Builds the 43-column `zarrzuela_reports()` result table matching `contracts/sql.md`
/// and `test/integration/reports.py` (`EXPECTED_REPORT_COLUMNS`).
///
/// Never adds `measurement_wire_bytes` to the disjoint byte categories; reports it as
/// its own separate overlapping subtotal column.
#[must_use]
pub fn build_reports_table(reports: &[ExecutionReport]) -> ResultTable {
    let mut c_exec_id = ColumnBuilder::new("execution_id", ColumnType::UBigInt, false);
    let mut c_status = ColumnBuilder::new("status", ColumnType::Varchar, false);
    let mut c_asset = ColumnBuilder::new("asset_id", ColumnType::Varchar, true);
    let mut c_strategy = ColumnBuilder::new("strategy", ColumnType::Varchar, true);
    let mut c_versions = ColumnBuilder::new("versions_json", ColumnType::Varchar, false);
    let mut c_err_code = ColumnBuilder::new("error_code", ColumnType::Varchar, true);
    let mut c_requests = ColumnBuilder::new("requests", ColumnType::UBigInt, false);
    let mut c_retries = ColumnBuilder::new("retries", ColumnType::UBigInt, false);
    let mut c_meta_b = ColumnBuilder::new("metadata_bytes", ColumnType::UBigInt, false);
    let mut c_idx_b = ColumnBuilder::new("index_bytes", ColumnType::UBigInt, false);
    let mut c_pay_b = ColumnBuilder::new("payload_bytes", ColumnType::UBigInt, false);
    let mut c_extra_b = ColumnBuilder::new("extra_bytes", ColumnType::UBigInt, false);
    let mut c_fail_b = ColumnBuilder::new("failed_bytes", ColumnType::UBigInt, false);
    let mut c_dec_b = ColumnBuilder::new("decoded_bytes", ColumnType::UBigInt, false);
    let mut c_uniq_dec = ColumnBuilder::new("unique_decodes", ColumnType::UBigInt, false);
    let mut c_peak_b = ColumnBuilder::new("peak_bytes", ColumnType::UBigInt, false);
    let mut c_first_ms = ColumnBuilder::new("first_batch_ms", ColumnType::Double, true);
    let mut c_elapsed_ms = ColumnBuilder::new("elapsed_ms", ColumnType::Double, false);
    let mut c_objective = ColumnBuilder::new("objective", ColumnType::Varchar, false);
    let mut c_profile = ColumnBuilder::new("profile_json", ColumnType::Varchar, false);
    let mut c_decision = ColumnBuilder::new("decision_reason", ColumnType::Varchar, false);
    let mut c_manifest = ColumnBuilder::new("manifest_json", ColumnType::Varchar, true);

    // 5 cache layers × 4 columns = 20 columns.
    let mut c_md_h = ColumnBuilder::new("metadata_hits", ColumnType::UBigInt, false);
    let mut c_md_m = ColumnBuilder::new("metadata_misses", ColumnType::UBigInt, false);
    let mut c_md_r = ColumnBuilder::new("metadata_resident_before", ColumnType::UBigInt, false);
    let mut c_md_e = ColumnBuilder::new("metadata_enabled", ColumnType::Boolean, false);

    let mut c_co_h = ColumnBuilder::new("coordinate_hits", ColumnType::UBigInt, false);
    let mut c_co_m = ColumnBuilder::new("coordinate_misses", ColumnType::UBigInt, false);
    let mut c_co_r = ColumnBuilder::new("coordinate_resident_before", ColumnType::UBigInt, false);
    let mut c_co_e = ColumnBuilder::new("coordinate_enabled", ColumnType::Boolean, false);

    let mut c_ix_h = ColumnBuilder::new("index_hits", ColumnType::UBigInt, false);
    let mut c_ix_m = ColumnBuilder::new("index_misses", ColumnType::UBigInt, false);
    let mut c_ix_r = ColumnBuilder::new("index_resident_before", ColumnType::UBigInt, false);
    let mut c_ix_e = ColumnBuilder::new("index_enabled", ColumnType::Boolean, false);

    let mut c_cp_h = ColumnBuilder::new("compressed_hits", ColumnType::UBigInt, false);
    let mut c_cp_m = ColumnBuilder::new("compressed_misses", ColumnType::UBigInt, false);
    let mut c_cp_r = ColumnBuilder::new("compressed_resident_before", ColumnType::UBigInt, false);
    let mut c_cp_e = ColumnBuilder::new("compressed_enabled", ColumnType::Boolean, false);

    let mut c_dc_h = ColumnBuilder::new("decoded_hits", ColumnType::UBigInt, false);
    let mut c_dc_m = ColumnBuilder::new("decoded_misses", ColumnType::UBigInt, false);
    let mut c_dc_r = ColumnBuilder::new("decoded_resident_before", ColumnType::UBigInt, false);
    let mut c_dc_e = ColumnBuilder::new("decoded_enabled", ColumnType::Boolean, false);

    let mut c_meas_wire = ColumnBuilder::new("measurement_wire_bytes", ColumnType::UBigInt, false);

    for r in reports {
        c_exec_id.push_u64(Some(r.execution_id));
        c_status.push_varchar(Some(r.status.as_str()));
        c_asset.push_varchar(r.asset_id.as_deref());
        c_strategy.push_varchar(r.strategy.as_deref());
        c_versions.push_varchar(Some(&r.versions_json));
        c_err_code.push_varchar(r.error_code.map(|c| c.as_str()));
        c_requests.push_u64(Some(r.requests));
        c_retries.push_u64(Some(r.retries));
        c_meta_b.push_u64(Some(r.metadata_bytes));
        c_idx_b.push_u64(Some(r.index_bytes));
        c_pay_b.push_u64(Some(r.payload_bytes));
        c_extra_b.push_u64(Some(r.extra_bytes));
        c_fail_b.push_u64(Some(r.failed_bytes));
        c_dec_b.push_u64(Some(r.decoded_bytes));
        c_uniq_dec.push_u64(Some(r.unique_decodes));
        c_peak_b.push_u64(Some(r.peak_bytes));
        c_first_ms.push_f64(r.first_batch_ms);
        c_elapsed_ms.push_f64(Some(r.elapsed_ms));
        c_objective.push_varchar(Some(r.objective.as_str()));
        c_profile.push_varchar(Some(&r.profile_json));
        c_decision.push_varchar(Some(&r.decision_reason));
        c_manifest.push_varchar(r.manifest_json.as_deref());

        c_md_h.push_u64(Some(r.cache.metadata.hits));
        c_md_m.push_u64(Some(r.cache.metadata.misses));
        c_md_r.push_u64(Some(r.cache.metadata.resident_before));
        c_md_e.push_bool(r.cache.metadata.enabled);

        c_co_h.push_u64(Some(r.cache.coordinate.hits));
        c_co_m.push_u64(Some(r.cache.coordinate.misses));
        c_co_r.push_u64(Some(r.cache.coordinate.resident_before));
        c_co_e.push_bool(r.cache.coordinate.enabled);

        c_ix_h.push_u64(Some(r.cache.index.hits));
        c_ix_m.push_u64(Some(r.cache.index.misses));
        c_ix_r.push_u64(Some(r.cache.index.resident_before));
        c_ix_e.push_bool(r.cache.index.enabled);

        c_cp_h.push_u64(Some(r.cache.compressed.hits));
        c_cp_m.push_u64(Some(r.cache.compressed.misses));
        c_cp_r.push_u64(Some(r.cache.compressed.resident_before));
        c_cp_e.push_bool(r.cache.compressed.enabled);

        c_dc_h.push_u64(Some(r.cache.decoded.hits));
        c_dc_m.push_u64(Some(r.cache.decoded.misses));
        c_dc_r.push_u64(Some(r.cache.decoded.resident_before));
        c_dc_e.push_bool(r.cache.decoded.enabled);

        c_meas_wire.push_u64(Some(r.measurement_wire_bytes));
    }

    ResultTable::from_columns(
        vec![
            c_exec_id.finish(),
            c_status.finish(),
            c_asset.finish(),
            c_strategy.finish(),
            c_versions.finish(),
            c_err_code.finish(),
            c_requests.finish(),
            c_retries.finish(),
            c_meta_b.finish(),
            c_idx_b.finish(),
            c_pay_b.finish(),
            c_extra_b.finish(),
            c_fail_b.finish(),
            c_dec_b.finish(),
            c_uniq_dec.finish(),
            c_peak_b.finish(),
            c_first_ms.finish(),
            c_elapsed_ms.finish(),
            c_objective.finish(),
            c_profile.finish(),
            c_decision.finish(),
            c_manifest.finish(),
            c_md_h.finish(),
            c_md_m.finish(),
            c_md_r.finish(),
            c_md_e.finish(),
            c_co_h.finish(),
            c_co_m.finish(),
            c_co_r.finish(),
            c_co_e.finish(),
            c_ix_h.finish(),
            c_ix_m.finish(),
            c_ix_r.finish(),
            c_ix_e.finish(),
            c_cp_h.finish(),
            c_cp_m.finish(),
            c_cp_r.finish(),
            c_cp_e.finish(),
            c_dc_h.finish(),
            c_dc_m.finish(),
            c_dc_r.finish(),
            c_dc_e.finish(),
            c_meas_wire.finish(),
        ],
        reports.len(),
    )
}

/// Returns up to 16 most recent terminal reports for `conn`, newest first.
/// Never mutates report history.
///
/// # Safety
/// `conn` and `out_table` must be valid pointers.
pub(crate) unsafe fn reports_query(
    conn: *mut ZzConnectionHandle,
    out_table: *mut *mut ZzResultTableHandle,
) -> Result<u32, ZarrzuelaError> {
    if conn.is_null() {
        return Err(ZarrzuelaError::invalid_selection("connection handle is null"));
    }
    if out_table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_table is null"));
    }
    // SAFETY: caller guarantees `conn` is a live connection handle.
    let state = unsafe { &*conn.cast::<ConnectionState>() };
    let reports = state.snapshot_reports();
    let table = build_reports_table(&reports);
    unsafe { write_result_table(out_table, table) }
}

/// Test-controls-only helper returning the single most recent terminal report for `conn`.
///
/// # Safety
/// `conn` and `out_table` must be valid pointers.
#[cfg(feature = "test-controls")]
pub(crate) unsafe fn test_last_report(
    conn: *mut ZzConnectionHandle,
    out_table: *mut *mut ZzResultTableHandle,
) -> Result<u32, ZarrzuelaError> {
    if conn.is_null() {
        return Err(ZarrzuelaError::invalid_selection("connection handle is null"));
    }
    if out_table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_table is null"));
    }
    // SAFETY: caller guarantees `conn` is a live connection handle.
    let state = unsafe { &*conn.cast::<ConnectionState>() };
    let reports = state.latest_report().into_iter().collect::<Vec<_>>();
    let table = build_reports_table(&reports);
    unsafe { write_result_table(out_table, table) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrzuela_core::model::{CacheStats, ErrorCode, ExecutionStatus, Objective};

    #[test]
    fn reports_table_exposes_all_43_contract_columns_and_preserves_nullability() {
        let rep = ExecutionReport {
            execution_id: 7,
            status: ExecutionStatus::Failed,
            asset_id: None,
            strategy: Some("full_read".to_owned()),
            versions_json: "{}".to_owned(),
            error_code: Some(ErrorCode::Transport),
            requests: 2,
            retries: 1,
            metadata_bytes: 100,
            index_bytes: 0,
            payload_bytes: 0,
            extra_bytes: 0,
            failed_bytes: 50,
            decoded_bytes: 0,
            unique_decodes: 0,
            peak_bytes: 1024,
            first_batch_ms: None,
            elapsed_ms: 12.5,
            objective: Objective::Auto,
            profile_json: "{}".to_owned(),
            decision_reason: "sole_eligible".to_owned(),
            manifest_json: None,
            cache: CacheStats::all_disabled(),
            measurement_wire_bytes: 50,
        };
        let table = build_reports_table(&[rep]);
        assert_eq!(table.row_count(), 1);
        assert_eq!(table.column_count(), 43);
        let names: Vec<&str> = table.columns().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names[0], "execution_id");
        assert_eq!(names[21], "manifest_json");
        assert_eq!(names[42], "measurement_wire_bytes");
        // first_batch_ms and manifest_json and asset_id are NULL -> validity bitsets populated.
        assert!(!table.columns()[2].validity.is_empty());
        assert!(!table.columns()[16].validity.is_empty());
        assert!(!table.columns()[21].validity.is_empty());
    }
}
