//! Offline STAC 1.1 catalog listing (`zarrzuela_catalog`) and reusable columnar
//! [`ResultTable`] storage backing `zarrzuela_catalog`, `zarrzuela_plan`, and
//! `zarrzuela_reports` over the private C ABI.

use std::ffi::c_char;

use zarrzuela_core::catalog::{Catalog, CatalogRow};
use zarrzuela_core::model::{ColumnType, ZarrzuelaError};

use crate::types::{
    ZARRZUELA_FFI_ABI_VERSION, ZzBatchView, ZzCatalogRequest, ZzColumnBuffer, ZzColumnSchema,
    ZzColumnType, ZzErrorCode, ZzResultTableHandle, ZzRuntimeHandle, ZzStringView,
    validate_abi_header, validate_bool_u8, validate_string_view,
};
use crate::scan::parse_access_policy;

/// Builder for a single typed column inside a [`ResultTable`].
pub struct ColumnBuilder {
    name: String,
    col_type: ColumnType,
    nullable: bool,
    row_count: usize,
    data: Vec<u8>,
    string_offsets: Vec<u64>,
    validity_bits: Vec<bool>,
}

impl ColumnBuilder {
    #[must_use]
    pub fn new(name: impl Into<String>, col_type: ColumnType, nullable: bool) -> Self {
        let string_offsets = if col_type == ColumnType::Varchar {
            vec![0_u64]
        } else {
            Vec::new()
        };
        Self {
            name: name.into(),
            col_type,
            nullable,
            row_count: 0,
            data: Vec::new(),
            string_offsets,
            validity_bits: Vec::new(),
        }
    }

    pub fn push_varchar(&mut self, value: Option<&str>) {
        debug_assert_eq!(self.col_type, ColumnType::Varchar);
        if let Some(s) = value {
            self.data.extend_from_slice(s.as_bytes());
            self.validity_bits.push(true);
        } else {
            self.validity_bits.push(false);
        }
        self.string_offsets.push(self.data.len() as u64);
        self.row_count += 1;
    }

    pub fn push_bool(&mut self, value: bool) {
        debug_assert_eq!(self.col_type, ColumnType::Boolean);
        self.data.push(u8::from(value));
        self.validity_bits.push(true);
        self.row_count += 1;
    }

    pub fn push_u64(&mut self, value: Option<u64>) {
        debug_assert_eq!(self.col_type, ColumnType::UBigInt);
        match value {
            Some(v) => {
                self.data.extend_from_slice(&v.to_le_bytes());
                self.validity_bits.push(true);
            }
            None => {
                self.data.extend_from_slice(&0_u64.to_le_bytes());
                self.validity_bits.push(false);
            }
        }
        self.row_count += 1;
    }

    pub fn push_f64(&mut self, value: Option<f64>) {
        debug_assert_eq!(self.col_type, ColumnType::Double);
        match value {
            Some(v) => {
                self.data.extend_from_slice(&v.to_le_bytes());
                self.validity_bits.push(true);
            }
            None => {
                self.data.extend_from_slice(&0.0_f64.to_le_bytes());
                self.validity_bits.push(false);
            }
        }
        self.row_count += 1;
    }

    #[must_use]
    pub fn finish(self) -> TableColumn {
        let all_valid = self.validity_bits.iter().all(|&v| v);
        let validity = if all_valid {
            Vec::new()
        } else {
            let byte_len = self.validity_bits.len().div_ceil(8);
            let mut bits = vec![0_u8; byte_len];
            for (idx, &is_valid) in self.validity_bits.iter().enumerate() {
                if is_valid {
                    bits[idx / 8] |= 1_u8 << (idx % 8);
                }
            }
            bits
        };
        TableColumn {
            name: self.name,
            col_type: self.col_type,
            nullable: self.nullable,
            row_count: self.row_count,
            data: self.data,
            string_offsets: self.string_offsets,
            validity,
        }
    }
}

/// Owned immutable column buffer backing a [`ResultTable`].
pub struct TableColumn {
    pub name: String,
    pub col_type: ColumnType,
    pub nullable: bool,
    pub row_count: usize,
    pub data: Vec<u8>,
    pub string_offsets: Vec<u64>,
    pub validity: Vec<u8>,
}

/// Owned columnar result table exposed as `ZzResultTableHandle` across the C ABI.
pub struct ResultTable {
    columns: Vec<TableColumn>,
    ffi_columns: Vec<ZzColumnBuffer>,
    row_count: usize,
}

impl ResultTable {
    #[must_use]
    pub fn from_columns(columns: Vec<TableColumn>, row_count: usize) -> Self {
        let mut ffi_columns = Vec::with_capacity(columns.len());
        for (idx, col) in columns.iter().enumerate() {
            debug_assert_eq!(col.row_count, row_count);
            ffi_columns.push(ZzColumnBuffer {
                col_type: ZzColumnType::from_column_type(col.col_type) as u32,
                col_index: u32::try_from(idx).unwrap_or(u32::MAX),
                row_count: col.row_count,
                data_ptr: if col.data.is_empty() {
                    std::ptr::null()
                } else {
                    col.data.as_ptr()
                },
                data_len: col.data.len(),
                string_offsets_ptr: if col.string_offsets.is_empty() {
                    std::ptr::null()
                } else {
                    col.string_offsets.as_ptr()
                },
                string_offsets_len: col.string_offsets.len(),
                validity_ptr: if col.validity.is_empty() {
                    std::ptr::null()
                } else {
                    col.validity.as_ptr()
                },
                validity_len: col.validity.len(),
            });
        }
        Self {
            columns,
            ffi_columns,
            row_count,
        }
    }

    #[must_use]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_count
    }

    #[must_use]
    pub fn column_schema(&self, col_index: usize) -> Option<ZzColumnSchema> {
        let col = self.columns.get(col_index)?;
        Some(ZzColumnSchema {
            col_type: ZzColumnType::from_column_type(col.col_type) as u32,
            nullable: u8::from(col.nullable),
            reserved0: [0; 3],
            name: ZzStringView {
                ptr: col.name.as_ptr().cast::<c_char>(),
                len: col.name.len(),
            },
        })
    }

    #[must_use]
    pub fn as_batch_view(&self) -> ZzBatchView {
        ZzBatchView {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzBatchView>()).unwrap_or(0),
            lease: std::ptr::null_mut(),
            row_count: self.row_count,
            columns: if self.ffi_columns.is_empty() {
                std::ptr::null()
            } else {
                self.ffi_columns.as_ptr()
            },
            columns_len: self.ffi_columns.len(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub fn columns(&self) -> &[TableColumn] {
        &self.columns
    }
}

/// Converts a boxed [`ResultTable`] into an opaque handle written to `out_table`.
///
/// # Safety
/// `out_table` must be non-null and writable.
pub(crate) unsafe fn write_result_table(
    out_table: *mut *mut ZzResultTableHandle,
    table: ResultTable,
) -> Result<u32, ZarrzuelaError> {
    if out_table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_table is null"));
    }
    let boxed = Box::new(table);
    // SAFETY: caller guarantees `out_table` is writable.
    unsafe {
        *out_table = Box::into_raw(boxed).cast::<ZzResultTableHandle>();
    }
    Ok(ZzErrorCode::Ok as u32)
}

/// Builds the 8-column `VARCHAR` result table matching `contracts/sql.md#discovery`.
#[must_use]
pub fn build_catalog_table(rows: &[CatalogRow]) -> ResultTable {
    let mut c_collection = ColumnBuilder::new("collection_id", ColumnType::Varchar, false);
    let mut c_title = ColumnBuilder::new("title", ColumnType::Varchar, false);
    let mut c_desc = ColumnBuilder::new("description", ColumnType::Varchar, false);
    let mut c_asset = ColumnBuilder::new("asset_id", ColumnType::Varchar, false);
    let mut c_href = ColumnBuilder::new("href", ColumnType::Varchar, false);
    let mut c_media = ColumnBuilder::new("media_type", ColumnType::Varchar, false);
    let mut c_access = ColumnBuilder::new("access_description", ColumnType::Varchar, false);
    let mut c_extent = ColumnBuilder::new("extent_json", ColumnType::Varchar, false);

    for row in rows {
        c_collection.push_varchar(Some(&row.collection_id));
        c_title.push_varchar(Some(&row.title));
        c_desc.push_varchar(Some(&row.description));
        c_asset.push_varchar(Some(&row.asset_id));
        c_href.push_varchar(Some(&row.href));
        c_media.push_varchar(Some(&row.media_type));
        c_access.push_varchar(Some(&row.access_description));
        c_extent.push_varchar(Some(&row.extent_json));
    }

    ResultTable::from_columns(
        vec![
            c_collection.finish(),
            c_title.finish(),
            c_desc.finish(),
            c_asset.finish(),
            c_href.finish(),
            c_media.finish(),
            c_access.finish(),
            c_extent.finish(),
        ],
        rows.len(),
    )
}

/// Executes an offline catalog query (embedded or local override) with zero remote opens.
///
/// # Safety
/// All non-null pointers must remain valid for the duration of the call.
pub(crate) unsafe fn catalog_query(
    runtime: *mut ZzRuntimeHandle,
    req_ptr: *const ZzCatalogRequest,
    out_table: *mut *mut ZzResultTableHandle,
) -> Result<u32, ZarrzuelaError> {
    if runtime.is_null() {
        return Err(ZarrzuelaError::invalid_selection("runtime handle is null"));
    }
    if req_ptr.is_null() {
        return Err(ZarrzuelaError::invalid_selection(
            "catalog request pointer is null",
        ));
    }
    if out_table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_table is null"));
    }
    // SAFETY: non-null checked; caller provides a valid `ZzCatalogRequest`.
    let req = unsafe { &*req_ptr };
    validate_abi_header::<ZzCatalogRequest>(
        req.abi_version,
        req.struct_size,
        "ZzCatalogRequest",
    )?;
    let has_catalog = validate_bool_u8(req.has_catalog, "has_catalog")?;
    let access = unsafe { parse_access_policy(&req.access)? };

    let catalog = if has_catalog {
        let raw_path = unsafe { validate_string_view(req.catalog, "catalog")? };
        if raw_path.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "catalog path must not be empty",
            ));
        }
        access.check_local_path(raw_path, false, "catalog")?;
        Catalog::load_local(raw_path)?
    } else {
        // Embedded catalog performs zero host filesystem or network I/O.
        Catalog::load_embedded()?
    };

    let table = build_catalog_table(&catalog.list_rows());
    unsafe { write_result_table(out_table, table) }
}

// --- Table inspection helpers called from lib.rs ---

pub(crate) unsafe fn table_column_count(table: *const ZzResultTableHandle) -> usize {
    if table.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `table` is a live handle.
    let state = unsafe { &*table.cast::<ResultTable>() };
    state.column_count()
}

pub(crate) unsafe fn table_column(
    table: *const ZzResultTableHandle,
    col_index: usize,
    out_schema: *mut ZzColumnSchema,
) -> Result<u32, ZarrzuelaError> {
    if table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("table handle is null"));
    }
    if out_schema.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_schema is null"));
    }
    let state = unsafe { &*table.cast::<ResultTable>() };
    let Some(schema) = state.column_schema(col_index) else {
        return Err(ZarrzuelaError::invalid_selection(format!(
            "table column index {col_index} out of range (len {})",
            state.column_count()
        )));
    };
    unsafe {
        *out_schema = schema;
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn table_row_count(table: *const ZzResultTableHandle) -> usize {
    if table.is_null() {
        return 0;
    }
    let state = unsafe { &*table.cast::<ResultTable>() };
    state.row_count()
}

pub(crate) unsafe fn table_batch(
    table: *const ZzResultTableHandle,
    out_batch: *mut ZzBatchView,
) -> Result<u32, ZarrzuelaError> {
    if table.is_null() {
        return Err(ZarrzuelaError::invalid_selection("table handle is null"));
    }
    if out_batch.is_null() {
        return Err(ZarrzuelaError::invalid_selection("out_batch is null"));
    }
    let state = unsafe { &*table.cast::<ResultTable>() };
    unsafe {
        *out_batch = state.as_batch_view();
    }
    Ok(ZzErrorCode::Ok as u32)
}

pub(crate) unsafe fn table_free(table: *mut ZzResultTableHandle) {
    if table.is_null() {
        return;
    }
    // SAFETY: pointer originated from `Box::into_raw` in `write_result_table`.
    let _ = unsafe { Box::from_raw(table.cast::<ResultTable>()) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ZzAccessPolicy;
    use crate::{
        zarrzuela_catalog_query, zarrzuela_error_free, zarrzuela_runtime_create,
        zarrzuela_runtime_destroy, zarrzuela_table_batch, zarrzuela_table_column,
        zarrzuela_table_column_count, zarrzuela_table_free, zarrzuela_table_row_count,
    };
    use std::path::PathBuf;

    fn sv(s: &str) -> ZzStringView {
        ZzStringView {
            ptr: s.as_ptr().cast::<c_char>(),
            len: s.len(),
        }
    }

    fn policy(external: bool, local: bool) -> ZzAccessPolicy {
        ZzAccessPolicy {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzAccessPolicy>()).unwrap(),
            enable_external_access: u8::from(external),
            allow_local_filesystem: u8::from(local),
            allow_gcs: 0,
            reserved0: [0; 5],
            allowed_paths: std::ptr::null(),
            allowed_paths_len: 0,
            allowed_directories: std::ptr::null(),
            allowed_directories_len: 0,
            access_epoch: 1,
        }
    }

    fn catalog_req(path: Option<&str>, access: ZzAccessPolicy) -> ZzCatalogRequest {
        ZzCatalogRequest {
            abi_version: ZARRZUELA_FFI_ABI_VERSION,
            struct_size: u32::try_from(std::mem::size_of::<ZzCatalogRequest>()).unwrap(),
            has_catalog: u8::from(path.is_some()),
            reserved0: [0; 7],
            catalog: path.map_or_else(ZzStringView::empty, sv),
            access,
        }
    }

    #[test]
    fn embedded_catalog_works_without_external_access_and_local_override_enforces_policy() {
        unsafe {
            let mut err = crate::types::ZzError::empty();
            let mut rt: *mut ZzRuntimeHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_runtime_create(&mut rt, &mut err), 0);

            // Embedded works even with external access completely disabled.
            let req = catalog_req(None, policy(false, false));
            let mut tbl: *mut ZzResultTableHandle = std::ptr::null_mut();
            assert_eq!(zarrzuela_catalog_query(rt, &req, &mut tbl, &mut err), 0);
            assert_eq!(zarrzuela_table_column_count(tbl), 8);
            assert_eq!(zarrzuela_table_row_count(tbl), 2);
            let mut col = ZzColumnSchema {
                col_type: 0,
                nullable: 0,
                reserved0: [0; 3],
                name: ZzStringView::empty(),
            };
            assert_eq!(zarrzuela_table_column(tbl, 0, &mut col, &mut err), 0);
            assert_eq!(col.col_type, ZzColumnType::Varchar as u32);
            let mut view = std::mem::zeroed::<ZzBatchView>();
            assert_eq!(zarrzuela_table_batch(tbl, &mut view, &mut err), 0);
            assert_eq!(view.row_count, 2);
            assert_eq!(view.columns_len, 8);
            assert!(view.lease.is_null());
            zarrzuela_table_free(tbl);

            // Local override denied when external access is disabled.
            let local_cat = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../test/fixtures/catalogs/valid/catalog.json");
            let denied_req = catalog_req(local_cat.to_str(), policy(false, false));
            let mut tbl2: *mut ZzResultTableHandle = std::ptr::null_mut();
            assert_eq!(
                zarrzuela_catalog_query(rt, &denied_req, &mut tbl2, &mut err),
                ZzErrorCode::AccessDenied as u32
            );
            assert!(tbl2.is_null());
            zarrzuela_error_free(&mut err);

            // Local override allowed when external access & local fs enabled.
            let ok_req = catalog_req(local_cat.to_str(), policy(true, true));
            assert_eq!(zarrzuela_catalog_query(rt, &ok_req, &mut tbl2, &mut err), 0);
            assert_eq!(zarrzuela_table_row_count(tbl2), 2);
            zarrzuela_table_free(tbl2);

            zarrzuela_runtime_destroy(rt);
        }
    }
}
