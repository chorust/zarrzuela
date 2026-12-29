#ifndef ZARRZUELA_FFI_H
#define ZARRZUELA_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Private versioned C ABI between the DuckDB C++17 host and libzarrzuela_ffi.a.
 * All structs use fixed-width integers, explicit padding, and abi_version /
 * struct_size headers validated on both sides. No C++ exception or Rust panic
 * may cross this boundary. */

#define ZARRZUELA_FFI_ABI_VERSION UINT32_C(2)

/* Opaque handle types owned behind the Rust boundary. */
typedef struct ZzRuntimeHandle ZzRuntimeHandle;
typedef struct ZzConnectionHandle ZzConnectionHandle;
typedef struct ZzDescriptorHandle ZzDescriptorHandle;
typedef struct ZzExecutionHandle ZzExecutionHandle;
typedef struct ZzBatchHandle ZzBatchHandle;
typedef struct ZzResultTableHandle ZzResultTableHandle;
typedef struct ZzCancelHandle ZzCancelHandle;

/* Error codes matching zarrzuela_core::model::ErrorCode. */
typedef enum ZzErrorCode {
    ZZ_OK = 0,
    ZZ_ERR_INVALID_SELECTION = 1,
    ZZ_ERR_UNKNOWN_SOURCE = 2,
    ZZ_ERR_UNSUPPORTED_LAYOUT = 3,
    ZZ_ERR_UNAVAILABLE = 4,
    ZZ_ERR_ACCESS_DENIED = 5,
    ZZ_ERR_SOURCE_CHANGED = 6,
    ZZ_ERR_CORRUPT_DATA = 7,
    ZZ_ERR_TRANSPORT = 8,
    ZZ_ERR_BUDGET_EXCEEDED = 9,
    ZZ_ERR_CANCELLED = 10,
    ZZ_ERR_PIN_REQUIRED = 11,
    ZZ_ERR_INVALID_MANIFEST = 12
} ZzErrorCode;

/* Optimization objectives matching zarrzuela_core::model::Objective. */
typedef enum ZzObjective {
    ZZ_OBJECTIVE_AUTO = 0,
    ZZ_OBJECTIVE_BANDWIDTH = 1
} ZzObjective;

/* Output column types matching zarrzuela_core::model::ColumnType. */
typedef enum ZzColumnType {
    ZZ_COL_BOOLEAN = 0,
    ZZ_COL_TINYINT = 1,
    ZZ_COL_SMALLINT = 2,
    ZZ_COL_INTEGER = 3,
    ZZ_COL_BIGINT = 4,
    ZZ_COL_UTINYINT = 5,
    ZZ_COL_USMALLINT = 6,
    ZZ_COL_UINTEGER = 7,
    ZZ_COL_UBIGINT = 8,
    ZZ_COL_FLOAT = 9,
    ZZ_COL_DOUBLE = 10,
    ZZ_COL_VARCHAR = 11,
    ZZ_COL_TIMESTAMPTZ = 12
} ZzColumnType;

/* Poll outcome returned by zarrzuela_scan_next. */
typedef enum ZzNextStatus {
    ZZ_NEXT_BATCH = 0,
    ZZ_NEXT_PENDING = 1,
    ZZ_NEXT_EXHAUSTED = 2,
    ZZ_NEXT_ERROR = 3
} ZzNextStatus;

/* Owned sanitized error record. Release non-null messages via zarrzuela_error_free. */
typedef struct ZzError {
    uint32_t code;
    uint32_t reserved0;
    const char *message_ptr;
    size_t message_len;
} ZzError;

/* Borrowed UTF-8 byte slice (ptr may be NULL only when len == 0). */
typedef struct ZzStringView {
    const char *ptr;
    size_t len;
} ZzStringView;

/* Zero-based half-open slice selector [start, stop) for one named axis. */
typedef struct ZzSliceParam {
    ZzStringView axis;
    int64_t start;
    int64_t stop;
} ZzSliceParam;

/* Ordered point index tuples over distinct axes.
 * coords points to a flat row-major array of length (point_count * axes_len). */
typedef struct ZzPointSelection {
    const ZzStringView *axes;
    size_t axes_len;
    const int64_t *coords;
    size_t point_count;
} ZzPointSelection;

/* Longitude-first coordinate pair in degrees. */
typedef struct ZzLonLat {
    double lon;
    double lat;
} ZzLonLat;

/* Geographic bounding box [west, south, east, north]. */
typedef struct ZzBBox {
    double west;
    double south;
    double east;
    double north;
} ZzBBox;

/* Half-open UTC timestamp range [start, stop) with trailing 'Z'. */
typedef struct ZzTimeRange {
    ZzStringView start_utc_z;
    ZzStringView stop_utc_z;
} ZzTimeRange;

/* Half-open integer forecast lead-hour range [start, stop). */
typedef struct ZzLeadRange {
    int64_t start;
    int64_t stop;
} ZzLeadRange;

/* Effective host access policy checked at both bind and execution. */
typedef struct ZzAccessPolicy {
    uint32_t abi_version;
    uint32_t struct_size;
    uint8_t enable_external_access;
    uint8_t allow_local_filesystem;
    uint8_t allow_gcs;
    uint8_t reserved0[5];
    const ZzStringView *allowed_paths;
    size_t allowed_paths_len;
    const ZzStringView *allowed_directories;
    size_t allowed_directories_len;
    uint64_t access_epoch;
} ZzAccessPolicy;

/* Request envelope passed to zarrzuela_scan_bind and nested inside ZzPlanRequest. */
typedef struct ZzScanRequest {
    uint32_t abi_version;
    uint32_t struct_size;
    ZzStringView source;
    ZzStringView array_path;
    uint8_t has_catalog;
    uint8_t has_asset;
    uint8_t has_point_selection;
    uint8_t has_bbox;
    uint8_t has_time_range;
    uint8_t has_level;
    uint8_t allow_preliminary;
    uint8_t has_init_time;
    uint8_t has_lead_range;
    uint8_t has_memory_bytes;
    uint8_t has_version_manifest;
    uint8_t has_locations;
    uint8_t reserved0[4];
    ZzStringView catalog;
    ZzStringView asset;
    const ZzSliceParam *slices;
    size_t slices_len;
    ZzPointSelection point_selection;
    const ZzLonLat *locations;
    size_t locations_len;
    ZzBBox bbox;
    ZzTimeRange time_range;
    double level;
    ZzStringView init_time_utc_z;
    ZzLeadRange lead_range;
    uint64_t memory_bytes;
    uint32_t objective;
    uint32_t reserved1;
    ZzStringView version_manifest;
} ZzScanRequest;

/* Request envelope for zarrzuela_catalog_query. */
typedef struct ZzCatalogRequest {
    uint32_t abi_version;
    uint32_t struct_size;
    uint8_t has_catalog;
    uint8_t reserved0[7];
    ZzStringView catalog;
    ZzAccessPolicy access;
} ZzCatalogRequest;

/* Request envelope for zarrzuela_plan_query (preview). */
typedef struct ZzPlanRequest {
    uint32_t abi_version;
    uint32_t struct_size;
    ZzScanRequest scan;
    uint8_t has_projection;
    uint8_t reserved0[7];
    const ZzStringView *projection_cols;
    size_t projection_cols_len;
    ZzAccessPolicy access;
} ZzPlanRequest;

/* Per-execution start parameters passed to zarrzuela_scan_start. */
typedef struct ZzStartRequest {
    uint32_t abi_version;
    uint32_t struct_size;
    uint8_t has_projection;
    uint8_t reserved0[7];
    const uint32_t *projection_col_indices;
    size_t projection_col_indices_len;
    uint64_t max_batch_rows;
    ZzAccessPolicy access;
} ZzStartRequest;

/* Output column metadata returned from a descriptor or result table. */
typedef struct ZzColumnSchema {
    uint32_t col_type;
    uint8_t nullable;
    uint8_t reserved0[3];
    ZzStringView name;
} ZzColumnSchema;

/* Borrowed columnar buffer inside a leased batch.
 * - Fixed-width columns: data_ptr holds little-endian element bytes.
 * - VARCHAR columns: data_ptr holds concatenated UTF-8 bytes and
 *   string_offsets_ptr holds (row_count + 1) byte offsets.
 * - validity_ptr: optional LSB-first validity bitset (1 = valid, 0 = null);
 *   NULL indicates all rows are valid. */
typedef struct ZzColumnBuffer {
    uint32_t col_type;
    uint32_t col_index;
    size_t row_count;
    const uint8_t *data_ptr;
    size_t data_len;
    const uint64_t *string_offsets_ptr;
    size_t string_offsets_len;
    const uint8_t *validity_ptr;
    size_t validity_len;
} ZzColumnBuffer;

/* Leased output batch returned by zarrzuela_scan_next or zarrzuela_table_batch. */
typedef struct ZzBatchView {
    uint32_t abi_version;
    uint32_t struct_size;
    ZzBatchHandle *lease;
    size_t row_count;
    const ZzColumnBuffer *columns;
    size_t columns_len;
} ZzBatchView;

/* --- Core ABI lifecycle & error ownership --- */
uint32_t zarrzuela_ffi_abi_version(void);
void zarrzuela_error_free(ZzError *err);

ZzCancelHandle *zarrzuela_cancel_create(void);
void zarrzuela_cancel_trigger(ZzCancelHandle *cancel);
void zarrzuela_cancel_free(ZzCancelHandle *cancel);

uint32_t zarrzuela_runtime_create(ZzRuntimeHandle **out_runtime, ZzError *out_err);
void zarrzuela_runtime_destroy(ZzRuntimeHandle *runtime);

uint32_t zarrzuela_connection_create(ZzRuntimeHandle *runtime,
                                     ZzConnectionHandle **out_conn,
                                     ZzError *out_err);
void zarrzuela_connection_destroy(ZzConnectionHandle *conn);

/* --- Scan lifecycle (T019 / T020) --- */
uint32_t zarrzuela_scan_bind(ZzRuntimeHandle *runtime,
                             const ZzScanRequest *req,
                             const ZzAccessPolicy *access,
                             ZzCancelHandle *cancel,
                             ZzDescriptorHandle **out_desc,
                             ZzError *out_err);
size_t zarrzuela_descriptor_column_count(const ZzDescriptorHandle *desc);
uint32_t zarrzuela_descriptor_column(const ZzDescriptorHandle *desc,
                                     size_t col_index,
                                     ZzColumnSchema *out_schema,
                                     ZzError *out_err);
void zarrzuela_descriptor_free(ZzDescriptorHandle *desc);

uint32_t zarrzuela_scan_start(ZzConnectionHandle *conn,
                              const ZzDescriptorHandle *desc,
                              const ZzStartRequest *start_req,
                              ZzCancelHandle *cancel,
                              ZzExecutionHandle **out_exec,
                              ZzError *out_err);
uint32_t zarrzuela_scan_next(ZzExecutionHandle *exec,
                             uint32_t poll_timeout_ms,
                             ZzBatchView *out_batch,
                             ZzError *out_err);
void zarrzuela_scan_release_batch(ZzExecutionHandle *exec, ZzBatchHandle *lease);
void zarrzuela_scan_cancel(ZzExecutionHandle *exec);
void zarrzuela_scan_close(ZzExecutionHandle *exec);

/* --- Catalog, preview, and connection-local reports (T028 / T049 / T050) --- */
uint32_t zarrzuela_catalog_query(ZzRuntimeHandle *runtime,
                                 const ZzCatalogRequest *req,
                                 ZzResultTableHandle **out_table,
                                 ZzError *out_err);
uint32_t zarrzuela_plan_query(ZzRuntimeHandle *runtime,
                              const ZzPlanRequest *req,
                              ZzCancelHandle *cancel,
                              ZzResultTableHandle **out_table,
                              ZzError *out_err);
uint32_t zarrzuela_reports_query(ZzConnectionHandle *conn,
                                 ZzResultTableHandle **out_table,
                                 ZzError *out_err);

size_t zarrzuela_table_column_count(const ZzResultTableHandle *table);
uint32_t zarrzuela_table_column(const ZzResultTableHandle *table,
                                size_t col_index,
                                ZzColumnSchema *out_schema,
                                ZzError *out_err);
size_t zarrzuela_table_row_count(const ZzResultTableHandle *table);
uint32_t zarrzuela_table_batch(const ZzResultTableHandle *table,
                               ZzBatchView *out_batch,
                               ZzError *out_err);
void zarrzuela_table_free(ZzResultTableHandle *table);

#ifdef ZARRZUELA_TESTING
/* Test-only control hooks are never declared or exported in release builds. */
uint32_t zarrzuela_test_set_gcs_endpoint_ffi(ZzRuntimeHandle *runtime,
                                             ZzStringView endpoint_url,
                                             ZzError *out_err);
uint32_t zarrzuela_test_set_scope_ffi(ZzRuntimeHandle *runtime,
                                      ZzStringView kind,
                                      ZzStringView principal,
                                      ZzError *out_err);
uint32_t zarrzuela_test_revoke_scope_ffi(ZzRuntimeHandle *runtime,
                                         ZzStringView kind,
                                         ZzStringView principal,
                                         ZzError *out_err);
uint32_t zarrzuela_test_set_adc_endpoint_ffi(ZzRuntimeHandle *runtime,
                                             ZzStringView token_url,
                                             ZzStringView gcs_url,
                                             ZzError *out_err);
uint32_t zarrzuela_test_run_adc_matrix_ffi(ZzRuntimeHandle *runtime,
                                           ZzError *out_err);
uint32_t zarrzuela_test_last_report_ffi(ZzConnectionHandle *conn,
                                        ZzResultTableHandle **out_table,
                                        ZzError *out_err);
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

/* Compile-time layout invariants checked on 64-bit LP64 Linux targets. */
#if defined(__cplusplus) && (__cplusplus >= 201703L)
static_assert(sizeof(size_t) == 8, "Zarrzuela FFI expects 64-bit size_t");
static_assert(sizeof(ZzError) == 24, "ZzError size mismatch");
static_assert(sizeof(ZzStringView) == 16, "ZzStringView size mismatch");
static_assert(sizeof(ZzSliceParam) == 32, "ZzSliceParam size mismatch");
static_assert(sizeof(ZzPointSelection) == 32, "ZzPointSelection size mismatch");
static_assert(sizeof(ZzLonLat) == 16, "ZzLonLat size mismatch");
static_assert(sizeof(ZzBBox) == 32, "ZzBBox size mismatch");
static_assert(sizeof(ZzTimeRange) == 32, "ZzTimeRange size mismatch");
static_assert(sizeof(ZzLeadRange) == 16, "ZzLeadRange size mismatch");
static_assert(sizeof(ZzAccessPolicy) == 56, "ZzAccessPolicy size mismatch");
static_assert(sizeof(ZzScanRequest) == 288, "ZzScanRequest size mismatch");
static_assert(sizeof(ZzCatalogRequest) == 88, "ZzCatalogRequest size mismatch");
static_assert(sizeof(ZzPlanRequest) == 376, "ZzPlanRequest size mismatch");
static_assert(sizeof(ZzStartRequest) == 96, "ZzStartRequest size mismatch");
static_assert(sizeof(ZzColumnSchema) == 24, "ZzColumnSchema size mismatch");
static_assert(sizeof(ZzColumnBuffer) == 64, "ZzColumnBuffer size mismatch");
static_assert(sizeof(ZzBatchView) == 40, "ZzBatchView size mismatch");
static_assert(offsetof(ZzError, message_ptr) == 8, "ZzError.message_ptr offset mismatch");
static_assert(offsetof(ZzError, message_len) == 16, "ZzError.message_len offset mismatch");
static_assert(offsetof(ZzSliceParam, start) == 16, "ZzSliceParam.start offset mismatch");
static_assert(offsetof(ZzPointSelection, coords) == 16, "ZzPointSelection.coords offset mismatch");
static_assert(offsetof(ZzAccessPolicy, allowed_paths) == 16, "ZzAccessPolicy.allowed_paths offset mismatch");
static_assert(offsetof(ZzAccessPolicy, allowed_directories) == 32, "ZzAccessPolicy.allowed_directories offset mismatch");
static_assert(offsetof(ZzAccessPolicy, access_epoch) == 48, "ZzAccessPolicy.access_epoch offset mismatch");
static_assert(offsetof(ZzScanRequest, has_locations) == 51, "ZzScanRequest.has_locations offset mismatch");
static_assert(offsetof(ZzScanRequest, version_manifest) == 272, "ZzScanRequest.version_manifest offset mismatch");
static_assert(offsetof(ZzCatalogRequest, access) == 32, "ZzCatalogRequest.access offset mismatch");
static_assert(offsetof(ZzPlanRequest, has_projection) == 296, "ZzPlanRequest.has_projection offset mismatch");
static_assert(offsetof(ZzPlanRequest, projection_cols) == 304, "ZzPlanRequest.projection_cols offset mismatch");
static_assert(offsetof(ZzPlanRequest, access) == 320, "ZzPlanRequest.access offset mismatch");
static_assert(offsetof(ZzStartRequest, access) == 40, "ZzStartRequest.access offset mismatch");
static_assert(offsetof(ZzColumnSchema, name) == 8, "ZzColumnSchema.name offset mismatch");
static_assert(offsetof(ZzColumnBuffer, data_ptr) == 16, "ZzColumnBuffer.data_ptr offset mismatch");
static_assert(offsetof(ZzColumnBuffer, string_offsets_ptr) == 32, "ZzColumnBuffer.string_offsets_ptr offset mismatch");
static_assert(offsetof(ZzColumnBuffer, validity_ptr) == 48, "ZzColumnBuffer.validity_ptr offset mismatch");
static_assert(offsetof(ZzBatchView, columns) == 24, "ZzBatchView.columns offset mismatch");
#endif

#endif /* ZARRZUELA_FFI_H */
