#pragma once

#include "access.hpp"
#include "scan.hpp"
#include "zarrzuela_ffi.h"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace zarrzuela {

struct ResultTableDeleter {
	void operator()(ZzResultTableHandle *ptr) const {
		if (ptr != nullptr) {
			zarrzuela_table_free(ptr);
		}
	}
};

using ResultTablePtr = std::unique_ptr<ZzResultTableHandle, ResultTableDeleter>;

inline void VerifyFfiAbiVersion() {
	uint32_t actual = zarrzuela_ffi_abi_version();
	if (actual != ZARRZUELA_FFI_ABI_VERSION) {
		throw duckdb::FatalException("zarrzuela FFI ABI version mismatch: host=%u, rust=%u",
		                             static_cast<unsigned>(ZARRZUELA_FFI_ABI_VERSION),
		                             static_cast<unsigned>(actual));
	}
}

inline std::string TakeFfiErrorMessage(ZzError &err) {
	std::string msg;
	if (err.message_ptr != nullptr && err.message_len > 0) {
		msg.assign(err.message_ptr, err.message_len);
	}
	zarrzuela_error_free(&err);
	return msg;
}

inline const char *ErrorCodeName(uint32_t code) {
	switch (static_cast<ZzErrorCode>(code)) {
	case ZZ_OK:
		return "ok";
	case ZZ_ERR_INVALID_SELECTION:
		return "invalid_selection";
	case ZZ_ERR_UNKNOWN_SOURCE:
		return "unknown_source";
	case ZZ_ERR_UNSUPPORTED_LAYOUT:
		return "unsupported_layout";
	case ZZ_ERR_UNAVAILABLE:
		return "unavailable";
	case ZZ_ERR_ACCESS_DENIED:
		return "access_denied";
	case ZZ_ERR_SOURCE_CHANGED:
		return "source_changed";
	case ZZ_ERR_CORRUPT_DATA:
		return "corrupt_data";
	case ZZ_ERR_TRANSPORT:
		return "transport";
	case ZZ_ERR_BUDGET_EXCEEDED:
		return "budget_exceeded";
	case ZZ_ERR_CANCELLED:
		return "cancelled";
	case ZZ_ERR_PIN_REQUIRED:
		return "pin_required";
	case ZZ_ERR_INVALID_MANIFEST:
		return "invalid_manifest";
	}
	return "transport";
}

[[noreturn]] inline void ThrowFfiError(uint32_t code, ZzError &err) {
	std::string msg = TakeFfiErrorMessage(err);
	std::string formatted = std::string(ErrorCodeName(code)) + ": " + msg;
	switch (static_cast<ZzErrorCode>(code)) {
	case ZZ_ERR_ACCESS_DENIED:
		throw duckdb::PermissionException("%s", formatted);
	case ZZ_ERR_CANCELLED:
		throw duckdb::InterruptException();
	case ZZ_ERR_TRANSPORT:
	case ZZ_ERR_SOURCE_CHANGED:
	case ZZ_ERR_UNAVAILABLE:
		throw duckdb::IOException("%s", formatted);
	default:
		throw duckdb::InvalidInputException("%s", formatted);
	}
}

inline ZzStringView MakeSv(const std::string &s) {
	return s.empty() ? ZzStringView{nullptr, 0} : ZzStringView{s.data(), s.size()};
}

inline duckdb::LogicalType ToDuckDBType(uint32_t col_type) {
	switch (static_cast<ZzColumnType>(col_type)) {
	case ZZ_COL_BOOLEAN:
		return duckdb::LogicalType::BOOLEAN;
	case ZZ_COL_TINYINT:
		return duckdb::LogicalType::TINYINT;
	case ZZ_COL_SMALLINT:
		return duckdb::LogicalType::SMALLINT;
	case ZZ_COL_INTEGER:
		return duckdb::LogicalType::INTEGER;
	case ZZ_COL_BIGINT:
		return duckdb::LogicalType::BIGINT;
	case ZZ_COL_UTINYINT:
		return duckdb::LogicalType::UTINYINT;
	case ZZ_COL_USMALLINT:
		return duckdb::LogicalType::USMALLINT;
	case ZZ_COL_UINTEGER:
		return duckdb::LogicalType::UINTEGER;
	case ZZ_COL_UBIGINT:
		return duckdb::LogicalType::UBIGINT;
	case ZZ_COL_FLOAT:
		return duckdb::LogicalType::FLOAT;
	case ZZ_COL_DOUBLE:
		return duckdb::LogicalType::DOUBLE;
	case ZZ_COL_VARCHAR:
		return duckdb::LogicalType::VARCHAR;
	case ZZ_COL_TIMESTAMPTZ:
		return duckdb::LogicalType::TIMESTAMP_TZ;
	}
	throw duckdb::InvalidInputException("unsupported_layout: unknown FFI column type %u", col_type);
}

inline duckdb::string ReadSchemaColumnName(const ZzColumnSchema &col) {
	if (col.name.len == 0) {
		return duckdb::string();
	}
	if (col.name.ptr == nullptr) {
		throw duckdb::InvalidInputException("corrupt_data: null column name pointer with non-zero length from FFI");
	}
	return duckdb::string(col.name.ptr, col.name.len);
}

inline void ValidateBatchView(const ZzBatchView &view) {
	if (view.abi_version != ZARRZUELA_FFI_ABI_VERSION || view.struct_size != sizeof(ZzBatchView)) {
		throw duckdb::InvalidInputException(
		    "corrupt_data: FFI ZzBatchView ABI header mismatch (version=%u, size=%u)",
		    static_cast<unsigned>(view.abi_version), static_cast<unsigned>(view.struct_size));
	}
	if (view.columns_len > 0 && view.columns == nullptr) {
		throw duckdb::InvalidInputException("corrupt_data: FFI ZzBatchView has null columns pointer with non-zero length");
	}
}

inline void CopyColumnSliceToVector(const ZzColumnBuffer &col,
                                    duckdb::Vector &dst,
                                    size_t row_offset,
                                    size_t chunk_rows) {
	if (chunk_rows == 0) {
		return;
	}
	if (row_offset > col.row_count || chunk_rows > col.row_count - row_offset) {
		throw duckdb::InvalidInputException("corrupt_data: FFI column slice out of range");
	}

	if (col.validity_ptr != nullptr && col.validity_len > 0) {
		auto &mask = duckdb::FlatVector::ValidityMutable(dst);
		for (size_t i = 0; i < chunk_rows; ++i) {
			size_t src = row_offset + i;
			size_t byte_idx = src / 8;
			size_t bit_idx = src % 8;
			bool is_valid = byte_idx < col.validity_len && ((col.validity_ptr[byte_idx] >> bit_idx) & 1U) != 0;
			if (!is_valid) {
				mask.SetInvalid(i);
			}
		}
	}

	auto require_bytes = [&](size_t width) {
		size_t needed = (row_offset + chunk_rows) * width;
		if (row_offset + chunk_rows > std::numeric_limits<size_t>::max() / width || col.data_ptr == nullptr ||
		    col.data_len < needed) {
			throw duckdb::InvalidInputException("corrupt_data: truncated FFI column buffer for type %u", col.col_type);
		}
	};

	switch (static_cast<ZzColumnType>(col.col_type)) {
	case ZZ_COL_BOOLEAN: {
		require_bytes(1);
		auto *out = duckdb::FlatVector::GetDataMutable<bool>(dst);
		for (size_t i = 0; i < chunk_rows; ++i) {
			out[i] = col.data_ptr[row_offset + i] != 0;
		}
		break;
	}
	case ZZ_COL_TINYINT: {
		require_bytes(1);
		std::memcpy(duckdb::FlatVector::GetDataMutable<int8_t>(dst), col.data_ptr + row_offset, chunk_rows);
		break;
	}
	case ZZ_COL_SMALLINT: {
		require_bytes(2);
		std::memcpy(duckdb::FlatVector::GetDataMutable<int16_t>(dst), col.data_ptr + row_offset * 2, chunk_rows * 2);
		break;
	}
	case ZZ_COL_INTEGER: {
		require_bytes(4);
		std::memcpy(duckdb::FlatVector::GetDataMutable<int32_t>(dst), col.data_ptr + row_offset * 4, chunk_rows * 4);
		break;
	}
	case ZZ_COL_BIGINT: {
		require_bytes(8);
		std::memcpy(duckdb::FlatVector::GetDataMutable<int64_t>(dst), col.data_ptr + row_offset * 8, chunk_rows * 8);
		break;
	}
	case ZZ_COL_UTINYINT: {
		require_bytes(1);
		std::memcpy(duckdb::FlatVector::GetDataMutable<uint8_t>(dst), col.data_ptr + row_offset, chunk_rows);
		break;
	}
	case ZZ_COL_USMALLINT: {
		require_bytes(2);
		std::memcpy(duckdb::FlatVector::GetDataMutable<uint16_t>(dst), col.data_ptr + row_offset * 2, chunk_rows * 2);
		break;
	}
	case ZZ_COL_UINTEGER: {
		require_bytes(4);
		std::memcpy(duckdb::FlatVector::GetDataMutable<uint32_t>(dst), col.data_ptr + row_offset * 4, chunk_rows * 4);
		break;
	}
	case ZZ_COL_UBIGINT: {
		require_bytes(8);
		std::memcpy(duckdb::FlatVector::GetDataMutable<uint64_t>(dst), col.data_ptr + row_offset * 8, chunk_rows * 8);
		break;
	}
	case ZZ_COL_FLOAT: {
		require_bytes(4);
		std::memcpy(duckdb::FlatVector::GetDataMutable<float>(dst), col.data_ptr + row_offset * 4, chunk_rows * 4);
		break;
	}
	case ZZ_COL_DOUBLE: {
		require_bytes(8);
		std::memcpy(duckdb::FlatVector::GetDataMutable<double>(dst), col.data_ptr + row_offset * 8, chunk_rows * 8);
		break;
	}
	case ZZ_COL_TIMESTAMPTZ: {
		require_bytes(8);
		std::memcpy(duckdb::FlatVector::GetDataMutable<duckdb::timestamp_tz_t>(dst), col.data_ptr + row_offset * 8,
		            chunk_rows * 8);
		break;
	}
	case ZZ_COL_VARCHAR: {
		if (col.string_offsets_ptr == nullptr || col.string_offsets_len < row_offset + chunk_rows + 1) {
			throw duckdb::InvalidInputException("corrupt_data: truncated VARCHAR offset buffer from FFI");
		}
		auto *out = duckdb::FlatVector::GetDataMutable<duckdb::string_t>(dst);
		auto &mask = duckdb::FlatVector::ValidityMutable(dst);
		for (size_t i = 0; i < chunk_rows; ++i) {
			if (!mask.RowIsValid(i)) {
				continue;
			}
			uint64_t start = col.string_offsets_ptr[row_offset + i];
			uint64_t end = col.string_offsets_ptr[row_offset + i + 1];
			if (end < start || end > col.data_len) {
				throw duckdb::InvalidInputException("corrupt_data: invalid VARCHAR offset span from FFI");
			}
			duckdb::idx_t str_len = static_cast<duckdb::idx_t>(end - start);
			if (str_len == 0) {
				out[i] = duckdb::string_t();
			} else {
				if (col.data_ptr == nullptr) {
					throw duckdb::InvalidInputException("corrupt_data: null VARCHAR byte buffer with non-empty string");
				}
				const char *ptr = reinterpret_cast<const char *>(col.data_ptr + start);
				out[i] = duckdb::StringVector::AddString(dst, ptr, str_len);
			}
		}
		break;
	}
	}
}

inline std::vector<uint32_t> ProjectedSchemaIds(const duckdb::TableFunctionInitInput &input, size_t column_count) {
	std::vector<uint32_t> ids;
	ids.reserve(input.column_ids.size());
	for (auto id : input.column_ids) {
		if (!duckdb::IsRowIdColumnId(id) && !duckdb::IsVirtualColumn(id) && id < column_count) {
			ids.push_back(static_cast<uint32_t>(id));
		}
	}
	return ids;
}

inline void CopyProjectedColumns(const ZzBatchView &batch, const std::vector<uint32_t> &projected_schema_ids,
                                 size_t row_offset, size_t chunk_rows, duckdb::DataChunk &output) {
	const auto count = std::min<size_t>(output.ColumnCount(), projected_schema_ids.size());
	for (duckdb::idx_t out_idx = 0; out_idx < count; ++out_idx) {
		auto want_schema_id = projected_schema_ids[out_idx];
		for (size_t c = 0; c < batch.columns_len; ++c) {
			if (batch.columns[c].col_index == want_schema_id) {
				CopyColumnSliceToVector(batch.columns[c], output.data[out_idx], row_offset, chunk_rows);
				break;
			}
		}
	}
}

struct ResultTableState final : public duckdb::GlobalTableFunctionState {
	// Reports retain the executing connection until the table is released.
	duckdb::shared_ptr<ConnectionStateEntry> conn;
	ResultTablePtr table;
	ZzBatchView batch{};
	std::vector<uint32_t> projected_schema_ids;
	size_t row_offset = 0;

	ResultTableState(ResultTablePtr result, const duckdb::TableFunctionInitInput &input, size_t column_count)
	    : table(std::move(result)), projected_schema_ids(ProjectedSchemaIds(input, column_count)) {
		ZzError err{};
		uint32_t rc = zarrzuela_table_batch(table.get(), &batch, &err);
		if (rc != ZZ_OK) {
			ThrowFfiError(rc, err);
		}
		ValidateBatchView(batch);
	}

	duckdb::idx_t MaxThreads() const override {
		return 1;
	}
};

inline void ScanResultTable(duckdb::ClientContext &context, duckdb::TableFunctionInput &data, duckdb::DataChunk &output) {
	auto &state = data.global_state->Cast<ResultTableState>();
	if (context.IsInterrupted()) {
		state.table.reset();
		throw duckdb::InterruptException();
	}
	if (!state.table || state.row_offset >= state.batch.row_count) {
		state.table.reset();
		output.SetChildCardinality(0);
		return;
	}
	size_t remaining = state.batch.row_count - state.row_offset;
	size_t chunk_rows = std::min<size_t>(remaining, STANDARD_VECTOR_SIZE);
	CopyProjectedColumns(state.batch, state.projected_schema_ids, state.row_offset, chunk_rows, output);
	state.row_offset += chunk_rows;
	output.SetChildCardinality(static_cast<duckdb::idx_t>(chunk_rows));
	if (state.row_offset >= state.batch.row_count) {
		state.table.reset();
	}
}

inline void PopulateResultTableSchema(ZzResultTableHandle *table,
                                      duckdb::vector<duckdb::LogicalType> &return_types,
                                      duckdb::vector<duckdb::Identifier> &names) {
	size_t col_count = zarrzuela_table_column_count(table);
	for (size_t i = 0; i < col_count; ++i) {
		ZzColumnSchema col{};
		ZzError col_err{};
		uint32_t crc = zarrzuela_table_column(table, i, &col, &col_err);
		if (crc != ZZ_OK) {
			ThrowFfiError(crc, col_err);
		}
		duckdb::LogicalType dtype = ToDuckDBType(col.col_type);
		duckdb::string name = ReadSchemaColumnName(col);
		return_types.push_back(dtype);
		names.emplace_back(name);
	}
}

struct CancelHandleDeleter {
	void operator()(ZzCancelHandle *ptr) const {
		if (ptr != nullptr) {
			zarrzuela_cancel_free(ptr);
		}
	}
};

using CancelHandlePtr = std::unique_ptr<ZzCancelHandle, CancelHandleDeleter>;

// Runs a blocking FFI call (bind/start/preview) on a worker thread while polling
// DuckDB's ClientContext::IsInterrupted() at <= 50 ms intervals. Never invokes
// DuckDB APIs from the worker thread.
template <typename Fn, typename CleanupFn>
inline uint32_t RunFfiWithInterruptPolling(duckdb::ClientContext &context,
                                           Fn &&fn,
                                           CleanupFn &&cleanup_on_interrupt) {
	if (context.IsInterrupted()) {
		throw duckdb::InterruptException();
	}
	CancelHandlePtr cancel(zarrzuela_cancel_create());
	if (!cancel) {
		throw duckdb::IOException("transport: failed to allocate FFI cancel token");
	}
	ZzCancelHandle *raw_cancel = cancel.get();
	std::promise<uint32_t> promise;
	std::future<uint32_t> future = promise.get_future();
	std::thread worker([raw_cancel, &fn, p = std::move(promise)]() mutable {
		try {
			p.set_value(fn(raw_cancel));
		} catch (...) {
			p.set_exception(std::current_exception());
		}
	});

	bool triggered = false;
	while (future.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) {
		if (!triggered && context.IsInterrupted()) {
			zarrzuela_cancel_trigger(raw_cancel);
			triggered = true;
		}
	}
	worker.join();
	uint32_t rc = future.get();
	if (triggered || context.IsInterrupted()) {
		cleanup_on_interrupt(rc);
		throw duckdb::InterruptException();
	}
	return rc;
}

// --- Shared DuckDB Value conversion & scan request decoding ---

inline bool IsIntegerLogicalType(const duckdb::LogicalType &t) {
	switch (t.id()) {
	case duckdb::LogicalTypeId::TINYINT:
	case duckdb::LogicalTypeId::SMALLINT:
	case duckdb::LogicalTypeId::INTEGER:
	case duckdb::LogicalTypeId::BIGINT:
	case duckdb::LogicalTypeId::HUGEINT:
	case duckdb::LogicalTypeId::UTINYINT:
	case duckdb::LogicalTypeId::USMALLINT:
	case duckdb::LogicalTypeId::UINTEGER:
	case duckdb::LogicalTypeId::UBIGINT:
	case duckdb::LogicalTypeId::UHUGEINT:
		return true;
	default:
		return false;
	}
}

inline bool IsNumericLogicalType(const duckdb::LogicalType &t) {
	return IsIntegerLogicalType(t) || t.id() == duckdb::LogicalTypeId::FLOAT ||
	       t.id() == duckdb::LogicalTypeId::DOUBLE || t.id() == duckdb::LogicalTypeId::DECIMAL;
}

inline std::string RequireVarcharValue(const duckdb::Value &val, const char *arg_name) {
	if (val.IsNull() || val.type().id() != duckdb::LogicalTypeId::VARCHAR) {
		throw duckdb::InvalidInputException("invalid_selection: %s must be a non-null VARCHAR", arg_name);
	}
	return duckdb::StringValue::Get(val);
}

inline int64_t RequireI64Value(const duckdb::Value &val, const char *arg_name) {
	if (val.IsNull() || !IsIntegerLogicalType(val.type())) {
		throw duckdb::InvalidInputException("invalid_selection: %s must contain non-null integers", arg_name);
	}
	return val.GetValue<int64_t>();
}

inline uint64_t RequireU64Value(const duckdb::Value &val, const char *arg_name) {
	if (val.IsNull() || !IsIntegerLogicalType(val.type())) {
		throw duckdb::InvalidInputException("invalid_selection: %s must be a non-null unsigned integer", arg_name);
	}
	if (val.type().id() == duckdb::LogicalTypeId::UBIGINT) {
		return val.GetValue<uint64_t>();
	}
	if (val.type().id() == duckdb::LogicalTypeId::UHUGEINT) {
		auto huge = val.GetValue<duckdb::uhugeint_t>();
		if (huge > duckdb::uhugeint_t(std::numeric_limits<uint64_t>::max())) {
			throw duckdb::InvalidInputException("invalid_selection: %s exceeds UBIGINT range", arg_name);
		}
		return static_cast<uint64_t>(huge.lower);
	}
	if (val.type().id() == duckdb::LogicalTypeId::HUGEINT) {
		auto huge = val.GetValue<duckdb::hugeint_t>();
		if (huge < 0 || huge > duckdb::hugeint_t(std::numeric_limits<uint64_t>::max())) {
			throw duckdb::InvalidInputException("invalid_selection: %s must be within UBIGINT range", arg_name);
		}
		return static_cast<uint64_t>(huge.lower);
	}
	int64_t signed_val = val.GetValue<int64_t>();
	if (signed_val < 0) {
		throw duckdb::InvalidInputException("invalid_selection: %s must be positive", arg_name);
	}
	return static_cast<uint64_t>(signed_val);
}

inline double RequireDoubleValue(const duckdb::Value &val, const char *arg_name) {
	if (val.IsNull() || !IsNumericLogicalType(val.type())) {
		throw duckdb::InvalidInputException("invalid_selection: %s must contain non-null numbers", arg_name);
	}
	double out = val.GetValue<double>();
	if (!std::isfinite(out)) {
		throw duckdb::InvalidInputException("invalid_selection: %s must be finite", arg_name);
	}
	return out;
}

inline const duckdb::vector<duckdb::Value> &RequireListChildren(const duckdb::Value &val, const char *arg_name) {
	auto tid = val.type().id();
	if (tid == duckdb::LogicalTypeId::LIST) {
		return duckdb::ListValue::GetChildren(val);
	}
	if (tid == duckdb::LogicalTypeId::ARRAY) {
		return duckdb::ArrayValue::GetChildren(val);
	}
	throw duckdb::InvalidInputException("invalid_selection: %s must be a LIST", arg_name);
}

struct OwnedScanArgs {
	std::string source;
	std::string array_path;
	bool has_catalog = false;
	std::string catalog;
	bool has_asset = false;
	std::string asset;
	std::vector<std::string> slice_axes;
	std::vector<int64_t> slice_starts;
	std::vector<int64_t> slice_stops;
	bool has_point_selection = false;
	std::vector<std::string> point_axes;
	std::vector<int64_t> point_coords;
	bool has_locations = false;
	std::vector<ZzLonLat> locations;
	bool has_bbox = false;
	ZzBBox bbox{};
	bool has_time_range = false;
	std::string time_start;
	std::string time_stop;
	bool has_level = false;
	double level = 0.0;
	bool allow_preliminary = false;
	bool has_init_time = false;
	std::string init_time;
	bool has_lead_range = false;
	ZzLeadRange lead_range{};
	bool has_memory_bytes = false;
	uint64_t memory_bytes = 0;
	uint32_t objective = ZZ_OBJECTIVE_AUTO;
	bool has_version_manifest = false;
	std::string version_manifest;

	// Scratch view buffers kept alive alongside MaterializedScanRequest.
	mutable std::vector<ZzSliceParam> slice_params;
	mutable std::vector<ZzStringView> point_axes_views;

	ZzScanRequest Materialize() const {
		ZzScanRequest req{};
		req.abi_version = ZARRZUELA_FFI_ABI_VERSION;
		req.struct_size = static_cast<uint32_t>(sizeof(ZzScanRequest));
		req.source = MakeSv(source);
		req.array_path = MakeSv(array_path);
		req.has_catalog = has_catalog ? 1 : 0;
		req.catalog = MakeSv(catalog);
		req.has_asset = has_asset ? 1 : 0;
		req.asset = MakeSv(asset);

		slice_params.clear();
		slice_params.reserve(slice_axes.size());
		for (size_t i = 0; i < slice_axes.size(); ++i) {
			slice_params.push_back(ZzSliceParam{MakeSv(slice_axes[i]), slice_starts[i], slice_stops[i]});
		}
		req.slices = slice_params.empty() ? nullptr : slice_params.data();
		req.slices_len = slice_params.size();

		if (has_point_selection) {
			point_axes_views.clear();
			point_axes_views.reserve(point_axes.size());
			for (const auto &axis : point_axes) {
				point_axes_views.push_back(MakeSv(axis));
			}
			size_t point_count = point_axes.empty() ? 0 : point_coords.size() / point_axes.size();
			req.has_point_selection = 1;
			req.point_selection = ZzPointSelection{
			    point_axes_views.data(),
			    point_axes_views.size(),
			    point_coords.empty() ? nullptr : point_coords.data(),
			    point_count,
			};
		}

		req.has_locations = has_locations ? 1 : 0;
		if (has_locations) {
			req.locations = locations.empty() ? nullptr : locations.data();
			req.locations_len = locations.size();
		}
		req.has_bbox = has_bbox ? 1 : 0;
		req.bbox = bbox;
		req.has_time_range = has_time_range ? 1 : 0;
		req.time_range = ZzTimeRange{MakeSv(time_start), MakeSv(time_stop)};
		req.has_level = has_level ? 1 : 0;
		req.level = level;
		req.allow_preliminary = allow_preliminary ? 1 : 0;
		req.has_init_time = has_init_time ? 1 : 0;
		req.init_time_utc_z = MakeSv(init_time);
		req.has_lead_range = has_lead_range ? 1 : 0;
		req.lead_range = lead_range;
		req.has_memory_bytes = has_memory_bytes ? 1 : 0;
		req.memory_bytes = memory_bytes;
		req.objective = objective;
		req.has_version_manifest = has_version_manifest ? 1 : 0;
		req.version_manifest = MakeSv(version_manifest);
		return req;
	}
};

inline bool DecodeScanNamedParameter(OwnedScanArgs &owned,
                                     const duckdb::Identifier &ident,
                                     const duckdb::Value &val,
                                     bool &has_point_axes,
                                     bool &has_points,
                                     size_t &point_count,
                                     std::vector<size_t> &point_tuple_lens) {
	if (ident == "catalog") {
		owned.catalog = RequireVarcharValue(val, "catalog");
		owned.has_catalog = true;
		return true;
	}
	if (ident == "asset") {
		owned.asset = RequireVarcharValue(val, "asset");
		owned.has_asset = true;
		return true;
	}
	if (ident == "slices") {
		if (val.type().id() != duckdb::LogicalTypeId::MAP) {
			throw duckdb::InvalidInputException("invalid_selection: slices must be a MAP(VARCHAR, BIGINT[])");
		}
		const auto &entries = duckdb::MapValue::GetChildren(val);
		owned.slice_axes.reserve(entries.size());
		owned.slice_starts.reserve(entries.size());
		owned.slice_stops.reserve(entries.size());
		for (const auto &kv : entries) {
			const auto &pair = duckdb::StructValue::GetChildren(kv);
			if (pair.size() != 2) {
				throw duckdb::InvalidInputException("invalid_selection: malformed slices map entry");
			}
			std::string axis = RequireVarcharValue(pair[0], "slices key");
			if (pair[1].IsNull()) {
				throw duckdb::InvalidInputException("invalid_selection: slice bounds must not be NULL");
			}
			const auto &bounds = RequireListChildren(pair[1], "slices value");
			if (bounds.size() != 2) {
				throw duckdb::InvalidInputException("invalid_selection: slice bounds for axis '%s' must have length 2",
				                                    axis);
			}
			owned.slice_axes.push_back(std::move(axis));
			owned.slice_starts.push_back(RequireI64Value(bounds[0], "slice start"));
			owned.slice_stops.push_back(RequireI64Value(bounds[1], "slice stop"));
		}
		return true;
	}
	if (ident == "point_axes") {
		has_point_axes = true;
		const auto &items = RequireListChildren(val, "point_axes");
		owned.point_axes.reserve(items.size());
		for (const auto &item : items) {
			owned.point_axes.push_back(RequireVarcharValue(item, "point_axes element"));
		}
		return true;
	}
	if (ident == "points") {
		has_points = true;
		const auto &tuples = RequireListChildren(val, "points");
		point_count = tuples.size();
		point_tuple_lens.reserve(tuples.size());
		for (const auto &tup : tuples) {
			if (tup.IsNull()) {
				throw duckdb::InvalidInputException("invalid_selection: point tuple must not be NULL");
			}
			const auto &coords = RequireListChildren(tup, "points tuple");
			point_tuple_lens.push_back(coords.size());
			for (const auto &c : coords) {
				owned.point_coords.push_back(RequireI64Value(c, "points coordinate"));
			}
		}
		return true;
	}
	if (ident == "locations") {
		owned.has_locations = true;
		const auto &pairs = RequireListChildren(val, "locations");
		owned.locations.reserve(pairs.size());
		for (const auto &pair_val : pairs) {
			if (pair_val.IsNull()) {
				throw duckdb::InvalidInputException("invalid_selection: location pair must not be NULL");
			}
			const auto &pair = RequireListChildren(pair_val, "locations pair");
			if (pair.size() != 2) {
				throw duckdb::InvalidInputException("invalid_selection: each location must be [lon, lat]");
			}
			owned.locations.push_back(
			    ZzLonLat{RequireDoubleValue(pair[0], "longitude"), RequireDoubleValue(pair[1], "latitude")});
		}
		return true;
	}
	if (ident == "bbox") {
		const auto &vals = RequireListChildren(val, "bbox");
		if (vals.size() != 4) {
			throw duckdb::InvalidInputException("invalid_selection: bbox must have 4 elements [w, s, e, n]");
		}
		owned.has_bbox = true;
		owned.bbox = ZzBBox{RequireDoubleValue(vals[0], "bbox.west"), RequireDoubleValue(vals[1], "bbox.south"),
		                    RequireDoubleValue(vals[2], "bbox.east"), RequireDoubleValue(vals[3], "bbox.north")};
		return true;
	}
	if (ident == "time_range") {
		const auto &vals = RequireListChildren(val, "time_range");
		if (vals.size() != 2) {
			throw duckdb::InvalidInputException("invalid_selection: time_range must have 2 UTC timestamps");
		}
		owned.time_start = RequireVarcharValue(vals[0], "time_range[0]");
		owned.time_stop = RequireVarcharValue(vals[1], "time_range[1]");
		owned.has_time_range = true;
		return true;
	}
	if (ident == "level") {
		owned.has_level = true;
		owned.level = RequireDoubleValue(val, "level");
		return true;
	}
	if (ident == "allow_preliminary") {
		if (val.type().id() != duckdb::LogicalTypeId::BOOLEAN) {
			throw duckdb::InvalidInputException("invalid_selection: allow_preliminary must be BOOLEAN");
		}
		owned.allow_preliminary = val.GetValue<bool>();
		return true;
	}
	if (ident == "init_time") {
		owned.init_time = RequireVarcharValue(val, "init_time");
		owned.has_init_time = true;
		return true;
	}
	if (ident == "lead_range") {
		const auto &vals = RequireListChildren(val, "lead_range");
		if (vals.size() != 2) {
			throw duckdb::InvalidInputException("invalid_selection: lead_range must have 2 integers");
		}
		owned.has_lead_range = true;
		owned.lead_range = ZzLeadRange{RequireI64Value(vals[0], "lead_range[0]"), RequireI64Value(vals[1], "lead_range[1]")};
		return true;
	}
	if (ident == "memory_bytes") {
		owned.has_memory_bytes = true;
		owned.memory_bytes = RequireU64Value(val, "memory_bytes");
		return true;
	}
	if (ident == "objective") {
		std::string obj = RequireVarcharValue(val, "objective");
		if (obj == "auto") {
			owned.objective = ZZ_OBJECTIVE_AUTO;
		} else if (obj == "bandwidth") {
			owned.objective = ZZ_OBJECTIVE_BANDWIDTH;
		} else {
			throw duckdb::InvalidInputException(
			    "invalid_selection: unsupported objective '%s' (expected 'auto' or 'bandwidth')", obj);
		}
		return true;
	}
	if (ident == "version_manifest") {
		owned.version_manifest = RequireVarcharValue(val, "version_manifest");
		owned.has_version_manifest = true;
		return true;
	}
	return false;
}

inline void FinalizePointSelection(OwnedScanArgs &owned,
                                   bool has_point_axes,
                                   bool has_points,
                                   size_t point_count,
                                   const std::vector<size_t> &point_tuple_lens) {
	if (has_point_axes != has_points) {
		throw duckdb::InvalidInputException("invalid_selection: point_axes and points must be supplied together");
	}
	if (!has_point_axes) {
		return;
	}
	if (owned.point_axes.empty()) {
		throw duckdb::InvalidInputException("invalid_selection: point_axes must not be empty");
	}
	for (size_t tuple_len : point_tuple_lens) {
		if (tuple_len != owned.point_axes.size()) {
			throw duckdb::InvalidInputException(
			    "invalid_selection: each point tuple must match length of point_axes (%zu)", owned.point_axes.size());
		}
	}
	if (point_count > std::numeric_limits<size_t>::max() / owned.point_axes.size()) {
		throw duckdb::InvalidInputException("invalid_selection: point selection size overflow");
	}
	if (owned.point_coords.size() != point_count * owned.point_axes.size()) {
		throw duckdb::InvalidInputException(
		    "invalid_selection: each point tuple must match length of point_axes (%zu)", owned.point_axes.size());
	}
	owned.has_point_selection = true;
}

struct PlanProjection {
	bool specified = false;
	std::vector<std::string> columns;
};

inline OwnedScanArgs DecodeScanRequest(const duckdb::TableFunctionBindInput &input, PlanProjection *projection = nullptr) {
	OwnedScanArgs owned;
	if (input.inputs.size() < 2) {
		throw duckdb::InvalidInputException("invalid_selection: %s requires source and array_path",
		                                    projection ? "zarrzuela_plan" : "zarrzuela_scan");
	}
	owned.source = RequireVarcharValue(input.inputs[0], "source");
	owned.array_path = RequireVarcharValue(input.inputs[1], "array_path");

	bool has_point_axes = false;
	bool has_points = false;
	size_t point_count = 0;
	std::vector<size_t> point_tuple_lens;
	for (const auto &entry : input.named_parameters) {
		const auto &val = entry.second;
		// SQL NULL means omitted when forwarding macro arguments, including projection.
		if (val.IsNull()) {
			continue;
		}
		if (projection && entry.first == "projection") {
			projection->specified = true;
			const auto &cols = RequireListChildren(val, "projection");
			projection->columns.reserve(cols.size());
			for (const auto &col : cols) {
				projection->columns.push_back(RequireVarcharValue(col, "projection element"));
			}
		} else if (!DecodeScanNamedParameter(owned, entry.first, val, has_point_axes, has_points, point_count,
		                                     point_tuple_lens)) {
			throw duckdb::InvalidInputException("invalid_selection: unknown named argument '%s'",
			                                    entry.first.GetIdentifierName());
		}
	}
	FinalizePointSelection(owned, has_point_axes, has_points, point_count, point_tuple_lens);
	return owned;
}

inline AccessPolicySnapshot CheckScanAccess(duckdb::ClientContext &context, const OwnedScanArgs &scan) {
	auto policy = AccessPolicySnapshot::Capture(context);
	ThrowIfAccessFailed(CheckSourceAccess(context, scan.source, /*allow_collection=*/true, &policy));
	ThrowIfAccessFailed(ValidateRelativePath(scan.array_path));
	if (scan.has_catalog) {
		ThrowIfAccessFailed(CheckLocalFileAccess(context, scan.catalog, /*is_directory=*/false, &policy));
	}
	if (scan.has_version_manifest) {
		ThrowIfAccessFailed(CheckLocalFileAccess(context, scan.version_manifest, /*is_directory=*/false, &policy));
	}
	return policy;
}

inline void AddScanKwargs(duckdb::TypedKwargs &options) {
	options.Add("catalog", duckdb::LogicalType::ANY)
	    .Add("asset", duckdb::LogicalType::ANY)
	    .Add("slices", duckdb::LogicalType::ANY)
	    .Add("point_axes", duckdb::LogicalType::ANY)
	    .Add("points", duckdb::LogicalType::ANY)
	    .Add("locations", duckdb::LogicalType::ANY)
	    .Add("bbox", duckdb::LogicalType::ANY)
	    .Add("time_range", duckdb::LogicalType::ANY)
	    .Add("level", duckdb::LogicalType::ANY)
	    .Add("allow_preliminary", duckdb::LogicalType::ANY)
	    .Add("init_time", duckdb::LogicalType::ANY)
	    .Add("lead_range", duckdb::LogicalType::ANY)
	    .Add("memory_bytes", duckdb::LogicalType::ANY)
	    .Add("objective", duckdb::LogicalType::ANY)
	    .Add("version_manifest", duckdb::LogicalType::ANY);
}

} // namespace zarrzuela
