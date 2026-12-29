#include "scan.hpp"

#include "access.hpp"
#include "ffi_util.hpp"

#include "duckdb/common/table_column.hpp"
#include "duckdb/common/vector/constant_vector.hpp"
#include "duckdb/function/table_function.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace zarrzuela {
namespace {

struct DescriptorDeleter {
	void operator()(ZzDescriptorHandle *ptr) const {
		if (ptr != nullptr) {
			zarrzuela_descriptor_free(ptr);
		}
	}
};

struct ZarrzuelaBindData final : public duckdb::TableFunctionData {
	std::string source;
	std::string catalog;
	bool has_catalog = false;
	std::string version_manifest;
	bool has_manifest = false;
	std::unique_ptr<ZzDescriptorHandle, DescriptorDeleter> descriptor;
	size_t column_count = 0;
};

struct BatchLeaseGuard {
	ZzExecutionHandle *exec = nullptr;
	ZzBatchHandle *lease = nullptr;
	~BatchLeaseGuard() {
		if (lease != nullptr) {
			zarrzuela_scan_release_batch(exec, lease);
			lease = nullptr;
		}
	}
};

struct ZarrzuelaGlobalState final : public duckdb::GlobalTableFunctionState {
	duckdb::shared_ptr<ConnectionStateEntry> conn;
	ZzExecutionHandle *exec = nullptr;
	std::vector<uint32_t> projected_schema_ids;
	bool exhausted = false;

	~ZarrzuelaGlobalState() override {
		if (exec != nullptr) {
			// Do not mark early LIMIT shutdowns as `cancelled`; explicit interrupts
			// call `zarrzuela_scan_cancel` inside `ZarrzuelaScan`.
			zarrzuela_scan_close(exec);
			exec = nullptr;
		}
	}

	duckdb::idx_t MaxThreads() const override {
		return 1;
	}
};

duckdb::unique_ptr<duckdb::FunctionData> ZarrzuelaBind(duckdb::ClientContext &context,
                                                        duckdb::TableFunctionBindInput &input,
                                                        duckdb::vector<duckdb::LogicalType> &return_types,
                                                        duckdb::vector<duckdb::Identifier> &names) {
	auto owned = DecodeScanRequest(input);

	auto policy = CheckScanAccess(context, owned);
	auto runtime = GetOrCreateRuntime(context);
	ZzScanRequest req = owned.Materialize();
	ZzAccessPolicy ffi_policy = policy.ToFfiPolicy();
	ZzDescriptorHandle *raw_desc = nullptr;
	ZzError err{};
	uint32_t rc = RunFfiWithInterruptPolling(
	    context,
	    [&](ZzCancelHandle *cancel) {
		    return zarrzuela_scan_bind(runtime->Get(), &req, &ffi_policy, cancel, &raw_desc, &err);
	    },
	    [&](uint32_t call_rc) {
		    if (call_rc == ZZ_OK && raw_desc != nullptr) {
			    zarrzuela_descriptor_free(raw_desc);
			    raw_desc = nullptr;
		    } else {
			    zarrzuela_error_free(&err);
		    }
	    });
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}

	auto bind_data = duckdb::make_uniq<ZarrzuelaBindData>();
	bind_data->source = std::move(owned.source);
	bind_data->has_catalog = owned.has_catalog;
	bind_data->catalog = std::move(owned.catalog);
	bind_data->has_manifest = owned.has_version_manifest;
	bind_data->version_manifest = std::move(owned.version_manifest);
	bind_data->descriptor.reset(raw_desc);

	bind_data->column_count = zarrzuela_descriptor_column_count(raw_desc);
	for (size_t i = 0; i < bind_data->column_count; ++i) {
		ZzColumnSchema col{};
		ZzError col_err{};
		uint32_t crc = zarrzuela_descriptor_column(raw_desc, i, &col, &col_err);
		if (crc != ZZ_OK) {
			ThrowFfiError(crc, col_err);
		}
		duckdb::LogicalType dtype = ToDuckDBType(col.col_type);
		duckdb::string name = ReadSchemaColumnName(col);
		return_types.push_back(dtype);
		names.emplace_back(name);
	}

	return bind_data;
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> ZarrzuelaInitGlobal(duckdb::ClientContext &context,
                                                                         duckdb::TableFunctionInitInput &input) {
	const auto &bind_data = input.bind_data->Cast<ZarrzuelaBindData>();

	// Recheck executing connection's permissions on every EXECUTE (handles PREPARE -> SET -> EXECUTE).
	auto policy = AccessPolicySnapshot::Capture(context);
	ThrowIfAccessFailed(CheckSourceAccess(context, bind_data.source, /*allow_collection=*/true, &policy));
	if (bind_data.has_catalog) {
		ThrowIfAccessFailed(CheckLocalFileAccess(context, bind_data.catalog, /*is_directory=*/false, &policy));
	}
	if (bind_data.has_manifest) {
		ThrowIfAccessFailed(CheckLocalFileAccess(context, bind_data.version_manifest, /*is_directory=*/false, &policy));
	}

	auto state = duckdb::make_uniq<ZarrzuelaGlobalState>();
	state->conn = GetOrCreateConnection(context);

	state->projected_schema_ids = ProjectedSchemaIds(input, bind_data.column_count);
	const auto &ids = state->projected_schema_ids;
	ZzStartRequest start_req{};
	start_req.abi_version = ZARRZUELA_FFI_ABI_VERSION;
	start_req.struct_size = static_cast<uint32_t>(sizeof(ZzStartRequest));
	start_req.has_projection = 1;
	start_req.projection_col_indices = ids.empty() ? nullptr : ids.data();
	start_req.projection_col_indices_len = ids.size();
	start_req.max_batch_rows = STANDARD_VECTOR_SIZE;
	start_req.access = policy.ToFfiPolicy();

	ZzError err{};
	uint32_t rc = RunFfiWithInterruptPolling(
	    context,
	    [&](ZzCancelHandle *cancel) {
		    return zarrzuela_scan_start(state->conn->Get(), bind_data.descriptor.get(), &start_req, cancel,
		                                &state->exec, &err);
	    },
	    [&](uint32_t call_rc) {
		    if (call_rc == ZZ_OK && state->exec != nullptr) {
			    zarrzuela_scan_cancel(state->exec);
			    zarrzuela_scan_close(state->exec);
			    state->exec = nullptr;
		    } else {
			    zarrzuela_error_free(&err);
		    }
	    });
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	return state;
}

void ZarrzuelaScan(duckdb::ClientContext &context, duckdb::TableFunctionInput &data, duckdb::DataChunk &output) {
	auto &state = data.global_state->Cast<ZarrzuelaGlobalState>();
	if (state.exhausted || state.exec == nullptr) {
		output.SetChildCardinality(0);
		return;
	}

	while (true) {
		if (context.IsInterrupted()) {
			zarrzuela_scan_cancel(state.exec);
			zarrzuela_scan_close(state.exec);
			state.exec = nullptr;
			state.exhausted = true;
			throw duckdb::InterruptException();
		}

		ZzBatchView view{};
		ZzError err{};
		uint32_t status = zarrzuela_scan_next(state.exec, 50, &view, &err);
		if (status == ZZ_NEXT_PENDING) {
			continue;
		}
		if (status == ZZ_NEXT_EXHAUSTED) {
			state.exhausted = true;
			zarrzuela_scan_close(state.exec);
			state.exec = nullptr;
			output.SetChildCardinality(0);
			return;
		}
		if (status == ZZ_NEXT_ERROR) {
			zarrzuela_scan_close(state.exec);
			state.exec = nullptr;
			state.exhausted = true;
			ThrowFfiError(err.code, err);
		}
		if (status != ZZ_NEXT_BATCH) {
			zarrzuela_error_free(&err);
			throw duckdb::IOException("transport: unexpected poll status %u from FFI", status);
		}

		// Ensure leased batch is always returned even if copying throws.
		BatchLeaseGuard lease_guard{state.exec, view.lease};
		ValidateBatchView(view);
		if (view.row_count > STANDARD_VECTOR_SIZE) {
			throw duckdb::InvalidInputException("corrupt_data: FFI batch row_count %zu exceeds vector size %zu",
			                                    view.row_count, static_cast<size_t>(STANDARD_VECTOR_SIZE));
		}

		if (state.projected_schema_ids.empty() && output.ColumnCount() != 0) {
			// DuckDB still expects a BOOLEAN vector for its virtual empty column.
			output.data[0].SetVectorType(duckdb::VectorType::CONSTANT_VECTOR);
			duckdb::ConstantVector::SetNull(output.data[0], true);
		} else {
			CopyProjectedColumns(view, state.projected_schema_ids, 0, view.row_count, output);
		}
		output.SetChildCardinality(static_cast<duckdb::idx_t>(view.row_count));
		return;
	}
}

} // namespace

RuntimeCacheEntry::RuntimeCacheEntry() {
	VerifyFfiAbiVersion();
	ZzError err{};
	uint32_t rc = zarrzuela_runtime_create(&runtime_, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
}

RuntimeCacheEntry::~RuntimeCacheEntry() {
	if (runtime_ != nullptr) {
		zarrzuela_runtime_destroy(runtime_);
		runtime_ = nullptr;
	}
}

ConnectionStateEntry::ConnectionStateEntry(duckdb::shared_ptr<RuntimeCacheEntry> runtime)
    : runtime_(std::move(runtime)) {
	ZzError err{};
	uint32_t rc = zarrzuela_connection_create(runtime_->Get(), &conn_, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
}

ConnectionStateEntry::~ConnectionStateEntry() {
	if (conn_ != nullptr) {
		zarrzuela_connection_destroy(conn_);
		conn_ = nullptr;
	}
}

duckdb::shared_ptr<RuntimeCacheEntry> GetOrCreateRuntime(duckdb::ClientContext &context) {
	auto &cache = duckdb::ObjectCache::GetObjectCache(context);
	return cache.GetOrCreate<RuntimeCacheEntry>("zarrzuela.runtime");
}

duckdb::shared_ptr<ConnectionStateEntry> GetOrCreateConnection(duckdb::ClientContext &context) {
	auto runtime = GetOrCreateRuntime(context);
	return context.registered_state->GetOrCreate<ConnectionStateEntry>("zarrzuela.connection", runtime);
}

void RegisterScanFunction(duckdb::ExtensionLoader &loader) {
	duckdb::TableFunction scan_fn(
	    "zarrzuela_scan",
	    {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR},
	    ZarrzuelaScan,
	    ZarrzuelaBind,
	    ZarrzuelaInitGlobal);

	scan_fn.projection_pushdown = true;
	// Without this virtual column DuckDB requests schema column 0 for count(*).
	scan_fn.get_virtual_columns = [](duckdb::ClientContext &, duckdb::optional_ptr<duckdb::FunctionData>) {
		duckdb::virtual_column_map_t columns;
		columns.emplace(duckdb::COLUMN_IDENTIFIER_EMPTY, duckdb::TableColumn("", duckdb::LogicalType::BOOLEAN));
		return columns;
	};
	scan_fn.filter_pushdown = false;

	// Use LogicalType::ANY for nested selector containers so DuckDB literals
	// like MAP {'time': [0, 24]} (INTEGER[]) and BIGINT[][] both bind cleanly.
	scan_fn.GetSignature().WithTypedKwargs("options", [](duckdb::TypedKwargs &options) {
		AddScanKwargs(options);
	});

	loader.RegisterFunction(scan_fn);
}

} // namespace zarrzuela
