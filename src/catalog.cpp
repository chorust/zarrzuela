#include "catalog.hpp"

#include "access.hpp"
#include "ffi_util.hpp"
#include "scan.hpp"

#include "duckdb/function/table_function.hpp"

#include <string>

namespace {

using zarrzuela::AccessPolicySnapshot;
using zarrzuela::CheckEmbeddedCatalogAccess;
using zarrzuela::CheckLocalFileAccess;
using zarrzuela::GetOrCreateRuntime;
using zarrzuela::MakeSv;
using zarrzuela::PopulateResultTableSchema;
using zarrzuela::RequireVarcharValue;
using zarrzuela::ResultTablePtr;
using zarrzuela::ResultTableState;
using zarrzuela::ScanResultTable;
using zarrzuela::ThrowFfiError;
using zarrzuela::ThrowIfAccessFailed;

ResultTablePtr ExecuteCatalogFfi(duckdb::ClientContext &context,
                                 bool has_catalog,
                                 const std::string &catalog_path) {
	auto policy = AccessPolicySnapshot::Capture(context);
	if (has_catalog) {
		ThrowIfAccessFailed(CheckLocalFileAccess(context, catalog_path, /*is_directory=*/false, &policy));
	} else {
		ThrowIfAccessFailed(CheckEmbeddedCatalogAccess(context));
	}

	auto runtime = GetOrCreateRuntime(context);
	ZzCatalogRequest req{};
	req.abi_version = ZARRZUELA_FFI_ABI_VERSION;
	req.struct_size = static_cast<uint32_t>(sizeof(ZzCatalogRequest));
	req.has_catalog = has_catalog ? 1 : 0;
	req.catalog = has_catalog ? MakeSv(catalog_path) : ZzStringView{nullptr, 0};
	req.access = policy.ToFfiPolicy();

	ZzResultTableHandle *raw_table = nullptr;
	ZzError err{};
	uint32_t rc = zarrzuela_catalog_query(runtime->Get(), &req, &raw_table, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	return ResultTablePtr(raw_table);
}

struct CatalogBindData final : public duckdb::TableFunctionData {
	bool has_catalog = false;
	std::string catalog_path;
	size_t column_count = 0;
};

duckdb::unique_ptr<duckdb::FunctionData> CatalogBind(duckdb::ClientContext &context,
                                                     duckdb::TableFunctionBindInput &input,
                                                     duckdb::vector<duckdb::LogicalType> &return_types,
                                                     duckdb::vector<duckdb::Identifier> &names) {
	auto bind_data = duckdb::make_uniq<CatalogBindData>();

	for (const auto &entry : input.named_parameters) {
		const std::string &key = entry.first.GetIdentifierName();
		const duckdb::Value &val = entry.second;
		if (val.IsNull()) {
			continue;
		}
		if (entry.first == "catalog") {
			if (bind_data->has_catalog) {
				throw duckdb::InvalidInputException("invalid_selection: catalog specified more than once");
			}
			bind_data->has_catalog = true;
			bind_data->catalog_path = RequireVarcharValue(val, "catalog");
		} else {
			throw duckdb::InvalidInputException("invalid_selection: unknown named argument '%s'", key);
		}
	}

	ResultTablePtr table = ExecuteCatalogFfi(context, bind_data->has_catalog, bind_data->catalog_path);
	PopulateResultTableSchema(table.get(), return_types, names);
	bind_data->column_count = return_types.size();
	return bind_data;
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> CatalogInitGlobal(duckdb::ClientContext &context,
                                                                       duckdb::TableFunctionInitInput &input) {
	const auto &bind_data = input.bind_data->Cast<CatalogBindData>();

	// Recheck host access and load catalog rows at execution time (handles PREPARE -> SET -> EXECUTE).
	return duckdb::make_uniq<ResultTableState>(ExecuteCatalogFfi(context, bind_data.has_catalog, bind_data.catalog_path),
	                                           input, bind_data.column_count);
}

} // namespace

namespace duckdb {

void RegisterZarrzuelaCatalog(ExtensionLoader &loader) {
	TableFunction catalog_fn("zarrzuela_catalog", {}, ScanResultTable, CatalogBind, CatalogInitGlobal);
	catalog_fn.projection_pushdown = true;
	catalog_fn.filter_pushdown = false;
	catalog_fn.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
		options.Add("catalog", LogicalType::ANY);
	});
	loader.RegisterFunction(catalog_fn);
}

} // namespace duckdb
