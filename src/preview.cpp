#include "preview.hpp"

#include "ffi_util.hpp"
#include "scan.hpp"

#include "duckdb/function/table_function.hpp"

#include <vector>

namespace {

using zarrzuela::AddScanKwargs;
using zarrzuela::CheckScanAccess;
using zarrzuela::DecodeScanRequest;
using zarrzuela::GetOrCreateRuntime;
using zarrzuela::MakeSv;
using zarrzuela::OwnedScanArgs;
using zarrzuela::PlanProjection;
using zarrzuela::PopulateResultTableSchema;
using zarrzuela::ResultTablePtr;
using zarrzuela::ResultTableState;
using zarrzuela::RunFfiWithInterruptPolling;
using zarrzuela::ScanResultTable;
using zarrzuela::ThrowFfiError;

struct OwnedPlanRequest {
	OwnedScanArgs scan;
	PlanProjection projection;

	struct Materialized {
		std::vector<ZzStringView> proj_views;
		ZzPlanRequest req{};
	};

	Materialized Materialize(const ZzAccessPolicy &policy) const {
		Materialized out;
		out.req.abi_version = ZARRZUELA_FFI_ABI_VERSION;
		out.req.struct_size = static_cast<uint32_t>(sizeof(ZzPlanRequest));
		out.req.scan = scan.Materialize();
		out.req.has_projection = projection.specified ? 1 : 0;
		if (projection.specified) {
			out.proj_views.reserve(projection.columns.size());
			for (const auto &col : projection.columns) {
				out.proj_views.push_back(MakeSv(col));
			}
			out.req.projection_cols = out.proj_views.empty() ? nullptr : out.proj_views.data();
			out.req.projection_cols_len = out.proj_views.size();
		}
		out.req.access = policy;
		return out;
	}
};

ResultTablePtr ExecutePlanFfi(duckdb::ClientContext &context, const OwnedPlanRequest &owned) {
	auto policy = CheckScanAccess(context, owned.scan);
	auto runtime = GetOrCreateRuntime(context);
	auto materialized = owned.Materialize(policy.ToFfiPolicy());

	ZzResultTableHandle *raw_table = nullptr;
	ZzError err{};
	uint32_t rc = RunFfiWithInterruptPolling(
	    context,
	    [&](ZzCancelHandle *cancel) {
		    return zarrzuela_plan_query(runtime->Get(), &materialized.req, cancel, &raw_table, &err);
	    },
	    [&](uint32_t call_rc) {
		    if (call_rc == ZZ_OK && raw_table != nullptr) {
			    zarrzuela_table_free(raw_table);
			    raw_table = nullptr;
		    } else {
			    zarrzuela_error_free(&err);
		    }
	    });
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	return ResultTablePtr(raw_table);
}

struct PlanBindData final : public duckdb::TableFunctionData {
	OwnedPlanRequest request;
	size_t column_count = 0;
};

duckdb::unique_ptr<duckdb::FunctionData> PlanBind(duckdb::ClientContext &context,
                                                  duckdb::TableFunctionBindInput &input,
                                                  duckdb::vector<duckdb::LogicalType> &return_types,
                                                  duckdb::vector<duckdb::Identifier> &names) {
	auto bind_data = duckdb::make_uniq<PlanBindData>();
	bind_data->request.scan = DecodeScanRequest(input, &bind_data->request.projection);

	ResultTablePtr table = ExecutePlanFfi(context, bind_data->request);
	PopulateResultTableSchema(table.get(), return_types, names);
	bind_data->column_count = return_types.size();
	return bind_data;
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> PlanInitGlobal(duckdb::ClientContext &context,
                                                                    duckdb::TableFunctionInitInput &input) {
	const auto &bind_data = input.bind_data->Cast<PlanBindData>();

	// Recheck host permissions and re-evaluate preview at execution time (handles PREPARE -> SET -> EXECUTE).
	return duckdb::make_uniq<ResultTableState>(ExecutePlanFfi(context, bind_data.request), input, bind_data.column_count);
}

} // namespace

namespace duckdb {

void RegisterZarrzuelaPlan(ExtensionLoader &loader) {
	TableFunction plan_fn(
	    "zarrzuela_plan",
	    {LogicalType::VARCHAR, LogicalType::VARCHAR},
	    ScanResultTable,
	    PlanBind,
	    PlanInitGlobal);

	plan_fn.projection_pushdown = true;
	plan_fn.filter_pushdown = false;

	plan_fn.GetSignature().WithTypedKwargs("options", [](TypedKwargs &options) {
		AddScanKwargs(options);
		options.Add("projection", LogicalType::ANY);
	});

	loader.RegisterFunction(plan_fn);
}

} // namespace duckdb
