#include "catalog.hpp"
#include "ffi_util.hpp"
#include "preview.hpp"
#include "reports.hpp"
#include "scan.hpp"

#include "duckdb/main/extension/extension_loader.hpp"

#ifdef ZARRZUELA_TESTING
#include "duckdb/function/table_function.hpp"

#include <string>

namespace zarrzuela {
namespace {

struct TestStatusBindData final : public duckdb::TableFunctionData {
	enum class Op {
		SetGcsEndpoint,
		SetScope,
		RevokeScope,
		SetAdcEndpoint,
		RunAdcMatrix,
	};
	Op op = Op::RunAdcMatrix;
	std::string arg1;
	std::string arg2;
};

struct TestStatusState final : public duckdb::GlobalTableFunctionState {
	bool done = false;
};

duckdb::unique_ptr<duckdb::FunctionData> BindStatusOp(TestStatusBindData::Op op,
                                                      duckdb::TableFunctionBindInput &input,
                                                      duckdb::vector<duckdb::LogicalType> &return_types,
                                                      duckdb::vector<duckdb::Identifier> &names) {
	auto data = duckdb::make_uniq<TestStatusBindData>();
	data->op = op;
	if (!input.inputs.empty() && !input.inputs[0].IsNull()) {
		data->arg1 = duckdb::StringValue::Get(input.inputs[0]);
	}
	if (input.inputs.size() >= 2 && !input.inputs[1].IsNull()) {
		data->arg2 = duckdb::StringValue::Get(input.inputs[1]);
	}
	return_types.push_back(duckdb::LogicalType::VARCHAR);
	names.emplace_back("status");
	return data;
}

void ExecTestStatus(duckdb::ClientContext &context,
                    duckdb::TableFunctionInput &data,
                    duckdb::DataChunk &output) {
	auto &state = data.global_state->Cast<TestStatusState>();
	if (state.done) {
		output.SetChildCardinality(0);
		return;
	}
	state.done = true;
	const auto &bind = data.bind_data->Cast<TestStatusBindData>();
	auto runtime = GetOrCreateRuntime(context);
	ZzError err{};
	uint32_t rc = ZZ_OK;
	switch (bind.op) {
	case TestStatusBindData::Op::SetGcsEndpoint:
		rc = zarrzuela_test_set_gcs_endpoint_ffi(runtime->Get(), MakeSv(bind.arg1), &err);
		break;
	case TestStatusBindData::Op::SetScope:
		rc = zarrzuela_test_set_scope_ffi(runtime->Get(), MakeSv(bind.arg1), MakeSv(bind.arg2), &err);
		break;
	case TestStatusBindData::Op::RevokeScope:
		rc = zarrzuela_test_revoke_scope_ffi(runtime->Get(), MakeSv(bind.arg1), MakeSv(bind.arg2), &err);
		break;
	case TestStatusBindData::Op::SetAdcEndpoint:
		rc = zarrzuela_test_set_adc_endpoint_ffi(runtime->Get(), MakeSv(bind.arg1), MakeSv(bind.arg2), &err);
		break;
	case TestStatusBindData::Op::RunAdcMatrix:
		rc = zarrzuela_test_run_adc_matrix_ffi(runtime->Get(), &err);
		break;
	}
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	auto *out = duckdb::FlatVector::GetDataMutable<duckdb::string_t>(output.data[0]);
	out[0] = duckdb::StringVector::AddString(output.data[0], "ok");
	output.SetChildCardinality(1);
}

duckdb::unique_ptr<duckdb::FunctionData> BindTestLastReport(duckdb::ClientContext &context,
                                                            duckdb::TableFunctionBindInput &,
                                                            duckdb::vector<duckdb::LogicalType> &return_types,
                                                            duckdb::vector<duckdb::Identifier> &names) {
	auto conn = GetOrCreateConnection(context);
	ZzResultTableHandle *raw_table = nullptr;
	ZzError err{};
	uint32_t rc = zarrzuela_test_last_report_ffi(conn->Get(), &raw_table, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	ResultTablePtr table(raw_table);
	PopulateResultTableSchema(table.get(), return_types, names);
	return duckdb::make_uniq<duckdb::TableFunctionData>();
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> InitTestLastReport(duckdb::ClientContext &context,
                                                                        duckdb::TableFunctionInitInput &input) {
	auto conn = GetOrCreateConnection(context);
	ZzResultTableHandle *raw_table = nullptr;
	ZzError err{};
	uint32_t rc = zarrzuela_test_last_report_ffi(conn->Get(), &raw_table, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	return duckdb::make_uniq<ResultTableState>(ResultTablePtr(raw_table), input, zarrzuela_table_column_count(raw_table));
}

void RegisterTestControlFunctions(duckdb::ExtensionLoader &loader) {
	auto init_status = [](duckdb::ClientContext &, duckdb::TableFunctionInitInput &) {
		return duckdb::unique_ptr<duckdb::GlobalTableFunctionState>(duckdb::make_uniq<TestStatusState>());
	};

	loader.RegisterFunction(duckdb::TableFunction(
	    "zarrzuela_test_set_gcs_endpoint", {duckdb::LogicalType::VARCHAR}, ExecTestStatus,
	    [](duckdb::ClientContext &, duckdb::TableFunctionBindInput &in,
	       duckdb::vector<duckdb::LogicalType> &types, duckdb::vector<duckdb::Identifier> &names) {
		    return BindStatusOp(TestStatusBindData::Op::SetGcsEndpoint, in, types, names);
	    },
	    init_status));

	loader.RegisterFunction(duckdb::TableFunction(
	    "zarrzuela_test_set_scope", {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR}, ExecTestStatus,
	    [](duckdb::ClientContext &, duckdb::TableFunctionBindInput &in,
	       duckdb::vector<duckdb::LogicalType> &types, duckdb::vector<duckdb::Identifier> &names) {
		    return BindStatusOp(TestStatusBindData::Op::SetScope, in, types, names);
	    },
	    init_status));

	loader.RegisterFunction(duckdb::TableFunction(
	    "zarrzuela_test_revoke_scope", {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR}, ExecTestStatus,
	    [](duckdb::ClientContext &, duckdb::TableFunctionBindInput &in,
	       duckdb::vector<duckdb::LogicalType> &types, duckdb::vector<duckdb::Identifier> &names) {
		    return BindStatusOp(TestStatusBindData::Op::RevokeScope, in, types, names);
	    },
	    init_status));

	loader.RegisterFunction(duckdb::TableFunction(
	    "zarrzuela_test_set_adc_endpoint", {duckdb::LogicalType::VARCHAR, duckdb::LogicalType::VARCHAR}, ExecTestStatus,
	    [](duckdb::ClientContext &, duckdb::TableFunctionBindInput &in,
	       duckdb::vector<duckdb::LogicalType> &types, duckdb::vector<duckdb::Identifier> &names) {
		    return BindStatusOp(TestStatusBindData::Op::SetAdcEndpoint, in, types, names);
	    },
	    init_status));

	loader.RegisterFunction(duckdb::TableFunction(
	    "zarrzuela_test_run_adc_matrix", {}, ExecTestStatus,
	    [](duckdb::ClientContext &, duckdb::TableFunctionBindInput &in,
	       duckdb::vector<duckdb::LogicalType> &types, duckdb::vector<duckdb::Identifier> &names) {
		    return BindStatusOp(TestStatusBindData::Op::RunAdcMatrix, in, types, names);
	    },
	    init_status));

	duckdb::TableFunction last_report_fn("zarrzuela_test_last_report", {}, ScanResultTable, BindTestLastReport,
	                                     InitTestLastReport);
	last_report_fn.projection_pushdown = true;
	loader.RegisterFunction(last_report_fn);
}

} // namespace
} // namespace zarrzuela
#endif // ZARRZUELA_TESTING

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(zarrzuela, loader) {
	zarrzuela::VerifyFfiAbiVersion();
	zarrzuela::RegisterZarrzuelaScan(loader);
	duckdb::RegisterZarrzuelaCatalog(loader);
	duckdb::RegisterZarrzuelaPlan(loader);
	duckdb::RegisterZarrzuelaReports(loader);
#ifdef ZARRZUELA_TESTING
	zarrzuela::RegisterTestControlFunctions(loader);
#endif
}

} // extern "C"
