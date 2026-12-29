#include "reports.hpp"

#include "ffi_util.hpp"
#include "scan.hpp"

#include "duckdb/function/table_function.hpp"

#include <utility>

namespace {

using zarrzuela::ConnectionStateEntry;
using zarrzuela::GetOrCreateConnection;
using zarrzuela::PopulateResultTableSchema;
using zarrzuela::ResultTablePtr;
using zarrzuela::ResultTableState;
using zarrzuela::ScanResultTable;
using zarrzuela::ThrowFfiError;

ResultTablePtr ExecuteReportsFfi(const duckdb::shared_ptr<ConnectionStateEntry> &conn) {
	ZzResultTableHandle *raw_table = nullptr;
	ZzError err{};
	uint32_t rc = zarrzuela_reports_query(conn->Get(), &raw_table, &err);
	if (rc != ZZ_OK) {
		ThrowFfiError(rc, err);
	}
	return ResultTablePtr(raw_table);
}

struct ReportsBindData final : public duckdb::TableFunctionData {
	size_t column_count = 0;
};

duckdb::unique_ptr<duckdb::FunctionData> ReportsBind(duckdb::ClientContext &context,
                                                     duckdb::TableFunctionBindInput &,
                                                     duckdb::vector<duckdb::LogicalType> &return_types,
                                                     duckdb::vector<duckdb::Identifier> &names) {
	auto conn = GetOrCreateConnection(context);
	ResultTablePtr table = ExecuteReportsFfi(conn);

	auto bind_data = duckdb::make_uniq<ReportsBindData>();
	PopulateResultTableSchema(table.get(), return_types, names);
	bind_data->column_count = return_types.size();
	return bind_data;
}

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> ReportsInitGlobal(duckdb::ClientContext &context,
                                                                       duckdb::TableFunctionInitInput &input) {
	const auto &bind_data = input.bind_data->Cast<ReportsBindData>();

	// Always snapshot live connection-local reports at execution time so prepared/repeated
	// executions observe new terminal scans without mutating history.
	auto conn = GetOrCreateConnection(context);
	auto state = duckdb::make_uniq<ResultTableState>(ExecuteReportsFfi(conn), input, bind_data.column_count);
	state->conn = std::move(conn);
	return state;
}

} // namespace

namespace duckdb {

void RegisterZarrzuelaReports(ExtensionLoader &loader) {
	TableFunction reports_fn("zarrzuela_reports", {}, ScanResultTable, ReportsBind, ReportsInitGlobal);
	reports_fn.projection_pushdown = true;
	reports_fn.filter_pushdown = false;
	loader.RegisterFunction(reports_fn);
}

} // namespace duckdb
