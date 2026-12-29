#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {

// Registers the native `zarrzuela_reports` connection-local report table function.
void RegisterZarrzuelaReports(ExtensionLoader &loader);

} // namespace duckdb
