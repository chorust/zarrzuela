#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {

// Registers the native `zarrzuela_plan` preview table function.
void RegisterZarrzuelaPlan(ExtensionLoader &loader);

} // namespace duckdb
