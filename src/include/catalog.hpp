#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {

// Registers the native `zarrzuela_catalog` table function.
void RegisterZarrzuelaCatalog(ExtensionLoader &loader);

} // namespace duckdb
