#pragma once

#include "zarrzuela_ffi.h"

#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/storage/object_cache.hpp"

namespace zarrzuela {

// Non-evictable per-database runtime handle attached to DuckDB's ObjectCache.
class RuntimeCacheEntry final : public duckdb::ObjectCacheEntry {
public:
	static duckdb::string ObjectType() {
		return "zarrzuela_runtime";
	}
	duckdb::string GetObjectType() override {
		return ObjectType();
	}
	duckdb::optional_idx GetEstimatedCacheMemory() const override {
		// Invalid index prevents LRU eviction while the database is open.
		return duckdb::optional_idx();
	}

	RuntimeCacheEntry();
	~RuntimeCacheEntry() override;

	RuntimeCacheEntry(const RuntimeCacheEntry &) = delete;
	RuntimeCacheEntry &operator=(const RuntimeCacheEntry &) = delete;

	ZzRuntimeHandle *Get() const {
		return runtime_;
	}

private:
	ZzRuntimeHandle *runtime_ = nullptr;
};

// Per-connection handle attached to ClientContext::registered_state.
// Destroying the connection releases its private report history.
class ConnectionStateEntry final : public duckdb::ClientContextState {
public:
	explicit ConnectionStateEntry(duckdb::shared_ptr<RuntimeCacheEntry> runtime);
	~ConnectionStateEntry() override;

	ConnectionStateEntry(const ConnectionStateEntry &) = delete;
	ConnectionStateEntry &operator=(const ConnectionStateEntry &) = delete;

	ZzConnectionHandle *Get() const {
		return conn_;
	}

private:
	duckdb::shared_ptr<RuntimeCacheEntry> runtime_;
	ZzConnectionHandle *conn_ = nullptr;
};

duckdb::shared_ptr<RuntimeCacheEntry> GetOrCreateRuntime(duckdb::ClientContext &context);
duckdb::shared_ptr<ConnectionStateEntry> GetOrCreateConnection(duckdb::ClientContext &context);

// Registers the native `zarrzuela_scan` table function (never bare `read_zarr`).
void RegisterScanFunction(duckdb::ExtensionLoader &loader);
inline void RegisterZarrzuelaScan(duckdb::ExtensionLoader &loader) {
	RegisterScanFunction(loader);
}

} // namespace zarrzuela
