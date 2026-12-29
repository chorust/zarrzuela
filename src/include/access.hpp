#pragma once

#include "zarrzuela_ffi.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace duckdb {
class ClientContext;
} // namespace duckdb

namespace zarrzuela {

enum class AccessCheckCode {
	Ok = 0,
	AccessDenied,
	InvalidSelection,
	UnsupportedLayout,
};

enum class TargetKind {
	LocalPath,
	GcsUri,
	Collection,
	UnsupportedScheme,
};

struct AccessCheckResult {
	AccessCheckCode code = AccessCheckCode::Ok;
	TargetKind kind = TargetKind::LocalPath;
	std::string canonical_target;
	std::string message; // Always sanitized; never echoes credentials or signed queries.

	bool Ok() const {
		return code == AccessCheckCode::Ok;
	}
	ZzErrorCode ToFfiErrorCode() const;
	std::string FormatError() const;
};

// Pure validation helpers (no DuckDB dependency; directly unit-testable).
bool ContainsCredentialMaterial(std::string_view raw);
AccessCheckResult ValidateAndClassifyTarget(std::string_view raw, bool allow_collection, bool require_local);
AccessCheckResult ValidateRelativePath(std::string_view raw);
bool CheckLocalPathAgainstAllowlist(std::string_view path,
                                    bool enable_external_access,
                                    const std::vector<std::string> &allowed_paths,
                                    const std::vector<std::string> &allowed_directories);
bool IsFileSystemNameDisabled(const std::vector<std::string> &disabled_filesystems,
                              std::string_view candidate_name);

// Immutable host permission snapshot captured at bind or execution time.
// Owns backing string storage referenced by ToFfiPolicy().
class AccessPolicySnapshot {
public:
	bool enable_external_access = false;
	bool allow_local_filesystem = false;
	bool allow_gcs = false;
	bool custom_filesystem = false;
	std::vector<std::string> allowed_paths;
	std::vector<std::string> allowed_directories;
	std::vector<std::string> disabled_filesystems;
	uint64_t access_epoch = 0;

	static AccessPolicySnapshot Capture(duckdb::ClientContext &context);
	ZzAccessPolicy ToFfiPolicy() const;

private:
	mutable std::vector<ZzStringView> ffi_allowed_paths_;
	mutable std::vector<ZzStringView> ffi_allowed_directories_;
};

uint64_t ComputeAccessEpoch(const AccessPolicySnapshot &snapshot);

// Host checks callable at both bind and execution (PREPARE -> EXECUTE).
AccessCheckResult CheckEmbeddedCatalogAccess(duckdb::ClientContext &context);
AccessCheckResult CheckSourceAccess(duckdb::ClientContext &context,
                                    std::string_view source,
                                    bool allow_collection,
                                    const AccessPolicySnapshot *snapshot = nullptr);
AccessCheckResult CheckLocalFileAccess(duckdb::ClientContext &context,
                                       std::string_view path,
                                       bool is_directory,
                                       const AccessPolicySnapshot *snapshot = nullptr);

// Throws the appropriate DuckDB exception on denial/invalid input.
void ThrowIfAccessFailed(const AccessCheckResult &result);

} // namespace zarrzuela
