#include "access.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>

#ifndef ZARRZUELA_ACCESS_NO_DUCKDB
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_opener.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_file_opener.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/settings.hpp"
#endif

namespace zarrzuela {
namespace {

std::string ToLowerAscii(std::string_view input) {
	std::string out;
	out.reserve(input.size());
	for (unsigned char ch : input) {
		out.push_back(static_cast<char>(std::tolower(ch)));
	}
	return out;
}

std::string TrimAscii(std::string_view input) {
	size_t start = 0;
	while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
		++start;
	}
	size_t end = input.size();
	while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
		--end;
	}
	return std::string(input.substr(start, end - start));
}

bool HasControlChars(std::string_view input) {
	for (unsigned char ch : input) {
		if (ch < 0x20 || ch == 0x7f) {
			return true;
		}
	}
	return false;
}

#ifndef ZARRZUELA_ACCESS_NO_DUCKDB
std::vector<std::string> SplitCsvTrimmed(std::string_view csv) {
	std::vector<std::string> out;
	size_t pos = 0;
	while (pos <= csv.size()) {
		size_t comma = csv.find(',', pos);
		std::string_view piece = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
		std::string trimmed = TrimAscii(piece);
		if (!trimmed.empty()) {
			out.push_back(std::move(trimmed));
		}
		if (comma == std::string_view::npos) {
			break;
		}
		pos = comma + 1;
	}
	return out;
}
#endif

bool HasUriUserInfo(std::string_view raw) {
	size_t pos = 0;
	while ((pos = raw.find("://", pos)) != std::string_view::npos) {
		size_t auth_start = pos + 3;
		size_t auth_end = raw.find_first_of("/?# \t\"')", auth_start);
		if (auth_end == std::string_view::npos) {
			auth_end = raw.size();
		}
		std::string_view authority = raw.substr(auth_start, auth_end - auth_start);
		if (authority.find('@') != std::string_view::npos) {
			return true;
		}
		pos = auth_end;
	}
	return false;
}

bool IsBucketCharAllowed(unsigned char ch) {
	return std::isalnum(ch) != 0 || ch == '-' || ch == '_' || ch == '.';
}

bool HasTraversalComponent(std::string_view path_str) {
	std::filesystem::path p(path_str);
	for (const auto &part : p) {
		if (part == "..") {
			return true;
		}
	}
	return false;
}

std::string NormalizeAbsoluteForCompare(std::string_view raw_path) {
	std::filesystem::path p(raw_path);
	std::error_code ec;
	std::filesystem::path resolved = std::filesystem::weakly_canonical(p, ec);
	if (ec || resolved.empty()) {
		resolved = p.lexically_normal();
	}
	std::string out = resolved.generic_string();
	while (out.size() > 1 && out.back() == '/') {
		out.pop_back();
	}
	return out;
}

bool StartsWithDirectoryBoundary(std::string_view path, std::string_view dir_prefix) {
	if (dir_prefix.empty()) {
		return false;
	}
	std::string norm_dir(dir_prefix);
	while (norm_dir.size() > 1 && norm_dir.back() == '/') {
		norm_dir.pop_back();
	}
	if (norm_dir == "/") {
		return !path.empty() && path.front() == '/';
	}
	if (path == norm_dir) {
		return true;
	}
	return path.size() > norm_dir.size() && path.compare(0, norm_dir.size(), norm_dir) == 0 &&
	       path[norm_dir.size()] == '/';
}

void Fnv1aUpdate(uint64_t &hash, const void *data, size_t len) {
	constexpr uint64_t kPrime = 1099511628211ULL;
	const auto *bytes = static_cast<const unsigned char *>(data);
	for (size_t i = 0; i < len; ++i) {
		hash ^= static_cast<uint64_t>(bytes[i]);
		hash *= kPrime;
	}
}

void Fnv1aUpdateByte(uint64_t &hash, uint8_t value) {
	Fnv1aUpdate(hash, &value, sizeof(value));
}

void Fnv1aUpdateString(uint64_t &hash, const std::string &value) {
	uint64_t len = static_cast<uint64_t>(value.size());
	Fnv1aUpdate(hash, &len, sizeof(len));
	Fnv1aUpdate(hash, value.data(), value.size());
}

AccessCheckResult MakeError(AccessCheckCode code, TargetKind kind, std::string message) {
	AccessCheckResult res;
	res.code = code;
	res.kind = kind;
	res.message = std::move(message);
	return res;
}

} // namespace

ZzErrorCode AccessCheckResult::ToFfiErrorCode() const {
	switch (code) {
	case AccessCheckCode::Ok:
		return ZZ_OK;
	case AccessCheckCode::AccessDenied:
		return ZZ_ERR_ACCESS_DENIED;
	case AccessCheckCode::InvalidSelection:
		return ZZ_ERR_INVALID_SELECTION;
	case AccessCheckCode::UnsupportedLayout:
		return ZZ_ERR_UNSUPPORTED_LAYOUT;
	}
	return ZZ_ERR_ACCESS_DENIED;
}

std::string AccessCheckResult::FormatError() const {
	switch (code) {
	case AccessCheckCode::Ok:
		return "";
	case AccessCheckCode::AccessDenied:
		return "access_denied: " + message;
	case AccessCheckCode::InvalidSelection:
		return "invalid_selection: " + message;
	case AccessCheckCode::UnsupportedLayout:
		return "unsupported_layout: " + message;
	}
	return "access_denied: " + message;
}

bool ContainsCredentialMaterial(std::string_view raw) {
	if (HasUriUserInfo(raw)) {
		return true;
	}
	std::string lower = ToLowerAscii(raw);
	static constexpr std::string_view kNeedles[] = {
	    "x-goog-signature=",
	    "x-goog-credential=",
	    "googleaccessid=",
	    "signature=",
	    "access_token=",
	    "refresh_token=",
	    "id_token=",
	    "client_secret=",
	    "client_id=",
	    "api_key=",
	    "apikey=",
	    "password=",
	    "passwd=",
	    "token=",
	    "secret=",
	    "authorization:",
	    "authorization=",
	    "proxy-authorization:",
	    "bearer ",
	    "ya29.",
	    "1//0",
	    "x-amz-signature=",
	    "x-amz-security-token=",
	};
	for (std::string_view needle : kNeedles) {
		if (lower.find(needle) != std::string_view::npos) {
			return true;
		}
	}
	return false;
}

AccessCheckResult ValidateRelativePath(std::string_view raw) {
	if (raw.empty()) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath, "relative path must not be empty");
	}
	if (HasControlChars(raw)) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "relative path must not contain control characters");
	}
	if (raw.front() == '/' || raw.front() == '\\' || raw.find('\\') != std::string_view::npos) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "array path must be relative without leading slash or backslashes");
	}
	if (raw.find("://") != std::string_view::npos) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "array path must not contain a URI scheme");
	}
	if (raw.find('?') != std::string_view::npos || raw.find('#') != std::string_view::npos) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "array path must not contain query or fragment delimiters");
	}
	if (HasTraversalComponent(raw)) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "path traversal ('..') is forbidden");
	}
	return {};
}

AccessCheckResult ValidateAndClassifyTarget(std::string_view raw, bool allow_collection, bool require_local) {
	if (raw.empty()) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath, "source path must not be empty");
	}
	if (HasControlChars(raw)) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "source path must not contain control characters");
	}
	if (ContainsCredentialMaterial(raw)) {
		return MakeError(AccessCheckCode::AccessDenied, TargetKind::UnsupportedScheme,
		                 "credential-bearing URIs are rejected before open");
	}

	constexpr std::string_view kCollectionPrefix = "collection:";
	if (raw.compare(0, kCollectionPrefix.size(), kCollectionPrefix) == 0) {
		if (!allow_collection || require_local) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::Collection,
			                 "collection references are not allowed for this argument");
		}
		std::string_view id = raw.substr(kCollectionPrefix.size());
		if (id.empty() || id == "." || id == ".." || id.find_first_of("/\\?# ") != std::string_view::npos) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::Collection,
			                 "invalid collection identifier");
		}
		AccessCheckResult ok;
		ok.kind = TargetKind::Collection;
		ok.canonical_target = std::string(raw);
		return ok;
	}

	size_t scheme_sep = raw.find("://");
	if (scheme_sep != std::string_view::npos) {
		std::string_view scheme = raw.substr(0, scheme_sep);
		if (require_local) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::UnsupportedScheme,
			                 "remote URIs are not permitted; a local path is required");
		}
		if (scheme != "gs") {
			return MakeError(AccessCheckCode::UnsupportedLayout, TargetKind::UnsupportedScheme,
			                 "unsupported URI scheme '" + std::string(scheme) + "'");
		}
		std::string_view rest = raw.substr(scheme_sep + 3);
		if (rest.find('?') != std::string_view::npos || rest.find('#') != std::string_view::npos) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::GcsUri,
			                 "gs:// URI must not contain query or fragment delimiters");
		}
		if (rest.find('\\') != std::string_view::npos) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::GcsUri,
			                 "gs:// URI must not contain backslashes");
		}
		size_t slash = rest.find('/');
		std::string_view bucket = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
		std::string_view prefix = (slash == std::string_view::npos) ? std::string_view{} : rest.substr(slash + 1);
		while (!prefix.empty() && prefix.back() == '/') {
			prefix.remove_suffix(1);
		}
		if (bucket.empty()) {
			return MakeError(AccessCheckCode::InvalidSelection, TargetKind::GcsUri, "GCS bucket name is empty");
		}
		for (unsigned char ch : bucket) {
			if (!IsBucketCharAllowed(ch)) {
				return MakeError(AccessCheckCode::InvalidSelection, TargetKind::GcsUri,
				                 "invalid character in GCS bucket name");
			}
		}
		if (!prefix.empty()) {
			size_t seg_start = 0;
			while (seg_start <= prefix.size()) {
				size_t seg_end = prefix.find('/', seg_start);
				std::string_view seg =
				    (seg_end == std::string_view::npos) ? prefix.substr(seg_start) : prefix.substr(seg_start, seg_end - seg_start);
				if (seg.empty() || seg == "." || seg == "..") {
					return MakeError(AccessCheckCode::InvalidSelection, TargetKind::GcsUri,
					                 "gs:// prefix must not contain empty or traversal segments");
				}
				if (seg_end == std::string_view::npos) {
					break;
				}
				seg_start = seg_end + 1;
			}
		}
		AccessCheckResult ok;
		ok.kind = TargetKind::GcsUri;
		ok.canonical_target = prefix.empty() ? ("gs://" + std::string(bucket))
		                                     : ("gs://" + std::string(bucket) + "/" + std::string(prefix));
		return ok;
	}

	if (raw.find('?') != std::string_view::npos || raw.find('#') != std::string_view::npos) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "local path must not contain query or fragment delimiters");
	}
	if (raw.find('\\') != std::string_view::npos) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "local path must not contain backslashes");
	}
	if (HasTraversalComponent(raw)) {
		return MakeError(AccessCheckCode::InvalidSelection, TargetKind::LocalPath,
		                 "path traversal ('..') is forbidden");
	}

	AccessCheckResult ok;
	ok.kind = TargetKind::LocalPath;
	ok.canonical_target = NormalizeAbsoluteForCompare(raw);
	return ok;
}

bool IsFileSystemNameDisabled(const std::vector<std::string> &disabled_filesystems,
                              std::string_view candidate_name) {
	std::string target_lower = ToLowerAscii(candidate_name);
	for (const auto &entry : disabled_filesystems) {
		std::string entry_lower = ToLowerAscii(TrimAscii(entry));
		if (entry_lower == "*" || entry_lower == target_lower) {
			return true;
		}
	}
	return false;
}

bool CheckLocalPathAgainstAllowlist(std::string_view path,
                                    bool enable_external_access,
                                    const std::vector<std::string> &allowed_paths,
                                    const std::vector<std::string> &allowed_directories) {
	if (enable_external_access) {
		return true;
	}
	std::string norm_path = NormalizeAbsoluteForCompare(path);
	for (const auto &allowed : allowed_paths) {
		if (NormalizeAbsoluteForCompare(allowed) == norm_path) {
			return true;
		}
	}
	for (const auto &allowed_dir : allowed_directories) {
		if (StartsWithDirectoryBoundary(norm_path, NormalizeAbsoluteForCompare(allowed_dir))) {
			return true;
		}
	}
	return false;
}

uint64_t ComputeAccessEpoch(const AccessPolicySnapshot &snapshot) {
	uint64_t hash = 14695981039346656037ULL;
	Fnv1aUpdateByte(hash, snapshot.enable_external_access ? 1 : 0);
	Fnv1aUpdateByte(hash, snapshot.allow_local_filesystem ? 1 : 0);
	Fnv1aUpdateByte(hash, snapshot.allow_gcs ? 1 : 0);
	Fnv1aUpdateByte(hash, snapshot.custom_filesystem ? 1 : 0);

	auto hash_sorted = [&](const std::vector<std::string> &items) {
		std::vector<std::string> sorted = items;
		std::sort(sorted.begin(), sorted.end());
		uint64_t count = static_cast<uint64_t>(sorted.size());
		Fnv1aUpdate(hash, &count, sizeof(count));
		for (const auto &item : sorted) {
			Fnv1aUpdateString(hash, item);
		}
	};

	hash_sorted(snapshot.allowed_paths);
	hash_sorted(snapshot.allowed_directories);
	hash_sorted(snapshot.disabled_filesystems);
	return hash;
}

ZzAccessPolicy AccessPolicySnapshot::ToFfiPolicy() const {
	ffi_allowed_paths_.clear();
	ffi_allowed_paths_.reserve(allowed_paths.size());
	for (const auto &p : allowed_paths) {
		ffi_allowed_paths_.push_back(ZzStringView{p.data(), p.size()});
	}
	ffi_allowed_directories_.clear();
	ffi_allowed_directories_.reserve(allowed_directories.size());
	for (const auto &d : allowed_directories) {
		ffi_allowed_directories_.push_back(ZzStringView{d.data(), d.size()});
	}
	ZzAccessPolicy policy{};
	policy.abi_version = ZARRZUELA_FFI_ABI_VERSION;
	policy.struct_size = static_cast<uint32_t>(sizeof(ZzAccessPolicy));
	policy.enable_external_access = enable_external_access ? 1 : 0;
	policy.allow_local_filesystem = allow_local_filesystem ? 1 : 0;
	policy.allow_gcs = allow_gcs ? 1 : 0;
	policy.allowed_paths = ffi_allowed_paths_.empty() ? nullptr : ffi_allowed_paths_.data();
	policy.allowed_paths_len = ffi_allowed_paths_.size();
	policy.allowed_directories = ffi_allowed_directories_.empty() ? nullptr : ffi_allowed_directories_.data();
	policy.allowed_directories_len = ffi_allowed_directories_.size();
	policy.access_epoch = access_epoch;
	return policy;
}

#ifndef ZARRZUELA_ACCESS_NO_DUCKDB

AccessPolicySnapshot AccessPolicySnapshot::Capture(duckdb::ClientContext &context) {
	AccessPolicySnapshot snap;
	auto &config = duckdb::DBConfig::GetConfig(context);

	snap.enable_external_access = duckdb::Settings::Get<duckdb::EnableExternalAccessSetting>(config);
	snap.allowed_paths = config.GetAllowedPaths();
	snap.allowed_directories = config.GetAllowedDirectories();

	duckdb::Value disabled_val = duckdb::DisabledFilesystemsSetting::GetSetting(context);
	std::string disabled_csv = disabled_val.IsNull() ? std::string() : disabled_val.ToString();
	snap.disabled_filesystems = SplitCsvTrimmed(disabled_csv);

	auto &fs = duckdb::FileSystem::GetFileSystem(context);
	std::string fs_name = fs.GetName();
	snap.custom_filesystem = (fs_name != "VirtualFileSystem" && fs_name != "OpenerFileSystem - VirtualFileSystem");

	bool local_disabled = IsFileSystemNameDisabled(snap.disabled_filesystems, "LocalFileSystem") ||
	                      IsFileSystemNameDisabled(snap.disabled_filesystems, "local");
	bool gcs_disabled = IsFileSystemNameDisabled(snap.disabled_filesystems, "GCSFileSystem") ||
	                    IsFileSystemNameDisabled(snap.disabled_filesystems, "HTTPFileSystem") ||
	                    IsFileSystemNameDisabled(snap.disabled_filesystems, "httpfs") ||
	                    IsFileSystemNameDisabled(snap.disabled_filesystems, "gcs");

	if (!snap.custom_filesystem) {
		if (fs.SubSystemIsDisabled("LocalFileSystem") || fs.SubSystemIsDisabled("*")) {
			local_disabled = true;
		}
		if (fs.SubSystemIsDisabled("GCSFileSystem") || fs.SubSystemIsDisabled("HTTPFileSystem") ||
		    fs.SubSystemIsDisabled("*")) {
			gcs_disabled = true;
		}
	}

	// Fail closed when an unsupported custom FileSystem is installed on the host.
	if (snap.custom_filesystem) {
		snap.allow_local_filesystem = false;
		snap.allow_gcs = false;
	} else {
		bool has_local_allowlist = !snap.allowed_paths.empty() || !snap.allowed_directories.empty();
		snap.allow_local_filesystem = !local_disabled && (snap.enable_external_access || has_local_allowlist);
		snap.allow_gcs = !gcs_disabled && snap.enable_external_access;
	}

	snap.access_epoch = ComputeAccessEpoch(snap);
	return snap;
}

AccessCheckResult CheckEmbeddedCatalogAccess(duckdb::ClientContext &) {
	AccessCheckResult ok;
	ok.kind = TargetKind::Collection;
	ok.canonical_target = "embedded://catalog";
	return ok;
}

AccessCheckResult CheckLocalFileAccess(duckdb::ClientContext &context,
                                       std::string_view path,
                                       bool is_directory,
                                       const AccessPolicySnapshot *snapshot) {
	AccessCheckResult classified = ValidateAndClassifyTarget(path, /*allow_collection=*/false, /*require_local=*/true);
	if (!classified.Ok()) {
		return classified;
	}

	AccessPolicySnapshot local_snap;
	const AccessPolicySnapshot &snap = snapshot ? *snapshot : (local_snap = AccessPolicySnapshot::Capture(context));

	if (snap.custom_filesystem) {
		return MakeError(AccessCheckCode::AccessDenied, TargetKind::LocalPath,
		                 "custom DuckDB FileSystem cannot be enforced by the native Zarr reader");
	}
	if (IsFileSystemNameDisabled(snap.disabled_filesystems, "LocalFileSystem") ||
	    IsFileSystemNameDisabled(snap.disabled_filesystems, "local") ||
	    !snap.allow_local_filesystem) {
		if (!snap.enable_external_access && snap.allowed_paths.empty() && snap.allowed_directories.empty()) {
			return MakeError(AccessCheckCode::AccessDenied, TargetKind::LocalPath,
			                 "external access is disabled by host configuration");
		}
		return MakeError(AccessCheckCode::AccessDenied, TargetKind::LocalPath,
		                 "LocalFileSystem is disabled by host configuration");
	}

	if (!snap.enable_external_access) {
		auto &config = duckdb::DBConfig::GetConfig(context);
		duckdb::ClientContextFileOpener opener(context);
		duckdb::FileType ftype = is_directory ? duckdb::FileType::FILE_TYPE_DIR : duckdb::FileType::FILE_TYPE_REGULAR;
		bool raw_ok = config.CanAccessFile(std::string(path), ftype, &opener);
		bool norm_ok = config.CanAccessFile(classified.canonical_target, ftype, &opener);
		if (!raw_ok || !norm_ok) {
			return MakeError(AccessCheckCode::AccessDenied, TargetKind::LocalPath,
			                 "path is not permitted by host external access policy");
		}
	}

	return classified;
}

AccessCheckResult CheckSourceAccess(duckdb::ClientContext &context,
                                    std::string_view source,
                                    bool allow_collection,
                                    const AccessPolicySnapshot *snapshot) {
	AccessCheckResult classified = ValidateAndClassifyTarget(source, allow_collection, /*require_local=*/false);
	if (!classified.Ok()) {
		return classified;
	}

	if (classified.kind == TargetKind::Collection) {
		AccessPolicySnapshot local_snap;
		const AccessPolicySnapshot &snap = snapshot ? *snapshot : (local_snap = AccessPolicySnapshot::Capture(context));
		if (snap.custom_filesystem) {
			return MakeError(AccessCheckCode::AccessDenied, TargetKind::Collection,
			                 "custom DuckDB FileSystem cannot be enforced for collection reads");
		}
		// Resolved collection asset hrefs are enforced against HostAccessPolicy in Rust
		// at bind, preview, and every execution start before opening any asset store.
		return classified;
	}

	if (classified.kind == TargetKind::LocalPath) {
		return CheckLocalFileAccess(context, source, /*is_directory=*/true, snapshot);
	}

	// GCS URI checks.
	AccessPolicySnapshot local_snap;
	const AccessPolicySnapshot &snap = snapshot ? *snapshot : (local_snap = AccessPolicySnapshot::Capture(context));

	if (snap.custom_filesystem) {
		return MakeError(AccessCheckCode::AccessDenied, TargetKind::GcsUri,
		                 "custom DuckDB FileSystem cannot be enforced for gs:// reads");
	}
	if (!snap.enable_external_access) {
		auto &config = duckdb::DBConfig::GetConfig(context);
		duckdb::ClientContextFileOpener opener(context);
		if (!config.CanAccessFile(classified.canonical_target, duckdb::FileType::FILE_TYPE_DIR, &opener)) {
			return MakeError(AccessCheckCode::AccessDenied, TargetKind::GcsUri,
			                 "external access to gs:// origin is disabled by host configuration");
		}
	}
	if (!snap.allow_gcs) {
		return MakeError(AccessCheckCode::AccessDenied, TargetKind::GcsUri,
		                 "remote GCS filesystem access is disabled by host configuration");
	}
	return classified;
}

void ThrowIfAccessFailed(const AccessCheckResult &result) {
	if (result.Ok()) {
		return;
	}
	if (result.code == AccessCheckCode::AccessDenied) {
		throw duckdb::PermissionException("%s", result.FormatError());
	}
	throw duckdb::InvalidInputException("%s", result.FormatError());
}

#endif // ZARRZUELA_ACCESS_NO_DUCKDB

} // namespace zarrzuela
