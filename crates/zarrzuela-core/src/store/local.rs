//! Authorized positional local filesystem store with before/after identity verification.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use crate::model::{
    FileIdentity, ObjectVersion, ZarrzuelaError, contains_credential_material,
};

use super::identity::{ScopeRegistry, StoreBackend};
use super::{
    ByteRange, CancelToken, ObjectMeta, ObjectStore, ReadClassification, ReadOutcome, ReadRequest,
    classify_io_error, ensure_absent_allowed, validate_range_body_len, validate_store_relative_key,
    validate_version_pin,
};

/// Read slice size used to poll cooperative cancellation during large local reads (1 MiB).
const READ_CHUNK_BYTES: usize = 1024 * 1024;

/// Maximum symlink hops followed while lexically checking a dangling symlink target.
const MAX_SYMLINK_HOPS: usize = 16;

/// Authorized local directory store enforcing canonical-root confinement,
/// regular-file checks, positional reads (`read_at`), and before/after file and path
/// identity verification.
#[derive(Debug, Clone)]
pub struct LocalStore {
    root_dir: PathBuf,
    canonical_root: String,
    scope_registry: Option<ScopeRegistry>,
}

impl LocalStore {
    /// Opens a local store rooted at `root`, canonicalizing the directory path.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, ZarrzuelaError> {
        Self::open_inner(root.as_ref(), None)
    }

    /// Opens a local store bound to a [`ScopeRegistry`] for live epoch/revocation checks.
    pub fn with_registry(
        root: impl AsRef<Path>,
        registry: ScopeRegistry,
    ) -> Result<Self, ZarrzuelaError> {
        Self::open_inner(root.as_ref(), Some(registry))
    }

    fn open_inner(
        root: &Path,
        scope_registry: Option<ScopeRegistry>,
    ) -> Result<Self, ZarrzuelaError> {
        let raw = root.to_str().ok_or_else(|| {
            ZarrzuelaError::invalid_selection("local store root path must be valid UTF-8")
        })?;
        if raw.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "local store root path must not be empty",
            ));
        }
        if raw.chars().any(char::is_control) {
            return Err(ZarrzuelaError::invalid_selection(
                "local store root path must not contain control characters",
            ));
        }
        if contains_credential_material(raw) {
            return Err(ZarrzuelaError::access_denied(
                "credential-bearing local store root rejected",
            ));
        }

        let canon = fs::canonicalize(root).map_err(|err| match err.kind() {
            io::ErrorKind::NotFound => {
                ZarrzuelaError::unknown_source(format!("local store root not found: {raw}"))
            }
            io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied(format!("local store root access denied: {raw}"))
            }
            _ => ZarrzuelaError::transport(format!("failed to open local store root: {err}")),
        })?;
        let meta = fs::metadata(&canon).map_err(|err| match err.kind() {
            io::ErrorKind::NotFound => {
                ZarrzuelaError::unknown_source(format!("local store root not found: {raw}"))
            }
            io::ErrorKind::PermissionDenied => {
                ZarrzuelaError::access_denied(format!("local store root access denied: {raw}"))
            }
            _ => ZarrzuelaError::transport(format!("failed to inspect local store root: {err}")),
        })?;
        if !meta.is_dir() {
            return Err(ZarrzuelaError::unsupported_layout(
                "local store root must be a directory",
            ));
        }

        let canonical_root = canon
            .to_str()
            .ok_or_else(|| {
                ZarrzuelaError::invalid_selection(
                    "canonical local store root path must be valid UTF-8",
                )
            })?
            .to_owned();

        Ok(Self {
            root_dir: canon,
            canonical_root,
            scope_registry,
        })
    }

    /// Returns the canonical absolute directory path of this store root.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    fn authorize_request(&self, req: &ReadRequest) -> Result<(), ZarrzuelaError> {
        req.validate()?;
        if req.scope.backend() != StoreBackend::Local {
            return Err(ZarrzuelaError::access_denied(
                "local store requires a Local access scope",
            ));
        }
        let expected_origin = self.canonical_root.trim_end_matches('/');
        let provided_origin = req.scope.origin().trim_end_matches('/');
        if provided_origin != expected_origin {
            return Err(ZarrzuelaError::access_denied(
                "access scope origin does not match local store root",
            ));
        }
        if let Some(registry) = &self.scope_registry {
            registry.validate_scope(&req.scope)?;
        }
        Ok(())
    }

    /// Resolves a validated store-relative key step-by-step while rejecting traversal
    /// and any symlink (existing or dangling) that escapes `self.root_dir`.
    fn resolve_key(&self, key: &str) -> Result<PathBuf, ReadClassification> {
        if let Err(err) = validate_store_relative_key(key) {
            return Err(ReadClassification::Error(err));
        }

        let mut current = self.root_dir.clone();
        let segments: Vec<&str> = key.split('/').collect();
        for (idx, seg) in segments.iter().enumerate() {
            let is_last = idx + 1 == segments.len();
            let next = current.join(seg);
            let sym_meta = match fs::symlink_metadata(&next) {
                Ok(m) => m,
                Err(err) => return Err(classify_io_error(&err, key)),
            };

            if sym_meta.file_type().is_symlink() {
                match fs::canonicalize(&next) {
                    Ok(canon) => {
                        if !canon.starts_with(&self.root_dir) {
                            return Err(ReadClassification::Error(ZarrzuelaError::access_denied(
                                format!("{key}: symlink escapes canonical store root"),
                            )));
                        }
                        if !is_last {
                            let target_meta = match fs::metadata(&canon) {
                                Ok(m) => m,
                                Err(err) => return Err(classify_io_error(&err, key)),
                            };
                            if !target_meta.is_dir() {
                                return Err(ReadClassification::Error(
                                    ZarrzuelaError::unsupported_layout(format!(
                                        "{key}: intermediate path component is not a directory"
                                    )),
                                ));
                            }
                        }
                        current = canon;
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        if self.dangling_symlink_escapes(&current, &next) {
                            return Err(ReadClassification::Error(ZarrzuelaError::access_denied(
                                format!("{key}: symlink escapes canonical store root"),
                            )));
                        }
                        return Err(ReadClassification::Absent);
                    }
                    Err(err) => return Err(classify_io_error(&err, key)),
                }
            } else {
                if !is_last && !sym_meta.file_type().is_dir() {
                    return Err(ReadClassification::Error(
                        ZarrzuelaError::unsupported_layout(format!(
                            "{key}: intermediate path component is not a directory"
                        )),
                    ));
                }
                current = next;
            }
        }

        if !current.starts_with(&self.root_dir) {
            return Err(ReadClassification::Error(ZarrzuelaError::access_denied(
                format!("{key}: resolved path escapes canonical store root"),
            )));
        }
        Ok(current)
    }

    fn dangling_symlink_escapes(&self, parent: &Path, link_path: &Path) -> bool {
        let mut current_parent = parent.to_path_buf();
        let mut current_link = link_path.to_path_buf();

        for _ in 0..MAX_SYMLINK_HOPS {
            let Ok(target) = fs::read_link(&current_link) else {
                return true;
            };
            let joined = if target.is_absolute() {
                target
            } else {
                current_parent.join(target)
            };
            let normalized = normalize_lexical(&joined);
            if !normalized.starts_with(&self.root_dir) {
                return true;
            }
            match fs::symlink_metadata(&normalized) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    current_parent = normalized
                        .parent()
                        .map_or_else(|| self.root_dir.clone(), Path::to_path_buf);
                    current_link = normalized;
                }
                Ok(_) => return false,
                Err(err) if err.kind() == io::ErrorKind::NotFound => return false,
                Err(_) => return true,
            }
        }
        true
    }

    fn open_verified(
        &self,
        key: &str,
        resolved: &Path,
    ) -> Result<(File, FileIdentity), ReadClassification> {
        // O_NOFOLLOW prevents following a last-second symlink swap after canonicalization.
        // O_NONBLOCK prevents hanging forever if the target is swapped with a FIFO.
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(resolved)
            .map_err(|err| {
                if err.raw_os_error() == Some(libc::ELOOP) {
                    ReadClassification::Error(ZarrzuelaError::source_changed(format!(
                        "{key}: path replaced with symlink before open"
                    )))
                } else {
                    classify_io_error(&err, key)
                }
            })?;

        let fd_meta = file.metadata().map_err(|err| classify_io_error(&err, key))?;
        if !fd_meta.file_type().is_file() {
            return Err(ReadClassification::Error(
                ZarrzuelaError::unsupported_layout(format!("{key}: path is not a regular file")),
            ));
        }
        let fd_id = file_identity_from_metadata(&fd_meta, key)
            .map_err(ReadClassification::Error)?;

        let path_meta = fs::symlink_metadata(resolved).map_err(|err| {
            ReadClassification::Error(ZarrzuelaError::source_changed(format!(
                "{key}: path changed or disappeared during open: {err}"
            )))
        })?;
        if path_meta.file_type().is_symlink() || !path_meta.file_type().is_file() {
            return Err(ReadClassification::Error(ZarrzuelaError::source_changed(
                format!("{key}: path replaced with non-regular entry during open"),
            )));
        }
        let path_id = file_identity_from_metadata(&path_meta, key)
            .map_err(ReadClassification::Error)?;
        if path_id != fd_id {
            return Err(ReadClassification::Error(ZarrzuelaError::source_changed(
                format!("{key}: file replaced between path lookup and open"),
            )));
        }

        Ok((file, fd_id))
    }

    fn verify_after_read(
        &self,
        key: &str,
        resolved: &Path,
        file: &File,
        before_id: FileIdentity,
    ) -> Result<(), ZarrzuelaError> {
        let after_fd_meta = file.metadata().map_err(|err| {
            ZarrzuelaError::source_changed(format!(
                "{key}: failed to re-stat open file after read: {err}"
            ))
        })?;
        if !after_fd_meta.file_type().is_file() {
            return Err(ZarrzuelaError::source_changed(format!(
                "{key}: open file is no longer a regular file"
            )));
        }
        let after_fd_id = file_identity_from_metadata(&after_fd_meta, key)?;
        if after_fd_id != before_id {
            return Err(ZarrzuelaError::source_changed(format!(
                "{key}: file identity changed during read"
            )));
        }

        let after_resolved = match self.resolve_key(key) {
            Ok(p) => p,
            Err(ReadClassification::Absent) => {
                return Err(ZarrzuelaError::source_changed(format!(
                    "{key}: file path disappeared during read"
                )));
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };
        if after_resolved != resolved {
            return Err(ZarrzuelaError::source_changed(format!(
                "{key}: resolved file path changed during read"
            )));
        }

        let after_path_meta = fs::symlink_metadata(resolved).map_err(|err| {
            ZarrzuelaError::source_changed(format!(
                "{key}: file path disappeared during read: {err}"
            ))
        })?;
        if after_path_meta.file_type().is_symlink() || !after_path_meta.file_type().is_file() {
            return Err(ZarrzuelaError::source_changed(format!(
                "{key}: file path replaced with non-regular entry during read"
            )));
        }
        let after_path_id = file_identity_from_metadata(&after_path_meta, key)?;
        if after_path_id != before_id {
            return Err(ZarrzuelaError::source_changed(format!(
                "{key}: file path identity changed during read"
            )));
        }

        Ok(())
    }

    fn read_internal(
        &self,
        req: &ReadRequest,
        range: Option<ByteRange>,
        between_open_and_verify: impl FnOnce(),
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.authorize_request(req)?;

        let resolved = match self.resolve_key(&req.key) {
            Ok(p) => p,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };

        let (file, before_id) = match self.open_verified(&req.key, &resolved) {
            Ok(v) => v,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };

        let version = ObjectVersion::Local(before_id);
        validate_version_pin(&req.pin, &version, &req.key)?;

        let (offset, len_u64) = match range {
            Some(r) => {
                r.validate_within(before_id.len)?;
                (r.start, r.len())
            }
            None => (0, before_id.len),
        };

        let data = read_exact_at(&file, offset, len_u64, &req.cancel, &req.key)?;
        if let Some(r) = range {
            validate_range_body_len(r, data.len() as u64, &req.key)?;
        }

        between_open_and_verify();

        self.verify_after_read(&req.key, &resolved, &file, before_id)?;
        req.cancel.check()?;

        let wire_bytes = data.len() as u64;
        Ok(ReadOutcome::Present {
            data,
            version,
            size_bytes: before_id.len,
            wire_bytes,
            attempts: 1,
        })
    }
}

impl ObjectStore for LocalStore {
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
        self.authorize_request(req)?;

        let resolved = match self.resolve_key(&req.key) {
            Ok(p) => p,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(None);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };

        let (file, before_id) = match self.open_verified(&req.key, &resolved) {
            Ok(v) => v,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(None);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };

        let version = ObjectVersion::Local(before_id);
        validate_version_pin(&req.pin, &version, &req.key)?;
        self.verify_after_read(&req.key, &resolved, &file, before_id)?;
        req.cancel.check()?;

        Ok(Some(ObjectMeta {
            key: req.key.clone(),
            size_bytes: before_id.len,
            version,
        }))
    }

    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.read_internal(req, None, || {})
    }

    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        self.read_internal(req, Some(range), || {})
    }

    fn get_prefix(
        &self,
        req: &ReadRequest,
        max_bytes: u64,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
        if max_bytes == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "prefix read length must be positive",
            ));
        }
        self.authorize_request(req)?;
        let resolved = match self.resolve_key(&req.key) {
            Ok(p) => p,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };
        let (file, before_id) = match self.open_verified(&req.key, &resolved) {
            Ok(v) => v,
            Err(ReadClassification::Absent) => {
                ensure_absent_allowed(&req.pin, &req.key)?;
                return Ok(ReadOutcome::Absent);
            }
            Err(ReadClassification::Error(err)) => return Err(err),
        };
        let version = ObjectVersion::Local(before_id);
        validate_version_pin(&req.pin, &version, &req.key)?;
        let len_u64 = max_bytes.min(before_id.len);
        let data = read_exact_at(&file, 0, len_u64, &req.cancel, &req.key)?;
        self.verify_after_read(&req.key, &resolved, &file, before_id)?;
        req.cancel.check()?;
        let wire_bytes = data.len() as u64;
        Ok(ReadOutcome::Present {
            data,
            version,
            size_bytes: before_id.len,
            wire_bytes,
            attempts: 1,
        })
    }

    fn backend(&self) -> StoreBackend {
        StoreBackend::Local
    }

    fn canonical_root(&self) -> &str {
        &self.canonical_root
    }

    fn supports_range_reads(&self) -> bool {
        true
    }
}

/// Extracts the immutable identity tuple verified before and after local reads.
pub fn file_identity_from_metadata(
    meta: &Metadata,
    context: &str,
) -> Result<FileIdentity, ZarrzuelaError> {
    let mtime_nanos = u32::try_from(meta.mtime_nsec())
        .map_err(|_| ZarrzuelaError::corrupt_data(format!("{context}: invalid mtime_nsec")))?;
    let ctime_nanos = u32::try_from(meta.ctime_nsec())
        .map_err(|_| ZarrzuelaError::corrupt_data(format!("{context}: invalid ctime_nsec")))?;
    Ok(FileIdentity {
        device: meta.dev(),
        inode: meta.ino(),
        len: meta.len(),
        mtime_secs: meta.mtime(),
        mtime_nanos,
        ctime_secs: meta.ctime(),
        ctime_nanos,
    })
}

fn read_exact_at(
    file: &File,
    start: u64,
    len_u64: u64,
    cancel: &CancelToken,
    context: &str,
) -> Result<Vec<u8>, ZarrzuelaError> {
    let total = usize::try_from(len_u64).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "{context}: requested read length {len_u64} exceeds addressable memory"
        ))
    })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total).map_err(|_| {
        ZarrzuelaError::budget_exceeded(format!(
            "{context}: unable to allocate {total} bytes for read buffer"
        ))
    })?;
    buf.resize(total, 0);

    let mut read_done = 0usize;
    while read_done < total {
        cancel.check()?;
        let remaining = total - read_done;
        let to_read = remaining.min(READ_CHUNK_BYTES);
        let offset = start.checked_add(read_done as u64).ok_or_else(|| {
            ZarrzuelaError::corrupt_data(format!("{context}: positional read offset overflow"))
        })?;
        match file.read_at(&mut buf[read_done..read_done + to_read], offset) {
            Ok(0) => {
                return Err(ZarrzuelaError::source_changed(format!(
                    "{context}: file truncated during positional read at offset {offset}"
                )));
            }
            Ok(n) => {
                read_done += n;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                cancel.check()?;
            }
            Err(err) => match classify_io_error(&err, context) {
                ReadClassification::Absent => {
                    return Err(ZarrzuelaError::source_changed(format!(
                        "{context}: file became unavailable during read"
                    )));
                }
                ReadClassification::Error(zerr) => return Err(zerr),
            },
        }
    }
    Ok(buf)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ErrorCode, ObjectRole};
    use crate::store::identity::{AccessScope, BillingContext, PrincipalScope};
    use crate::store::VersionPin;
    use std::os::unix::fs as unix_fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "zarrzuela-local-store-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn local_scope(store: &LocalStore) -> AccessScope {
        AccessScope::public(
            StoreBackend::Local,
            store.canonical_root(),
            BillingContext::None,
        )
        .unwrap()
    }

    fn make_req(store: &LocalStore, key: &str, pin: VersionPin, cancel: CancelToken) -> ReadRequest {
        ReadRequest::new(local_scope(store), key, ObjectRole::Measurement, pin, cancel).unwrap()
    }

    #[test]
    fn full_range_and_absent_reads_and_head() {
        let dir = TempDir::new("basic");
        let payload = b"0123456789abcdef".to_vec();
        fs::create_dir_all(dir.path.join("arr/c")).unwrap();
        fs::write(dir.path.join("arr/c/0"), &payload).unwrap();

        let store = LocalStore::open(&dir.path).unwrap();
        assert_eq!(store.backend(), StoreBackend::Local);
        assert!(store.supports_range_reads());

        let head = store
            .head_object(&make_req(&store, "arr/c/0", VersionPin::Any, CancelToken::new()))
            .unwrap()
            .expect("object should exist");
        assert_eq!(head.size_bytes, payload.len() as u64);
        assert_eq!(head.key, "arr/c/0");

        let full = store
            .get_object(&make_req(&store, "arr/c/0", VersionPin::Any, CancelToken::new()))
            .unwrap();
        match full {
            ReadOutcome::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                attempts,
            } => {
                assert_eq!(data, payload);
                assert_eq!(version, head.version);
                assert_eq!(size_bytes, 16);
                assert_eq!(wire_bytes, 16);
                assert_eq!(attempts, 1);
            }
            ReadOutcome::Absent => panic!("expected present"),
        }

        let range = ByteRange::new(4, 10).unwrap();
        let partial = store
            .get_range(
                &make_req(
                    &store,
                    "arr/c/0",
                    VersionPin::Exact(head.version.clone()),
                    CancelToken::new(),
                ),
                range,
            )
            .unwrap();
        match partial {
            ReadOutcome::Present {
                data,
                size_bytes,
                wire_bytes,
                ..
            } => {
                assert_eq!(data, b"456789");
                assert_eq!(size_bytes, 16);
                assert_eq!(wire_bytes, 6);
            }
            ReadOutcome::Absent => panic!("expected present"),
        }

        // Range past EOF is rejected.
        let oob = store
            .get_range(
                &make_req(&store, "arr/c/0", VersionPin::Any, CancelToken::new()),
                ByteRange::new(10, 17).unwrap(),
            )
            .unwrap_err();
        assert_eq!(oob.code(), ErrorCode::CorruptData);

        // Legitimate absent file returns Absent / None.
        assert!(
            store
                .head_object(&make_req(&store, "arr/c/99", VersionPin::Any, CancelToken::new()))
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .get_object(&make_req(&store, "arr/c/99", VersionPin::Any, CancelToken::new()))
                .unwrap()
                .is_absent()
        );

        // Absent file when pinned exact returns SourceChanged.
        let missing_pin = store
            .get_object(&make_req(
                &store,
                "arr/c/99",
                VersionPin::Exact(head.version),
                CancelToken::new(),
            ))
            .unwrap_err();
        assert_eq!(missing_pin.code(), ErrorCode::SourceChanged);
    }

    #[test]
    fn rejects_traversal_non_regular_files_and_symlink_escapes() {
        let dir = TempDir::new("escape");
        let outside = TempDir::new("outside");
        fs::write(outside.path.join("secret.txt"), b"top-secret").unwrap();
        fs::create_dir_all(dir.path.join("sub")).unwrap();
        fs::write(dir.path.join("sub/real.bin"), b"inside").unwrap();

        unix_fs::symlink(outside.path.join("secret.txt"), dir.path.join("evil_file")).unwrap();
        unix_fs::symlink(&outside.path, dir.path.join("evil_dir")).unwrap();
        unix_fs::symlink(
            outside.path.join("does-not-exist"),
            dir.path.join("evil_dangling"),
        )
        .unwrap();
        unix_fs::symlink(dir.path.join("sub/real.bin"), dir.path.join("in_root_link")).unwrap();

        let store = LocalStore::open(&dir.path).unwrap();

        // Traversal keys are rejected before any filesystem access.
        let raw_traversal = ReadRequest {
            scope: local_scope(&store),
            key: "../outside/secret.txt".to_owned(),
            role: ObjectRole::Metadata,
            pin: VersionPin::Any,
            cancel: CancelToken::new(),
        };
        assert_eq!(
            store.get_object(&raw_traversal).unwrap_err().code(),
            ErrorCode::InvalidSelection
        );

        // Symlinks escaping root (file, dir+absent, dangling) are denied.
        for escaping in ["evil_file", "evil_dir/missing.bin", "evil_dangling"] {
            let err = store
                .get_object(&make_req(&store, escaping, VersionPin::Any, CancelToken::new()))
                .unwrap_err();
            assert_eq!(err.code(), ErrorCode::AccessDenied, "key={escaping}");
        }

        // In-root symlink resolves cleanly within root.
        let inside = store
            .get_object(&make_req(
                &store,
                "in_root_link",
                VersionPin::Any,
                CancelToken::new(),
            ))
            .unwrap();
        assert_eq!(inside.present_data().unwrap(), b"inside");

        // Directory is rejected as non-regular file.
        let dir_err = store
            .get_object(&make_req(&store, "sub", VersionPin::Any, CancelToken::new()))
            .unwrap_err();
        assert_eq!(dir_err.code(), ErrorCode::UnsupportedLayout);

        // Regular file used as intermediate directory is rejected.
        let inter_err = store
            .get_object(&make_req(
                &store,
                "sub/real.bin/child",
                VersionPin::Any,
                CancelToken::new(),
            ))
            .unwrap_err();
        assert_eq!(inter_err.code(), ErrorCode::UnsupportedLayout);
    }

    #[test]
    fn enforces_version_pin_mismatch_scope_revocation_and_cancellation() {
        let dir = TempDir::new("pin");
        let path = dir.path.join("data.bin");
        fs::write(&path, b"version-1").unwrap();

        let registry = ScopeRegistry::new();
        let store = LocalStore::with_registry(&dir.path, registry.clone()).unwrap();
        let scope = registry
            .issue_scope(
                StoreBackend::Local,
                store.canonical_root(),
                PrincipalScope::Public,
                BillingContext::None,
            )
            .unwrap();

        let head1 = store
            .head_object(
                &ReadRequest::new(
                    scope.clone(),
                    "data.bin",
                    ObjectRole::Measurement,
                    VersionPin::Any,
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap()
            .unwrap();

        // Replace file atomically -> inode changes -> Exact pin fails with SourceChanged.
        let tmp = dir.path.join("data.bin.tmp");
        fs::write(&tmp, b"version-2").unwrap();
        fs::rename(&tmp, &path).unwrap();

        let err = store
            .get_object(
                &ReadRequest::new(
                    scope.clone(),
                    "data.bin",
                    ObjectRole::Measurement,
                    VersionPin::Exact(head1.version),
                    CancelToken::new(),
                )
                .unwrap(),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::SourceChanged);

        // Wrong backend scope denied.
        let gcs_scope = AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        gcs_scope,
                        "data.bin",
                        ObjectRole::Measurement,
                        VersionPin::Any,
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::AccessDenied
        );

        // Revoked scope denied.
        registry.revoke_scope(&scope);
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        scope.clone(),
                        "data.bin",
                        ObjectRole::Measurement,
                        VersionPin::Any,
                        CancelToken::new(),
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::AccessDenied
        );

        // Pre-cancelled token returns Cancelled.
        let fresh_scope = registry
            .issue_scope(
                StoreBackend::Local,
                store.canonical_root(),
                PrincipalScope::Public,
                BillingContext::None,
            )
            .unwrap();
        let cancel = CancelToken::new();
        cancel.cancel();
        assert_eq!(
            store
                .get_object(
                    &ReadRequest::new(
                        fresh_scope,
                        "data.bin",
                        ObjectRole::Measurement,
                        VersionPin::Any,
                        cancel,
                    )
                    .unwrap()
                )
                .unwrap_err()
                .code(),
            ErrorCode::Cancelled
        );
    }

    #[test]
    fn detects_post_open_replacement_truncation_and_unlink() {
        let dir = TempDir::new("race");
        let path = dir.path.join("chunk.bin");
        fs::write(&path, b"0123456789abcdef").unwrap();
        let store = LocalStore::open(&dir.path).unwrap();

        // Atomic replacement between open and verify -> SourceChanged.
        let tmp = dir.path.join("chunk.bin.new");
        let replace_err = store
            .read_internal(
                &make_req(&store, "chunk.bin", VersionPin::Any, CancelToken::new()),
                None,
                || {
                    fs::write(&tmp, b"0123456789abcdef").unwrap();
                    fs::rename(&tmp, &path).unwrap();
                },
            )
            .unwrap_err();
        assert_eq!(replace_err.code(), ErrorCode::SourceChanged);

        // In-place truncation between open and verify -> SourceChanged.
        let trunc_err = store
            .read_internal(
                &make_req(&store, "chunk.bin", VersionPin::Any, CancelToken::new()),
                Some(ByteRange::new(0, 8).unwrap()),
                || {
                    thread::sleep(Duration::from_millis(5));
                    let f = OpenOptions::new().write(true).open(&path).unwrap();
                    f.set_len(4).unwrap();
                },
            )
            .unwrap_err();
        assert_eq!(trunc_err.code(), ErrorCode::SourceChanged);

        // Unlink between open and verify -> SourceChanged.
        let unlink_err = store
            .read_internal(
                &make_req(&store, "chunk.bin", VersionPin::Any, CancelToken::new()),
                None,
                || {
                    fs::remove_file(&path).unwrap();
                },
            )
            .unwrap_err();
        assert_eq!(unlink_err.code(), ErrorCode::SourceChanged);
    }

    #[test]
    fn reads_real_grid_fixture_when_present() {
        let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/fixtures/grid.zarr");
        if !fixture_root.is_dir() {
            return;
        }
        let store = LocalStore::open(&fixture_root).unwrap();
        let res = store
            .get_object(&make_req(
                &store,
                "temperature/.zarray",
                VersionPin::Any,
                CancelToken::new(),
            ))
            .unwrap();
        let bytes = res.present_data().expect("temperature/.zarray should exist");
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["zarr_format"], 2);
    }
}
