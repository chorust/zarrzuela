//! Storage traits, object-version requirements, cancellation tokens, and access scopes.

pub mod auth;
pub mod gcs;
pub mod identity;
pub mod local;

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::model::{
    ErrorCode, ObjectRole, ObjectVersion, ZarrzuelaError, validate_relative_key,
};

pub use auth::{AdcAuthProvider, AdcConfig};
pub use gcs::{AnonymousAuth, AuthHeaderProvider, GcsConfig, GcsStore, GcsUri, is_throttle_error};
pub use identity::{
    AccessScope, BillingContext, CacheDomainKey, CacheNamespace, PrincipalScope, RevocationTracker,
    ScopeKey, ScopeRegistry, StoreBackend,
};
pub use local::LocalStore;

struct CancelInner {
    cancelled: bool,
    links: Vec<WeakCancelToken>,
}

struct CancelState {
    flag: AtomicBool,
    inner: Mutex<CancelInner>,
    cvar: Condvar,
}

/// Weak handle to a [`CancelToken`], used for parent-to-child links and scope registries
/// so short-lived tokens can be dropped without leaking memory.
#[derive(Clone)]
pub(crate) struct WeakCancelToken(Weak<CancelState>);

impl WeakCancelToken {
    pub(crate) fn upgrade(&self) -> Option<CancelToken> {
        self.0.upgrade().map(CancelToken)
    }

    pub(crate) fn is_live_and_active(&self) -> bool {
        self.0
            .upgrade()
            .is_some_and(|s| !s.flag.load(Ordering::Acquire))
    }
}

/// Cooperative, idempotent cancellation token supporting linked parent/child propagation
/// and bounded condvar waits.
#[derive(Clone)]
pub struct CancelToken(Arc<CancelState>);

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

impl CancelToken {
    /// Creates a new uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(CancelState {
            flag: AtomicBool::new(false),
            inner: Mutex::new(CancelInner {
                cancelled: false,
                links: Vec::new(),
            }),
            cvar: Condvar::new(),
        }))
    }

    /// Creates a new child token that is cancelled whenever `self` is cancelled.
    ///
    /// Cancelling the child does not cancel the parent. If `self` is already cancelled,
    /// the returned child starts cancelled.
    #[must_use]
    pub fn child(&self) -> Self {
        let child = Self::new();
        self.link_to(&child);
        child
    }

    /// Links `target` so that cancelling `self` also cancels `target`.
    ///
    /// If `self` is already cancelled, `target` is cancelled immediately.
    pub fn link_to(&self, target: &Self) {
        if Arc::ptr_eq(&self.0, &target.0) {
            return;
        }
        let already_cancelled = {
            let mut inner = self
                .0
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.cancelled {
                true
            } else {
                inner.links.retain(WeakCancelToken::is_live_and_active);
                inner.links.push(target.downgrade());
                false
            }
        };
        if already_cancelled {
            target.cancel();
        }
    }

    /// Returns `true` if this token has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::Acquire)
    }

    /// Returns `Err(ErrorCode::Cancelled)` if this token has been cancelled.
    pub fn check(&self) -> Result<(), ZarrzuelaError> {
        if self.is_cancelled() {
            Err(ZarrzuelaError::cancelled("operation cancelled"))
        } else {
            Ok(())
        }
    }

    /// Cooperatively cancels this token and all linked descendants.
    ///
    /// Safe to call repeatedly or concurrently; wakes every thread blocked in [`wait_timeout`](Self::wait_timeout).
    pub fn cancel(&self) {
        let mut queue = VecDeque::new();
        queue.push_back(Arc::clone(&self.0));

        while let Some(state) = queue.pop_front() {
            let drained = {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if inner.cancelled {
                    continue;
                }
                inner.cancelled = true;
                state.flag.store(true, Ordering::Release);
                let links = std::mem::take(&mut inner.links);
                state.cvar.notify_all();
                links
            };
            for weak in drained {
                if let Some(next) = weak.0.upgrade() {
                    queue.push_back(next);
                }
            }
        }
    }

    /// Blocks until this token is cancelled or `timeout` elapses.
    ///
    /// Returns `true` if cancelled, `false` if the timeout elapsed without cancellation.
    #[must_use]
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.is_cancelled() {
            return true;
        }
        if timeout.is_zero() {
            return false;
        }
        let deadline = Instant::now() + timeout;
        let mut inner = self
            .0
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !inner.cancelled {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, _) = self
                .0
                .cvar
                .wait_timeout(inner, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner = guard;
        }
        true
    }

    pub(crate) fn downgrade(&self) -> WeakCancelToken {
        WeakCancelToken(Arc::downgrade(&self.0))
    }
}

/// Half-open byte interval `[start, end)` with invariant `start < end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    /// Constructs a validated non-empty half-open byte range `[start, end)`.
    pub fn new(start: u64, end: u64) -> Result<Self, ZarrzuelaError> {
        if start >= end {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "invalid byte range [{start}, {end}): start must be less than end"
            )));
        }
        Ok(Self { start, end })
    }

    /// Constructs a byte range from a starting offset and positive length with checked arithmetic.
    pub fn from_offset_len(offset: u64, len: u64) -> Result<Self, ZarrzuelaError> {
        if len == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "byte range length must be positive",
            ));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            ZarrzuelaError::invalid_selection("byte range end overflows u64")
        })?;
        Ok(Self { start: offset, end })
    }

    /// Returns the number of bytes in this range (always positive).
    #[must_use]
    pub const fn len(self) -> u64 {
        self.end - self.start
    }

    /// Returns `false` because validated `ByteRange` values are always non-empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Returns the inclusive end offset (`end - 1`).
    #[must_use]
    pub const fn last_inclusive(self) -> u64 {
        self.end - 1
    }

    /// Formats this range as an HTTP `Range` header value (`bytes=start-last`).
    #[must_use]
    pub fn to_http_range_header(self) -> String {
        format!("bytes={}-{}", self.start, self.last_inclusive())
    }

    /// Validates that this range fits inside an object of length `object_len`.
    pub fn validate_within(self, object_len: u64) -> Result<(), ZarrzuelaError> {
        if self.end > object_len {
            return Err(ZarrzuelaError::corrupt_data(format!(
                "byte range [{}, {}) exceeds object length {object_len}",
                self.start, self.end
            )));
        }
        Ok(())
    }
}

impl fmt::Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {})", self.start, self.end)
    }
}

/// Optional exact object-version precondition for reads and replay verification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub enum VersionPin {
    #[default]
    Any,
    Exact(ObjectVersion),
}

impl VersionPin {
    #[must_use]
    pub fn exact(&self) -> Option<&ObjectVersion> {
        match self {
            Self::Any => None,
            Self::Exact(v) => Some(v),
        }
    }

    #[must_use]
    pub fn matches(&self, observed: &ObjectVersion) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(expected) => expected == observed,
        }
    }
}

/// Authorized read request passed to an [`ObjectStore`].
#[derive(Debug, Clone)]
pub struct ReadRequest {
    pub scope: AccessScope,
    pub key: String,
    pub role: ObjectRole,
    pub pin: VersionPin,
    pub cancel: CancelToken,
}

impl ReadRequest {
    /// Constructs a validated read request, rejecting unsafe or non-relative keys.
    pub fn new(
        scope: AccessScope,
        key: impl Into<String>,
        role: ObjectRole,
        pin: VersionPin,
        cancel: CancelToken,
    ) -> Result<Self, ZarrzuelaError> {
        let key = key.into();
        validate_store_relative_key(&key)?;
        Ok(Self {
            scope,
            key,
            role,
            pin,
            cancel,
        })
    }

    /// Validates key safety and checks cooperative cancellation before issuing I/O.
    pub fn validate(&self) -> Result<(), ZarrzuelaError> {
        self.cancel.check()?;
        validate_store_relative_key(&self.key)?;
        Ok(())
    }
}

/// Metadata returned by [`ObjectStore::head_object`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectMeta {
    pub key: String,
    pub size_bytes: u64,
    pub version: ObjectVersion,
}

/// Outcome of a full or byte-range read, explicitly separating legitimate absence from errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome<T> {
    Present {
        data: T,
        version: ObjectVersion,
        size_bytes: u64,
        wire_bytes: u64,
        attempts: u32,
    },
    /// Legitimate absence (e.g. HTTP 404 or ENOENT), distinct from access denial,
    /// revision conflict, corrupt responses, transport errors, or cancellation.
    Absent,
}

impl<T> ReadOutcome<T> {
    #[must_use]
    pub const fn is_present(&self) -> bool {
        matches!(self, Self::Present { .. })
    }

    #[must_use]
    pub const fn is_absent(&self) -> bool {
        matches!(self, Self::Absent)
    }

    #[must_use]
    pub fn present_data(self) -> Option<T> {
        match self {
            Self::Present { data, .. } => Some(data),
            Self::Absent => None,
        }
    }

    #[must_use]
    pub fn version(&self) -> Option<&ObjectVersion> {
        match self {
            Self::Present { version, .. } => Some(version),
            Self::Absent => None,
        }
    }

    #[must_use]
    pub fn wire_bytes(&self) -> u64 {
        match self {
            Self::Present { wire_bytes, .. } => *wire_bytes,
            Self::Absent => 0,
        }
    }

    #[must_use]
    pub fn attempts(&self) -> u32 {
        match self {
            Self::Present { attempts, .. } => *attempts,
            Self::Absent => 0,
        }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> ReadOutcome<U> {
        match self {
            Self::Present {
                data,
                version,
                size_bytes,
                wire_bytes,
                attempts,
            } => ReadOutcome::Present {
                data: f(data),
                version,
                size_bytes,
                wire_bytes,
                attempts,
            },
            Self::Absent => ReadOutcome::Absent,
        }
    }
}

/// Authorized object storage interface implemented by local, GCS, and synthetic stores.
pub trait ObjectStore: Send + Sync {
    /// Checks object existence, total size, and version identity without reading payloads.
    fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError>;

    /// Reads the complete object body while capturing or verifying its version identity.
    fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError>;

    /// Reads an exact half-open byte range, enforcing strict partial-content length and version checks.
    fn get_range(
        &self,
        req: &ReadRequest,
        range: ByteRange,
    ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError>;

    /// Reads up to `max_bytes` from byte offset `0` in a single request, returning both the
    /// prefix bytes and the object's total `size_bytes` and `version`.
    ///
    /// Default implementation falls back to `head_object` + `get_range`. Backends with native
    /// range clamping (such as GCS and local files) override this to avoid an extra HEAD RTT.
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
        let Some(meta) = self.head_object(req)? else {
            return Ok(ReadOutcome::Absent);
        };
        if meta.size_bytes == 0 {
            return Ok(ReadOutcome::Present {
                data: Vec::new(),
                version: meta.version,
                size_bytes: 0,
                wire_bytes: 0,
                attempts: 1,
            });
        }
        let end = max_bytes.min(meta.size_bytes);
        let range = ByteRange::new(0, end)?;
        let pinned_req = ReadRequest::new(
            req.scope.clone(),
            req.key.clone(),
            req.role,
            VersionPin::Exact(meta.version),
            req.cancel.clone(),
        )?;
        self.get_range(&pinned_req, range)
    }

    /// Returns the backend kind of this store.
    fn backend(&self) -> StoreBackend;

    /// Returns the canonical credential-free root string of this store.
    fn canonical_root(&self) -> &str;

    /// Reports whether this store supports server-side byte-range reads.
    fn supports_range_reads(&self) -> bool;
}

/// Validates a store-relative object key, rejecting empty keys, absolute paths,
/// traversal (`..`/`.`), backslashes, NUL/control characters, URIs, and query/fragment injection.
pub fn validate_store_relative_key(key: &str) -> Result<(), ZarrzuelaError> {
    validate_relative_key(key, ErrorCode::InvalidSelection)
}

/// Result of classifying a transport status or filesystem error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadClassification {
    /// Legitimate object absence (distinct from denial, conflict, or transport failure).
    Absent,
    /// Typed, sanitized domain error.
    Error(ZarrzuelaError),
}

/// Classifies an HTTP response status code for full or byte-range object reads.
///
/// Returns `None` for the expected success status (`200` for full reads, `206` for range reads).
#[must_use]
pub fn classify_http_status(
    status: u16,
    is_range_request: bool,
    context: &str,
) -> Option<ReadClassification> {
    match (status, is_range_request) {
        (200, false) | (206, true) => None,
        (200, true) => Some(ReadClassification::Error(ZarrzuelaError::corrupt_data(
            format!("{context}: server ignored byte-range request (HTTP 200 instead of 206)"),
        ))),
        (404, _) => Some(ReadClassification::Absent),
        (401 | 403, _) => Some(ReadClassification::Error(ZarrzuelaError::access_denied(
            format!("{context}: access denied (HTTP {status})"),
        ))),
        (412, _) => Some(ReadClassification::Error(ZarrzuelaError::source_changed(
            format!("{context}: object version precondition failed (HTTP 412)"),
        ))),
        (416, _) => Some(ReadClassification::Error(ZarrzuelaError::corrupt_data(
            format!("{context}: byte range not satisfiable (HTTP 416)"),
        ))),
        (408 | 429 | 500 | 502 | 503 | 504, _) => Some(ReadClassification::Error(
            ZarrzuelaError::transport(format!("{context}: transient HTTP {status}")),
        )),
        (other, _) => Some(ReadClassification::Error(ZarrzuelaError::transport(
            format!("{context}: unexpected HTTP {other}"),
        ))),
    }
}

/// Classifies a local `std::io::Error` into legitimate absence or a typed domain error.
#[must_use]
pub fn classify_io_error(err: &io::Error, context: &str) -> ReadClassification {
    match err.kind() {
        io::ErrorKind::NotFound => ReadClassification::Absent,
        io::ErrorKind::PermissionDenied => ReadClassification::Error(
            ZarrzuelaError::access_denied(format!("{context}: permission denied")),
        ),
        io::ErrorKind::UnexpectedEof => ReadClassification::Error(
            ZarrzuelaError::corrupt_data(format!("{context}: unexpected EOF")),
        ),
        _ => ReadClassification::Error(ZarrzuelaError::transport(format!(
            "{context}: I/O error: {err}"
        ))),
    }
}

/// Verifies that an observed version satisfies a request's [`VersionPin`].
pub fn validate_version_pin(
    pin: &VersionPin,
    observed: &ObjectVersion,
    context: &str,
) -> Result<(), ZarrzuelaError> {
    if !pin.matches(observed) {
        return Err(ZarrzuelaError::source_changed(format!(
            "{context}: observed version changed"
        )));
    }
    Ok(())
}

/// Converts absence of a pinned-present object into `ErrorCode::SourceChanged`.
pub fn ensure_absent_allowed(pin: &VersionPin, context: &str) -> Result<(), ZarrzuelaError> {
    if pin.exact().is_some() {
        return Err(ZarrzuelaError::source_changed(format!(
            "{context}: pinned object version is missing"
        )));
    }
    Ok(())
}

/// Verifies that a byte-range response body has the exact requested length.
pub fn validate_range_body_len(
    requested: ByteRange,
    observed_len: u64,
    context: &str,
) -> Result<(), ZarrzuelaError> {
    let expected = requested.len();
    if observed_len != expected {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: range {requested} returned {observed_len} bytes, expected {expected}"
        )));
    }
    Ok(())
}

/// Verifies that a full-object response body matches the expected length when known.
pub fn validate_full_body_len(
    expected_len: Option<u64>,
    observed_len: u64,
    context: &str,
) -> Result<(), ZarrzuelaError> {
    if let Some(expected) = expected_len
        && observed_len != expected
    {
        return Err(ZarrzuelaError::corrupt_data(format!(
            "{context}: object body returned {observed_len} bytes, expected {expected}"
        )));
    }
    Ok(())
}

/// Returns `true` when an error represents a potentially transient transport failure.
#[must_use]
pub const fn is_retryable_error(err: &ZarrzuelaError) -> bool {
    matches!(err.code(), ErrorCode::Transport)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn public_and_private_namespaces_are_separated() {
        let public = AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();
        let private = AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "subject-alpha",
            BillingContext::None,
        )
        .unwrap();

        assert!(public.allows_cross_query_reuse());
        assert!(private.allows_cross_query_reuse());
        let pub_key = public.cache_domain_key().unwrap();
        let priv_key = private.cache_domain_key().unwrap();
        assert_ne!(pub_key, priv_key);
        assert_ne!(pub_key.to_digest_hex(), priv_key.to_digest_hex());
    }

    #[test]
    fn separate_principals_never_share_cache_keys() {
        let alice = AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "alice-stable-id",
            BillingContext::None,
        )
        .unwrap();
        let bob = AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "bob-stable-id",
            BillingContext::None,
        )
        .unwrap();
        let alice_other_provider = AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "other-provider",
            "alice-stable-id",
            BillingContext::None,
        )
        .unwrap();
        let alice_billed = AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "alice-stable-id",
            BillingContext::requester_pays("proj-123").unwrap(),
        )
        .unwrap();
        let alice_bumped = alice.with_epochs(1, 0);
        let alice_revoked = alice.with_epochs(0, 1);

        let keys = [
            alice.cache_domain_key().unwrap(),
            bob.cache_domain_key().unwrap(),
            alice_other_provider.cache_domain_key().unwrap(),
            alice_billed.cache_domain_key().unwrap(),
            alice_bumped.cache_domain_key().unwrap(),
            alice_revoked.cache_domain_key().unwrap(),
        ];
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j]);
                assert_ne!(keys[i].to_digest_hex(), keys[j].to_digest_hex());
            }
        }
    }

    #[test]
    fn unverified_private_disables_cross_query_reuse() {
        let unverified = AccessScope::unverified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();

        assert!(!unverified.allows_cross_query_reuse());
        assert!(unverified.cache_domain_key().is_none());
    }

    #[test]
    fn debug_and_display_never_leak_principal_identifiers_or_secrets() {
        let secret_subject = "alice@example.com";
        let principal =
            PrincipalScope::from_verified_subject_hash("google-adc", secret_subject).unwrap();
        let dbg = format!("{principal:?}");
        let disp = format!("{principal}");
        assert!(!dbg.contains(secret_subject));
        assert!(!disp.contains(secret_subject));

        let direct = PrincipalScope::VerifiedPrivate {
            principal_id: "raw-sensitive-id-xyz".to_owned(),
            provider: "google-adc".to_owned(),
        };
        assert!(!format!("{direct:?}").contains("raw-sensitive-id-xyz"));
        assert!(!format!("{direct}").contains("raw-sensitive-id-xyz"));

        assert!(PrincipalScope::verified_private("google-adc", "ya29.secret_token").is_err());
        assert!(PrincipalScope::verified_private("google-adc", "Bearer abc123").is_err());
        assert!(
            AccessScope::public(
                StoreBackend::Gcs,
                "https://user:pass@storage.googleapis.com",
                BillingContext::None
            )
            .is_err()
        );
        assert!(
            AccessScope::public(
                StoreBackend::Gcs,
                "https://storage.googleapis.com?access_token=abc",
                BillingContext::None
            )
            .is_err()
        );
    }

    #[test]
    fn revocation_bumps_epoch_and_cancels_linked_tokens() {
        let registry = ScopeRegistry::new();
        let scope = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::verified_private("google-adc", "user-1").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        let other_scope = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::verified_private("google-adc", "user-2").unwrap(),
                BillingContext::None,
            )
            .unwrap();

        let tok_a = CancelToken::new();
        let tok_a_child = tok_a.child();
        let tok_b = CancelToken::new();
        registry.register_cancel_token(&scope, &tok_a).unwrap();
        registry.register_cancel_token(&other_scope, &tok_b).unwrap();
        assert_eq!(registry.active_token_count(&scope), 1);

        assert!(registry.validate_scope(&scope).is_ok());
        let new_rev = registry.revoke_scope(&scope);
        assert_eq!(new_rev, 1);

        assert!(tok_a.is_cancelled());
        assert!(tok_a_child.is_cancelled());
        assert!(!tok_b.is_cancelled());
        assert_eq!(registry.active_token_count(&scope), 0);

        let err = registry.validate_scope(&scope).unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert!(registry.validate_scope(&other_scope).is_ok());

        let stale_tok = CancelToken::new();
        let reg_err = registry
            .register_cancel_token(&scope, &stale_tok)
            .unwrap_err();
        assert_eq!(reg_err.code(), ErrorCode::AccessDenied);
        assert!(stale_tok.is_cancelled());

        let reissued = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::verified_private("google-adc", "user-1").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        assert_eq!(reissued.revocation_epoch(), 1);
        assert!(registry.validate_scope(&reissued).is_ok());
        assert_ne!(
            scope.cache_domain_key().unwrap(),
            reissued.cache_domain_key().unwrap()
        );
    }

    #[test]
    fn origin_revocation_and_auth_epoch_rotation_invalidate_scopes() {
        let registry = ScopeRegistry::new();
        let s1 = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::verified_private("google-adc", "user-1").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        let s_other_origin = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://other.example.com",
                PrincipalScope::verified_private("google-adc", "user-1").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        let t1 = CancelToken::new();
        let t_other = CancelToken::new();
        registry.register_cancel_token(&s1, &t1).unwrap();
        registry
            .register_cancel_token(&s_other_origin, &t_other)
            .unwrap();

        let bumped = registry
            .rotate_auth_epoch(&s1);
        assert_eq!(bumped, 1);
        assert!(t1.is_cancelled());
        assert!(!t_other.is_cancelled());
        assert_eq!(registry.validate_scope(&s1).unwrap_err().code(), ErrorCode::AccessDenied);

        let s2 = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::verified_private("google-adc", "user-1").unwrap(),
                BillingContext::None,
            )
            .unwrap();
        assert_eq!(s2.auth_epoch(), 1);
        let t2 = CancelToken::new();
        registry.register_cancel_token(&s2, &t2).unwrap();

        let rev = registry
            .revoke_origin(StoreBackend::Gcs, "https://storage.googleapis.com")
            .unwrap();
        assert_eq!(rev, 1);
        assert!(t2.is_cancelled());
        assert!(!t_other.is_cancelled());
        assert_eq!(registry.validate_scope(&s2).unwrap_err().code(), ErrorCode::AccessDenied);
        assert!(registry.validate_scope(&s_other_origin).is_ok());

        // Even an unissued scope minted at epoch (0, 0) for the revoked origin is denied.
        let unissued = AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap();
        assert_eq!(
            registry.validate_scope(&unissued).unwrap_err().code(),
            ErrorCode::AccessDenied
        );
    }

    #[test]
    fn byte_range_validation_and_helpers() {
        let r = ByteRange::new(10, 25).unwrap();
        assert_eq!(r.len(), 15);
        assert!(!r.is_empty());
        assert_eq!(r.last_inclusive(), 24);
        assert_eq!(r.to_http_range_header(), "bytes=10-24");
        assert!(r.validate_within(25).is_ok());
        assert_eq!(r.validate_within(24).unwrap_err().code(), ErrorCode::CorruptData);

        assert!(ByteRange::new(10, 10).is_err());
        assert!(ByteRange::new(20, 10).is_err());
        assert!(ByteRange::from_offset_len(0, 0).is_err());
        assert!(ByteRange::from_offset_len(u64::MAX, 1).is_err());
        assert_eq!(ByteRange::from_offset_len(5, 3).unwrap(), ByteRange::new(5, 8).unwrap());
    }

    #[test]
    fn store_relative_key_validation() {
        for good in ["zarr.json", "2m_temperature/c/0/0/0", "a/b-c_d.0"] {
            assert!(validate_store_relative_key(good).is_ok(), "should accept {good}");
        }
        for bad in [
            "",
            "/etc/passwd",
            "\\windows\\path",
            "a/../b",
            "..",
            ".",
            "a/./b",
            "a//b",
            "a/",
            "a\\b",
            "a/b\0c",
            "a/b\nc",
            "a/b?token=secret",
            "a/b#frag",
            "gs://bucket/key",
        ] {
            assert_eq!(
                validate_store_relative_key(bad).unwrap_err().code(),
                ErrorCode::InvalidSelection,
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn cancel_token_idempotency_linking_and_wait_wakeup() {
        let parent = CancelToken::new();
        let child = parent.child();
        let grandchild = child.child();

        assert!(!parent.wait_timeout(Duration::from_millis(10)));
        child.cancel();
        child.cancel(); // idempotent
        assert!(child.is_cancelled());
        assert!(grandchild.is_cancelled());
        assert!(!parent.is_cancelled());
        assert_eq!(child.check().unwrap_err().code(), ErrorCode::Cancelled);

        // Cyclic linking must terminate cleanly without deadlock.
        let a = CancelToken::new();
        let b = CancelToken::new();
        a.link_to(&b);
        b.link_to(&a);
        a.cancel();
        assert!(a.is_cancelled());
        assert!(b.is_cancelled());

        // Waiter wakes promptly when cancelled from another thread.
        let token = CancelToken::new();
        let waiter_token = token.clone();
        let handle = thread::spawn(move || waiter_token.wait_timeout(Duration::from_secs(5)));
        thread::sleep(Duration::from_millis(20));
        token.cancel();
        assert!(handle.join().unwrap());
    }

    #[test]
    fn http_and_io_error_classification_and_length_checks() {
        assert_eq!(classify_http_status(200, false, "obj"), None);
        assert_eq!(classify_http_status(206, true, "obj"), None);
        assert_eq!(
            classify_http_status(404, false, "obj"),
            Some(ReadClassification::Absent)
        );
        match classify_http_status(403, false, "obj") {
            Some(ReadClassification::Error(e)) => assert_eq!(e.code(), ErrorCode::AccessDenied),
            other => panic!("unexpected {other:?}"),
        }
        match classify_http_status(412, false, "obj") {
            Some(ReadClassification::Error(e)) => assert_eq!(e.code(), ErrorCode::SourceChanged),
            other => panic!("unexpected {other:?}"),
        }
        match classify_http_status(200, true, "obj") {
            Some(ReadClassification::Error(e)) => assert_eq!(e.code(), ErrorCode::CorruptData),
            other => panic!("unexpected {other:?}"),
        }
        match classify_http_status(416, true, "obj") {
            Some(ReadClassification::Error(e)) => assert_eq!(e.code(), ErrorCode::CorruptData),
            other => panic!("unexpected {other:?}"),
        }
        match classify_http_status(503, false, "obj") {
            Some(ReadClassification::Error(e)) => {
                assert_eq!(e.code(), ErrorCode::Transport);
                assert!(is_retryable_error(&e));
            }
            other => panic!("unexpected {other:?}"),
        }

        assert_eq!(
            classify_io_error(&io::Error::from(io::ErrorKind::NotFound), "f"),
            ReadClassification::Absent
        );
        match classify_io_error(&io::Error::from(io::ErrorKind::PermissionDenied), "f") {
            ReadClassification::Error(e) => {
                assert_eq!(e.code(), ErrorCode::AccessDenied);
                assert!(!is_retryable_error(&e));
            }
            other => panic!("unexpected {other:?}"),
        }
        match classify_io_error(&io::Error::from(io::ErrorKind::UnexpectedEof), "f") {
            ReadClassification::Error(e) => assert_eq!(e.code(), ErrorCode::CorruptData),
            other => panic!("unexpected {other:?}"),
        }

        let range = ByteRange::new(0, 10).unwrap();
        assert!(validate_range_body_len(range, 10, "r").is_ok());
        assert_eq!(
            validate_range_body_len(range, 9, "r").unwrap_err().code(),
            ErrorCode::CorruptData
        );
        assert_eq!(
            validate_full_body_len(Some(10), 12, "f").unwrap_err().code(),
            ErrorCode::CorruptData
        );

        let v1 = ObjectVersion::gcs_generation("100").unwrap();
        let v2 = ObjectVersion::gcs_generation("101").unwrap();
        assert!(validate_version_pin(&VersionPin::Any, &v2, "k").is_ok());
        assert!(validate_version_pin(&VersionPin::Exact(v1.clone()), &v1, "k").is_ok());
        assert_eq!(
            validate_version_pin(&VersionPin::Exact(v1.clone()), &v2, "k")
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );
        assert!(ensure_absent_allowed(&VersionPin::Any, "k").is_ok());
        assert_eq!(
            ensure_absent_allowed(&VersionPin::Exact(v1), "k")
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );
    }
}
