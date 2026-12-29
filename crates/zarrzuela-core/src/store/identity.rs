//! Public and verified private access scopes, billing context, principal, and revocation epochs.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::model::{ZarrzuelaError, contains_credential_material, sanitize_message};
use crate::store::WeakCancelToken;

use super::CancelToken;

/// Storage backend category participating in access-scope and cache-domain isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoreBackend {
    Local,
    Gcs,
    Synthetic,
}

impl StoreBackend {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Gcs => "gcs",
            Self::Synthetic => "synthetic",
        }
    }
}

impl fmt::Display for StoreBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Billing context attached to storage operations and cache isolation keys.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum BillingContext {
    #[default]
    None,
    RequesterPays {
        project_id: String,
    },
}

impl BillingContext {
    /// Constructs a validated requester-pays billing context.
    pub fn requester_pays(project_id: impl Into<String>) -> Result<Self, ZarrzuelaError> {
        let project_id = project_id.into();
        let trimmed = project_id.trim();
        if trimmed.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "requester-pays project_id must not be empty",
            ));
        }
        if project_id.chars().any(char::is_control) || contains_credential_material(&project_id) {
            return Err(ZarrzuelaError::access_denied(
                "billing project_id contains invalid or credential material",
            ));
        }
        Ok(Self::RequesterPays {
            project_id: trimmed.to_owned(),
        })
    }

    #[must_use]
    pub fn is_requester_pays(&self) -> bool {
        matches!(self, Self::RequesterPays { .. })
    }

    #[must_use]
    pub fn canonical_label(&self) -> String {
        match self {
            Self::None => "none".to_owned(),
            Self::RequesterPays { project_id } => {
                format!("requester_pays:{}", sanitize_message(project_id))
            }
        }
    }
}

impl fmt::Debug for BillingContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("BillingContext::None"),
            Self::RequesterPays { project_id } => f
                .debug_struct("RequesterPays")
                .field("project_id", &sanitize_message(project_id))
                .finish(),
        }
    }
}

impl fmt::Display for BillingContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_label())
    }
}

/// Authenticated or anonymous principal scope controlling cache namespace separation.
///
/// Raw tokens, cookies, and secret keys must never be stored in `VerifiedPrivate`.
/// `Debug` and `Display` always emit a one-way SHA-256 prefix for `principal_id`
/// so sensitive identifiers are never leaked into logs or error output.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrincipalScope {
    /// Explicit anonymous or public-bucket access.
    Public,
    /// Verified authenticated identity bound to a stable provider and principal identifier.
    VerifiedPrivate {
        principal_id: String,
        provider: String,
    },
    /// Unverified or unknown private identity. Cross-query cache reuse is forbidden.
    UnverifiedPrivate,
}

impl PrincipalScope {
    /// Constructs a validated `VerifiedPrivate` principal scope.
    pub fn verified_private(
        provider: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Result<Self, ZarrzuelaError> {
        let provider = provider.into();
        let principal_id = principal_id.into();
        validate_principal_field("provider", &provider)?;
        validate_principal_field("principal_id", &principal_id)?;
        Ok(Self::VerifiedPrivate {
            principal_id,
            provider,
        })
    }

    /// Constructs a `VerifiedPrivate` principal scope by hashing an external subject
    /// identifier (such as an email or OAuth subject) with SHA-256 so the raw value
    /// is never retained in memory or cache keys.
    pub fn from_verified_subject_hash(
        provider: impl Into<String>,
        raw_subject: &str,
    ) -> Result<Self, ZarrzuelaError> {
        let provider = provider.into();
        validate_principal_field("provider", &provider)?;
        if raw_subject.trim().is_empty() || raw_subject.chars().any(char::is_control) {
            return Err(ZarrzuelaError::access_denied(
                "verified principal subject must be non-empty without control characters",
            ));
        }
        let digest = sha256_framed(&[
            b"zarrzuela-principal-v1",
            provider.as_bytes(),
            raw_subject.as_bytes(),
        ]);
        Ok(Self::VerifiedPrivate {
            principal_id: format!("sha256:{digest}"),
            provider,
        })
    }

    /// Returns `true` only when this principal is permitted to reuse cache entries across queries.
    #[must_use]
    pub fn allows_cross_query_reuse(&self) -> bool {
        match self {
            Self::Public => true,
            Self::VerifiedPrivate {
                principal_id,
                provider,
            } => !principal_id.trim().is_empty() && !provider.trim().is_empty(),
            Self::UnverifiedPrivate => false,
        }
    }

    #[must_use]
    pub fn is_public(&self) -> bool {
        matches!(self, Self::Public)
    }

    #[must_use]
    pub fn is_unverified(&self) -> bool {
        matches!(self, Self::UnverifiedPrivate)
    }

    fn principal_digest(&self) -> Option<String> {
        match self {
            Self::VerifiedPrivate {
                principal_id,
                provider,
            } => Some(sha256_framed(&[
                b"zarrzuela-principal-key-v1",
                provider.as_bytes(),
                principal_id.as_bytes(),
            ])),
            Self::Public | Self::UnverifiedPrivate => None,
        }
    }

    fn to_key_kind(&self) -> PrincipalKeyKind {
        match self {
            Self::Public => PrincipalKeyKind::Public,
            Self::VerifiedPrivate {
                provider,
                principal_id,
            } => PrincipalKeyKind::VerifiedPrivate {
                provider: sanitize_message(provider),
                principal_digest: sha256_framed(&[
                    b"zarrzuela-principal-key-v1",
                    provider.as_bytes(),
                    principal_id.as_bytes(),
                ]),
            },
            Self::UnverifiedPrivate => PrincipalKeyKind::UnverifiedPrivate,
        }
    }
}

impl fmt::Debug for PrincipalScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Public => f.write_str("PrincipalScope::Public"),
            Self::UnverifiedPrivate => f.write_str("PrincipalScope::UnverifiedPrivate"),
            Self::VerifiedPrivate { provider, .. } => {
                let digest = self.principal_digest().unwrap_or_default();
                let short = &digest[..digest.len().min(16)];
                f.debug_struct("VerifiedPrivate")
                    .field("provider", &sanitize_message(provider))
                    .field("principal_digest", &format_args!("sha256:{short}"))
                    .finish()
            }
        }
    }
}

impl fmt::Display for PrincipalScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Public => f.write_str("public"),
            Self::UnverifiedPrivate => f.write_str("unverified_private"),
            Self::VerifiedPrivate { provider, .. } => {
                let digest = self.principal_digest().unwrap_or_default();
                let short = &digest[..digest.len().min(16)];
                write!(f, "private:{}:sha256:{short}", sanitize_message(provider))
            }
        }
    }
}

/// Namespace discriminator inside [`CacheDomainKey`], strictly separating public and private entries.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheNamespace {
    Public,
    Private {
        provider: String,
        principal_digest: String,
    },
}

impl fmt::Debug for CacheNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Public => f.write_str("CacheNamespace::Public"),
            Self::Private {
                provider,
                principal_digest,
            } => {
                let short = &principal_digest[..principal_digest.len().min(16)];
                f.debug_struct("Private")
                    .field("provider", &sanitize_message(provider))
                    .field("principal_digest", &format_args!("sha256:{short}"))
                    .finish()
            }
        }
    }
}

/// Strongly typed, credential-free authorization domain key for cross-query caches.
///
/// Two scopes produce equal `CacheDomainKey` values if and only if they share the same
/// backend, canonical origin, public/private namespace, verified principal, billing context,
/// `auth_epoch`, and `revocation_epoch`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheDomainKey {
    backend: StoreBackend,
    origin: String,
    namespace: CacheNamespace,
    billing: BillingContext,
    auth_epoch: u64,
    revocation_epoch: u64,
}

impl CacheDomainKey {
    #[must_use]
    pub const fn backend(&self) -> StoreBackend {
        self.backend
    }

    #[must_use]
    pub fn origin(&self) -> &str {
        &self.origin
    }

    #[must_use]
    pub fn namespace(&self) -> &CacheNamespace {
        &self.namespace
    }

    #[must_use]
    pub fn billing(&self) -> &BillingContext {
        &self.billing
    }

    #[must_use]
    pub const fn auth_epoch(&self) -> u64 {
        self.auth_epoch
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> u64 {
        self.revocation_epoch
    }

    /// Returns a collision-resistant SHA-256 hex digest representing this cache domain.
    #[must_use]
    pub fn to_digest_hex(&self) -> String {
        let mut hasher = Sha256::new();
        update_framed(&mut hasher, b"zarrzuela-cache-domain-v1");
        update_framed(&mut hasher, self.backend.as_str().as_bytes());
        update_framed(&mut hasher, self.origin.as_bytes());
        match &self.namespace {
            CacheNamespace::Public => {
                update_framed(&mut hasher, b"public");
            }
            CacheNamespace::Private {
                provider,
                principal_digest,
            } => {
                update_framed(&mut hasher, b"private");
                update_framed(&mut hasher, provider.as_bytes());
                update_framed(&mut hasher, principal_digest.as_bytes());
            }
        }
        match &self.billing {
            BillingContext::None => {
                update_framed(&mut hasher, b"billing:none");
            }
            BillingContext::RequesterPays { project_id } => {
                update_framed(&mut hasher, b"billing:requester_pays");
                update_framed(&mut hasher, project_id.as_bytes());
            }
        }
        hasher.update(self.auth_epoch.to_le_bytes());
        hasher.update(self.revocation_epoch.to_le_bytes());
        hex_encode(&hasher.finalize())
    }
}

impl fmt::Display for CacheDomainKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cache-domain:{}", &self.to_digest_hex()[..16])
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PrincipalKeyKind {
    Public,
    VerifiedPrivate {
        provider: String,
        principal_digest: String,
    },
    UnverifiedPrivate,
}

/// Tracking key identifying `(backend, origin, principal)` in [`ScopeRegistry`].
///
/// Billing context is intentionally excluded here so revoking a principal invalidates
/// every billing context bound to that principal.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopeKey {
    backend: StoreBackend,
    origin: String,
    principal: PrincipalKeyKind,
}

impl ScopeKey {
    /// Constructs a validated scope key for registry queries and revocations.
    pub fn new(
        backend: StoreBackend,
        origin: impl Into<String>,
        principal: &PrincipalScope,
    ) -> Result<Self, ZarrzuelaError> {
        let origin = normalize_origin(origin.into())?;
        Ok(Self {
            backend,
            origin,
            principal: principal.to_key_kind(),
        })
    }

    #[must_use]
    pub const fn backend(&self) -> StoreBackend {
        self.backend
    }

    #[must_use]
    pub fn origin(&self) -> &str {
        &self.origin
    }
}

/// Authorization scope required before every cache lookup and storage read.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessScope {
    backend: StoreBackend,
    origin: String,
    principal: PrincipalScope,
    billing: BillingContext,
    auth_epoch: u64,
    revocation_epoch: u64,
}

impl AccessScope {
    /// Constructs a validated `AccessScope` with explicit epochs.
    pub fn new(
        backend: StoreBackend,
        origin: impl Into<String>,
        principal: PrincipalScope,
        billing: BillingContext,
        auth_epoch: u64,
        revocation_epoch: u64,
    ) -> Result<Self, ZarrzuelaError> {
        let origin = normalize_origin(origin.into())?;
        if let PrincipalScope::VerifiedPrivate {
            principal_id,
            provider,
        } = &principal
        {
            validate_principal_field("provider", provider)?;
            validate_principal_field("principal_id", principal_id)?;
        }
        Ok(Self {
            backend,
            origin,
            principal,
            billing,
            auth_epoch,
            revocation_epoch,
        })
    }

    /// Convenience constructor for an explicit anonymous/public scope at epoch `(0, 0)`.
    pub fn public(
        backend: StoreBackend,
        origin: impl Into<String>,
        billing: BillingContext,
    ) -> Result<Self, ZarrzuelaError> {
        Self::new(backend, origin, PrincipalScope::Public, billing, 0, 0)
    }

    /// Convenience constructor for a verified private scope at epoch `(0, 0)`.
    pub fn verified_private(
        backend: StoreBackend,
        origin: impl Into<String>,
        provider: impl Into<String>,
        principal_id: impl Into<String>,
        billing: BillingContext,
    ) -> Result<Self, ZarrzuelaError> {
        let principal = PrincipalScope::verified_private(provider, principal_id)?;
        Self::new(backend, origin, principal, billing, 0, 0)
    }

    /// Convenience constructor for an unverified private scope (cross-query reuse disabled).
    pub fn unverified_private(
        backend: StoreBackend,
        origin: impl Into<String>,
        billing: BillingContext,
    ) -> Result<Self, ZarrzuelaError> {
        Self::new(
            backend,
            origin,
            PrincipalScope::UnverifiedPrivate,
            billing,
            0,
            0,
        )
    }

    #[must_use]
    pub const fn backend(&self) -> StoreBackend {
        self.backend
    }

    #[must_use]
    pub fn origin(&self) -> &str {
        &self.origin
    }

    #[must_use]
    pub fn principal(&self) -> &PrincipalScope {
        &self.principal
    }

    #[must_use]
    pub fn billing(&self) -> &BillingContext {
        &self.billing
    }

    #[must_use]
    pub const fn auth_epoch(&self) -> u64 {
        self.auth_epoch
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> u64 {
        self.revocation_epoch
    }

    /// Returns a copy of this scope stamped with new `(auth_epoch, revocation_epoch)` values.
    #[must_use]
    pub fn with_epochs(&self, auth_epoch: u64, revocation_epoch: u64) -> Self {
        let mut next = self.clone();
        next.auth_epoch = auth_epoch;
        next.revocation_epoch = revocation_epoch;
        next
    }

    /// Returns `false` for `UnverifiedPrivate` (and any empty verified fields).
    #[must_use]
    pub fn allows_cross_query_reuse(&self) -> bool {
        self.principal.allows_cross_query_reuse()
    }

    /// Returns the isolated cache domain key when cross-query reuse is permitted,
    /// or `None` when reuse must be disabled.
    #[must_use]
    pub fn cache_domain_key(&self) -> Option<CacheDomainKey> {
        if !self.allows_cross_query_reuse() {
            return None;
        }
        let namespace = match &self.principal {
            PrincipalScope::Public => CacheNamespace::Public,
            PrincipalScope::VerifiedPrivate {
                provider,
                principal_id,
            } => CacheNamespace::Private {
                provider: provider.clone(),
                principal_digest: sha256_framed(&[
                    b"zarrzuela-principal-key-v1",
                    provider.as_bytes(),
                    principal_id.as_bytes(),
                ]),
            },
            PrincipalScope::UnverifiedPrivate => return None,
        };
        Some(CacheDomainKey {
            backend: self.backend,
            origin: self.origin.clone(),
            namespace,
            billing: self.billing.clone(),
            auth_epoch: self.auth_epoch,
            revocation_epoch: self.revocation_epoch,
        })
    }

    /// Returns the registry tracking key for this scope.
    #[must_use]
    pub fn scope_key(&self) -> ScopeKey {
        ScopeKey {
            backend: self.backend,
            origin: self.origin.clone(),
            principal: self.principal.to_key_kind(),
        }
    }
}

impl fmt::Display for AccessScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} {} billing={} epochs=({},{})",
            self.backend,
            self.origin,
            self.principal,
            self.billing,
            self.auth_epoch,
            self.revocation_epoch
        )
    }
}

#[derive(Default)]
struct ScopeEntry {
    auth_epoch: u64,
    revocation_epoch: u64,
    tokens: Vec<WeakCancelToken>,
}

impl ScopeEntry {
    fn prune_dead(&mut self) {
        self.tokens.retain(|w| w.is_live_and_active());
    }

    fn take_live_tokens(&mut self) -> Vec<CancelToken> {
        let mut live = Vec::with_capacity(self.tokens.len());
        for weak in self.tokens.drain(..) {
            if let Some(tok) = weak.upgrade() {
                live.push(tok);
            }
        }
        live
    }
}

#[derive(Default)]
struct RegistryState {
    entries: BTreeMap<ScopeKey, ScopeEntry>,
    origin_revocation_epochs: BTreeMap<(StoreBackend, String), u64>,
}

impl RegistryState {
    fn effective_epochs(&self, key: &ScopeKey) -> (u64, u64) {
        let origin_rev = self
            .origin_revocation_epochs
            .get(&(key.backend, key.origin.clone()))
            .copied()
            .unwrap_or(0);
        match self.entries.get(key) {
            Some(entry) => (entry.auth_epoch, entry.revocation_epoch.max(origin_rev)),
            None => (0, origin_rev),
        }
    }
}

/// Alias matching design terminology for revocation tracking.
pub type RevocationTracker = ScopeRegistry;

/// Thread-safe registry tracking active authorization and revocation epochs per scope.
///
/// Revoking a scope or rotating its auth epoch bumps the epoch and cooperatively cancels
/// every [`CancelToken`] currently bound to that scope.
#[derive(Clone, Default)]
pub struct ScopeRegistry {
    state: Arc<RwLock<RegistryState>>,
}

impl fmt::Debug for ScopeRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("ScopeRegistry")
            .field("tracked_scopes", &state.entries.len())
            .field(
                "tracked_origins",
                &state.origin_revocation_epochs.len(),
            )
            .finish()
    }
}

impl ScopeRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Issues an [`AccessScope`] stamped with the registry's current epochs.
    pub fn issue_scope(
        &self,
        backend: StoreBackend,
        origin: impl Into<String>,
        principal: PrincipalScope,
        billing: BillingContext,
    ) -> Result<AccessScope, ZarrzuelaError> {
        let scope = AccessScope::new(backend, origin, principal, billing, 0, 0)?;
        let key = scope.scope_key();
        let (auth_epoch, revocation_epoch) = self.current_epochs(&key);
        Ok(scope.with_epochs(auth_epoch, revocation_epoch))
    }

    /// Returns the active `(auth_epoch, revocation_epoch)` pair for `key`.
    #[must_use]
    pub fn current_epochs(&self, key: &ScopeKey) -> (u64, u64) {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.effective_epochs(key)
    }

    /// Validates that `scope` matches the registry's current `(auth_epoch, revocation_epoch)`.
    ///
    /// Call this before every cache lookup and before dispatching any authorized read.
    pub fn validate_scope(&self, scope: &AccessScope) -> Result<(), ZarrzuelaError> {
        let key = scope.scope_key();
        let (current_auth, current_rev) = self.current_epochs(&key);
        if scope.auth_epoch != current_auth {
            return Err(ZarrzuelaError::access_denied(
                "access scope invalidated by authentication epoch change",
            ));
        }
        if scope.revocation_epoch != current_rev {
            return Err(ZarrzuelaError::access_denied(
                "access scope has been revoked",
            ));
        }
        Ok(())
    }

    /// Returns `true` if `scope` is still active in the registry.
    #[must_use]
    pub fn is_scope_valid(&self, scope: &AccessScope) -> bool {
        self.validate_scope(scope).is_ok()
    }

    /// Binds a [`CancelToken`] to `scope` so that revocation or epoch rotation cancels it.
    ///
    /// If `scope` is already stale or revoked, `token` is cancelled immediately and an
    /// `AccessDenied` error is returned.
    pub fn register_cancel_token(
        &self,
        scope: &AccessScope,
        token: &CancelToken,
    ) -> Result<(), ZarrzuelaError> {
        let key = scope.scope_key();
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (current_auth, current_rev) = state.effective_epochs(&key);
        if scope.auth_epoch != current_auth || scope.revocation_epoch != current_rev {
            drop(state);
            token.cancel();
            return Err(ZarrzuelaError::access_denied(
                "cannot bind cancellation token to revoked or superseded scope",
            ));
        }
        if !token.is_cancelled() {
            let entry = state.entries.entry(key).or_default();
            entry.auth_epoch = current_auth;
            entry.revocation_epoch = current_rev;
            entry.prune_dead();
            entry.tokens.push(token.downgrade());
        }
        Ok(())
    }

    /// Explicitly revokes `scope`, bumping its `revocation_epoch` and cancelling all bound tokens.
    pub fn revoke_scope(&self, scope: &AccessScope) -> u64 {
        self.revoke_key(&scope.scope_key())
    }

    /// Explicitly revokes `key`, bumping its `revocation_epoch` and cancelling all bound tokens.
    pub fn revoke_key(&self, key: &ScopeKey) -> u64 {
        let (new_epoch, tokens) = {
            let mut state = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let origin_rev = state
                .origin_revocation_epochs
                .get(&(key.backend, key.origin.clone()))
                .copied()
                .unwrap_or(0);
            let entry = state.entries.entry(key.clone()).or_default();
            let base = entry.revocation_epoch.max(origin_rev);
            entry.revocation_epoch = base.saturating_add(1);
            let tokens = entry.take_live_tokens();
            (entry.revocation_epoch, tokens)
        };
        for tok in tokens {
            tok.cancel();
        }
        new_epoch
    }

    /// Rotates the authentication epoch for `scope` (e.g. credential refresh / identity change),
    /// invalidating prior cached scopes and cancelling all bound tokens.
    pub fn rotate_auth_epoch(&self, scope: &AccessScope) -> u64 {
        self.rotate_auth_epoch_for_key(&scope.scope_key())
    }

    /// Rotates the authentication epoch for `key` and cancels all bound tokens.
    pub fn rotate_auth_epoch_for_key(&self, key: &ScopeKey) -> u64 {
        let (new_epoch, tokens) = {
            let mut state = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let origin_rev = state
                .origin_revocation_epochs
                .get(&(key.backend, key.origin.clone()))
                .copied()
                .unwrap_or(0);
            let entry = state.entries.entry(key.clone()).or_default();
            entry.revocation_epoch = entry.revocation_epoch.max(origin_rev);
            entry.auth_epoch = entry.auth_epoch.saturating_add(1);
            let tokens = entry.take_live_tokens();
            (entry.auth_epoch, tokens)
        };
        for tok in tokens {
            tok.cancel();
        }
        new_epoch
    }

    /// Revokes every principal currently or previously active on `(backend, origin)`,
    /// cancelling all bound tokens and advancing the origin revocation epoch floor.
    pub fn revoke_origin(
        &self,
        backend: StoreBackend,
        origin: impl Into<String>,
    ) -> Result<u64, ZarrzuelaError> {
        let origin = normalize_origin(origin.into())?;
        let (new_epoch, tokens) = {
            let mut state = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut max_rev = state
                .origin_revocation_epochs
                .get(&(backend, origin.clone()))
                .copied()
                .unwrap_or(0);
            for (k, entry) in &state.entries {
                if k.backend == backend && k.origin == origin {
                    max_rev = max_rev.max(entry.revocation_epoch);
                }
            }
            let next_rev = max_rev.saturating_add(1);
            state
                .origin_revocation_epochs
                .insert((backend, origin.clone()), next_rev);
            let mut tokens = Vec::new();
            for (k, entry) in &mut state.entries {
                if k.backend == backend && k.origin == origin {
                    entry.revocation_epoch = next_rev;
                    tokens.extend(entry.take_live_tokens());
                }
            }
            (next_rev, tokens)
        };
        for tok in tokens {
            tok.cancel();
        }
        Ok(new_epoch)
    }

    /// Returns the number of currently live, uncancelled tokens registered for `scope`.
    #[must_use]
    pub fn active_token_count(&self, scope: &AccessScope) -> usize {
        let key = scope.scope_key();
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .entries
            .get(&key)
            .map(|e| e.tokens.iter().filter(|w| w.is_live_and_active()).count())
            .unwrap_or(0)
    }
}

fn normalize_origin(origin: String) -> Result<String, ZarrzuelaError> {
    let trimmed = origin.trim();
    if trimmed.is_empty() {
        return Err(ZarrzuelaError::invalid_selection(
            "access scope origin must not be empty",
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(ZarrzuelaError::invalid_selection(
            "access scope origin must not contain control characters",
        ));
    }
    if trimmed.contains(['?', '#']) {
        return Err(ZarrzuelaError::access_denied(
            "access scope origin must not contain query or fragment delimiters",
        ));
    }
    if contains_credential_material(trimmed) {
        return Err(ZarrzuelaError::access_denied(
            "credential-bearing access scope origin rejected",
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

fn validate_principal_field(name: &str, value: &str) -> Result<(), ZarrzuelaError> {
    if value.trim().is_empty() {
        return Err(ZarrzuelaError::access_denied(format!(
            "verified principal {name} must not be empty"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(ZarrzuelaError::access_denied(format!(
            "verified principal {name} must not contain control characters"
        )));
    }
    if contains_credential_material(value) {
        return Err(ZarrzuelaError::access_denied(format!(
            "verified principal {name} must not contain credential material"
        )));
    }
    let lower = value.to_ascii_lowercase();
    if lower.starts_with("bearer ")
        || lower.starts_with("basic ")
        || lower.starts_with("1//0")
        || lower.contains("authorization:")
    {
        return Err(ZarrzuelaError::access_denied(format!(
            "verified principal {name} must not contain raw tokens"
        )));
    }
    Ok(())
}

fn sha256_framed(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        update_framed(&mut hasher, part);
    }
    hex_encode(&hasher.finalize())
}

fn update_framed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Host filesystem and external-access policy forwarded from DuckDB on every
/// bind, preview, and execution start (including collection asset resolution and
/// prepared-statement re-execution).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostAccessPolicy {
    pub enable_external_access: bool,
    pub allow_local: bool,
    pub allow_gcs: bool,
    pub allowed_paths: Vec<String>,
    pub allowed_directories: Vec<String>,
    pub access_epoch: u64,
}

impl HostAccessPolicy {
    /// Permissive policy used by internal/direct core callers without a host sandbox.
    #[must_use]
    pub fn allow_all() -> Self {
        Self {
            enable_external_access: true,
            allow_local: true,
            allow_gcs: true,
            allowed_paths: Vec::new(),
            allowed_directories: Vec::new(),
            access_epoch: 0,
        }
    }

    /// Validates a local file or directory path against this host policy.
    ///
    /// When `enable_external_access` is `false`, requires an explicit match against
    /// `allowed_paths` (exact) or `allowed_directories` (directory-boundary prefix),
    /// verifying both the lexical normalized path and the canonical path when it exists
    /// so symlinks cannot escape allowlisted roots.
    pub fn check_local_path(
        &self,
        raw_path: &str,
        is_directory: bool,
        stage: &str,
    ) -> Result<(), ZarrzuelaError> {
        if !self.allow_local {
            return Err(ZarrzuelaError::access_denied(format!(
                "local filesystem access is denied by host policy at {stage}"
            )));
        }
        if self.enable_external_access {
            return Ok(());
        }
        if self.allowed_paths.is_empty() && self.allowed_directories.is_empty() {
            return Err(ZarrzuelaError::access_denied(format!(
                "external access is disabled by host policy at {stage}"
            )));
        }
        let target_norm = normalize_lexical_abs_path(raw_path)?;
        let target_canon = std::fs::canonicalize(raw_path).ok();
        let target_dir_norm = if is_directory {
            Some(target_norm.as_path())
        } else {
            None
        };

        let exact_match = self.allowed_paths.iter().any(|entry| {
            let Ok(entry_norm) = normalize_lexical_abs_path(entry) else {
                return false;
            };
            let lex_ok = target_norm == entry_norm;
            let canon_ok = match (&target_canon, std::fs::canonicalize(entry).ok()) {
                (Some(tc), Some(ec)) => tc == &ec,
                _ => lex_ok,
            };
            lex_ok && canon_ok
        });
        if exact_match {
            return Ok(());
        }

        let dir_match = self.allowed_directories.iter().any(|entry| {
            let Ok(entry_norm) = normalize_lexical_abs_path(entry) else {
                return false;
            };
            let lex_ok = target_norm.starts_with(&entry_norm)
                || target_dir_norm.is_some_and(|p| p == entry_norm.as_path());
            let canon_ok = match (&target_canon, std::fs::canonicalize(entry).ok()) {
                (Some(tc), Some(ec)) => tc.starts_with(&ec),
                (None, Some(_)) => lex_ok,
                _ => lex_ok,
            };
            lex_ok && canon_ok
        });
        if dir_match {
            return Ok(());
        }

        Err(ZarrzuelaError::access_denied(format!(
            "local path is not permitted by host external access allowlist at {stage}"
        )))
    }

    /// Validates a `gs://` URI against host external-access and GCS filesystem rules.
    pub fn check_gcs_uri(&self, _uri: &str, stage: &str) -> Result<(), ZarrzuelaError> {
        if !self.enable_external_access || !self.allow_gcs {
            return Err(ZarrzuelaError::access_denied(format!(
                "GCS access is denied by host policy at {stage}"
            )));
        }
        Ok(())
    }

    /// Validates a resolved local path or `gs://` asset href against this host policy.
    pub fn check_target(
        &self,
        raw_href: &str,
        is_directory: bool,
        stage: &str,
    ) -> Result<(), ZarrzuelaError> {
        if raw_href.starts_with("gs://") {
            self.check_gcs_uri(raw_href, stage)
        } else {
            self.check_local_path(raw_href, is_directory, stage)
        }
    }
}

fn normalize_lexical_abs_path(raw: &str) -> Result<std::path::PathBuf, ZarrzuelaError> {
    use std::path::{Component, Path, PathBuf};
    if raw.is_empty() || raw.contains('\0') {
        return Err(ZarrzuelaError::access_denied(
            "invalid local path for allowlist check",
        ));
    }
    let path = Path::new(raw);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|_| ZarrzuelaError::access_denied("cannot resolve current directory"))?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(p) => normalized.push(p.as_os_str()),
            Component::RootDir => normalized.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(s) => normalized.push(s),
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_access_policy_enforces_allowlist_directories_and_gcs() {
        let base = std::env::temp_dir().join(format!("zarrzuela-policy-{}", std::process::id()));
        let allowed_dir = base.join("allowed");
        let outside_dir = base.join("outside");
        let evil_dir = base.join("allowed_evil");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::create_dir_all(&evil_dir).unwrap();
        let allowed_file = allowed_dir.join("cat.json");
        let outside_file = outside_dir.join("secret.json");
        std::fs::write(&allowed_file, b"{}").unwrap();
        std::fs::write(&outside_file, b"{}").unwrap();

        let p = HostAccessPolicy {
            enable_external_access: false,
            allow_local: true,
            allow_gcs: true,
            allowed_paths: vec![allowed_file.to_string_lossy().into_owned()],
            allowed_directories: vec![allowed_dir.to_string_lossy().into_owned()],
            access_epoch: 7,
        };
        assert!(
            p.check_local_path(&allowed_file.to_string_lossy(), false, "test")
                .is_ok()
        );
        assert!(
            p.check_local_path(&allowed_dir.to_string_lossy(), true, "test")
                .is_ok()
        );
        assert!(
            p.check_local_path(&outside_file.to_string_lossy(), false, "test")
                .is_err()
        );
        assert!(
            p.check_local_path(&evil_dir.to_string_lossy(), true, "test")
                .is_err()
        );
        assert!(p.check_gcs_uri("gs://bucket/store", "test").is_err());
        assert!(p.check_target("gs://bucket/store", true, "test").is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}
