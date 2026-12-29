//! Authorized multi-layer in-memory cache with 64 MiB idle budget, LRU eviction of
//! unpinned entries, pre-bind residency snapshots, and scope-revocation invalidation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::model::ObjectVersion;
use crate::runtime::{CacheAdmission, CacheLayer, CacheLayerAdmission};
use crate::store::identity::{AccessScope, CacheDomainKey, ScopeKey, ScopeRegistry};

pub use crate::runtime::DEFAULT_IDLE_CACHE_LIMIT_BYTES;

/// Per-database cache configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    pub idle_limit_bytes: u64,
    pub metadata_enabled: bool,
    pub coordinate_enabled: bool,
    pub index_enabled: bool,
    pub compressed_enabled: bool,
    pub decoded_enabled: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            idle_limit_bytes: DEFAULT_IDLE_CACHE_LIMIT_BYTES,
            metadata_enabled: true,
            coordinate_enabled: true,
            index_enabled: true,
            compressed_enabled: true,
            decoded_enabled: true,
        }
    }
}

impl CacheConfig {
    #[must_use]
    pub const fn all_disabled() -> Self {
        Self {
            idle_limit_bytes: DEFAULT_IDLE_CACHE_LIMIT_BYTES,
            metadata_enabled: false,
            coordinate_enabled: false,
            index_enabled: false,
            compressed_enabled: false,
            decoded_enabled: false,
        }
    }

    #[must_use]
    pub const fn is_layer_enabled(&self, layer: CacheLayer) -> bool {
        match layer {
            CacheLayer::Metadata => self.metadata_enabled,
            CacheLayer::Coordinate => self.coordinate_enabled,
            CacheLayer::Index => self.index_enabled,
            CacheLayer::Compressed => self.compressed_enabled,
            CacheLayer::Decoded => self.decoded_enabled,
        }
    }

    #[must_use]
    pub const fn with_layer_enabled(mut self, layer: CacheLayer, enabled: bool) -> Self {
        match layer {
            CacheLayer::Metadata => self.metadata_enabled = enabled,
            CacheLayer::Coordinate => self.coordinate_enabled = enabled,
            CacheLayer::Index => self.index_enabled = enabled,
            CacheLayer::Compressed => self.compressed_enabled = enabled,
            CacheLayer::Decoded => self.decoded_enabled = enabled,
        }
        self
    }
}

/// Logical identity of a cache entry within an authorized scope.
#[derive(Debug, Clone, Copy)]
pub struct CacheLookup<'a> {
    pub layer: CacheLayer,
    pub canonical_source: &'a str,
    pub object_key: &'a str,
    pub object_version: &'a ObjectVersion,
    pub discriminator: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    domain: CacheDomainKey,
    canonical_source: String,
    layer: CacheLayer,
    object_key: String,
    object_version: String,
    discriminator: String,
}

#[derive(Debug)]
struct CacheEntry {
    bytes: Arc<Vec<u8>>,
    size_bytes: u64,
    last_access_seq: u64,
    pin_count: usize,
}

#[derive(Debug, Default)]
struct CacheState {
    entries: HashMap<CacheKey, CacheEntry>,
    total_bytes: u64,
    next_seq: u64,
}

impl CacheState {
    fn next_access_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.saturating_add(1);
        self.next_seq
    }

    fn evict_for(&mut self, incoming_bytes: u64, limit_bytes: u64) {
        while self.total_bytes.saturating_add(incoming_bytes) > limit_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.pin_count == 0)
                .min_by_key(|(_, e)| e.last_access_seq)
                .map(|(k, _)| k.clone());
            let Some(key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.size_bytes);
            }
        }
    }
}

struct CacheInner {
    config: CacheConfig,
    scope_registry: Option<ScopeRegistry>,
    state: Mutex<CacheState>,
}

/// Thread-safe, authorization-scoped multi-layer cache shared within a single database.
///
/// Every lookup and insertion verifies the caller's [`AccessScope`] against the optional
/// [`ScopeRegistry`] and requires a valid [`CacheDomainKey`]. Unverified private scopes
/// never read from or publish into cross-query storage.
#[derive(Clone)]
pub struct AuthorizedCache {
    inner: Arc<CacheInner>,
}

impl std::fmt::Debug for AuthorizedCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("AuthorizedCache")
            .field("idle_limit_bytes", &self.inner.config.idle_limit_bytes)
            .field("total_bytes", &st.total_bytes)
            .field("entry_count", &st.entries.len())
            .finish()
    }
}

impl AuthorizedCache {
    /// Creates a new authorized cache with default 64 MiB idle limit and all layers enabled.
    #[must_use]
    pub fn new(scope_registry: Option<ScopeRegistry>) -> Self {
        Self::with_config(CacheConfig::default(), scope_registry)
    }

    /// Creates a new authorized cache with explicit configuration.
    #[must_use]
    pub fn with_config(config: CacheConfig, scope_registry: Option<ScopeRegistry>) -> Self {
        Self {
            inner: Arc::new(CacheInner {
                config,
                scope_registry,
                state: Mutex::new(CacheState::default()),
            }),
        }
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes
    }

    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    #[must_use]
    pub fn is_layer_enabled(&self, layer: CacheLayer) -> bool {
        self.inner.config.is_layer_enabled(layer)
    }

    /// Captures per-layer entry residency for `(scope, canonical_source)` at admission,
    /// before any bind reads execute. Disabled layers always report `enabled = false` and `0`.
    #[must_use]
    pub fn residency_snapshot(
        &self,
        scope: &AccessScope,
        canonical_source: &str,
    ) -> CacheAdmission {
        let domain = self.authorized_domain(scope);
        let counts = match domain {
            Some(ref d) => {
                let st = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut per_layer = [0_u64; 5];
                for key in st.entries.keys() {
                    if &key.domain == d && key.canonical_source == canonical_source {
                        let idx = layer_idx(key.layer);
                        per_layer[idx] = per_layer[idx].saturating_add(1);
                    }
                }
                per_layer
            }
            None => [0_u64; 5],
        };

        let make = |layer: CacheLayer| -> CacheLayerAdmission {
            if self.inner.config.is_layer_enabled(layer) {
                CacheLayerAdmission::enabled(counts[layer_idx(layer)])
            } else {
                CacheLayerAdmission::disabled()
            }
        };

        CacheAdmission {
            metadata: make(CacheLayer::Metadata),
            coordinate: make(CacheLayer::Coordinate),
            index: make(CacheLayer::Index),
            compressed: make(CacheLayer::Compressed),
            decoded: make(CacheLayer::Decoded),
        }
    }

    /// Looks up a validated cached payload under `scope`.
    /// Returns `None` if the layer is disabled, the scope is unauthorized/revoked/unverified,
    /// or no matching entry exists.
    #[must_use]
    pub fn get(&self, scope: &AccessScope, lookup: CacheLookup<'_>) -> Option<Arc<Vec<u8>>> {
        if !self.inner.config.is_layer_enabled(lookup.layer) {
            return None;
        }
        let domain = self.authorized_domain(scope)?;
        let key = CacheKey {
            domain,
            canonical_source: lookup.canonical_source.to_owned(),
            layer: lookup.layer,
            object_key: lookup.object_key.to_owned(),
            object_version: lookup.object_version.as_version_string(),
            discriminator: lookup.discriminator.to_owned(),
        };
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = st.next_access_seq();
        if let Some(entry) = st.entries.get_mut(&key) {
            entry.last_access_seq = seq;
            return Some(Arc::clone(&entry.bytes));
        }
        None
    }

    /// Looks up a cached entry and pins it against idle eviction until the returned
    /// [`PinnedCacheEntry`] guard is dropped.
    #[must_use]
    pub fn get_pinned(
        &self,
        scope: &AccessScope,
        lookup: CacheLookup<'_>,
    ) -> Option<PinnedCacheEntry> {
        if !self.inner.config.is_layer_enabled(lookup.layer) {
            return None;
        }
        let domain = self.authorized_domain(scope)?;
        let key = CacheKey {
            domain,
            canonical_source: lookup.canonical_source.to_owned(),
            layer: lookup.layer,
            object_key: lookup.object_key.to_owned(),
            object_version: lookup.object_version.as_version_string(),
            discriminator: lookup.discriminator.to_owned(),
        };
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = st.next_access_seq();
        let entry = st.entries.get_mut(&key)?;
        entry.last_access_seq = seq;
        entry.pin_count = entry.pin_count.saturating_add(1);
        let bytes = Arc::clone(&entry.bytes);
        drop(st);
        Some(PinnedCacheEntry {
            inner: Arc::clone(&self.inner),
            key,
            bytes,
        })
    }

    /// Inserts a validated entry into the cache under `scope`.
    /// Returns `true` if cached, `false` if skipped (disabled layer, revoked/unverified scope,
    /// oversized entry, or insufficient unpinned space to stay within the idle byte limit).
    pub fn insert(
        &self,
        scope: &AccessScope,
        lookup: CacheLookup<'_>,
        data: Arc<Vec<u8>>,
    ) -> bool {
        if !self.inner.config.is_layer_enabled(lookup.layer) {
            return false;
        }
        let Some(domain) = self.authorized_domain(scope) else {
            return false;
        };
        let size_bytes = data.len() as u64;
        if size_bytes > self.inner.config.idle_limit_bytes {
            return false;
        }

        let key = CacheKey {
            domain,
            canonical_source: lookup.canonical_source.to_owned(),
            layer: lookup.layer,
            object_key: lookup.object_key.to_owned(),
            object_version: lookup.object_version.as_version_string(),
            discriminator: lookup.discriminator.to_owned(),
        };

        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = st.entries.remove(&key) {
            st.total_bytes = st.total_bytes.saturating_sub(existing.size_bytes);
        }
        st.evict_for(size_bytes, self.inner.config.idle_limit_bytes);
        if st.total_bytes.saturating_add(size_bytes) > self.inner.config.idle_limit_bytes {
            // All remaining entries are pinned; refuse to exceed the idle limit.
            return false;
        }
        let seq = st.next_access_seq();
        st.entries.insert(
            key,
            CacheEntry {
                bytes: data,
                size_bytes,
                last_access_seq: seq,
                pin_count: 0,
            },
        );
        st.total_bytes = st.total_bytes.saturating_add(size_bytes);
        true
    }

    /// Removes all cached entries belonging to `domain`.
    pub fn invalidate_domain(&self, domain: &CacheDomainKey) -> usize {
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = st.entries.len();
        let mut removed_bytes = 0_u64;
        st.entries.retain(|k, v| {
            if &k.domain == domain {
                removed_bytes = removed_bytes.saturating_add(v.size_bytes);
                false
            } else {
                true
            }
        });
        st.total_bytes = st.total_bytes.saturating_sub(removed_bytes);
        before - st.entries.len()
    }

    /// Removes all cached entries associated with `scope` (matching exact domain key).
    pub fn invalidate_scope(&self, scope: &AccessScope) -> usize {
        let Some(domain) = scope.cache_domain_key() else {
            return 0;
        };
        self.invalidate_domain(&domain)
    }

    /// Removes all cached entries matching a [`ScopeKey`]'s backend and origin (used on
    /// origin-wide revocation).
    pub fn invalidate_origin(&self, scope_key: &ScopeKey) -> usize {
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = st.entries.len();
        let mut removed_bytes = 0_u64;
        st.entries.retain(|k, v| {
            if k.domain.backend() == scope_key.backend() && k.domain.origin() == scope_key.origin()
            {
                removed_bytes = removed_bytes.saturating_add(v.size_bytes);
                false
            } else {
                true
            }
        });
        st.total_bytes = st.total_bytes.saturating_sub(removed_bytes);
        before - st.entries.len()
    }

    fn authorized_domain(&self, scope: &AccessScope) -> Option<CacheDomainKey> {
        if let Some(reg) = &self.inner.scope_registry
            && reg.validate_scope(scope).is_err()
        {
            return None;
        }
        scope.cache_domain_key()
    }
}

/// RAII handle holding a pin on a cached entry so eviction skips it until dropped.
pub struct PinnedCacheEntry {
    inner: Arc<CacheInner>,
    key: CacheKey,
    bytes: Arc<Vec<u8>>,
}

impl PinnedCacheEntry {
    #[must_use]
    pub fn bytes(&self) -> &Arc<Vec<u8>> {
        &self.bytes
    }
}

impl Drop for PinnedCacheEntry {
    fn drop(&mut self) {
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = st.entries.get_mut(&self.key) {
            entry.pin_count = entry.pin_count.saturating_sub(1);
        }
    }
}

const fn layer_idx(layer: CacheLayer) -> usize {
    match layer {
        CacheLayer::Metadata => 0,
        CacheLayer::Coordinate => 1,
        CacheLayer::Index => 2,
        CacheLayer::Compressed => 3,
        CacheLayer::Decoded => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};

    fn ver(g: &str) -> ObjectVersion {
        ObjectVersion::gcs_generation(g).unwrap()
    }

    #[test]
    fn enforces_public_private_principal_and_unverified_isolation() {
        let reg = ScopeRegistry::new();
        let cache = AuthorizedCache::new(Some(reg.clone()));

        let public = reg
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::Public,
                BillingContext::None,
            )
            .unwrap();
        let alice = reg
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::VerifiedPrivate {
                    provider: "google-adc".into(),
                    principal_id: "alice".into(),
                },
                BillingContext::None,
            )
            .unwrap();
        let bob = reg
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::VerifiedPrivate {
                    provider: "google-adc".into(),
                    principal_id: "bob".into(),
                },
                BillingContext::None,
            )
            .unwrap();
        let unverified = AccessScope::new(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            PrincipalScope::UnverifiedPrivate,
            BillingContext::None,
            0,
            0,
        )
        .unwrap();

        let src = "gs://bucket/store";
        let v10 = ver("10");
        let meta_lookup = CacheLookup {
            layer: CacheLayer::Metadata,
            canonical_source: src,
            object_key: "a/zarr.json",
            object_version: &v10,
            discriminator: "meta",
        };
        let dec_lookup = CacheLookup {
            layer: CacheLayer::Decoded,
            canonical_source: src,
            object_key: "a/c/0",
            object_version: &v10,
            discriminator: "unit",
        };
        assert!(cache.insert(&alice, meta_lookup, Arc::new(b"alice-meta".to_vec())));
        // Same verified principal hits.
        assert_eq!(
            cache.get(&alice, meta_lookup).as_deref().map(Vec::as_slice),
            Some(b"alice-meta".as_slice())
        );
        // Different principal, public, and unverified all miss.
        assert!(cache.get(&bob, meta_lookup).is_none());
        assert!(cache.get(&public, meta_lookup).is_none());
        assert!(cache.get(&unverified, meta_lookup).is_none());
        // Unverified private cannot publish into cross-query cache.
        assert!(!cache.insert(&unverified, dec_lookup, Arc::new(b"secret".to_vec())));
        assert_eq!(cache.entry_count(), 1);

        // Residency snapshot sees Alice's 1 metadata entry and 0 for Bob.
        let alice_adm = cache.residency_snapshot(&alice, src);
        assert!(alice_adm.metadata.enabled);
        assert_eq!(alice_adm.metadata.resident_before, 1);
        assert_eq!(alice_adm.decoded.resident_before, 0);
        let bob_adm = cache.residency_snapshot(&bob, src);
        assert_eq!(bob_adm.metadata.resident_before, 0);

        // Revoking Alice's scope immediately blocks lookup and explicit invalidate removes entry.
        let _ = reg.revoke_scope(&alice);
        assert!(cache.get(&alice, meta_lookup).is_none());
        assert_eq!(cache.residency_snapshot(&alice, src).metadata.resident_before, 0);
        assert_eq!(cache.invalidate_scope(&alice), 1);
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn enforces_idle_limit_with_lru_eviction_respecting_pins() {
        let cfg = CacheConfig {
            idle_limit_bytes: 100,
            ..CacheConfig::default()
        };
        let cache = AuthorizedCache::with_config(cfg, None);
        let scope = AccessScope::public(
            StoreBackend::Local,
            "/tmp/store",
            BillingContext::None,
        )
        .unwrap();
        let src = "/tmp/store";
        let v1 = ver("1");
        let l0 = CacheLookup {
            layer: CacheLayer::Compressed,
            canonical_source: src,
            object_key: "c/0",
            object_version: &v1,
            discriminator: "full",
        };
        let l1 = CacheLookup {
            layer: CacheLayer::Compressed,
            canonical_source: src,
            object_key: "c/1",
            object_version: &v1,
            discriminator: "full",
        };
        let l2 = CacheLookup {
            layer: CacheLayer::Compressed,
            canonical_source: src,
            object_key: "c/2",
            object_version: &v1,
            discriminator: "full",
        };
        let huge = CacheLookup {
            layer: CacheLayer::Compressed,
            canonical_source: src,
            object_key: "huge",
            object_version: &v1,
            discriminator: "full",
        };

        assert!(cache.insert(&scope, l0, Arc::new(vec![0u8; 40])));
        assert!(cache.insert(&scope, l1, Arc::new(vec![1u8; 40])));
        // Pin c/0 so inserting c/2 evicts c/1 (unpinned) instead of older pinned c/0.
        let pin = cache.get_pinned(&scope, l0).unwrap();
        assert!(cache.insert(&scope, l2, Arc::new(vec![2u8; 40])));
        assert!(cache.get(&scope, l0).is_some());
        assert!(cache.get(&scope, l1).is_none());
        assert!(cache.get(&scope, l2).is_some());
        assert_eq!(cache.total_bytes(), 80);

        // Oversized single entry is ignored without evicting valid entries.
        assert!(!cache.insert(&scope, huge, Arc::new(vec![9u8; 101])));
        assert_eq!(cache.total_bytes(), 80);
        drop(pin);
    }

    #[test]
    fn disabled_layer_always_reports_disabled_and_zero_residency() {
        let cfg = CacheConfig::default().with_layer_enabled(CacheLayer::Decoded, false);
        let cache = AuthorizedCache::with_config(cfg, None);
        let scope = AccessScope::public(
            StoreBackend::Local,
            "/tmp/store",
            BillingContext::None,
        )
        .unwrap();
        let v1 = ver("1");
        let dec = CacheLookup {
            layer: CacheLayer::Decoded,
            canonical_source: "/tmp/store",
            object_key: "c/0",
            object_version: &v1,
            discriminator: "u",
        };
        assert!(!cache.insert(&scope, dec, Arc::new(vec![1u8; 16])));
        let adm = cache.residency_snapshot(&scope, "/tmp/store");
        assert!(!adm.decoded.enabled);
        assert_eq!(adm.decoded.resident_before, 0);
        assert!(adm.metadata.enabled);
    }
}
