//! Per-execution identities, disjoint byte counters, steady-clock timings, and memory reservations.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::cache::AuthorizedCache;
use crate::catalog::Catalog;
use crate::model::{
    CacheLayerStats, CacheStats, DEFAULT_MEMORY_BUDGET_BYTES, ErrorCode, ExecutionReport,
    ExecutionStatus, MemoryBudget, ObjectRole, ObjectState, ObjectVersion, Objective,
    ZarrzuelaError, sanitize_object_key,
};
use crate::planner::profile::ProfileRegistry;
use crate::scheduler::OriginScheduler;
use crate::store::gcs::{DEFAULT_GCS_ENDPOINT, GcsConfig, GcsStore};
use crate::store::identity::{
    AccessScope, BillingContext, CacheDomainKey, PrincipalScope, ScopeRegistry, StoreBackend,
};
use crate::store::local::LocalStore;
use crate::store::{ObjectStore};

/// Default per-database idle cache limit (64 MiB).
pub const DEFAULT_IDLE_CACHE_LIMIT_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum number of unique object version records retained in memory per execution.
pub const DEFAULT_MAX_VERSION_RECORDS: usize = 65_536;

/// Maximum number of terminal execution reports retained per connection (SQL contract).
pub const DEFAULT_MAX_REPORTS_PER_CONNECTION: usize = 16;

/// Helper that recovers from a poisoned mutex so teardown/reporting paths never double-panic.
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Checked atomic addition returning `ErrorCode::BudgetExceeded` on `u64` overflow.
fn atomic_checked_add(counter: &AtomicU64, delta: u64, label: &str) -> Result<u64, ZarrzuelaError> {
    let mut prev = 0_u64;
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            prev = cur;
            cur.checked_add(delta)
        })
        .map(|old| old + delta)
        .map_err(|_| {
            ZarrzuelaError::budget_exceeded(format!(
                "counter overflow for '{label}': current {prev}, delta {delta}"
            ))
        })
}

/// Thread-safe generator producing monotonic non-zero execution IDs (`1, 2, 3, ...`).
#[derive(Debug)]
pub struct ExecutionIdGenerator {
    next: AtomicU64,
}

impl ExecutionIdGenerator {
    /// Creates a new generator starting at execution ID `1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next: AtomicU64::new(1),
        }
    }

    /// Allocates the next monotonic non-zero execution ID, failing if `u64::MAX` is exhausted.
    pub fn try_next_id(&self) -> Result<u64, ZarrzuelaError> {
        self.next
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| ZarrzuelaError::budget_exceeded("execution ID space exhausted"))
    }

    /// Allocates the next monotonic non-zero execution ID.
    ///
    /// # Panics
    ///
    /// Panics only if all `u64::MAX` IDs have been exhausted.
    #[must_use]
    pub fn next_id(&self) -> u64 {
        self.try_next_id()
            .expect("execution ID space should never overflow in practice")
    }
}

impl Default for ExecutionIdGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// Disjoint response-body byte categories reported by `zarrzuela_reports()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WireByteCategory {
    Metadata,
    Index,
    Payload,
    Extra,
    Failed,
}

/// Cache layers tracked separately in `zarrzuela_reports()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheLayer {
    Metadata,
    Coordinate,
    Index,
    Compressed,
    Decoded,
}

impl CacheLayer {
    /// All five cache layers in contract order.
    pub const ALL: [Self; 5] = [
        Self::Metadata,
        Self::Coordinate,
        Self::Index,
        Self::Compressed,
        Self::Decoded,
    ];

    const fn index(self) -> usize {
        match self {
            Self::Metadata => 0,
            Self::Coordinate => 1,
            Self::Index => 2,
            Self::Compressed => 3,
            Self::Decoded => 4,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Coordinate => "coordinate",
            Self::Index => "index",
            Self::Compressed => "compressed",
            Self::Decoded => "decoded",
        }
    }
}

/// Per-layer cache configuration and resident entry count captured at admission before bind reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheLayerAdmission {
    pub enabled: bool,
    pub resident_before: u64,
}

impl CacheLayerAdmission {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            resident_before: 0,
        }
    }

    #[must_use]
    pub const fn enabled(resident_before: u64) -> Self {
        Self {
            enabled: true,
            resident_before,
        }
    }
}

/// Admission-time residency snapshot for all five cache layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheAdmission {
    pub metadata: CacheLayerAdmission,
    pub coordinate: CacheLayerAdmission,
    pub index: CacheLayerAdmission,
    pub compressed: CacheLayerAdmission,
    pub decoded: CacheLayerAdmission,
}

impl CacheAdmission {
    #[must_use]
    pub const fn all_disabled() -> Self {
        Self {
            metadata: CacheLayerAdmission::disabled(),
            coordinate: CacheLayerAdmission::disabled(),
            index: CacheLayerAdmission::disabled(),
            compressed: CacheLayerAdmission::disabled(),
            decoded: CacheLayerAdmission::disabled(),
        }
    }

    #[must_use]
    pub const fn get(&self, layer: CacheLayer) -> CacheLayerAdmission {
        match layer {
            CacheLayer::Metadata => self.metadata,
            CacheLayer::Coordinate => self.coordinate,
            CacheLayer::Index => self.index,
            CacheLayer::Compressed => self.compressed,
            CacheLayer::Decoded => self.decoded,
        }
    }
}

/// Separate intra-scan reuse counts per layer.
///
/// Intra-scan reuse is strictly separated from pre-existing cache `hits` so a single scan
/// reusing its own fetched/decoded entries never inflates warm-cache hit counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IntraScanReuseStats {
    pub metadata: u64,
    pub coordinate: u64,
    pub index: u64,
    pub compressed: u64,
    pub decoded: u64,
}

impl IntraScanReuseStats {
    #[must_use]
    pub const fn get(&self, layer: CacheLayer) -> u64 {
        match layer {
            CacheLayer::Metadata => self.metadata,
            CacheLayer::Coordinate => self.coordinate,
            CacheLayer::Index => self.index,
            CacheLayer::Compressed => self.compressed,
            CacheLayer::Decoded => self.decoded,
        }
    }
}

#[derive(Debug)]
struct CacheLayerCounters {
    enabled: AtomicBool,
    resident_captured: AtomicBool,
    resident_before: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    intra_scan_reuses: AtomicU64,
}

impl CacheLayerCounters {
    fn from_admission(admission: CacheLayerAdmission) -> Self {
        let resident = if admission.enabled {
            admission.resident_before
        } else {
            0
        };
        Self {
            enabled: AtomicBool::new(admission.enabled),
            resident_captured: AtomicBool::new(true),
            resident_before: AtomicU64::new(resident),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            intra_scan_reuses: AtomicU64::new(0),
        }
    }

    fn disabled_uncaptured() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            resident_captured: AtomicBool::new(false),
            resident_before: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            intra_scan_reuses: AtomicU64::new(0),
        }
    }

    fn capture_admission(&self, admission: CacheLayerAdmission) -> Result<(), ZarrzuelaError> {
        if self
            .resident_captured
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(ZarrzuelaError::invalid_selection(
                "cache layer resident_before was already captured at admission",
            ));
        }
        self.enabled.store(admission.enabled, Ordering::Release);
        let resident = if admission.enabled {
            admission.resident_before
        } else {
            0
        };
        self.resident_before.store(resident, Ordering::Release);
        Ok(())
    }

    fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    fn record_hit(&self, label: &str) -> Result<(), ZarrzuelaError> {
        if !self.is_enabled() {
            return Ok(());
        }
        atomic_checked_add(&self.hits, 1, label)?;
        Ok(())
    }

    fn record_miss(&self, label: &str) -> Result<(), ZarrzuelaError> {
        if !self.is_enabled() {
            return Ok(());
        }
        atomic_checked_add(&self.misses, 1, label)?;
        Ok(())
    }

    fn record_intra_scan_reuse(&self, label: &str) -> Result<(), ZarrzuelaError> {
        if !self.is_enabled() {
            return Ok(());
        }
        atomic_checked_add(&self.intra_scan_reuses, 1, label)?;
        Ok(())
    }

    fn snapshot(&self) -> (CacheLayerStats, u64) {
        if !self.is_enabled() {
            return (CacheLayerStats::disabled(), 0);
        }
        (
            CacheLayerStats {
                enabled: true,
                hits: self.hits.load(Ordering::Acquire),
                misses: self.misses.load(Ordering::Acquire),
                resident_before: self.resident_before.load(Ordering::Acquire),
            },
            self.intra_scan_reuses.load(Ordering::Acquire),
        )
    }
}

/// Snapshot of all execution counters at a point in time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CountersSnapshot {
    pub requests: u64,
    pub retries: u64,
    pub metadata_bytes: u64,
    pub index_bytes: u64,
    pub payload_bytes: u64,
    pub extra_bytes: u64,
    pub failed_bytes: u64,
    /// Overlapping subtotal of all response-body bytes for measurement objects.
    /// Never add this to the five disjoint categories above.
    pub measurement_wire_bytes: u64,
    pub decoded_bytes: u64,
    pub unique_decodes: u64,
    pub cache: CacheStats,
    pub intra_scan_reuses: IntraScanReuseStats,
}

impl CountersSnapshot {
    /// Returns the checked sum of the five disjoint wire-byte categories.
    pub fn disjoint_wire_bytes(&self) -> Result<u64, ZarrzuelaError> {
        self.metadata_bytes
            .checked_add(self.index_bytes)
            .and_then(|v| v.checked_add(self.payload_bytes))
            .and_then(|v| v.checked_add(self.extra_bytes))
            .and_then(|v| v.checked_add(self.failed_bytes))
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("disjoint wire bytes sum overflowed"))
    }
}

/// Thread-safe, atomic execution counters with disjoint wire categories and separate
/// per-layer cache accounting.
#[derive(Debug)]
pub struct ExecutionCounters {
    requests: AtomicU64,
    retries: AtomicU64,
    metadata_bytes: AtomicU64,
    index_bytes: AtomicU64,
    payload_bytes: AtomicU64,
    extra_bytes: AtomicU64,
    failed_bytes: AtomicU64,
    measurement_wire_bytes: AtomicU64,
    decoded_bytes: AtomicU64,
    unique_decodes: AtomicU64,
    decode_nanos: AtomicU64,
    gathered_bytes: AtomicU64,
    gather_nanos: AtomicU64,
    ttfb_nanos_sum: AtomicU64,
    ttfb_count: AtomicU64,
    cache_layers: [CacheLayerCounters; 5],
}

impl ExecutionCounters {
    /// Creates counters with all cache layers disabled and uncaptured until admission.
    #[must_use]
    pub fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            retries: AtomicU64::new(0),
            metadata_bytes: AtomicU64::new(0),
            index_bytes: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
            extra_bytes: AtomicU64::new(0),
            failed_bytes: AtomicU64::new(0),
            measurement_wire_bytes: AtomicU64::new(0),
            decoded_bytes: AtomicU64::new(0),
            unique_decodes: AtomicU64::new(0),
            decode_nanos: AtomicU64::new(0),
            gathered_bytes: AtomicU64::new(0),
            gather_nanos: AtomicU64::new(0),
            ttfb_nanos_sum: AtomicU64::new(0),
            ttfb_count: AtomicU64::new(0),
            cache_layers: [
                CacheLayerCounters::disabled_uncaptured(),
                CacheLayerCounters::disabled_uncaptured(),
                CacheLayerCounters::disabled_uncaptured(),
                CacheLayerCounters::disabled_uncaptured(),
                CacheLayerCounters::disabled_uncaptured(),
            ],
        }
    }

    /// Creates counters with cache layer enablement and `resident_before` captured at admission.
    #[must_use]
    pub fn with_cache_admission(admission: CacheAdmission) -> Self {
        Self {
            requests: AtomicU64::new(0),
            retries: AtomicU64::new(0),
            metadata_bytes: AtomicU64::new(0),
            index_bytes: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
            extra_bytes: AtomicU64::new(0),
            failed_bytes: AtomicU64::new(0),
            measurement_wire_bytes: AtomicU64::new(0),
            decoded_bytes: AtomicU64::new(0),
            unique_decodes: AtomicU64::new(0),
            decode_nanos: AtomicU64::new(0),
            gathered_bytes: AtomicU64::new(0),
            gather_nanos: AtomicU64::new(0),
            ttfb_nanos_sum: AtomicU64::new(0),
            ttfb_count: AtomicU64::new(0),
            cache_layers: [
                CacheLayerCounters::from_admission(admission.metadata),
                CacheLayerCounters::from_admission(admission.coordinate),
                CacheLayerCounters::from_admission(admission.index),
                CacheLayerCounters::from_admission(admission.compressed),
                CacheLayerCounters::from_admission(admission.decoded),
            ],
        }
    }

    /// Captures a single layer's admission residency exactly once before bind reads.
    pub fn capture_cache_admission(
        &self,
        layer: CacheLayer,
        admission: CacheLayerAdmission,
    ) -> Result<(), ZarrzuelaError> {
        self.cache_layers[layer.index()].capture_admission(admission)
    }

    /// Records one outbound request attempt.
    pub fn record_request(&self) -> Result<(), ZarrzuelaError> {
        atomic_checked_add(&self.requests, 1, "requests")?;
        Ok(())
    }

    /// Records one retry attempt (counts toward both `requests` and `retries`).
    pub fn record_retry(&self) -> Result<(), ZarrzuelaError> {
        atomic_checked_add(&self.requests, 1, "requests")?;
        atomic_checked_add(&self.retries, 1, "retries")?;
        Ok(())
    }

    /// Records response-body bytes into one disjoint wire category without modifying `requests`.
    ///
    /// If `role == ObjectRole::Measurement`, `bytes` are also added to the overlapping
    /// `measurement_wire_bytes` subtotal (covering indices, payload, over-read gaps,
    /// unused prefixes, and failed attempts).
    pub fn record_response(
        &self,
        role: ObjectRole,
        category: WireByteCategory,
        bytes: u64,
    ) -> Result<(), ZarrzuelaError> {
        if bytes == 0 {
            return Ok(());
        }
        let (counter, label) = match category {
            WireByteCategory::Metadata => (&self.metadata_bytes, "metadata_bytes"),
            WireByteCategory::Index => (&self.index_bytes, "index_bytes"),
            WireByteCategory::Payload => (&self.payload_bytes, "payload_bytes"),
            WireByteCategory::Extra => (&self.extra_bytes, "extra_bytes"),
            WireByteCategory::Failed => (&self.failed_bytes, "failed_bytes"),
        };
        if role == ObjectRole::Measurement {
            // Check measurement subtotal first so we can avoid partial updates on overflow.
            let cur_m = self.measurement_wire_bytes.load(Ordering::Acquire);
            if cur_m.checked_add(bytes).is_none() {
                return Err(ZarrzuelaError::budget_exceeded(format!(
                    "counter overflow for 'measurement_wire_bytes': current {cur_m}, delta {bytes}"
                )));
            }
            atomic_checked_add(counter, bytes, label)?;
            atomic_checked_add(&self.measurement_wire_bytes, bytes, "measurement_wire_bytes")?;
        } else {
            atomic_checked_add(counter, bytes, label)?;
        }
        Ok(())
    }

    /// Records one transfer attempt (1 request, optional retry) and all its response-body
    /// byte categories (for example, `Payload` plus `Extra` gap bytes in a single response).
    pub fn record_transfer(
        &self,
        role: ObjectRole,
        is_retry: bool,
        parts: &[(WireByteCategory, u64)],
    ) -> Result<(), ZarrzuelaError> {
        if is_retry {
            self.record_retry()?;
        } else {
            self.record_request()?;
        }
        for &(category, bytes) in parts {
            self.record_response(role, category, bytes)?;
        }
        Ok(())
    }

    /// Records one unique unit decode and its decoded output byte count.
    pub fn record_decode(&self, decoded_bytes: u64) -> Result<(), ZarrzuelaError> {
        atomic_checked_add(&self.unique_decodes, 1, "unique_decodes")?;
        if decoded_bytes > 0 {
            atomic_checked_add(&self.decoded_bytes, decoded_bytes, "decoded_bytes")?;
        }
        Ok(())
    }

    /// Records one unique unit decode along with its measured codec wall duration.
    pub fn record_decode_with_duration(
        &self,
        decoded_bytes: u64,
        elapsed: Duration,
    ) -> Result<(), ZarrzuelaError> {
        self.record_decode(decoded_bytes)?;
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        if ns > 0 {
            self.decode_nanos.fetch_add(ns, Ordering::AcqRel);
        }
        Ok(())
    }

    /// Records gathered output bytes and measured gather wall duration.
    pub fn record_gather_with_duration(&self, gathered_bytes: u64, elapsed: Duration) {
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        if gathered_bytes > 0 && ns > 0 {
            self.gathered_bytes.fetch_add(gathered_bytes, Ordering::AcqRel);
            self.gather_nanos.fetch_add(ns, Ordering::AcqRel);
        }
    }

    /// Records one successful request's measured time-to-first-byte in nanoseconds.
    pub fn record_ttfb_nanos(&self, ttfb_nanos: u64) {
        if ttfb_nanos > 0 {
            self.ttfb_nanos_sum.fetch_add(ttfb_nanos, Ordering::AcqRel);
            self.ttfb_count.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Returns measured mean TTFB in milliseconds if at least one non-zero sample was recorded.
    #[must_use]
    pub fn mean_ttfb_ms(&self) -> Option<f64> {
        let count = self.ttfb_count.load(Ordering::Acquire);
        let sum_ns = self.ttfb_nanos_sum.load(Ordering::Acquire);
        if count == 0 || sum_ns == 0 {
            return None;
        }
        Some((sum_ns as f64 / count as f64) / 1_000_000.0)
    }

    /// Returns measured decode throughput (bytes/sec) if non-zero decode time was recorded.
    #[must_use]
    pub fn measured_decode_bps(&self) -> Option<f64> {
        let bytes = self.decoded_bytes.load(Ordering::Acquire);
        let ns = self.decode_nanos.load(Ordering::Acquire);
        if bytes == 0 || ns == 0 {
            return None;
        }
        Some(bytes as f64 / (ns as f64 / 1_000_000_000.0))
    }

    /// Returns measured gather throughput (bytes/sec) if non-zero gather time was recorded.
    #[must_use]
    pub fn measured_gather_bps(&self) -> Option<f64> {
        let bytes = self.gathered_bytes.load(Ordering::Acquire);
        let ns = self.gather_nanos.load(Ordering::Acquire);
        if bytes == 0 || ns == 0 {
            return None;
        }
        Some(bytes as f64 / (ns as f64 / 1_000_000_000.0))
    }

    /// Records a hit against a pre-existing cache entry (including bind lookups).
    /// Ignored when the layer is disabled.
    pub fn record_cache_hit(&self, layer: CacheLayer) -> Result<(), ZarrzuelaError> {
        self.cache_layers[layer.index()].record_hit(layer.as_str())
    }

    /// Records a cache miss (including bind lookups).
    /// Ignored when the layer is disabled.
    pub fn record_cache_miss(&self, layer: CacheLayer) -> Result<(), ZarrzuelaError> {
        self.cache_layers[layer.index()].record_miss(layer.as_str())
    }

    /// Records intra-scan reuse of an entry fetched or decoded earlier in the same execution.
    /// Tracked separately so it never pollutes pre-existing cache `hits`.
    /// Ignored when the layer is disabled.
    pub fn record_intra_scan_reuse(&self, layer: CacheLayer) -> Result<(), ZarrzuelaError> {
        self.cache_layers[layer.index()].record_intra_scan_reuse(layer.as_str())
    }

    /// Returns a snapshot of all counters and per-layer cache telemetry.
    #[must_use]
    pub fn snapshot(&self) -> CountersSnapshot {
        let (metadata, meta_reuse) = self.cache_layers[CacheLayer::Metadata.index()].snapshot();
        let (coordinate, coord_reuse) =
            self.cache_layers[CacheLayer::Coordinate.index()].snapshot();
        let (index, idx_reuse) = self.cache_layers[CacheLayer::Index.index()].snapshot();
        let (compressed, comp_reuse) = self.cache_layers[CacheLayer::Compressed.index()].snapshot();
        let (decoded, dec_reuse) = self.cache_layers[CacheLayer::Decoded.index()].snapshot();

        CountersSnapshot {
            requests: self.requests.load(Ordering::Acquire),
            retries: self.retries.load(Ordering::Acquire),
            metadata_bytes: self.metadata_bytes.load(Ordering::Acquire),
            index_bytes: self.index_bytes.load(Ordering::Acquire),
            payload_bytes: self.payload_bytes.load(Ordering::Acquire),
            extra_bytes: self.extra_bytes.load(Ordering::Acquire),
            failed_bytes: self.failed_bytes.load(Ordering::Acquire),
            measurement_wire_bytes: self.measurement_wire_bytes.load(Ordering::Acquire),
            decoded_bytes: self.decoded_bytes.load(Ordering::Acquire),
            unique_decodes: self.unique_decodes.load(Ordering::Acquire),
            cache: CacheStats {
                metadata,
                coordinate,
                index,
                compressed,
                decoded,
            },
            intra_scan_reuses: IntraScanReuseStats {
                metadata: meta_reuse,
                coordinate: coord_reuse,
                index: idx_reuse,
                compressed: comp_reuse,
                decoded: dec_reuse,
            },
        }
    }
}

impl Default for ExecutionCounters {
    fn default() -> Self {
        Self::new()
    }
}

/// Union of half-open active transfer intervals `[start, end]` measured as monotonic offsets
/// from scan initialization. Overlapping or adjacent intervals are coalesced on insert so
/// total active duration never double-counts concurrent transfers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IntervalUnion {
    /// Sorted, disjoint, non-empty intervals `[start, end]`.
    intervals: Vec<(Duration, Duration)>,
}

impl IntervalUnion {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            intervals: Vec::new(),
        }
    }

    /// Adds an active transfer interval `[start, end]` to the union.
    /// Zero-duration intervals (`start == end`) are ignored; reversed intervals are rejected.
    pub fn record_interval(&mut self, start: Duration, end: Duration) -> Result<(), ZarrzuelaError> {
        if end < start {
            return Err(ZarrzuelaError::invalid_selection(
                "transfer interval end must be greater than or equal to start",
            ));
        }
        if start == end {
            return Ok(());
        }

        // Find the first existing interval whose end is >= start (overlapping or adjacent).
        let mut first = self.intervals.partition_point(|&(_, e)| e < start);
        let mut merged_start = start;
        let mut merged_end = end;

        let mut last = first;
        while last < self.intervals.len() && self.intervals[last].0 <= merged_end {
            merged_start = merged_start.min(self.intervals[last].0);
            merged_end = merged_end.max(self.intervals[last].1);
            last += 1;
        }

        if first == last {
            self.intervals.insert(first, (merged_start, merged_end));
        } else {
            self.intervals[first] = (merged_start, merged_end);
            if last > first + 1 {
                first += 1;
                self.intervals.drain(first..last);
            }
        }
        Ok(())
    }

    /// Returns the sorted, disjoint, coalesced intervals.
    #[must_use]
    pub fn intervals(&self) -> &[(Duration, Duration)] {
        &self.intervals
    }

    /// Computes the exact total duration covered by the union of intervals.
    pub fn checked_total_duration(&self) -> Result<Duration, ZarrzuelaError> {
        let mut total = Duration::ZERO;
        for &(start, end) in &self.intervals {
            let span = end.saturating_sub(start);
            total = total.checked_add(span).ok_or_else(|| {
                ZarrzuelaError::budget_exceeded("transfer interval union duration overflowed")
            })?;
        }
        Ok(total)
    }

    /// Computes total active transfer duration in seconds, returning `0.0` if empty.
    #[must_use]
    pub fn total_duration(&self) -> Duration {
        self.checked_total_duration().unwrap_or(Duration::MAX)
    }

    /// Computes aggregate transfer bandwidth (`total_bytes / union_duration_secs`).
    /// Returns `None` when total active duration is zero.
    #[must_use]
    pub fn aggregate_bandwidth_bps(&self, total_bytes: u64) -> Option<f64> {
        let secs = self.checked_total_duration().ok()?.as_secs_f64();
        if !secs.is_finite() || secs <= 0.0 {
            return None;
        }
        Some(total_bytes as f64 / secs)
    }
}

/// Deterministic clock trait exposed only in tests or with the `test-controls` feature.
#[cfg(any(test, feature = "test-controls"))]
pub trait SteadyClockSource: Send + Sync + std::fmt::Debug {
    /// Returns monotonic elapsed time relative to an arbitrary fixed epoch.
    fn now(&self) -> Duration;
}

/// Controllable steady clock for deterministic unit and calibration tests.
#[cfg(any(test, feature = "test-controls"))]
#[derive(Debug, Default)]
pub struct ManualClock {
    nanos: AtomicU64,
}

#[cfg(any(test, feature = "test-controls"))]
impl ManualClock {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nanos: AtomicU64::new(0),
        }
    }

    /// Advances the manual clock forward by `delta`.
    pub fn advance(&self, delta: Duration) -> Duration {
        let add = u64::try_from(delta.as_nanos()).unwrap_or(u64::MAX);
        let new_val = self
            .nanos
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(add))
            })
            .map(|old| old.saturating_add(add))
            .unwrap_or(u64::MAX);
        Duration::from_nanos(new_val)
    }

    /// Sets the manual clock to an exact offset (must be non-decreasing for monotonicity).
    pub fn set(&self, offset: Duration) {
        let target = u64::try_from(offset.as_nanos()).unwrap_or(u64::MAX);
        self.nanos.fetch_max(target, Ordering::AcqRel);
    }
}

#[cfg(any(test, feature = "test-controls"))]
impl SteadyClockSource for ManualClock {
    fn now(&self) -> Duration {
        Duration::from_nanos(self.nanos.load(Ordering::Acquire))
    }
}

#[derive(Debug)]
enum ClockBackend {
    System {
        started_at: Instant,
    },
    #[cfg(any(test, feature = "test-controls"))]
    Injected {
        started_offset: Duration,
        source: Arc<dyn SteadyClockSource>,
    },
}

impl ClockBackend {
    fn elapsed(&self) -> Duration {
        match self {
            Self::System { started_at } => started_at.elapsed(),
            #[cfg(any(test, feature = "test-controls"))]
            Self::Injected {
                started_offset,
                source,
            } => source.now().saturating_sub(*started_offset),
        }
    }
}

/// Per-execution steady-clock tracker recording `first_batch_ms`, terminal `elapsed_ms`,
/// and the union of active transfer intervals.
#[derive(Debug)]
pub struct ExecutionClock {
    backend: ClockBackend,
    first_batch: OnceLock<Duration>,
    stopped_at: OnceLock<Duration>,
    transfers: Mutex<IntervalUnion>,
}

impl ExecutionClock {
    /// Starts a new steady clock anchored to `Instant::now()`.
    #[must_use]
    pub fn start() -> Self {
        Self {
            backend: ClockBackend::System {
                started_at: Instant::now(),
            },
            first_batch: OnceLock::new(),
            stopped_at: OnceLock::new(),
            transfers: Mutex::new(IntervalUnion::new()),
        }
    }

    /// Starts a clock backed by an injected deterministic clock source (test/test-controls only).
    #[cfg(any(test, feature = "test-controls"))]
    #[must_use]
    pub fn with_source(source: Arc<dyn SteadyClockSource>) -> Self {
        let started_offset = source.now();
        Self {
            backend: ClockBackend::Injected {
                started_offset,
                source,
            },
            first_batch: OnceLock::new(),
            stopped_at: OnceLock::new(),
            transfers: Mutex::new(IntervalUnion::new()),
        }
    }

    /// Returns the monotonic elapsed duration since initialization (or terminal stop time).
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        if let Some(&done) = self.stopped_at.get() {
            done
        } else {
            self.backend.elapsed()
        }
    }

    /// Returns current monotonic elapsed time in milliseconds.
    #[must_use]
    pub fn elapsed_ms(&self) -> f64 {
        duration_to_ms(self.elapsed())
    }

    /// Records the first emitted batch timestamp once; subsequent calls are no-ops.
    /// Returns the recorded `first_batch_ms`.
    pub fn record_first_batch(&self) -> f64 {
        let d = *self.first_batch.get_or_init(|| self.elapsed());
        duration_to_ms(d)
    }

    /// Returns `first_batch_ms` if a batch was emitted, or `None` otherwise.
    #[must_use]
    pub fn first_batch_ms(&self) -> Option<f64> {
        self.first_batch.get().copied().map(duration_to_ms)
    }

    /// Freezes the clock at the terminal outcome and returns final `elapsed_ms`.
    pub fn stop(&self) -> f64 {
        let d = *self.stopped_at.get_or_init(|| self.backend.elapsed());
        duration_to_ms(d)
    }

    /// Records an explicit active transfer interval `[start, end]` relative to initialization.
    pub fn record_transfer_interval(
        &self,
        start: Duration,
        end: Duration,
    ) -> Result<(), ZarrzuelaError> {
        lock_unpoisoned(&self.transfers).record_interval(start, end)
    }

    /// Begins tracking an active transfer interval; dropping the returned guard records it.
    #[must_use]
    pub fn start_transfer<'a>(&'a self) -> ActiveTransferGuard<'a> {
        ActiveTransferGuard {
            clock: self,
            start: self.backend.elapsed(),
            finished: false,
        }
    }

    /// Returns a snapshot of the coalesced active transfer interval union.
    #[must_use]
    pub fn transfer_union(&self) -> IntervalUnion {
        lock_unpoisoned(&self.transfers).clone()
    }

    /// Returns aggregate transfer bandwidth (`total_bytes / union_duration_secs`), or `None`
    /// if no non-zero active transfer interval has been recorded.
    #[must_use]
    pub fn aggregate_bandwidth_bps(&self, total_bytes: u64) -> Option<f64> {
        lock_unpoisoned(&self.transfers).aggregate_bandwidth_bps(total_bytes)
    }
}

impl Default for ExecutionClock {
    fn default() -> Self {
        Self::start()
    }
}

/// RAII guard recording an active transfer interval `[start, end]` into an [`ExecutionClock`].
#[derive(Debug)]
pub struct ActiveTransferGuard<'a> {
    clock: &'a ExecutionClock,
    start: Duration,
    finished: bool,
}

impl ActiveTransferGuard<'_> {
    /// Stops tracking the transfer immediately and records its interval.
    pub fn finish(mut self) {
        self.record_now();
    }

    fn record_now(&mut self) {
        if !self.finished {
            self.finished = true;
            let end = self.clock.backend.elapsed().max(self.start);
            let _ = self.clock.record_transfer_interval(self.start, end);
        }
    }
}

impl Drop for ActiveTransferGuard<'_> {
    fn drop(&mut self) {
        self.record_now();
    }
}

fn duration_to_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Working-memory accounting categories enforced by [`MemoryPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryCategory {
    Selection,
    Directory,
    InputBuffer,
    CodecScratch,
    DecodedBlock,
    QueuedOutput,
    InFlight,
    Report,
}

impl MemoryCategory {
    /// All eight memory accounting categories in fixed index order.
    pub const ALL: [Self; 8] = [
        Self::Selection,
        Self::Directory,
        Self::InputBuffer,
        Self::CodecScratch,
        Self::DecodedBlock,
        Self::QueuedOutput,
        Self::InFlight,
        Self::Report,
    ];

    const fn index(self) -> usize {
        match self {
            Self::Selection => 0,
            Self::Directory => 1,
            Self::InputBuffer => 2,
            Self::CodecScratch => 3,
            Self::DecodedBlock => 4,
            Self::QueuedOutput => 5,
            Self::InFlight => 6,
            Self::Report => 7,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Selection => "selection",
            Self::Directory => "directory",
            Self::InputBuffer => "input_buffer",
            Self::CodecScratch => "codec_scratch",
            Self::DecodedBlock => "decoded_block",
            Self::QueuedOutput => "queued_output",
            Self::InFlight => "in_flight",
            Self::Report => "report",
        }
    }
}

/// Point-in-time snapshot of a single memory category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryCategorySnapshot {
    pub current_bytes: u64,
    pub peak_bytes: u64,
}

/// Point-in-time snapshot of total and per-category memory usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub limit_bytes: u64,
    pub current_bytes: u64,
    pub peak_bytes: u64,
    categories: [MemoryCategorySnapshot; 8],
}

impl MemorySnapshot {
    #[must_use]
    pub const fn category(&self, category: MemoryCategory) -> MemoryCategorySnapshot {
        self.categories[category.index()]
    }

    #[must_use]
    pub fn available_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.current_bytes)
    }
}

#[derive(Debug, Default)]
struct MemoryPoolState {
    current_total: u64,
    peak_total: u64,
    current_by_cat: [u64; 8],
    peak_by_cat: [u64; 8],
}

#[derive(Debug)]
struct MemoryPoolInner {
    limit_bytes: u64,
    state: Mutex<MemoryPoolState>,
}

impl MemoryPoolInner {
    fn release_bytes(&self, category: MemoryCategory, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut state = lock_unpoisoned(&self.state);
        let idx = category.index();
        debug_assert!(state.current_total >= bytes);
        debug_assert!(state.current_by_cat[idx] >= bytes);
        state.current_total = state.current_total.saturating_sub(bytes);
        state.current_by_cat[idx] = state.current_by_cat[idx].saturating_sub(bytes);
    }

    fn try_add_bytes(&self, category: MemoryCategory, bytes: u64) -> Result<(), ZarrzuelaError> {
        if bytes == 0 {
            return Ok(());
        }
        let mut state = lock_unpoisoned(&self.state);
        let idx = category.index();
        let new_total = state.current_total.checked_add(bytes).ok_or_else(|| {
            ZarrzuelaError::budget_exceeded(format!(
                "memory budget overflow for category '{}': requested {bytes} bytes, current {} bytes, limit {} bytes",
                category.as_str(),
                state.current_total,
                self.limit_bytes
            ))
        })?;
        let new_cat = state.current_by_cat[idx].checked_add(bytes).ok_or_else(|| {
            ZarrzuelaError::budget_exceeded(format!(
                "category '{}' byte counter overflow: requested {bytes} bytes, current {} bytes",
                category.as_str(),
                state.current_by_cat[idx]
            ))
        })?;
        if new_total > self.limit_bytes {
            let available = self.limit_bytes.saturating_sub(state.current_total);
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "memory budget exceeded for category '{}': requested {bytes} bytes, available {available} bytes (current {}, limit {})",
                category.as_str(),
                state.current_total,
                self.limit_bytes
            )));
        }
        state.current_total = new_total;
        state.current_by_cat[idx] = new_cat;
        if new_total > state.peak_total {
            state.peak_total = new_total;
        }
        if new_cat > state.peak_by_cat[idx] {
            state.peak_by_cat[idx] = new_cat;
        }
        Ok(())
    }
}

/// Thread-safe per-scan memory pool enforcing a [`MemoryBudget`] with checked arithmetic
/// and RAII reservations.
#[derive(Debug, Clone)]
pub struct MemoryPool {
    inner: Arc<MemoryPoolInner>,
}

impl MemoryPool {
    /// Creates a pool enforcing `budget` (default 256 MiB via [`MemoryBudget::DEFAULT`]).
    #[must_use]
    pub fn new(budget: MemoryBudget) -> Self {
        Self {
            inner: Arc::new(MemoryPoolInner {
                limit_bytes: budget.bytes(),
                state: Mutex::new(MemoryPoolState::default()),
            }),
        }
    }

    /// Creates a pool enforcing the default 256 MiB working budget.
    #[must_use]
    pub fn with_default_budget() -> Self {
        Self::new(MemoryBudget::DEFAULT)
    }

    #[must_use]
    pub fn limit_bytes(&self) -> u64 {
        self.inner.limit_bytes
    }

    /// Attempts to reserve `bytes` under `category`, returning an RAII guard that releases
    /// credits automatically on drop, error return, panic unwind, or cancellation.
    pub fn try_reserve(
        &self,
        bytes: u64,
        category: MemoryCategory,
    ) -> Result<MemoryReservation, ZarrzuelaError> {
        self.inner.try_add_bytes(category, bytes)?;
        Ok(MemoryReservation {
            inner: Arc::clone(&self.inner),
            category,
            bytes,
        })
    }

    /// Computes `count * elem_size` with checked arithmetic and reserves the result.
    pub fn try_reserve_product(
        &self,
        count: u64,
        elem_size: u64,
        category: MemoryCategory,
    ) -> Result<MemoryReservation, ZarrzuelaError> {
        let bytes = count.checked_mul(elem_size).ok_or_else(|| {
            ZarrzuelaError::budget_exceeded(format!(
                "memory reservation size overflow for category '{}': {count} * {elem_size}",
                category.as_str()
            ))
        })?;
        self.try_reserve(bytes, category)
    }

    /// Returns a consistent snapshot of current and peak memory usage across all categories.
    #[must_use]
    pub fn snapshot(&self) -> MemorySnapshot {
        let state = lock_unpoisoned(self.state_ref());
        let mut categories = [MemoryCategorySnapshot::default(); 8];
        for i in 0..8 {
            categories[i] = MemoryCategorySnapshot {
                current_bytes: state.current_by_cat[i],
                peak_bytes: state.peak_by_cat[i],
            };
        }
        MemorySnapshot {
            limit_bytes: self.inner.limit_bytes,
            current_bytes: state.current_total,
            peak_bytes: state.peak_total,
            categories,
        }
    }

    fn state_ref(&self) -> &Mutex<MemoryPoolState> {
        &self.inner.state
    }
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::new(MemoryBudget::new(DEFAULT_MEMORY_BUDGET_BYTES).expect("default budget > 0"))
    }
}

/// RAII byte reservation guard tied to a [`MemoryPool`].
/// Automatically returns its reserved credits on drop.
#[derive(Debug)]
pub struct MemoryReservation {
    inner: Arc<MemoryPoolInner>,
    category: MemoryCategory,
    bytes: u64,
}

impl MemoryReservation {
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn category(&self) -> MemoryCategory {
        self.category
    }

    /// Shrinks this reservation to `new_bytes`, immediately releasing the difference.
    pub fn shrink(&mut self, new_bytes: u64) -> Result<(), ZarrzuelaError> {
        if new_bytes > self.bytes {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "cannot shrink memory reservation for '{}' from {} to larger size {new_bytes}",
                self.category.as_str(),
                self.bytes
            )));
        }
        let delta = self.bytes - new_bytes;
        self.inner.release_bytes(self.category, delta);
        self.bytes = new_bytes;
        Ok(())
    }

    /// Attempts to grow this reservation by `additional` bytes under the same category.
    pub fn try_grow(&mut self, additional: u64) -> Result<(), ZarrzuelaError> {
        let new_bytes = self.bytes.checked_add(additional).ok_or_else(|| {
            ZarrzuelaError::budget_exceeded(format!(
                "memory reservation overflow for category '{}': current {} + additional {additional}",
                self.category.as_str(),
                self.bytes
            ))
        })?;
        self.inner.try_add_bytes(self.category, additional)?;
        self.bytes = new_bytes;
        Ok(())
    }

    /// Explicitly releases all reserved bytes immediately.
    pub fn release(mut self) {
        self.inner.release_bytes(self.category, self.bytes);
        self.bytes = 0;
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.inner.release_bytes(self.category, self.bytes);
            self.bytes = 0;
        }
    }
}

/// Execution lifecycle states matching `data-model.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionState {
    Bound,
    Authorized,
    Planned,
    Reading,
    Drained,
    Complete,
    Failed,
    Cancelled,
    Stopped,
}

impl ExecutionState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bound => "bound",
            Self::Authorized => "authorized",
            Self::Planned => "planned",
            Self::Reading => "reading",
            Self::Drained => "drained",
            Self::Complete => "complete",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Stopped => "stopped",
        }
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Complete | Self::Failed | Self::Cancelled | Self::Stopped
        )
    }

    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        use ExecutionState as S;
        match (self, next) {
            (S::Bound, S::Authorized)
            | (S::Authorized, S::Planned)
            | (S::Planned, S::Reading | S::Drained)
            | (S::Reading, S::Drained)
            | (S::Drained, S::Complete) => true,
            (cur, S::Failed | S::Cancelled | S::Stopped) => !cur.is_terminal(),
            _ => false,
        }
    }

    #[must_use]
    pub const fn from_terminal_status(status: ExecutionStatus) -> Self {
        match status {
            ExecutionStatus::Complete => Self::Complete,
            ExecutionStatus::Failed => Self::Failed,
            ExecutionStatus::Cancelled => Self::Cancelled,
            ExecutionStatus::Stopped => Self::Stopped,
        }
    }
}

/// Sanitized record for one observed object version or fill-absent marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedObjectVersion {
    pub role: ObjectRole,
    pub state: ObjectState,
    pub size_bytes: Option<u64>,
    pub version: Option<ObjectVersion>,
}

impl ObservedObjectVersion {
    /// Creates a record for a present object with an observed version and optional size.
    #[must_use]
    pub const fn present(role: ObjectRole, size_bytes: Option<u64>, version: ObjectVersion) -> Self {
        Self {
            role,
            state: ObjectState::Present,
            size_bytes,
            version: Some(version),
        }
    }

    /// Creates a record for a legitimate fill-absent object.
    #[must_use]
    pub const fn fill_absent(role: ObjectRole) -> Self {
        Self {
            role,
            state: ObjectState::FillAbsent,
            size_bytes: None,
            version: None,
        }
    }

    #[must_use]
    pub fn report_version_string(&self) -> String {
        match (&self.state, &self.version) {
            (ObjectState::Present, Some(v)) => v.as_version_string(),
            (ObjectState::Present, None) => "present".to_owned(),
            (ObjectState::FillAbsent, _) => "fill-absent".to_owned(),
        }
    }
}

/// Bounded, deduplicated registry of sanitized object version records observed during one scan.
/// Rejects conflicting observations for the same sanitized key with `ErrorCode::SourceChanged`.
#[derive(Debug)]
pub struct VersionRegistry {
    max_records: usize,
    entries: BTreeMap<String, ObservedObjectVersion>,
}

impl VersionRegistry {
    #[must_use]
    pub fn new(max_records: usize) -> Self {
        Self {
            max_records,
            entries: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn max_records(&self) -> usize {
        self.max_records
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ObservedObjectVersion> {
        let sanitized = sanitize_object_key(key);
        self.entries.get(&sanitized)
    }

    /// Records a sanitized object version observation.
    ///
    /// Returns `Ok(Some(estimated_bytes))` when a new unique key was inserted,
    /// `Ok(None)` when the exact same observation was already recorded,
    /// `Err(SourceChanged)` when the key already exists with a conflicting role, state, size, or version,
    /// and `Err(BudgetExceeded)` when inserting a new key would exceed `max_records`.
    pub fn record(
        &mut self,
        raw_key: &str,
        observed: ObservedObjectVersion,
    ) -> Result<Option<u64>, ZarrzuelaError> {
        let key = sanitize_object_key(raw_key);
        if key.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "object version key must not be empty after sanitization",
            ));
        }

        if let Some(existing) = self.entries.get(&key) {
            if existing == &observed {
                return Ok(None);
            }
            return Err(ZarrzuelaError::source_changed(format!(
                "conflicting version observation for object '{key}'"
            )));
        }

        if self.entries.len() >= self.max_records {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "object version record limit exceeded (max {})",
                self.max_records
            )));
        }

        let estimated_bytes = (key.len() as u64)
            .checked_add(std::mem::size_of::<ObservedObjectVersion>() as u64)
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("version record size overflow"))?;
        self.entries.insert(key, observed);
        Ok(Some(estimated_bytes))
    }

    /// Serializes observed sanitized keys to their version strings as a deterministic JSON object.
    pub fn to_versions_json(&self) -> Result<String, ZarrzuelaError> {
        let map: BTreeMap<&str, String> = self
            .entries
            .iter()
            .map(|(k, v)| (k.as_str(), v.report_version_string()))
            .collect();
        serde_json::to_string(&map).map_err(|e| {
            ZarrzuelaError::invalid_selection(format!("failed to serialize versions_json: {e}"))
        })
    }

    /// Iterates over all recorded `(sanitized_key, observed_version)` entries.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ObservedObjectVersion)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

impl Default for VersionRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_VERSION_RECORDS)
    }
}

#[derive(Debug, Default)]
struct PlanMetadata {
    asset_id: Option<String>,
    strategy: Option<String>,
    profile_json: String,
    decision_reason: String,
}

/// Complete per-execution runtime context binding execution ID, lifecycle state machine,
/// counters, steady clock, memory pool, cancellation flag, and sanitized version registry.
#[derive(Debug)]
pub struct ExecutionContext {
    execution_id: u64,
    objective: Objective,
    state: Mutex<ExecutionState>,
    cancelled: Arc<AtomicBool>,
    counters: Arc<ExecutionCounters>,
    clock: Arc<ExecutionClock>,
    memory_pool: MemoryPool,
    versions: Mutex<VersionRegistry>,
    version_reservation: Mutex<MemoryReservation>,
    plan_metadata: Mutex<PlanMetadata>,
}

impl ExecutionContext {
    /// Creates a new execution context starting in [`ExecutionState::Bound`].
    pub fn new(
        execution_id: u64,
        budget: MemoryBudget,
        objective: Objective,
        cache_admission: CacheAdmission,
    ) -> Result<Self, ZarrzuelaError> {
        if execution_id == 0 {
            return Err(ZarrzuelaError::invalid_selection(
                "execution_id must be non-zero",
            ));
        }
        let memory_pool = MemoryPool::new(budget);
        let version_reservation = memory_pool.try_reserve(0, MemoryCategory::Report)?;
        Ok(Self {
            execution_id,
            objective,
            state: Mutex::new(ExecutionState::Bound),
            cancelled: Arc::new(AtomicBool::new(false)),
            counters: Arc::new(ExecutionCounters::with_cache_admission(cache_admission)),
            clock: Arc::new(ExecutionClock::start()),
            memory_pool,
            versions: Mutex::new(VersionRegistry::default()),
            version_reservation: Mutex::new(version_reservation),
            plan_metadata: Mutex::new(PlanMetadata {
                asset_id: None,
                strategy: None,
                profile_json: "{}".to_owned(),
                decision_reason: String::new(),
            }),
        })
    }

    /// Creates an execution context with an injected deterministic clock source
    /// (available only in tests or with the `test-controls` feature).
    #[cfg(any(test, feature = "test-controls"))]
    pub fn with_clock_source(
        execution_id: u64,
        budget: MemoryBudget,
        objective: Objective,
        cache_admission: CacheAdmission,
        clock_source: Arc<dyn SteadyClockSource>,
    ) -> Result<Self, ZarrzuelaError> {
        let mut ctx = Self::new(execution_id, budget, objective, cache_admission)?;
        ctx.clock = Arc::new(ExecutionClock::with_source(clock_source));
        Ok(ctx)
    }

    /// Overrides the maximum number of unique object version records allowed for this execution.
    pub fn set_max_version_records(&self, max_records: usize) -> Result<(), ZarrzuelaError> {
        let mut versions = lock_unpoisoned(&self.versions);
        if versions.len() > max_records {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "already recorded {} object versions, exceeding new max {max_records}",
                versions.len()
            )));
        }
        versions.max_records = max_records;
        Ok(())
    }

    #[must_use]
    pub const fn execution_id(&self) -> u64 {
        self.execution_id
    }

    #[must_use]
    pub const fn objective(&self) -> Objective {
        self.objective
    }

    #[must_use]
    pub fn state(&self) -> ExecutionState {
        *lock_unpoisoned(&self.state)
    }

    #[must_use]
    pub fn counters(&self) -> &Arc<ExecutionCounters> {
        &self.counters
    }

    #[must_use]
    pub fn clock(&self) -> &Arc<ExecutionClock> {
        &self.clock
    }

    #[must_use]
    pub fn memory_pool(&self) -> &MemoryPool {
        &self.memory_pool
    }

    #[must_use]
    pub fn cancellation_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Transitions the lifecycle state machine, rejecting illegal or post-terminal transitions.
    pub fn transition_to(&self, next: ExecutionState) -> Result<(), ZarrzuelaError> {
        let mut state = lock_unpoisoned(&self.state);
        if !state.can_transition_to(next) {
            return Err(ZarrzuelaError::invalid_selection(format!(
                "invalid execution state transition from '{}' to '{}'",
                state.as_str(),
                next.as_str()
            )));
        }
        *state = next;
        if next == ExecutionState::Cancelled {
            self.cancelled.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Marks the execution cancelled (if not already terminal) and closes admission.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let mut state = lock_unpoisoned(&self.state);
        if !state.is_terminal() {
            *state = ExecutionState::Cancelled;
        }
    }

    /// Records the resolved asset, strategy, frozen profile JSON, and decision reason.
    pub fn set_plan_metadata(
        &self,
        asset_id: Option<String>,
        strategy: Option<String>,
        profile_json: impl Into<String>,
        decision_reason: impl Into<String>,
    ) {
        let mut meta = lock_unpoisoned(&self.plan_metadata);
        meta.asset_id = asset_id;
        meta.strategy = strategy;
        meta.profile_json = profile_json.into();
        meta.decision_reason = decision_reason.into();
    }

    /// Reserves working-memory bytes through this execution's [`MemoryPool`].
    pub fn try_reserve(
        &self,
        bytes: u64,
        category: MemoryCategory,
    ) -> Result<MemoryReservation, ZarrzuelaError> {
        self.memory_pool.try_reserve(bytes, category)
    }

    /// Records a sanitized object version observation, charging `MemoryCategory::Report`
    /// for new unique keys and rejecting conflicting observations with `ErrorCode::SourceChanged`.
    pub fn record_object_version(
        &self,
        raw_key: &str,
        observed: ObservedObjectVersion,
    ) -> Result<(), ZarrzuelaError> {
        let mut versions = lock_unpoisoned(&self.versions);
        let key = sanitize_object_key(raw_key);
        if key.is_empty() {
            return Err(ZarrzuelaError::invalid_selection(
                "object version key must not be empty after sanitization",
            ));
        }

        if let Some(existing) = versions.entries.get(&key) {
            if existing == &observed {
                return Ok(());
            }
            return Err(ZarrzuelaError::source_changed(format!(
                "conflicting version observation for object '{key}'"
            )));
        }

        if versions.entries.len() >= versions.max_records {
            return Err(ZarrzuelaError::budget_exceeded(format!(
                "object version record limit exceeded (max {})",
                versions.max_records
            )));
        }

        let estimated_bytes = (key.len() as u64)
            .checked_add(std::mem::size_of::<ObservedObjectVersion>() as u64)
            .ok_or_else(|| ZarrzuelaError::budget_exceeded("version record size overflow"))?;

        lock_unpoisoned(&self.version_reservation).try_grow(estimated_bytes)?;
        versions.entries.insert(key, observed);
        Ok(())
    }

    pub(crate) fn observed_versions(&self) -> std::sync::MutexGuard<'_, VersionRegistry> {
        lock_unpoisoned(&self.versions)
    }

    /// Produces a snapshot of the sanitized `versions_json` map.
    pub fn versions_json(&self) -> Result<String, ZarrzuelaError> {
        lock_unpoisoned(&self.versions).to_versions_json()
    }

    /// Returns the number of unique object versions recorded so far.
    #[must_use]
    pub fn version_count(&self) -> usize {
        lock_unpoisoned(&self.versions).len()
    }

    /// Finalizes execution into a contract-valid [`ExecutionReport`], freezing the clock
    /// and checking all report invariants via [`ExecutionReport::validate_invariants`].
    pub fn finalize_report(
        &self,
        status: ExecutionStatus,
        error_code: Option<ErrorCode>,
        manifest_json: Option<String>,
    ) -> Result<ExecutionReport, ZarrzuelaError> {
        let target_state = ExecutionState::from_terminal_status(status);
        {
            let mut state = lock_unpoisoned(&self.state);
            if !state.is_terminal() {
                if !state.can_transition_to(target_state) {
                    return Err(ZarrzuelaError::invalid_selection(format!(
                        "cannot finalize execution in state '{}' as '{}'",
                        state.as_str(),
                        status.as_str()
                    )));
                }
                *state = target_state;
                if target_state == ExecutionState::Cancelled {
                    self.cancelled.store(true, Ordering::Release);
                }
            } else if *state != target_state {
                return Err(ZarrzuelaError::invalid_selection(format!(
                    "execution already finalized in state '{}', cannot finalize as '{}'",
                    state.as_str(),
                    status.as_str()
                )));
            }
        }

        let elapsed_ms = self.clock.stop();
        let first_batch_ms = self.clock.first_batch_ms();
        let counters = self.counters.snapshot();
        let mem = self.memory_pool.snapshot();
        let versions_json = self.versions_json()?;
        let meta = lock_unpoisoned(&self.plan_metadata);

        let report = ExecutionReport {
            execution_id: self.execution_id,
            status,
            asset_id: meta.asset_id.clone(),
            strategy: meta.strategy.clone(),
            versions_json,
            error_code,
            requests: counters.requests,
            retries: counters.retries,
            metadata_bytes: counters.metadata_bytes,
            index_bytes: counters.index_bytes,
            payload_bytes: counters.payload_bytes,
            extra_bytes: counters.extra_bytes,
            failed_bytes: counters.failed_bytes,
            decoded_bytes: counters.decoded_bytes,
            unique_decodes: counters.unique_decodes,
            peak_bytes: mem.peak_bytes,
            first_batch_ms,
            elapsed_ms,
            objective: self.objective,
            profile_json: meta.profile_json.clone(),
            decision_reason: meta.decision_reason.clone(),
            manifest_json,
            cache: counters.cache,
            measurement_wire_bytes: counters.measurement_wire_bytes,
        };
        report.validate_invariants()?;
        Ok(report)
    }
}

/// Thread-safe, per-connection bounded ring buffer retaining the most recent 16 terminal
/// execution reports (newest first). Completely isolated across concurrent connections.
#[derive(Debug)]
pub struct ConnectionReportStore {
    max_reports: usize,
    reports: Mutex<VecDeque<ExecutionReport>>,
}

impl ConnectionReportStore {
    /// Creates a report store with the contract default limit of 16 reports.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_REPORTS_PER_CONNECTION)
    }

    /// Creates a report store retaining at most `max_reports` terminal reports.
    #[must_use]
    pub fn with_capacity(max_reports: usize) -> Self {
        Self {
            max_reports: max_reports.max(1),
            reports: Mutex::new(VecDeque::with_capacity(max_reports.min(64))),
        }
    }

    /// Records a finalized terminal report at the front (newest first), evicting the oldest
    /// when retention exceeds `max_reports`.
    pub fn push(&self, report: ExecutionReport) {
        let mut guard = lock_unpoisoned(&self.reports);
        guard.push_front(report);
        while guard.len() > self.max_reports {
            guard.pop_back();
        }
    }

    /// Returns a snapshot of retained reports, newest first.
    #[must_use]
    pub fn snapshot(&self) -> Vec<ExecutionReport> {
        lock_unpoisoned(&self.reports).iter().cloned().collect()
    }

    /// Returns the newest terminal report, if any.
    #[must_use]
    pub fn latest(&self) -> Option<ExecutionReport> {
        lock_unpoisoned(&self.reports).front().cloned()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        lock_unpoisoned(&self.reports).len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        lock_unpoisoned(&self.reports).is_empty()
    }

    /// Clears all retained reports.
    pub fn clear(&self) {
        lock_unpoisoned(&self.reports).clear();
    }
}

impl Default for ConnectionReportStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "test-controls")]
#[derive(Debug, Default)]
struct TestControlsState {
    gcs_endpoint_override: Option<String>,
    scope_override: Option<PrincipalScope>,
    adc_token_url: Option<String>,
    adc_tokeninfo_url: Option<String>,
    adc_gcs_url: Option<String>,
}

/// Shared per-database runtime holding execution ID generation, access-scope registry,
/// per-origin request scheduler (8 concurrent/origin, throttling backoff, 3 retries / 120 s),
/// authorized multi-layer cache (64 MiB idle bound), calibration profiles, and cached
/// STAC catalogs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VersionHintKey {
    domain: CacheDomainKey,
    canonical_source: String,
    object_key: String,
}

#[derive(Debug)]
pub struct SharedRuntime {
    pub id_gen: ExecutionIdGenerator,
    pub scope_registry: ScopeRegistry,
    pub scheduler: OriginScheduler,
    pub cache: AuthorizedCache,
    pub profiles: ProfileRegistry,
    embedded_catalog: OnceLock<Arc<Catalog>>,
    version_hints: Mutex<std::collections::HashMap<VersionHintKey, (u64, ObjectVersion)>>,
    #[cfg(feature = "test-controls")]
    test_controls: Mutex<TestControlsState>,
}

impl SharedRuntime {
    /// Creates a new shared runtime with default scheduler (8/origin), 64 MiB idle cache,
    /// bootstrap calibration profiles, and an empty scope registry.
    #[must_use]
    pub fn new() -> Self {
        let scope_registry = ScopeRegistry::new();
        let scheduler = OriginScheduler::new(Some(scope_registry.clone()));
        let cache = AuthorizedCache::new(Some(scope_registry.clone()));
        let profiles = ProfileRegistry::new();
        Self {
            id_gen: ExecutionIdGenerator::new(),
            scope_registry,
            scheduler,
            cache,
            profiles,
            embedded_catalog: OnceLock::new(),
            version_hints: Mutex::new(std::collections::HashMap::new()),
            #[cfg(feature = "test-controls")]
            test_controls: Mutex::new(TestControlsState::default()),
        }
    }

    /// Records the observed `(size_bytes, version)` for a cached object strictly isolated
    /// under `scope`'s [`CacheDomainKey`]. No-op for unverified private scopes.
    pub fn record_cached_object_version(
        &self,
        scope: &AccessScope,
        canonical_source: &str,
        object_key: &str,
        size_bytes: u64,
        version: &ObjectVersion,
    ) {
        if self.scope_registry.validate_scope(scope).is_err() {
            return;
        }
        let Some(domain) = scope.cache_domain_key() else {
            return;
        };
        let mut hints = lock_unpoisoned(&self.version_hints);
        // Bound hint table size defensively alongside cache idle eviction.
        if hints.len() >= 16_384 {
            hints.clear();
        }
        hints.insert(
            VersionHintKey {
                domain,
                canonical_source: canonical_source.to_owned(),
                object_key: object_key.to_owned(),
            },
            (size_bytes, version.clone()),
        );
    }

    /// Looks up the last authorized `(size_bytes, version)` for a cached object under `scope`.
    /// Returns `None` if `scope` is revoked, superseded, or unverified private.
    #[must_use]
    pub fn lookup_cached_object_version(
        &self,
        scope: &AccessScope,
        canonical_source: &str,
        object_key: &str,
    ) -> Option<(u64, ObjectVersion)> {
        if self.scope_registry.validate_scope(scope).is_err() {
            return None;
        }
        let domain = scope.cache_domain_key()?;
        lock_unpoisoned(&self.version_hints)
            .get(&VersionHintKey {
                domain,
                canonical_source: canonical_source.to_owned(),
                object_key: object_key.to_owned(),
            })
            .cloned()
    }

    /// Resolves either the embedded STAC 1.1 catalog (`None`) or a local override path.
    pub fn resolve_catalog(&self, path: Option<&str>) -> Result<Arc<Catalog>, ZarrzuelaError> {
        match path {
            None => {
                if let Some(cat) = self.embedded_catalog.get() {
                    return Ok(Arc::clone(cat));
                }
                let loaded = Arc::new(Catalog::load_embedded()?);
                let _ = self.embedded_catalog.set(Arc::clone(&loaded));
                Ok(loaded)
            }
            Some(raw) => {
                let canon = std::fs::canonicalize(raw).map_err(|e| match e.kind() {
                    std::io::ErrorKind::NotFound => {
                        ZarrzuelaError::unknown_source(format!("catalog file not found: {raw}"))
                    }
                    std::io::ErrorKind::PermissionDenied => {
                        ZarrzuelaError::access_denied(format!("permission denied reading catalog: {e}"))
                    }
                    _ => ZarrzuelaError::corrupt_data(format!("failed to resolve catalog path: {e}")),
                })?;
                let loaded = Arc::new(Catalog::load_local(&canon)?);
                Ok(loaded)
            }
        }
    }

    /// Captures bind-time per-layer cache residency before any bind reads execute.
    #[must_use]
    pub fn cache_admission_for(
        &self,
        scope: &AccessScope,
        canonical_source: &str,
    ) -> CacheAdmission {
        self.cache.residency_snapshot(scope, canonical_source)
    }

    /// Issues an [`AccessScope`] stamped with the runtime's current epochs.
    pub fn issue_scope(
        &self,
        backend: StoreBackend,
        origin: impl Into<String>,
        principal: PrincipalScope,
        billing: BillingContext,
    ) -> Result<AccessScope, ZarrzuelaError> {
        self.scope_registry
            .issue_scope(backend, origin, principal, billing)
    }

    /// Revokes `scope`, cancelling pending admissions and purging cached entries under it.
    pub fn revoke_scope(&self, scope: &AccessScope) -> u64 {
        let old_domain = scope.cache_domain_key();
        let new_epoch = self.scope_registry.revoke_scope(scope);
        let _ = self.cache.invalidate_scope(scope);
        if let Some(d) = old_domain {
            lock_unpoisoned(&self.version_hints).retain(|k, _| k.domain != d);
        }
        new_epoch
    }

    /// Opens a local store bound to this runtime's scope registry and returns its
    /// `(ObjectStore, AccessScope)` pair.
    pub fn open_local_store(
        &self,
        path: &Path,
    ) -> Result<(Arc<dyn ObjectStore>, AccessScope), ZarrzuelaError> {
        let store = LocalStore::with_registry(path, self.scope_registry.clone())?;
        let origin = store.canonical_root().to_owned();
        let principal = self.effective_principal(PrincipalScope::Public);
        let scope = self.scope_registry.issue_scope(
            StoreBackend::Local,
            origin,
            principal,
            BillingContext::None,
        )?;
        Ok((Arc::new(store), scope))
    }

    /// Opens a GCS store bound to this runtime's scope registry and returns its
    /// `(ObjectStore, AccessScope)` pair.
    pub fn open_gcs_store(
        &self,
        gs_uri: &str,
        requires_auth: bool,
    ) -> Result<(Arc<dyn ObjectStore>, AccessScope), ZarrzuelaError> {
        #[cfg_attr(not(feature = "test-controls"), allow(unused_mut))]
        let mut cfg = GcsConfig::default();
        #[cfg_attr(not(feature = "test-controls"), allow(unused_mut))]
        let mut origin = DEFAULT_GCS_ENDPOINT.to_owned();

        #[cfg(feature = "test-controls")]
        {
            let override_ep = {
                let st = lock_unpoisoned(&self.test_controls);
                st.gcs_endpoint_override
                    .clone()
                    .or_else(|| std::env::var("ZARRZUELA_TEST_GCS_ENDPOINT").ok())
            };
            if let Some(ep) = override_ep {
                if ep.starts_with("http://") {
                    cfg = cfg.with_insecure_http_endpoint_for_test(&ep)?;
                } else {
                    cfg = cfg.with_https_endpoint(&ep)?;
                }
                origin = cfg.endpoint_base().to_owned();
            }
        }

        if requires_auth {
            let adc_cfg = self.build_adc_config(&origin)?;
            let (store, adc) = GcsStore::from_env_adc(
                gs_uri,
                cfg,
                adc_cfg,
                self.scope_registry.clone(),
            )?;
            let billing = adc.billing_context_if_allowed();
            let scope = adc.issue_scope(&origin, billing)?;
            Ok((Arc::new(store), scope))
        } else {
            let store = GcsStore::with_registry(
                gs_uri,
                cfg,
                Arc::new(crate::store::gcs::AnonymousAuth),
                self.scope_registry.clone(),
            )?;
            let principal = self.effective_principal(PrincipalScope::Public);
            let scope = self.scope_registry.issue_scope(
                StoreBackend::Gcs,
                origin,
                principal,
                BillingContext::None,
            )?;
            Ok((Arc::new(store), scope))
        }
    }

    fn effective_principal(&self, default: PrincipalScope) -> PrincipalScope {
        #[cfg(feature = "test-controls")]
        {
            let st = lock_unpoisoned(&self.test_controls);
            if let Some(override_p) = &st.scope_override {
                return override_p.clone();
            }
        }
        default
    }

    fn build_adc_config(
        &self,
        origin: &str,
    ) -> Result<crate::store::auth::AdcConfig, ZarrzuelaError> {
        #[cfg_attr(not(feature = "test-controls"), allow(unused_mut))]
        let mut adc_cfg = crate::store::auth::AdcConfig::default();
        #[cfg(feature = "test-controls")]
        {
            let (tok_ep, ti_ep) = {
                let st = lock_unpoisoned(&self.test_controls);
                let t = st
                    .adc_token_url
                    .clone()
                    .or_else(|| std::env::var("ZARRZUELA_TEST_ADC_ENDPOINT").ok());
                let ti = st
                    .adc_tokeninfo_url
                    .clone()
                    .or_else(|| std::env::var("ZARRZUELA_TEST_TOKENINFO_ENDPOINT").ok());
                (t, ti)
            };
            if let Some(tok_url) = tok_ep {
                let host = origin
                    .strip_prefix("https://")
                    .or_else(|| origin.strip_prefix("http://"))
                    .unwrap_or(origin);
                adc_cfg = adc_cfg.with_insecure_endpoints_for_test(tok_url, ti_ep, host)?;
            }
        }
        #[cfg(not(feature = "test-controls"))]
        let _ = origin;
        Ok(adc_cfg)
    }

    /// Sets or clears the loopback/HTTPS GCS endpoint override (`test-controls` feature only).
    #[cfg(feature = "test-controls")]
    pub fn set_gcs_endpoint_override(
        &self,
        endpoint: Option<String>,
    ) -> Result<(), ZarrzuelaError> {
        if let Some(ref ep) = endpoint {
            let mut probe = GcsConfig::default();
            if ep.starts_with("http://") {
                probe = probe.with_insecure_http_endpoint_for_test(ep)?;
            } else {
                probe = probe.with_https_endpoint(ep)?;
            }
            lock_unpoisoned(&self.test_controls).gcs_endpoint_override =
                Some(probe.endpoint_base().to_owned());
        } else {
            lock_unpoisoned(&self.test_controls).gcs_endpoint_override = None;
        }
        Ok(())
    }

    /// Returns the active GCS endpoint override, if configured (`test-controls` feature only).
    #[cfg(feature = "test-controls")]
    #[must_use]
    pub fn gcs_endpoint_override(&self) -> Option<String> {
        lock_unpoisoned(&self.test_controls)
            .gcs_endpoint_override
            .clone()
    }

    /// Configures a controlled access-scope override for cache-isolation tests (`test-controls`).
    ///
    /// Accepted `kind` values: `"public"`, `"verified_private"`, `"unverified_private"`,
    /// or `"default"`/`"clear"`.
    #[cfg(feature = "test-controls")]
    pub fn set_scope_override(
        &self,
        kind: &str,
        principal: Option<&str>,
    ) -> Result<PrincipalScope, ZarrzuelaError> {
        let next = parse_test_principal(kind, principal)?;
        lock_unpoisoned(&self.test_controls).scope_override = next.clone();
        Ok(next.unwrap_or(PrincipalScope::Public))
    }

    /// Revokes a controlled access scope across active GCS/override origins, cancelling bound
    /// admissions and purging cached entries (`test-controls` feature only).
    #[cfg(feature = "test-controls")]
    pub fn revoke_test_scope(
        &self,
        kind: &str,
        principal: Option<&str>,
        origin: &str,
    ) -> Result<u64, ZarrzuelaError> {
        let p = parse_test_principal(kind, principal)?
            .unwrap_or(PrincipalScope::Public);
        let scope = self
            .scope_registry
            .issue_scope(StoreBackend::Gcs, origin, p, BillingContext::None)?;
        Ok(self.revoke_scope(&scope))
    }

    /// Configures controlled ADC token, optional tokeninfo, and GCS endpoints (`test-controls`).
    #[cfg(feature = "test-controls")]
    pub fn set_adc_endpoints(
        &self,
        token_url: &str,
        gcs_url: Option<&str>,
        tokeninfo_url: Option<&str>,
    ) -> Result<(), ZarrzuelaError> {
        let mut st = lock_unpoisoned(&self.test_controls);
        st.adc_token_url = Some(token_url.to_owned());
        st.adc_tokeninfo_url = tokeninfo_url.map(str::to_owned);
        if let Some(g) = gcs_url {
            st.adc_gcs_url = Some(g.to_owned());
            st.gcs_endpoint_override = Some(g.to_owned());
        }
        Ok(())
    }

    /// Executes the controlled ADC verification matrix using an inline ADC JSON payload
    /// (`test-controls` feature only; avoids mutating process environment in tests).
    #[cfg(feature = "test-controls")]
    pub fn run_adc_matrix_with_json(&self, adc_json: &str) -> Result<String, ZarrzuelaError> {
        self.run_adc_matrix_inner(Some(adc_json))
    }

    /// Executes the controlled ADC verification matrix against loopback token/GCS endpoints:
    /// single refresh on HTTP 401, scope revocation on HTTP 403 denial, identity-change
    /// revocation, and credential redaction (`test-controls` feature only).
    #[cfg(feature = "test-controls")]
    pub fn run_adc_matrix(&self) -> Result<String, ZarrzuelaError> {
        self.run_adc_matrix_inner(None)
    }

    #[cfg(feature = "test-controls")]
    fn run_adc_matrix_inner(&self, inline_json: Option<&str>) -> Result<String, ZarrzuelaError> {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::AtomicUsize;

        let (token_ep, tokeninfo_ep) = {
            let st = lock_unpoisoned(&self.test_controls);
            let t = st
                .adc_token_url
                .clone()
                .or_else(|| std::env::var("ZARRZUELA_TEST_ADC_ENDPOINT").ok())
                .ok_or_else(|| {
                    ZarrzuelaError::unavailable("test ADC token endpoint is not configured")
                })?;
            let ti = st
                .adc_tokeninfo_url
                .clone()
                .or_else(|| std::env::var("ZARRZUELA_TEST_TOKENINFO_ENDPOINT").ok());
            (t, ti)
        };

        // Spin up a bounded loopback GCS endpoint simulating 401 -> refresh -> 200 -> 403.
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| {
            ZarrzuelaError::transport(format!("failed to bind loopback GCS test server: {e}"))
        })?;
        let gcs_addr = listener.local_addr().map_err(|e| {
            ZarrzuelaError::transport(format!("failed to read loopback address: {e}"))
        })?;
        let gcs_host = format!("{}:{}", gcs_addr.ip(), gcs_addr.port());
        let gcs_base = format!("http://{gcs_host}");
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_count_srv = Arc::clone(&req_count);
        let server_thread = std::thread::spawn(move || {
            for idx in 0..3_usize {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0_u8; 4096];
                let _ = stream.read(&mut buf);
                req_count_srv.fetch_add(1, Ordering::SeqCst);
                let resp = match idx {
                    0 => "HTTP/1.1 401 Unauthorized\r\nContent-Length: 12\r\nConnection: close\r\n\r\nunauthorized".to_owned(),
                    1 => "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nx-goog-generation: 1\r\nConnection: close\r\n\r\nok".to_owned(),
                    _ => "HTTP/1.1 403 Forbidden\r\nContent-Length: 6\r\nConnection: close\r\n\r\ndenied".to_owned(),
                };
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let adc_cfg = crate::store::auth::AdcConfig::default()
            .with_insecure_endpoints_for_test(token_ep, tokeninfo_ep, &gcs_host)?
            .with_allowed_buckets(["adc-matrix-bucket".to_owned()]);
        let adc = Arc::new(match inline_json {
            Some(json) => crate::store::auth::AdcAuthProvider::from_json(
                json,
                adc_cfg,
                self.scope_registry.clone(),
            )?,
            None => crate::store::auth::AdcAuthProvider::from_env(
                adc_cfg,
                self.scope_registry.clone(),
            )?,
        });
        let gcs_cfg = GcsConfig::default().with_insecure_http_endpoint_for_test(&gcs_base)?;
        let store = GcsStore::with_adc(
            "gs://adc-matrix-bucket/store",
            gcs_cfg,
            Arc::clone(&adc),
            self.scope_registry.clone(),
        )?;
        let scope = adc.issue_scope(&gcs_base, BillingContext::None)?;
        let req = crate::store::ReadRequest::new(
            scope.clone(),
            "obj",
            ObjectRole::Metadata,
            crate::store::VersionPin::Any,
            crate::store::CancelToken::new(),
        )?;

        // Call 1: 401 triggers exactly one refresh, then retries and receives 200.
        let out = store.get_object(&req)?;
        if !out.is_present() {
            let _ = server_thread.join();
            return Err(ZarrzuelaError::transport("ADC matrix expected 200 after 401 refresh"));
        }

        // Call 2: 403 returns AccessDenied and revokes the scope.
        let denied = store.get_object(&req);
        let denied_ok = matches!(denied, Err(ref e) if e.code() == ErrorCode::AccessDenied);
        let revoked_after_403 = self.scope_registry.validate_scope(&scope).is_err();

        // Call 3: rotate auth epoch to verify identity-change revocation invalidates stale scopes.
        let fresh_scope = self.scope_registry.issue_scope(
            StoreBackend::Gcs,
            &gcs_base,
            PrincipalScope::verified_private("google-adc", "adc-matrix-user")?,
            BillingContext::None,
        )?;
        self.scope_registry.rotate_auth_epoch(&fresh_scope);
        let identity_revoked = self.scope_registry.validate_scope(&fresh_scope).is_err();

        let _ = server_thread.join();
        if !denied_ok || !revoked_after_403 || !identity_revoked {
            return Err(ZarrzuelaError::access_denied(
                "ADC controlled matrix failed revocation verification",
            ));
        }

        Ok(serde_json::json!({
            "refresh_after_401": true,
            "denial_revoked_403": revoked_after_403,
            "identity_change_revoked": identity_revoked,
            "requests": req_count.load(Ordering::SeqCst),
        })
        .to_string())
    }
}

impl Default for SharedRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "test-controls")]
fn parse_test_principal(
    kind: &str,
    principal: Option<&str>,
) -> Result<Option<PrincipalScope>, ZarrzuelaError> {
    match kind {
        "default" | "clear" => Ok(None),
        "public" => Ok(Some(PrincipalScope::Public)),
        "unverified_private" => Ok(Some(PrincipalScope::UnverifiedPrivate)),
        "verified_private" => {
            let pid = principal.unwrap_or("test-principal");
            Ok(Some(PrincipalScope::verified_private(
                "test-provider",
                pid,
            )?))
        }
        other => Err(ZarrzuelaError::invalid_selection(format!(
            "unsupported test scope kind '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FileIdentity;
    use std::collections::BTreeSet;
    use std::thread;

    #[test]
    fn execution_id_generator_is_monotonic_non_zero_and_thread_safe() {
        let generator = Arc::new(ExecutionIdGenerator::new());
        let mut handles = Vec::new();
        for _ in 0..4 {
            let g = Arc::clone(&generator);
            handles.push(thread::spawn(move || {
                (0..100).map(|_| g.next_id()).collect::<Vec<_>>()
            }));
        }
        let mut all = BTreeSet::new();
        for h in handles {
            for id in h.join().unwrap() {
                assert!(id > 0);
                assert!(all.insert(id), "duplicate execution ID {id}");
            }
        }
        assert_eq!(all.len(), 400);
        assert_eq!(*all.first().unwrap(), 1);
        assert_eq!(*all.last().unwrap(), 400);
    }

    #[test]
    fn disjoint_wire_categories_and_measurement_subtotal() {
        let counters = ExecutionCounters::new();

        counters
            .record_transfer(
                ObjectRole::Metadata,
                false,
                &[(WireByteCategory::Metadata, 250)],
            )
            .unwrap();
        counters
            .record_transfer(
                ObjectRole::Coordinate,
                false,
                &[(WireByteCategory::Metadata, 100)],
            )
            .unwrap();
        counters
            .record_transfer(
                ObjectRole::Publication,
                true,
                &[(WireByteCategory::Failed, 80)],
            )
            .unwrap();

        // Measurement object responses: index, payload + over-read gap, failed retry.
        counters
            .record_transfer(
                ObjectRole::Measurement,
                false,
                &[(WireByteCategory::Index, 4096)],
            )
            .unwrap();
        counters
            .record_transfer(
                ObjectRole::Measurement,
                false,
                &[
                    (WireByteCategory::Payload, 10_000),
                    (WireByteCategory::Extra, 512),
                ],
            )
            .unwrap();
        counters
            .record_transfer(
                ObjectRole::Measurement,
                true,
                &[(WireByteCategory::Failed, 1_024)],
            )
            .unwrap();
        counters.record_decode(65_536).unwrap();

        let snap = counters.snapshot();
        assert_eq!(snap.requests, 6);
        assert_eq!(snap.retries, 2);
        assert_eq!(snap.metadata_bytes, 350);
        assert_eq!(snap.index_bytes, 4096);
        assert_eq!(snap.payload_bytes, 10_000);
        assert_eq!(snap.extra_bytes, 512);
        assert_eq!(snap.failed_bytes, 1_104);
        assert_eq!(snap.disjoint_wire_bytes().unwrap(), 16_062);
        // Measurement subtotal sums ONLY measurement-object bodies (overlapping!).
        assert_eq!(snap.measurement_wire_bytes, 4096 + 10_000 + 512 + 1_024);
        assert_eq!(snap.decoded_bytes, 65_536);
        assert_eq!(snap.unique_decodes, 1);
    }

    #[test]
    fn counter_checked_arithmetic_detects_overflow() {
        let counters = ExecutionCounters::new();
        counters
            .record_response(ObjectRole::Measurement, WireByteCategory::Payload, u64::MAX)
            .unwrap();
        let err = counters
            .record_response(ObjectRole::Measurement, WireByteCategory::Payload, 1)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::BudgetExceeded);
        assert_eq!(counters.snapshot().payload_bytes, u64::MAX);
        assert_eq!(counters.snapshot().measurement_wire_bytes, u64::MAX);

        // Overflow on measurement_wire_bytes prevents partial mutation of extra_bytes.
        let err2 = counters
            .record_response(ObjectRole::Measurement, WireByteCategory::Extra, 1)
            .unwrap_err();
        assert_eq!(err2.code(), ErrorCode::BudgetExceeded);
        assert_eq!(counters.snapshot().extra_bytes, 0);
    }

    #[test]
    fn cache_layer_accounting_separates_hits_from_intra_scan_reuse_and_zeros_disabled() {
        let admission = CacheAdmission {
            metadata: CacheLayerAdmission::enabled(3),
            coordinate: CacheLayerAdmission::enabled(2),
            index: CacheLayerAdmission::disabled(),
            compressed: CacheLayerAdmission::enabled(0),
            decoded: CacheLayerAdmission {
                enabled: false,
                resident_before: 99, // Must be zeroed when disabled.
            },
        };
        let counters = ExecutionCounters::with_cache_admission(admission);

        // Pre-existing hit + miss + intra-scan reuse on enabled layer.
        counters.record_cache_hit(CacheLayer::Metadata).unwrap();
        counters.record_cache_miss(CacheLayer::Metadata).unwrap();
        counters
            .record_intra_scan_reuse(CacheLayer::Metadata)
            .unwrap();
        counters
            .record_intra_scan_reuse(CacheLayer::Metadata)
            .unwrap();

        // Disabled layers ignore all counts and always report false + zeros.
        counters.record_cache_hit(CacheLayer::Index).unwrap();
        counters.record_cache_miss(CacheLayer::Index).unwrap();
        counters.record_intra_scan_reuse(CacheLayer::Index).unwrap();
        counters.record_cache_hit(CacheLayer::Decoded).unwrap();
        counters.record_cache_miss(CacheLayer::Decoded).unwrap();
        counters
            .record_intra_scan_reuse(CacheLayer::Decoded)
            .unwrap();

        // Double capture is rejected.
        assert_eq!(
            counters
                .capture_cache_admission(CacheLayer::Metadata, CacheLayerAdmission::enabled(1))
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        let snap = counters.snapshot();
        assert!(snap.cache.is_valid());
        assert_eq!(
            snap.cache.metadata,
            CacheLayerStats {
                enabled: true,
                hits: 1,
                misses: 1,
                resident_before: 3,
            }
        );
        assert_eq!(snap.intra_scan_reuses.metadata, 2);
        assert_eq!(snap.cache.index, CacheLayerStats::disabled());
        assert_eq!(snap.intra_scan_reuses.index, 0);
        assert_eq!(snap.cache.decoded, CacheLayerStats::disabled());
        assert_eq!(snap.intra_scan_reuses.decoded, 0);
        assert_eq!(
            snap.cache.coordinate,
            CacheLayerStats {
                enabled: true,
                hits: 0,
                misses: 0,
                resident_before: 2,
            }
        );
    }

    #[test]
    fn clock_first_batch_none_without_batch_and_recorded_once() {
        let manual = Arc::new(ManualClock::new());
        let clock = ExecutionClock::with_source(Arc::clone(&manual) as Arc<dyn SteadyClockSource>);

        manual.advance(Duration::from_millis(40));
        assert_eq!(clock.first_batch_ms(), None);

        let final_elapsed = clock.stop();
        assert!((final_elapsed - 40.0).abs() < 1e-6);
        // Advancing after stop does not change terminal elapsed_ms.
        manual.advance(Duration::from_millis(100));
        assert!((clock.elapsed_ms() - 40.0).abs() < 1e-6);

        let manual2 = Arc::new(ManualClock::new());
        let clock2 = ExecutionClock::with_source(Arc::clone(&manual2) as Arc<dyn SteadyClockSource>);
        manual2.advance(Duration::from_millis(15));
        assert!((clock2.record_first_batch() - 15.0).abs() < 1e-6);
        manual2.advance(Duration::from_millis(50));
        assert!((clock2.record_first_batch() - 15.0).abs() < 1e-6);
        assert_eq!(clock2.first_batch_ms(), Some(15.0));
        assert!((clock2.stop() - 65.0).abs() < 1e-6);
    }

    #[test]
    fn interval_union_coalesces_overlaps_and_computes_bandwidth() {
        let mut union = IntervalUnion::new();
        assert_eq!(union.total_duration(), Duration::ZERO);
        assert_eq!(union.aggregate_bandwidth_bps(1000), None);

        // Zero-duration ignored.
        union
            .record_interval(Duration::from_millis(10), Duration::from_millis(10))
            .unwrap();
        assert!(union.intervals().is_empty());

        // Reversed rejected.
        assert_eq!(
            union
                .record_interval(Duration::from_millis(20), Duration::from_millis(10))
                .unwrap_err()
                .code(),
            ErrorCode::InvalidSelection
        );

        // Overlapping and adjacent intervals coalesce cleanly.
        union
            .record_interval(Duration::from_millis(100), Duration::from_millis(300))
            .unwrap();
        union
            .record_interval(Duration::from_millis(200), Duration::from_millis(500))
            .unwrap();
        union
            .record_interval(Duration::from_millis(500), Duration::from_millis(600))
            .unwrap();
        union
            .record_interval(Duration::from_millis(800), Duration::from_millis(1_000))
            .unwrap();
        // Bridge both disjoint ranges into one.
        union
            .record_interval(Duration::from_millis(550), Duration::from_millis(850))
            .unwrap();

        assert_eq!(
            union.intervals(),
            &[(Duration::from_millis(100), Duration::from_millis(1_000))]
        );
        assert_eq!(union.total_duration(), Duration::from_millis(900));
        let bw = union.aggregate_bandwidth_bps(900_000).unwrap();
        assert!((bw - 1_000_000.0).abs() < 1.0);

        // Test ActiveTransferGuard with ManualClock.
        let manual = Arc::new(ManualClock::new());
        let clock = ExecutionClock::with_source(Arc::clone(&manual) as Arc<dyn SteadyClockSource>);
        {
            let _g = clock.start_transfer();
            manual.advance(Duration::from_millis(250));
        }
        assert_eq!(
            clock.transfer_union().total_duration(),
            Duration::from_millis(250)
        );
        assert!((clock.aggregate_bandwidth_bps(250).unwrap() - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn memory_pool_enforces_budget_tracks_peaks_and_releases_on_drop_and_error() {
        let pool = MemoryPool::new(MemoryBudget::new(1000).unwrap());

        let mut r1 = pool.try_reserve(600, MemoryCategory::InputBuffer).unwrap();
        let r2 = pool.try_reserve(300, MemoryCategory::CodecScratch).unwrap();

        // Over budget returns actionable BudgetExceeded error naming category and bytes.
        let err = pool
            .try_reserve(200, MemoryCategory::DecodedBlock)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::BudgetExceeded);
        assert!(err.message().contains("decoded_block"));
        assert!(err.message().contains("200"));
        assert!(err.message().contains("100"));

        // Overflow returns BudgetExceeded.
        let overflow_err = pool
            .try_reserve(u64::MAX, MemoryCategory::Selection)
            .unwrap_err();
        assert_eq!(overflow_err.code(), ErrorCode::BudgetExceeded);

        // Product overflow returns BudgetExceeded.
        let prod_err = pool
            .try_reserve_product(u64::MAX, 2, MemoryCategory::Directory)
            .unwrap_err();
        assert_eq!(prod_err.code(), ErrorCode::BudgetExceeded);

        // Shrink releases difference immediately while preserving peak.
        r1.shrink(200).unwrap();
        assert_eq!(r1.bytes(), 200);
        assert!(r1.shrink(250).is_err());

        let snap = pool.snapshot();
        assert_eq!(snap.current_bytes, 500);
        assert_eq!(snap.peak_bytes, 900);
        assert_eq!(
            snap.category(MemoryCategory::InputBuffer),
            MemoryCategorySnapshot {
                current_bytes: 200,
                peak_bytes: 600,
            }
        );
        assert_eq!(
            snap.category(MemoryCategory::CodecScratch),
            MemoryCategorySnapshot {
                current_bytes: 300,
                peak_bytes: 300,
            }
        );

        // Grow within budget updates peak.
        r1.try_grow(450).unwrap();
        assert_eq!(pool.snapshot().current_bytes, 950);
        assert_eq!(pool.snapshot().peak_bytes, 950);

        // Failed try_grow leaves reservation unchanged.
        assert_eq!(
            r1.try_grow(100).unwrap_err().code(),
            ErrorCode::BudgetExceeded
        );
        assert_eq!(r1.bytes(), 650);

        // Explicit release and Drop release credits cleanly.
        r2.release();
        assert_eq!(pool.snapshot().current_bytes, 650);
        drop(r1);
        assert_eq!(pool.snapshot().current_bytes, 0);
        assert_eq!(pool.snapshot().peak_bytes, 950);

        // Verify RAII release during simulated error path / early return.
        fn failing_work(pool: &MemoryPool) -> Result<(), ZarrzuelaError> {
            let _hold = pool.try_reserve(400, MemoryCategory::QueuedOutput)?;
            assert_eq!(pool.snapshot().current_bytes, 400);
            Err(ZarrzuelaError::corrupt_data("simulated failure"))
        }
        assert!(failing_work(&pool).is_err());
        assert_eq!(pool.snapshot().current_bytes, 0);
    }

    #[test]
    fn execution_context_lifecycle_versions_and_report_invariants() {
        let manual = Arc::new(ManualClock::new());
        let admission = CacheAdmission {
            metadata: CacheLayerAdmission::enabled(1),
            coordinate: CacheLayerAdmission::disabled(),
            index: CacheLayerAdmission::disabled(),
            compressed: CacheLayerAdmission::disabled(),
            decoded: CacheLayerAdmission::disabled(),
        };
        let ctx = ExecutionContext::with_clock_source(
            42,
            MemoryBudget::DEFAULT,
            Objective::Auto,
            admission,
            Arc::clone(&manual) as Arc<dyn SteadyClockSource>,
        )
        .unwrap();
        ctx.set_max_version_records(2).unwrap();

        assert_eq!(ctx.state(), ExecutionState::Bound);
        assert!(ctx.transition_to(ExecutionState::Complete).is_err());

        ctx.transition_to(ExecutionState::Authorized).unwrap();
        ctx.transition_to(ExecutionState::Planned).unwrap();
        ctx.set_plan_metadata(
            Some("arco-era5".into()),
            Some("partial_blosc".into()),
            r#"{"revision":1}"#,
            "lowest_estimated_ms",
        );

        // Sanitized key deduplication + conflict rejection.
        let v1 = ObservedObjectVersion::present(
            ObjectRole::Metadata,
            Some(512),
            ObjectVersion::gcs_generation("100").unwrap(),
        );
        let v1_conflict = ObservedObjectVersion::present(
            ObjectRole::Metadata,
            Some(512),
            ObjectVersion::gcs_generation("101").unwrap(),
        );
        ctx.record_object_version("2m_temperature/.zarray?X-Goog-Signature=secret", v1.clone())
            .unwrap();
        // Exact duplicate with different query string deduplicates.
        ctx.record_object_version("2m_temperature/.zarray?Signature=other", v1)
            .unwrap();
        assert_eq!(ctx.version_count(), 1);
        assert_eq!(
            ctx.record_object_version("2m_temperature/.zarray", v1_conflict)
                .unwrap_err()
                .code(),
            ErrorCode::SourceChanged
        );

        // Second unique record fits; third exceeds max_records bound.
        let v_local = ObservedObjectVersion::present(
            ObjectRole::Measurement,
            Some(1024),
            ObjectVersion::Local(FileIdentity {
                device: 1,
                inode: 2,
                len: 1024,
                mtime_secs: 10,
                mtime_nanos: 0,
                ctime_secs: 10,
                ctime_nanos: 0,
            }),
        );
        ctx.record_object_version("c/0/0", v_local).unwrap();
        assert_eq!(
            ctx.record_object_version(
                "c/0/1",
                ObservedObjectVersion::fill_absent(ObjectRole::Measurement)
            )
            .unwrap_err()
            .code(),
            ErrorCode::BudgetExceeded
        );

        ctx.transition_to(ExecutionState::Reading).unwrap();
        manual.advance(Duration::from_millis(12));
        ctx.clock().record_first_batch();
        ctx.counters()
            .record_cache_hit(CacheLayer::Metadata)
            .unwrap();
        ctx.counters()
            .record_transfer(
                ObjectRole::Measurement,
                false,
                &[(WireByteCategory::Payload, 4096)],
            )
            .unwrap();
        ctx.counters().record_decode(16_384).unwrap();
        manual.advance(Duration::from_millis(18));
        ctx.transition_to(ExecutionState::Drained).unwrap();

        let report = ctx
            .finalize_report(ExecutionStatus::Complete, None, Some("{}".into()))
            .unwrap();
        assert!(report.validate_invariants().is_ok());
        assert_eq!(report.execution_id, 42);
        assert_eq!(report.status, ExecutionStatus::Complete);
        assert_eq!(report.first_batch_ms, Some(12.0));
        assert_eq!(report.elapsed_ms, 30.0);
        assert_eq!(report.payload_bytes, 4096);
        assert_eq!(report.measurement_wire_bytes, 4096);
        assert_eq!(report.decoded_bytes, 16_384);
        assert_eq!(report.unique_decodes, 1);
        assert!(!report.versions_json.contains("secret"));
        assert!(!report.versions_json.contains("Signature"));
        assert!(report.versions_json.contains("2m_temperature/.zarray"));
        assert!(report.peak_bytes > 0);
        assert_eq!(ctx.state(), ExecutionState::Complete);

        // Zero-row fast path: Planned -> Drained -> Complete with None first_batch_ms.
        let zero_ctx = ExecutionContext::with_clock_source(
            43,
            MemoryBudget::DEFAULT,
            Objective::Bandwidth,
            CacheAdmission::all_disabled(),
            Arc::clone(&manual) as Arc<dyn SteadyClockSource>,
        )
        .unwrap();
        zero_ctx.transition_to(ExecutionState::Authorized).unwrap();
        zero_ctx.transition_to(ExecutionState::Planned).unwrap();
        zero_ctx.transition_to(ExecutionState::Drained).unwrap();
        let zero_report = zero_ctx
            .finalize_report(ExecutionStatus::Complete, None, Some("{}".into()))
            .unwrap();
        assert_eq!(zero_report.first_batch_ms, None);
        assert!(zero_report.validate_invariants().is_ok());

        // Cancellation path rejects manifest export and sets cancelled flag.
        let cancel_ctx = ExecutionContext::new(
            44,
            MemoryBudget::DEFAULT,
            Objective::Auto,
            CacheAdmission::all_disabled(),
        )
        .unwrap();
        cancel_ctx.cancel();
        assert!(cancel_ctx.is_cancelled());
        assert_eq!(cancel_ctx.state(), ExecutionState::Cancelled);
        assert!(
            cancel_ctx
                .finalize_report(
                    ExecutionStatus::Cancelled,
                    Some(ErrorCode::Cancelled),
                    Some("{}".into())
                )
                .is_err()
        );
        let cancelled_report = cancel_ctx
            .finalize_report(ExecutionStatus::Cancelled, Some(ErrorCode::Cancelled), None)
            .unwrap();
        assert!(cancelled_report.validate_invariants().is_ok());
    }
}
