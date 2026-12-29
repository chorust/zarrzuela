//! Frozen bootstrap and principal-isolated per-domain calibration profiles
//! implementing `plan.md#calibration-contract`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::model::{DType, ZarrzuelaError};
use crate::store::identity::{AccessScope, CacheDomainKey, StoreBackend};

/// Bootstrap remote request latency (50.0 ms).
pub const BOOTSTRAP_REMOTE_LATENCY_MS: f64 = 50.0;

/// Bootstrap local request latency (0.1 ms).
pub const BOOTSTRAP_LOCAL_LATENCY_MS: f64 = 0.1;

/// Bootstrap remote aggregate transfer bandwidth (100 MiB/s).
pub const BOOTSTRAP_REMOTE_BANDWIDTH_BPS: f64 = 104_857_600.0;

/// Bootstrap local aggregate transfer bandwidth (1 GiB/s).
pub const BOOTSTRAP_LOCAL_BANDWIDTH_BPS: f64 = 1_073_741_824.0;

/// Bootstrap decode throughput (500 MiB/s).
pub const BOOTSTRAP_DECODE_BPS: f64 = 524_288_000.0;

/// Bootstrap gather throughput (2 GiB/s).
pub const BOOTSTRAP_GATHER_BPS: f64 = 2_147_483_648.0;

/// Number of valid observations required before replacing bootstrap with their arithmetic mean.
pub const CALIBRATION_REPLACE_COUNT: usize = 4;

/// Weight applied to the prior estimate on observations 5+.
pub const CALIBRATION_OLD_WEIGHT: f64 = 0.75;

/// Weight applied to the new observation on observations 5+.
pub const CALIBRATION_NEW_WEIGHT: f64 = 0.25;

/// Origin of a calibration metric exposed in `profile_json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricProvenance {
    Default,
    Measured,
}

/// Qualification flags describing whether an observation may train calibration profiles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SampleFlags {
    pub cache_only: bool,
    pub failed: bool,
    pub throttled: bool,
    pub cancelled: bool,
    pub is_preview: bool,
}

impl SampleFlags {
    #[must_use]
    pub const fn valid_execution() -> Self {
        Self {
            cache_only: false,
            failed: false,
            throttled: false,
            cancelled: false,
            is_preview: false,
        }
    }

    #[must_use]
    pub const fn is_eligible(self) -> bool {
        !self.cache_only && !self.failed && !self.throttled && !self.cancelled && !self.is_preview
    }
}

#[derive(Debug, Clone)]
struct MetricState {
    value: f64,
    provenance: MetricProvenance,
    warmup_samples: Vec<f64>,
    valid_observations: u64,
}

impl MetricState {
    fn bootstrap(value: f64) -> Self {
        Self {
            value,
            provenance: MetricProvenance::Default,
            warmup_samples: Vec::with_capacity(CALIBRATION_REPLACE_COUNT),
            valid_observations: 0,
        }
    }

    fn record(&mut self, sample: f64) -> bool {
        if !sample.is_finite() || sample <= 0.0 {
            return false;
        }
        self.valid_observations = self.valid_observations.saturating_add(1);
        if self.provenance == MetricProvenance::Default {
            self.warmup_samples.push(sample);
            if self.warmup_samples.len() >= CALIBRATION_REPLACE_COUNT {
                let sum: f64 = self.warmup_samples.iter().copied().sum();
                self.value = sum / (self.warmup_samples.len() as f64);
                self.warmup_samples.clear();
                self.provenance = MetricProvenance::Measured;
            }
        } else {
            self.value = CALIBRATION_OLD_WEIGHT * self.value + CALIBRATION_NEW_WEIGHT * sample;
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TransportKey {
    backend: StoreBackend,
    origin: String,
    domain: CacheDomainKey,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CpuKey {
    domain: CacheDomainKey,
    codec_chain: String,
    dtype: DType,
}

#[derive(Debug, Clone)]
struct TransportProfile {
    latency_ms: MetricState,
    bandwidth_bps: MetricState,
}

impl TransportProfile {
    fn bootstrap(backend: StoreBackend) -> Self {
        let (lat, bw) = match backend {
            StoreBackend::Local => (BOOTSTRAP_LOCAL_LATENCY_MS, BOOTSTRAP_LOCAL_BANDWIDTH_BPS),
            StoreBackend::Gcs | StoreBackend::Synthetic => {
                (BOOTSTRAP_REMOTE_LATENCY_MS, BOOTSTRAP_REMOTE_BANDWIDTH_BPS)
            }
        };
        Self {
            latency_ms: MetricState::bootstrap(lat),
            bandwidth_bps: MetricState::bootstrap(bw),
        }
    }
}

#[derive(Debug, Clone)]
struct CpuProfile {
    decode_bps: MetricState,
    gather_bps: MetricState,
}

impl CpuProfile {
    fn bootstrap() -> Self {
        Self {
            decode_bps: MetricState::bootstrap(BOOTSTRAP_DECODE_BPS),
            gather_bps: MetricState::bootstrap(BOOTSTRAP_GATHER_BPS),
        }
    }
}

/// Immutable frozen cost-profile snapshot bound to a single preview or execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostProfileSnapshot {
    pub revision: u64,
    pub latency_ms: f64,
    pub latency_provenance: MetricProvenance,
    pub bandwidth_bps: f64,
    pub bandwidth_provenance: MetricProvenance,
    pub decode_bps: f64,
    pub decode_provenance: MetricProvenance,
    pub gather_bps: f64,
    pub gather_provenance: MetricProvenance,
    pub available_slots: usize,
}

impl CostProfileSnapshot {
    /// Returns the frozen bootstrap snapshot for `backend`.
    #[must_use]
    pub fn bootstrap(backend: StoreBackend, available_slots: usize) -> Self {
        let (latency_ms, bandwidth_bps) = match backend {
            StoreBackend::Local => (BOOTSTRAP_LOCAL_LATENCY_MS, BOOTSTRAP_LOCAL_BANDWIDTH_BPS),
            StoreBackend::Gcs | StoreBackend::Synthetic => {
                (BOOTSTRAP_REMOTE_LATENCY_MS, BOOTSTRAP_REMOTE_BANDWIDTH_BPS)
            }
        };
        Self {
            revision: 0,
            latency_ms,
            latency_provenance: MetricProvenance::Default,
            bandwidth_bps,
            bandwidth_provenance: MetricProvenance::Default,
            decode_bps: BOOTSTRAP_DECODE_BPS,
            decode_provenance: MetricProvenance::Default,
            gather_bps: BOOTSTRAP_GATHER_BPS,
            gather_provenance: MetricProvenance::Default,
            available_slots: available_slots.max(1),
        }
    }

    /// Constructs a fixed snapshot for deterministic tests (test/test-controls only).
    #[cfg(any(test, feature = "test-controls"))]
    #[must_use]
    pub fn fixed(
        revision: u64,
        latency_ms: f64,
        bandwidth_bps: f64,
        decode_bps: f64,
        gather_bps: f64,
        available_slots: usize,
    ) -> Self {
        Self {
            revision,
            latency_ms,
            latency_provenance: MetricProvenance::Measured,
            bandwidth_bps,
            bandwidth_provenance: MetricProvenance::Measured,
            decode_bps,
            decode_provenance: MetricProvenance::Measured,
            gather_bps,
            gather_provenance: MetricProvenance::Measured,
            available_slots: available_slots.max(1),
        }
    }

    /// Estimates one dependent transfer phase in milliseconds:
    /// `ceil(requests / available_slots) * latency_ms + (wire_bytes / bandwidth_bps) * 1000`.
    #[must_use]
    pub fn estimate_phase_ms(&self, requests: u64, wire_bytes: u64) -> f64 {
        let slots = self.available_slots.max(1) as u64;
        let waves = if requests == 0 {
            0
        } else {
            requests.div_ceil(slots)
        };
        let latency_part = (waves as f64) * self.latency_ms;
        let transfer_part = (wire_bytes as f64 / self.bandwidth_bps) * 1000.0;
        latency_part + transfer_part
    }

    /// Estimates decode time in milliseconds.
    #[must_use]
    pub fn estimate_decode_ms(&self, decoded_bytes: u64) -> f64 {
        (decoded_bytes as f64 / self.decode_bps) * 1000.0
    }

    /// Estimates gather time in milliseconds.
    #[must_use]
    pub fn estimate_gather_ms(&self, gathered_bytes: u64) -> f64 {
        (gathered_bytes as f64 / self.gather_bps) * 1000.0
    }

    /// Serializes this profile snapshot for `profile_json` in `zarrzuela_plan` / `zarrzuela_reports()`.
    pub fn to_json(&self) -> Result<String, ZarrzuelaError> {
        serde_json::to_string(self).map_err(|e| {
            ZarrzuelaError::invalid_selection(format!("failed to serialize profile_json: {e}"))
        })
    }
}

#[derive(Debug, Default)]
struct RegistryInner {
    revision: u64,
    transport: HashMap<TransportKey, TransportProfile>,
    cpu: HashMap<CpuKey, CpuProfile>,
    #[cfg(any(test, feature = "test-controls"))]
    fixed_override: Option<CostProfileSnapshot>,
}

/// Thread-safe per-database calibration registry strictly isolated by authorization domain.
#[derive(Clone, Default)]
pub struct ProfileRegistry {
    inner: Arc<Mutex<RegistryInner>>,
}

impl std::fmt::Debug for ProfileRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("ProfileRegistry")
            .field("revision", &inner.revision)
            .field("transport_profiles", &inner.transport.len())
            .field("cpu_profiles", &inner.cpu.len())
            .finish()
    }
}

impl ProfileRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Injects a fixed snapshot override returned by all `snapshot` calls (test/test-controls only).
    #[cfg(any(test, feature = "test-controls"))]
    pub fn set_fixed_override(&self, snapshot: Option<CostProfileSnapshot>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.fixed_override = snapshot;
    }

    /// Returns one immutable frozen profile snapshot for a preview or execution.
    /// Unverified private scopes always receive bootstrap defaults and never read shared profiles.
    #[must_use]
    pub fn snapshot(
        &self,
        scope: &AccessScope,
        codec_chain: &str,
        dtype: DType,
        available_slots: usize,
    ) -> CostProfileSnapshot {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::snapshot_locked(&inner, scope, codec_chain, dtype, available_slots)
    }

    /// Freeze every candidate at one revision. Never hold the registry lock during
    /// metadata I/O, selection planning or strategy estimation.
    pub(super) fn snapshot_many<'a>(
        &self,
        keys: impl Iterator<Item = (&'a AccessScope, &'a str, DType, usize)>,
    ) -> Vec<CostProfileSnapshot> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.map(|(scope, codec, dtype, slots)| {
            Self::snapshot_locked(&inner, scope, codec, dtype, slots)
        })
        .collect()
    }

    fn snapshot_locked(
        inner: &RegistryInner,
        scope: &AccessScope,
        codec_chain: &str,
        dtype: DType,
        available_slots: usize,
    ) -> CostProfileSnapshot {
        #[cfg(any(test, feature = "test-controls"))]
        if let Some(fixed) = &inner.fixed_override {
            let mut out = fixed.clone();
            out.available_slots = available_slots.max(1);
            return out;
        }

        let Some(domain) = scope.cache_domain_key() else {
            return CostProfileSnapshot::bootstrap(scope.backend(), available_slots);
        };

        let t_key = TransportKey {
            backend: scope.backend(),
            origin: scope.origin().to_owned(),
            domain: domain.clone(),
        };
        let c_key = CpuKey {
            domain,
            codec_chain: codec_chain.to_owned(),
            dtype,
        };

        let default_t = TransportProfile::bootstrap(scope.backend());
        let t = inner.transport.get(&t_key).unwrap_or(&default_t);
        let default_c = CpuProfile::bootstrap();
        let c = inner.cpu.get(&c_key).unwrap_or(&default_c);

        CostProfileSnapshot {
            revision: inner.revision,
            latency_ms: t.latency_ms.value,
            latency_provenance: t.latency_ms.provenance,
            bandwidth_bps: t.bandwidth_bps.value,
            bandwidth_provenance: t.bandwidth_bps.provenance,
            decode_bps: c.decode_bps.value,
            decode_provenance: c.decode_bps.provenance,
            gather_bps: c.gather_bps.value,
            gather_provenance: c.gather_bps.provenance,
            available_slots: available_slots.max(1),
        }
    }

    /// Records transport observations (`ttfb_ms`, `aggregate_bandwidth_bps`) after a completed
    /// execution. Ignores previews, unverified scopes, zero/non-finite samples, cache-only,
    /// failed, throttled, and cancelled samples.
    pub fn record_transport_sample(
        &self,
        scope: &AccessScope,
        ttfb_ms: Option<f64>,
        aggregate_bandwidth_bps: Option<f64>,
        flags: SampleFlags,
    ) -> bool {
        if !flags.is_eligible() {
            return false;
        }
        let Some(domain) = scope.cache_domain_key() else {
            return false;
        };
        let t_key = TransportKey {
            backend: scope.backend(),
            origin: scope.origin().to_owned(),
            domain,
        };
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let profile = inner
            .transport
            .entry(t_key)
            .or_insert_with(|| TransportProfile::bootstrap(scope.backend()));
        let mut updated = false;
        if let Some(lat) = ttfb_ms {
            updated |= profile.latency_ms.record(lat);
        }
        if let Some(bw) = aggregate_bandwidth_bps {
            updated |= profile.bandwidth_bps.record(bw);
        }
        if updated {
            inner.revision = inner.revision.saturating_add(1);
        }
        updated
    }

    /// Records CPU observations (`decoded_bytes / decode_secs`, `output_bytes / gather_secs`)
    /// after a completed execution.
    pub fn record_cpu_sample(
        &self,
        scope: &AccessScope,
        codec_chain: &str,
        dtype: DType,
        decode_bps: Option<f64>,
        gather_bps: Option<f64>,
        flags: SampleFlags,
    ) -> bool {
        if !flags.is_eligible() {
            return false;
        }
        let Some(domain) = scope.cache_domain_key() else {
            return false;
        };
        let c_key = CpuKey {
            domain,
            codec_chain: codec_chain.to_owned(),
            dtype,
        };
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let profile = inner
            .cpu
            .entry(c_key)
            .or_insert_with(CpuProfile::bootstrap);
        let mut updated = false;
        if let Some(d) = decode_bps {
            updated |= profile.decode_bps.record(d);
        }
        if let Some(g) = gather_bps {
            updated |= profile.gather_bps.record(g);
        }
        if updated {
            inner.revision = inner.revision.saturating_add(1);
        }
        updated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::identity::{BillingContext, PrincipalScope};

    fn alice_scope() -> AccessScope {
        AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "alice",
            BillingContext::None,
        )
        .unwrap()
    }

    fn bob_scope() -> AccessScope {
        AccessScope::verified_private(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            "google-adc",
            "bob",
            BillingContext::None,
        )
        .unwrap()
    }

    #[test]
    fn bootstrap_constants_and_latency_contrast_math() {
        let remote = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        assert_eq!(remote.latency_ms, 50.0);
        assert_eq!(remote.bandwidth_bps, 104_857_600.0);
        assert_eq!(remote.decode_bps, 524_288_000.0);
        assert_eq!(remote.gather_bps, 2_147_483_648.0);
        assert_eq!(remote.latency_provenance, MetricProvenance::Default);

        let local = CostProfileSnapshot::bootstrap(StoreBackend::Local, 4);
        assert_eq!(local.latency_ms, 0.1);
        assert_eq!(local.bandwidth_bps, 1_073_741_824.0);

        // Quickstart fixed latency contrast (1 x 2 MiB vs 2 sequential x 128 KiB at 100 MiB/s).
        let p50 = CostProfileSnapshot::fixed(1, 50.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let whole_50 = p50.estimate_phase_ms(1, 2 * 1024 * 1024);
        let partial_50 = p50.estimate_phase_ms(2, 256 * 1024);
        assert!((whole_50 - 70.0).abs() < 1e-6);
        assert!((partial_50 - 102.5).abs() < 1e-6);

        let p1 = CostProfileSnapshot::fixed(2, 1.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let whole_1 = p1.estimate_phase_ms(1, 2 * 1024 * 1024);
        let partial_1 = p1.estimate_phase_ms(2, 256 * 1024);
        assert!((whole_1 - 21.0).abs() < 1e-6);
        assert!((partial_1 - 4.5).abs() < 1e-6);
    }

    #[test]
    fn fourth_observation_replaces_bootstrap_and_fifth_applies_ema() {
        let reg = ProfileRegistry::new();
        let alice = alice_scope();
        let ok = SampleFlags::valid_execution();

        // Observations 1..=3 keep bootstrap value and Default provenance.
        for lat in [10.0, 20.0, 30.0] {
            assert!(reg.record_transport_sample(&alice, Some(lat), None, ok));
            let s = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
            assert_eq!(s.latency_ms, BOOTSTRAP_REMOTE_LATENCY_MS);
            assert_eq!(s.latency_provenance, MetricProvenance::Default);
        }

        // 4th valid observation replaces bootstrap with exact arithmetic mean (10+20+30+40)/4 = 25.0.
        assert!(reg.record_transport_sample(&alice, Some(40.0), None, ok));
        let s4 = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
        assert_eq!(s4.latency_ms, 25.0);
        assert_eq!(s4.latency_provenance, MetricProvenance::Measured);

        // 5th valid observation applies 0.75 * 25.0 + 0.25 * 65.0 = 35.0.
        assert!(reg.record_transport_sample(&alice, Some(65.0), None, ok));
        let s5 = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
        assert!((s5.latency_ms - 35.0).abs() < 1e-9);
        assert_eq!(s5.latency_provenance, MetricProvenance::Measured);

        // JSON serialization round-trips cleanly.
        let json = s5.to_json().unwrap();
        let decoded: CostProfileSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, s5);
    }

    #[test]
    fn ignores_invalid_preview_cache_failed_throttled_cancelled_and_isolates_principals() {
        let reg = ProfileRegistry::new();
        let alice = alice_scope();
        let bob = bob_scope();
        let unverified = AccessScope::new(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            PrincipalScope::UnverifiedPrivate,
            BillingContext::None,
            0,
            0,
        )
        .unwrap();

        let bad_flags = [
            SampleFlags {
                is_preview: true,
                ..SampleFlags::valid_execution()
            },
            SampleFlags {
                cache_only: true,
                ..SampleFlags::valid_execution()
            },
            SampleFlags {
                failed: true,
                ..SampleFlags::valid_execution()
            },
            SampleFlags {
                throttled: true,
                ..SampleFlags::valid_execution()
            },
            SampleFlags {
                cancelled: true,
                ..SampleFlags::valid_execution()
            },
        ];
        for f in bad_flags {
            assert!(!reg.record_transport_sample(&alice, Some(5.0), Some(1.0), f));
            assert!(!reg.record_cpu_sample(&alice, "blosc-lz4", DType::Float32, Some(1.0), Some(1.0), f));
        }

        // Zero / negative / NaN samples ignored.
        let ok = SampleFlags::valid_execution();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(!reg.record_transport_sample(&alice, Some(bad), None, ok));
        }

        // Unverified private never trains shared state.
        for _ in 0..5 {
            assert!(!reg.record_transport_sample(&unverified, Some(1.0), Some(1.0), ok));
        }

        // Train Alice to Measured; Bob must stay on Default bootstrap!
        for _ in 0..4 {
            assert!(reg.record_transport_sample(&alice, Some(12.0), Some(200.0), ok));
            assert!(reg.record_cpu_sample(&alice, "blosc-lz4", DType::Float32, Some(900.0), None, ok));
        }
        let sa = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 4);
        let sb = reg.snapshot(&bob, "blosc-lz4", DType::Float32, 4);
        assert_eq!(sa.latency_provenance, MetricProvenance::Measured);
        assert_eq!(sa.decode_provenance, MetricProvenance::Measured);
        assert_eq!(sb.latency_provenance, MetricProvenance::Default);
        assert_eq!(sb.decode_provenance, MetricProvenance::Default);
        assert_eq!(sb.latency_ms, BOOTSTRAP_REMOTE_LATENCY_MS);
        // Different codec chain stays on Default even for Alice.
        let sa_zstd = reg.snapshot(&alice, "zstd", DType::Float32, 4);
        assert_eq!(sa_zstd.decode_provenance, MetricProvenance::Default);
    }
}
