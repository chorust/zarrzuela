//! T044 calibration & cost-ranking integration tests implementing
//! `plan.md#calibration-contract`, quickstart fixed-latency contrasts, and opposite
//! equivalent-layout winners from `build/fixtures/layouts/layouts_truth.json`.

use std::cmp::Ordering;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

use zarrzuela_core::model::{DType, Objective};
use zarrzuela_core::planner::cost::{
    PhaseWork, RankingDecision, ReadStrategy, StrategyInput, compare_strategies,
    estimate_strategy, rank_asset_winners, select_best_strategy_for_asset, should_merge_ranges,
};
use zarrzuela_core::planner::profile::{
    BOOTSTRAP_DECODE_BPS, BOOTSTRAP_GATHER_BPS, BOOTSTRAP_LOCAL_BANDWIDTH_BPS,
    BOOTSTRAP_LOCAL_LATENCY_MS, BOOTSTRAP_REMOTE_BANDWIDTH_BPS, BOOTSTRAP_REMOTE_LATENCY_MS,
    CostProfileSnapshot, MetricProvenance, ProfileRegistry, SampleFlags,
};
use zarrzuela_core::runtime::IntervalUnion;
use zarrzuela_core::store::identity::{AccessScope, BillingContext, PrincipalScope, StoreBackend};

fn fixed_snapshot(latency_ms: f64, bandwidth_bps: f64, slots: usize) -> CostProfileSnapshot {
    CostProfileSnapshot {
        revision: 1,
        latency_ms,
        latency_provenance: MetricProvenance::Measured,
        bandwidth_bps,
        bandwidth_provenance: MetricProvenance::Measured,
        decode_bps: BOOTSTRAP_DECODE_BPS,
        decode_provenance: MetricProvenance::Measured,
        gather_bps: BOOTSTRAP_GATHER_BPS,
        gather_provenance: MetricProvenance::Measured,
        available_slots: slots.max(1),
    }
}

fn load_layouts_truth() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("build/fixtures/layouts/layouts_truth.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn verified_scope(origin: &str, principal_id: &str) -> AccessScope {
    AccessScope::verified_private(
        StoreBackend::Gcs,
        origin,
        "google-adc",
        principal_id,
        BillingContext::None,
    )
    .unwrap()
}

#[test]
fn cold_bootstrap_fourth_observation_and_ema_smoothing_transport_and_cpu() {
    let reg = ProfileRegistry::new();
    let alice = verified_scope("https://storage.googleapis.com", "alice");
    let ok = SampleFlags::valid_execution();

    // Verify exact frozen bootstrap defaults (remote + local) and slots floor of 1.
    let remote = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 0);
    assert_eq!(remote.revision, 0);
    assert_eq!(remote.available_slots, 1);
    assert_eq!(remote.latency_ms, BOOTSTRAP_REMOTE_LATENCY_MS);
    assert_eq!(remote.bandwidth_bps, BOOTSTRAP_REMOTE_BANDWIDTH_BPS);
    assert_eq!(remote.decode_bps, BOOTSTRAP_DECODE_BPS);
    assert_eq!(remote.gather_bps, BOOTSTRAP_GATHER_BPS);
    assert_eq!(remote.latency_provenance, MetricProvenance::Default);
    assert_eq!(remote.bandwidth_provenance, MetricProvenance::Default);
    assert_eq!(remote.decode_provenance, MetricProvenance::Default);
    assert_eq!(remote.gather_provenance, MetricProvenance::Default);

    let local_scope =
        AccessScope::public(StoreBackend::Local, "/tmp/store", BillingContext::None).unwrap();
    let local = reg.snapshot(&local_scope, "bytes", DType::Float32, 4);
    assert_eq!(local.latency_ms, BOOTSTRAP_LOCAL_LATENCY_MS);
    assert_eq!(local.bandwidth_bps, BOOTSTRAP_LOCAL_BANDWIDTH_BPS);
    assert_eq!(local.decode_bps, BOOTSTRAP_DECODE_BPS);
    assert_eq!(local.gather_bps, BOOTSTRAP_GATHER_BPS);
    assert_eq!(local.latency_provenance, MetricProvenance::Default);
    assert_eq!(local.available_slots, 4);

    // Observations 1..=3 keep bootstrap value & Default provenance for transport and CPU.
    for (lat, bw, dec, gat) in [
        (10.0, 100.0, 1_000.0, 2_000.0),
        (20.0, 200.0, 2_000.0, 4_000.0),
        (30.0, 300.0, 3_000.0, 6_000.0),
    ] {
        assert!(reg.record_transport_sample(&alice, Some(lat), Some(bw), ok));
        assert!(reg.record_cpu_sample(&alice, "blosc-lz4", DType::Float32, Some(dec), Some(gat), ok));
        let snap = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
        assert_eq!(snap.latency_ms, BOOTSTRAP_REMOTE_LATENCY_MS);
        assert_eq!(snap.bandwidth_bps, BOOTSTRAP_REMOTE_BANDWIDTH_BPS);
        assert_eq!(snap.decode_bps, BOOTSTRAP_DECODE_BPS);
        assert_eq!(snap.gather_bps, BOOTSTRAP_GATHER_BPS);
        assert_eq!(snap.latency_provenance, MetricProvenance::Default);
        assert_eq!(snap.bandwidth_provenance, MetricProvenance::Default);
        assert_eq!(snap.decode_provenance, MetricProvenance::Default);
        assert_eq!(snap.gather_provenance, MetricProvenance::Default);
    }

    // 4th valid observation replaces bootstrap with exact arithmetic mean.
    assert!(reg.record_transport_sample(&alice, Some(40.0), Some(400.0), ok));
    assert!(reg.record_cpu_sample(
        &alice,
        "blosc-lz4",
        DType::Float32,
        Some(4_000.0),
        Some(8_000.0),
        ok
    ));
    let s4 = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
    assert!((s4.latency_ms - 25.0).abs() < 1e-9);
    assert!((s4.bandwidth_bps - 250.0).abs() < 1e-9);
    assert!((s4.decode_bps - 2_500.0).abs() < 1e-9);
    assert!((s4.gather_bps - 5_000.0).abs() < 1e-9);
    assert_eq!(s4.latency_provenance, MetricProvenance::Measured);
    assert_eq!(s4.bandwidth_provenance, MetricProvenance::Measured);
    assert_eq!(s4.decode_provenance, MetricProvenance::Measured);
    assert_eq!(s4.gather_provenance, MetricProvenance::Measured);
    assert!(s4.revision > remote.revision);

    // 5th valid observation applies 0.75 * prev + 0.25 * sample.
    assert!(reg.record_transport_sample(&alice, Some(65.0), Some(650.0), ok));
    assert!(reg.record_cpu_sample(
        &alice,
        "blosc-lz4",
        DType::Float32,
        Some(6_500.0),
        Some(13_000.0),
        ok
    ));
    let s5 = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
    assert!((s5.latency_ms - 35.0).abs() < 1e-9);
    assert!((s5.bandwidth_bps - 350.0).abs() < 1e-9);
    assert!((s5.decode_bps - 3_500.0).abs() < 1e-9);
    assert!((s5.gather_bps - 7_000.0).abs() < 1e-9);

    // Earlier frozen snapshot remains completely immutable after later updates.
    assert!((s4.latency_ms - 25.0).abs() < 1e-9);
    assert!((s4.decode_bps - 2_500.0).abs() < 1e-9);
    assert!(s5.revision > s4.revision);

    // JSON provenance round-trip preserves exact fields.
    let json_text = s5.to_json().unwrap();
    let parsed: CostProfileSnapshot = serde_json::from_str(&json_text).unwrap();
    assert_eq!(parsed, s5);
}

#[test]
fn invalid_samples_preview_immutability_and_full_domain_isolation() {
    let reg = ProfileRegistry::new();
    let alice = verified_scope("https://storage.googleapis.com", "alice");
    let bob = verified_scope("https://storage.googleapis.com", "bob");
    let alice_other_origin = verified_scope("https://other.googleapis.com", "alice");
    let public_gcs = AccessScope::public(
        StoreBackend::Gcs,
        "https://storage.googleapis.com",
        BillingContext::None,
    )
    .unwrap();
    let alice_local = AccessScope::verified_private(
        StoreBackend::Local,
        "https://storage.googleapis.com",
        "google-adc",
        "alice",
        BillingContext::None,
    )
    .unwrap();
    let alice_req_pays = AccessScope::verified_private(
        StoreBackend::Gcs,
        "https://storage.googleapis.com",
        "google-adc",
        "alice",
        BillingContext::requester_pays("proj-123").unwrap(),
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

    let before = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);

    // Preview, cache-only, failed, throttled, and cancelled samples never train.
    for flag in [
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
    ] {
        assert!(!reg.record_transport_sample(&alice, Some(5.0), Some(5.0), flag));
        assert!(!reg.record_cpu_sample(
            &alice,
            "blosc-lz4",
            DType::Float32,
            Some(5.0),
            Some(5.0),
            flag
        ));
    }

    // Zero-duration / zero, negative, NaN, and infinite samples are ignored.
    let ok = SampleFlags::valid_execution();
    for bad in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!reg.record_transport_sample(&alice, Some(bad), Some(bad), ok));
        assert!(!reg.record_cpu_sample(
            &alice,
            "blosc-lz4",
            DType::Float32,
            Some(bad),
            Some(bad),
            ok
        ));
    }

    // Zero-duration IntervalUnion produces no bandwidth sample (None).
    let mut zero_union = IntervalUnion::new();
    zero_union
        .record_interval(Duration::from_millis(50), Duration::from_millis(50))
        .unwrap();
    assert_eq!(zero_union.aggregate_bandwidth_bps(4096), None);
    assert!(!reg.record_transport_sample(
        &alice,
        None,
        zero_union.aggregate_bandwidth_bps(4096),
        ok
    ));

    let after_invalid = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
    assert_eq!(before, after_invalid);

    // Train Alice (transport + CPU); verify every other dimension stays isolated.
    for _ in 0..4 {
        assert!(reg.record_transport_sample(&alice, Some(15.0), Some(500.0), ok));
        assert!(reg.record_cpu_sample(
            &alice,
            "blosc-lz4",
            DType::Float32,
            Some(900.0),
            Some(1800.0),
            ok
        ));
        assert!(!reg.record_transport_sample(&unverified, Some(1.0), Some(1.0), ok));
        assert!(!reg.record_cpu_sample(
            &unverified,
            "blosc-lz4",
            DType::Float32,
            Some(1.0),
            Some(1.0),
            ok
        ));
    }

    let sa = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
    assert_eq!(sa.latency_provenance, MetricProvenance::Measured);
    assert_eq!(sa.bandwidth_provenance, MetricProvenance::Measured);
    assert_eq!(sa.decode_provenance, MetricProvenance::Measured);
    assert_eq!(sa.gather_provenance, MetricProvenance::Measured);

    // Different principal, origin, backend, billing context, public scope, and unverified private.
    for isolated in [
        &bob,
        &alice_other_origin,
        &public_gcs,
        &alice_local,
        &alice_req_pays,
        &unverified,
    ] {
        let snap = reg.snapshot(isolated, "blosc-lz4", DType::Float32, 8);
        assert_eq!(snap.latency_provenance, MetricProvenance::Default);
        assert_eq!(snap.bandwidth_provenance, MetricProvenance::Default);
        assert_eq!(snap.decode_provenance, MetricProvenance::Default);
        assert_eq!(snap.gather_provenance, MetricProvenance::Default);
    }

    // Same principal, different codec chain or dtype stays on Default CPU profile.
    let diff_codec = reg.snapshot(&alice, "zstd", DType::Float32, 8);
    assert_eq!(diff_codec.latency_provenance, MetricProvenance::Measured);
    assert_eq!(diff_codec.decode_provenance, MetricProvenance::Default);
    assert_eq!(diff_codec.gather_provenance, MetricProvenance::Default);

    let diff_dtype = reg.snapshot(&alice, "blosc-lz4", DType::Float64, 8);
    assert_eq!(diff_dtype.latency_provenance, MetricProvenance::Measured);
    assert_eq!(diff_dtype.decode_provenance, MetricProvenance::Default);
    assert_eq!(diff_dtype.gather_provenance, MetricProvenance::Default);
}

#[test]
fn interval_union_coalesces_overlapping_transfers_for_aggregate_bandwidth() {
    let mut union = IntervalUnion::new();
    // Two overlapping transfers: [0, 100ms] and [50ms, 150ms] -> union is 150ms, NOT 200ms.
    union
        .record_interval(Duration::from_millis(0), Duration::from_millis(100))
        .unwrap();
    union
        .record_interval(Duration::from_millis(50), Duration::from_millis(150))
        .unwrap();
    // Adjacent interval [150ms, 200ms] -> coalesced into [0, 200ms].
    union
        .record_interval(Duration::from_millis(150), Duration::from_millis(200))
        .unwrap();
    // Disjoint interval [300ms, 500ms] -> total union = 400ms.
    union
        .record_interval(Duration::from_millis(300), Duration::from_millis(500))
        .unwrap();

    assert_eq!(union.intervals().len(), 2);
    assert_eq!(union.total_duration(), Duration::from_millis(400));
    let bw = union.aggregate_bandwidth_bps(400_000).unwrap();
    assert!((bw - 1_000_000.0).abs() < 1e-6);

    // Reversed interval rejected.
    assert!(
        union
            .record_interval(Duration::from_millis(200), Duration::from_millis(100))
            .is_err()
    );
}

#[test]
fn quickstart_fixed_latency_contrast_flips_auto_while_bandwidth_keeps_partial() {
    let truth = load_layouts_truth();
    let ex = &truth["latency_examples"];
    let bw = ex["bandwidth_bytes_per_sec"].as_f64().unwrap();
    let whole_bytes = ex["whole_bytes"].as_u64().unwrap();
    let partial_bytes = ex["partial_bytes"].as_u64().unwrap();

    for (lat_ms, key) in [(50.0, "at_50ms_latency"), (1.0, "at_1ms_latency")] {
        let snap = fixed_snapshot(lat_ms, bw, 1);
        let whole = estimate_strategy(
            Objective::Auto,
            &snap,
            &StrategyInput {
                asset_id: "era5".into(),
                strategy: ReadStrategy::FullRead,
                phases: vec![PhaseWork::known(1, whole_bytes)],
                decoded_bytes: Some(0),
                gathered_bytes: Some(0),
                peak_bytes: Some(whole_bytes),
                memory_budget_bytes: 268_435_456,
                full_coverage: false,
                partial_addressable: true,
                preview_requests: 0,
                preview_bytes: 0,
            },
        );
        // Two sequential dependent reads (1 request per phase).
        let partial = estimate_strategy(
            Objective::Auto,
            &snap,
            &StrategyInput {
                asset_id: "era5".into(),
                strategy: ReadStrategy::ExactRanges,
                phases: vec![
                    PhaseWork::known(1, partial_bytes / 2),
                    PhaseWork::known(1, partial_bytes / 2),
                ],
                decoded_bytes: Some(0),
                gathered_bytes: Some(0),
                peak_bytes: Some(partial_bytes),
                memory_budget_bytes: 268_435_456,
                full_coverage: false,
                partial_addressable: true,
                preview_requests: 0,
                preview_bytes: 0,
            },
        );

        let exp_whole_ms = ex[key]["whole_ms"].as_f64().unwrap();
        let exp_partial_ms = ex[key]["partial_ms"].as_f64().unwrap();
        assert!((whole.estimated_ms.unwrap() - exp_whole_ms).abs() < 1e-6);
        assert!((partial.estimated_ms.unwrap() - exp_partial_ms).abs() < 1e-6);

        let auto_win =
            select_best_strategy_for_asset(Objective::Auto, &[whole.clone(), partial.clone()])
                .unwrap();
        let bw_win = select_best_strategy_for_asset(Objective::Bandwidth, &[whole, partial]).unwrap();
        let exp_auto = match ex[key]["auto_winner"].as_str().unwrap() {
            "whole" => ReadStrategy::FullRead,
            "partial" => ReadStrategy::ExactRanges,
            other => panic!("unexpected winner {other}"),
        };
        assert_eq!(auto_win.strategy, exp_auto);
        assert_eq!(bw_win.strategy, ReadStrategy::ExactRanges);
    }

    // Verify range merge rule under both objectives.
    let p50 = fixed_snapshot(50.0, bw, 1);
    let p1 = fixed_snapshot(1.0, bw, 1);
    assert!(should_merge_ranges(Objective::Bandwidth, &p50, 2, 1024, 1, 1024));
    assert!(!should_merge_ranges(
        Objective::Bandwidth,
        &p50,
        2,
        1024,
        1,
        1024 + 1024 * 1024
    ));
    assert!(should_merge_ranges(
        Objective::Auto,
        &p50,
        2,
        1024,
        1,
        1024 + 1024 * 1024
    ));
    assert!(!should_merge_ranges(
        Objective::Auto,
        &p1,
        2,
        1024,
        1,
        1024 + 1024 * 1024
    ));
}

#[test]
fn opposite_layout_winners_unknown_cost_fallback_and_tie_breaking() {
    let truth = load_layouts_truth();
    let snap = fixed_snapshot(50.0, BOOTSTRAP_REMOTE_BANDWIDTH_BPS, 8);

    // Workload 1: 8,736h point -> temporal wins regardless of catalog order.
    let w_pt = &truth["workloads"]["point_8736h"];
    let temporal_pt = estimate_strategy(
        Objective::Auto,
        &snap,
        &StrategyInput {
            asset_id: "temporal".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(
                w_pt["temporal_chunks_touched"].as_u64().unwrap(),
                w_pt["temporal_wire_bytes"].as_u64().unwrap(),
            )],
            decoded_bytes: Some(w_pt["temporal_wire_bytes"].as_u64().unwrap()),
            gathered_bytes: Some(35_000),
            peak_bytes: Some(1_000_000),
            memory_budget_bytes: 268_435_456,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 1,
            preview_bytes: 512,
        },
    );
    let spatial_pt = estimate_strategy(
        Objective::Auto,
        &snap,
        &StrategyInput {
            asset_id: "spatial".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(
                w_pt["spatial_chunks_touched"].as_u64().unwrap(),
                w_pt["spatial_wire_bytes"].as_u64().unwrap(),
            )],
            decoded_bytes: Some(w_pt["spatial_wire_bytes"].as_u64().unwrap()),
            gathered_bytes: Some(35_000),
            peak_bytes: Some(1_000_000),
            memory_budget_bytes: 268_435_456,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 1,
            preview_bytes: 512,
        },
    );
    for list in [
        [temporal_pt.clone(), spatial_pt.clone()],
        [spatial_pt, temporal_pt],
    ] {
        assert_eq!(
            rank_asset_winners(Objective::Auto, &list, None, false),
            RankingDecision::Selected {
                asset_id: w_pt["expected_winner"].as_str().unwrap().into(),
                strategy: ReadStrategy::FullRead,
                uncertain: false,
                decision_reason: "lowest_estimated_ms".into(),
            }
        );
    }

    // Workload 2: 1h global map -> spatial wins.
    let w_map = &truth["workloads"]["global_map_1h"];
    let temporal_map = estimate_strategy(
        Objective::Auto,
        &snap,
        &StrategyInput {
            asset_id: "temporal".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(
                w_map["temporal_chunks_touched"].as_u64().unwrap(),
                w_map["temporal_wire_bytes"].as_u64().unwrap(),
            )],
            decoded_bytes: Some(w_map["temporal_wire_bytes"].as_u64().unwrap()),
            gathered_bytes: Some(2_592),
            peak_bytes: Some(1_000_000),
            memory_budget_bytes: 268_435_456,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 1,
            preview_bytes: 512,
        },
    );
    let spatial_map = estimate_strategy(
        Objective::Auto,
        &snap,
        &StrategyInput {
            asset_id: "spatial".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(
                w_map["spatial_chunks_touched"].as_u64().unwrap(),
                w_map["spatial_wire_bytes"].as_u64().unwrap(),
            )],
            decoded_bytes: Some(w_map["spatial_wire_bytes"].as_u64().unwrap()),
            gathered_bytes: Some(2_592),
            peak_bytes: Some(1_000_000),
            memory_budget_bytes: 268_435_456,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 1,
            preview_bytes: 512,
        },
    );
    assert_eq!(
        rank_asset_winners(Objective::Auto, &[temporal_map, spatial_map], None, false),
        RankingDecision::Selected {
            asset_id: w_map["expected_winner"].as_str().unwrap().into(),
            strategy: ReadStrategy::FullRead,
            uncertain: false,
            decision_reason: "lowest_estimated_ms".into(),
        }
    );

    // Unknown cost never treated as zero; secondary unknown ignored under Bandwidth.
    let unknown_cpu = estimate_strategy(
        Objective::Bandwidth,
        &snap,
        &StrategyInput {
            asset_id: "alpha".into(),
            strategy: ReadStrategy::ExactRanges,
            phases: vec![PhaseWork::known(2, 1024)],
            decoded_bytes: None,
            gathered_bytes: None,
            peak_bytes: Some(100),
            memory_budget_bytes: 1000,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    let known_beta = estimate_strategy(
        Objective::Bandwidth,
        &snap,
        &StrategyInput {
            asset_id: "beta".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(1, 2048)],
            decoded_bytes: Some(2048),
            gathered_bytes: Some(2048),
            peak_bytes: Some(100),
            memory_budget_bytes: 1000,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    assert_eq!(unknown_cpu.estimated_ms, None);
    assert!(!unknown_cpu.uncertain);
    assert_eq!(
        rank_asset_winners(Objective::Bandwidth, &[known_beta.clone(), unknown_cpu.clone()], None, false),
        RankingDecision::Selected {
            asset_id: "alpha".into(),
            strategy: ReadStrategy::ExactRanges,
            uncertain: false,
            decision_reason: "lowest_wire_bytes".into(),
        }
    );
    assert_eq!(
        rank_asset_winners(Objective::Auto, &[known_beta.clone(), unknown_cpu.clone()], None, false),
        RankingDecision::PinRequired {
            decision_reason: "pin_required".into(),
        }
    );
    assert_eq!(
        rank_asset_winners(
            Objective::Auto,
            &[known_beta, unknown_cpu],
            Some("beta"),
            false
        ),
        RankingDecision::PrimaryFallback {
            asset_id: "beta".into(),
            strategy: ReadStrategy::FullRead,
            decision_reason: "primary_fallback".into(),
        }
    );

    // Budget infeasibility rejected.
    let over_budget = estimate_strategy(
        Objective::Auto,
        &snap,
        &StrategyInput {
            asset_id: "alpha".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(1, 512)],
            decoded_bytes: Some(512),
            gathered_bytes: Some(512),
            peak_bytes: Some(2000),
            memory_budget_bytes: 1000,
            full_coverage: true,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    assert!(!over_budget.feasible);
    assert_eq!(over_budget.reason, "budget_exceeded");

    // Deterministic tie-breakers: ascending asset_id, then wire_bytes, requests, strategy.
    let mut t_a = estimate_strategy(
        Objective::Bandwidth,
        &snap,
        &StrategyInput {
            asset_id: "alpha".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(2, 1024)],
            decoded_bytes: None,
            gathered_bytes: None,
            peak_bytes: Some(100),
            memory_budget_bytes: 1000,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    let t_b = estimate_strategy(
        Objective::Bandwidth,
        &snap,
        &StrategyInput {
            asset_id: "beta".into(),
            strategy: ReadStrategy::FullRead,
            phases: vec![PhaseWork::known(1, 1024)],
            decoded_bytes: None,
            gathered_bytes: None,
            peak_bytes: Some(100),
            memory_budget_bytes: 1000,
            full_coverage: false,
            partial_addressable: true,
            preview_requests: 0,
            preview_bytes: 0,
        },
    );
    assert_eq!(compare_strategies(Objective::Bandwidth, &t_a, &t_b), Ordering::Less);

    let mut t_a_unknown_reqs = t_a.clone();
    t_a_unknown_reqs.requests = None;
    t_a.requests = Some(5);
    assert_eq!(
        compare_strategies(Objective::Bandwidth, &t_a, &t_a_unknown_reqs),
        Ordering::Less
    );
}

#[cfg(feature = "test-controls")]
#[test]
fn deterministic_manual_clock_and_fixed_profile_override() {
    use std::sync::Arc;
    use zarrzuela_core::runtime::{ExecutionClock, ManualClock};

    let clock_src = Arc::new(ManualClock::new());
    let exec_clock = ExecutionClock::with_source(Arc::clone(&clock_src) as Arc<_>);
    let reg = ProfileRegistry::new();
    let alice = verified_scope("https://storage.googleapis.com", "alice");
    let ok = SampleFlags::valid_execution();

    // Zero-duration transfer yields None aggregate bandwidth.
    let g0 = exec_clock.start_transfer();
    g0.finish();
    assert_eq!(exec_clock.aggregate_bandwidth_bps(4096), None);

    // Non-zero overlapping transfers coalesce via deterministic ManualClock.
    let g1 = exec_clock.start_transfer();
    clock_src.advance(Duration::from_millis(50));
    let g2 = exec_clock.start_transfer();
    clock_src.advance(Duration::from_millis(50));
    g1.finish();
    clock_src.advance(Duration::from_millis(50));
    g2.finish();
    // Union covers [0, 150ms] => 150_000 / 0.15s = 1_000_000 B/s.
    let bw = exec_clock.aggregate_bandwidth_bps(150_000).unwrap();
    assert!((bw - 1_000_000.0).abs() < 1e-3);
    assert!(reg.record_transport_sample(&alice, Some(exec_clock.elapsed_ms()), Some(bw), ok));

    // Verify first_batch_ms and stop() freeze on ManualClock.
    let fb = exec_clock.record_first_batch();
    assert!((fb - 150.0).abs() < 1e-6);
    clock_src.advance(Duration::from_millis(100));
    let total = exec_clock.stop();
    assert!((total - 250.0).abs() < 1e-6);
    clock_src.advance(Duration::from_millis(500));
    assert!((exec_clock.elapsed_ms() - 250.0).abs() < 1e-6);

    // Fixed profile injection overrides snapshots and enforces available_slots floor of 1.
    let injected = CostProfileSnapshot::fixed(
        99,
        12.5,
        50_000_000.0,
        250_000_000.0,
        1_000_000_000.0,
        4,
    );
    reg.set_fixed_override(Some(injected));
    let snap = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 0);
    assert_eq!(snap.revision, 99);
    assert_eq!(snap.latency_ms, 12.5);
    assert_eq!(snap.available_slots, 1);
    assert_eq!(snap.latency_provenance, MetricProvenance::Measured);

    // Clearing override restores registry default/observed state.
    reg.set_fixed_override(None);
    let restored = reg.snapshot(&alice, "blosc-lz4", DType::Float32, 8);
    assert_eq!(restored.latency_provenance, MetricProvenance::Default);
    assert_eq!(restored.latency_ms, BOOTSTRAP_REMOTE_LATENCY_MS);
}
