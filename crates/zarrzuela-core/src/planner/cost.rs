//! Cost estimation, strategy comparison, range-merge decisions, and asset winner ranking
//! implementing `plan.md#planning-rules` and `data-model.md#planning-and-resource-rules`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::model::Objective;
use crate::planner::profile::CostProfileSnapshot;

/// Candidate physical read strategy evaluated for a single asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadStrategy {
    FullRead,
    ExactRanges,
    MergedRanges,
    IndexOnly,
}

impl ReadStrategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullRead => "full_read",
            Self::ExactRanges => "exact_ranges",
            Self::MergedRanges => "merged_ranges",
            Self::IndexOnly => "index_only",
        }
    }
}

/// One dependent I/O phase contributing to total request waves and wire bytes.
///
/// Leaving `wire_bytes` as `None` records an unknown compressed span so callers
/// never extrapolate a missing byte count as zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseWork {
    pub requests: u64,
    pub wire_bytes: Option<u64>,
}

impl PhaseWork {
    #[must_use]
    pub const fn known(requests: u64, wire_bytes: u64) -> Self {
        Self {
            requests,
            wire_bytes: Some(wire_bytes),
        }
    }

    #[must_use]
    pub const fn unknown_bytes(requests: u64) -> Self {
        Self {
            requests,
            wire_bytes: None,
        }
    }
}

/// Inputs describing one feasible or infeasible strategy for a single asset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrategyInput {
    pub asset_id: String,
    pub strategy: ReadStrategy,
    /// Dependent transfer phases (including remaining metadata/directory misses;
    /// exclude already-authorized cache hits).
    pub phases: Vec<PhaseWork>,
    pub decoded_bytes: Option<u64>,
    pub gathered_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub memory_budget_bytes: u64,
    pub full_coverage: bool,
    pub partial_addressable: bool,
    pub preview_requests: u64,
    pub preview_bytes: u64,
}

/// Computed cost estimate for one `(asset_id, strategy)` candidate row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyEstimate {
    pub asset_id: String,
    pub strategy: ReadStrategy,
    pub feasible: bool,
    pub reason: String,
    pub uncertain: bool,
    pub estimated_ms: Option<f64>,
    pub requests: Option<u64>,
    pub wire_bytes: Option<u64>,
    pub decoded_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub preview_requests: u64,
    pub preview_bytes: u64,
    pub full_coverage: bool,
    pub partial_addressable: bool,
}

impl StrategyEstimate {
    /// Returns `true` when the primary score required by `objective` is unknown (`None`).
    /// Unknown non-objective metrics do NOT make the primary score uncertain.
    #[must_use]
    pub const fn is_primary_unknown(&self, objective: Objective) -> bool {
        match objective {
            Objective::Auto => self.estimated_ms.is_none(),
            Objective::Bandwidth => self.wire_bytes.is_none(),
        }
    }
}

/// Evaluates one strategy against a single immutable [`CostProfileSnapshot`].
///
/// Never treats an unknown byte count as zero, and marks strategies whose
/// `peak_bytes > memory_budget_bytes` infeasible (`reason = "budget_exceeded"`).
#[must_use]
pub fn estimate_strategy(
    objective: Objective,
    snapshot: &CostProfileSnapshot,
    input: &StrategyInput,
) -> StrategyEstimate {
    // Sum request counts (checked).
    let requests = input
        .phases
        .iter()
        .try_fold(0_u64, |acc, p| acc.checked_add(p.requests));

    // Sum wire bytes ONLY when every dependent phase has a known byte count.
    let wire_bytes = input.phases.iter().try_fold(0_u64, |acc, p| {
        let b = p.wire_bytes?;
        acc.checked_add(b)
    });

    // Reject infeasible memory footprint before ranking.
    if let Some(peak) = input.peak_bytes
        && peak > input.memory_budget_bytes
    {
        return StrategyEstimate {
            asset_id: input.asset_id.clone(),
            strategy: input.strategy,
            feasible: false,
            reason: "budget_exceeded".to_owned(),
            uncertain: false,
            estimated_ms: None,
            requests,
            wire_bytes,
            decoded_bytes: input.decoded_bytes,
            peak_bytes: input.peak_bytes,
            preview_requests: input.preview_requests,
            preview_bytes: input.preview_bytes,
            full_coverage: input.full_coverage,
            partial_addressable: input.partial_addressable,
        };
    }

    // Compute estimated total time only when every phase wire size and CPU work size is known.
    let estimated_ms = match (wire_bytes, input.decoded_bytes, input.gathered_bytes) {
        (Some(_), Some(decoded), Some(gathered)) => {
            let mut total_ms = 0.0_f64;
            let mut all_valid = true;
            for phase in &input.phases {
                let Some(b) = phase.wire_bytes else {
                    all_valid = false;
                    break;
                };
                let phase_ms = snapshot.estimate_phase_ms(phase.requests, b);
                if !phase_ms.is_finite() {
                    all_valid = false;
                    break;
                }
                total_ms += phase_ms;
            }
            if all_valid {
                let dec_ms = snapshot.estimate_decode_ms(decoded);
                let gat_ms = snapshot.estimate_gather_ms(gathered);
                let sum = total_ms + dec_ms + gat_ms;
                if sum.is_finite() { Some(sum) } else { None }
            } else {
                None
            }
        }
        _ => None,
    };

    let uncertain = match objective {
        Objective::Auto => estimated_ms.is_none(),
        Objective::Bandwidth => wire_bytes.is_none(),
    };

    let reason = if uncertain {
        "unknown_cost".to_owned()
    } else {
        "feasible".to_owned()
    };

    StrategyEstimate {
        asset_id: input.asset_id.clone(),
        strategy: input.strategy,
        feasible: true,
        reason,
        uncertain,
        estimated_ms,
        requests,
        wire_bytes,
        decoded_bytes: input.decoded_bytes,
        peak_bytes: input.peak_bytes,
        preview_requests: input.preview_requests,
        preview_bytes: input.preview_bytes,
        full_coverage: input.full_coverage,
        partial_addressable: input.partial_addressable,
    }
}

/// Compares two strategies under `objective` using the exact deterministic tie-breakers
/// from `plan.md#planning-rules`:
/// 1. Primary score (`estimated_ms` for `Auto`, `wire_bytes` for `Bandwidth`), `None` last.
/// 2. Ascending `asset_id`.
/// 3. Ascending `wire_bytes`, `None` last.
/// 4. Ascending `requests`, `None` last.
/// 5. Ascending `strategy` name.
#[must_use]
pub fn compare_strategies(
    objective: Objective,
    a: &StrategyEstimate,
    b: &StrategyEstimate,
) -> Ordering {
    let primary = match objective {
        Objective::Auto => cmp_opt_f64(a.estimated_ms, b.estimated_ms),
        Objective::Bandwidth => cmp_opt_u64(a.wire_bytes, b.wire_bytes),
    };
    if primary != Ordering::Equal {
        return primary;
    }

    let asset_ord = a.asset_id.cmp(&b.asset_id);
    if asset_ord != Ordering::Equal {
        return asset_ord;
    }

    let bytes_ord = cmp_opt_u64(a.wire_bytes, b.wire_bytes);
    if bytes_ord != Ordering::Equal {
        return bytes_ord;
    }

    let reqs_ord = cmp_opt_u64(a.requests, b.requests);
    if reqs_ord != Ordering::Equal {
        return reqs_ord;
    }

    a.strategy.as_str().cmp(b.strategy.as_str())
}

/// Selects the best feasible strategy for a single asset.
///
/// If all feasible strategies have known primary scores, ranks with [`compare_strategies`].
/// If any feasible strategy has an unknown primary score, falls back per `data-model.md` #2:
/// full coverage prefers `FullRead`; sparse selections prefer `ExactRanges` when addressable,
/// otherwise a feasible `FullRead`.
#[must_use]
pub fn select_best_strategy_for_asset(
    objective: Objective,
    strategies: &[StrategyEstimate],
) -> Option<StrategyEstimate> {
    let feasible: Vec<&StrategyEstimate> = strategies.iter().filter(|s| s.feasible).collect();
    if feasible.is_empty() {
        return None;
    }
    if feasible.len() == 1 {
        return Some(feasible[0].clone());
    }

    let any_primary_unknown = feasible.iter().any(|s| s.is_primary_unknown(objective));
    if !any_primary_unknown {
        return feasible
            .into_iter()
            .min_by(|a, b| compare_strategies(objective, a, b))
            .cloned();
    }

    let is_full_coverage = feasible.iter().any(|s| s.full_coverage);
    let partial_ok = feasible.iter().any(|s| s.partial_addressable);

    let preferred_order: &[ReadStrategy] = if is_full_coverage {
        &[
            ReadStrategy::FullRead,
            ReadStrategy::ExactRanges,
            ReadStrategy::MergedRanges,
            ReadStrategy::IndexOnly,
        ]
    } else if partial_ok {
        &[
            ReadStrategy::ExactRanges,
            ReadStrategy::FullRead,
            ReadStrategy::MergedRanges,
            ReadStrategy::IndexOnly,
        ]
    } else {
        &[
            ReadStrategy::FullRead,
            ReadStrategy::MergedRanges,
            ReadStrategy::ExactRanges,
            ReadStrategy::IndexOnly,
        ]
    };

    for &pref in preferred_order {
        if let Some(found) = feasible.iter().find(|s| s.strategy == pref) {
            return Some((*found).clone());
        }
    }
    Some(feasible[0].clone())
}

/// Decides whether merging exact spans into fewer requests improves the chosen objective
/// (or preserves wire bytes while strictly reducing request count).
#[must_use]
pub fn should_merge_ranges(
    objective: Objective,
    snapshot: &CostProfileSnapshot,
    exact_requests: u64,
    exact_wire_bytes: u64,
    merged_requests: u64,
    merged_wire_bytes: u64,
) -> bool {
    if merged_requests >= exact_requests && merged_wire_bytes >= exact_wire_bytes {
        return false;
    }
    if merged_wire_bytes == exact_wire_bytes && merged_requests < exact_requests {
        return true;
    }
    match objective {
        Objective::Bandwidth => merged_wire_bytes < exact_wire_bytes,
        Objective::Auto => {
            let exact_ms = snapshot.estimate_phase_ms(exact_requests, exact_wire_bytes);
            let merged_ms = snapshot.estimate_phase_ms(merged_requests, merged_wire_bytes);
            merged_ms < exact_ms
        }
    }
}

/// Final asset winner selection outcome produced by [`rank_asset_winners`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RankingDecision {
    Selected {
        asset_id: String,
        strategy: ReadStrategy,
        uncertain: bool,
        decision_reason: String,
    },
    PrimaryFallback {
        asset_id: String,
        strategy: ReadStrategy,
        decision_reason: String,
    },
    PinRequired {
        decision_reason: String,
    },
    NoEligible,
}

/// Ranks the best feasible strategy from each eligible proven-equivalent asset.
///
/// Never overrides an explicit pin, never treats an unknown primary score as zero,
/// and ignores unknown secondary metrics when primary scores are comparable.
#[must_use]
pub fn rank_asset_winners(
    objective: Objective,
    eligible_best: &[StrategyEstimate],
    primary_asset_id: Option<&str>,
    explicit_pin: bool,
) -> RankingDecision {
    let feasible: Vec<&StrategyEstimate> = eligible_best.iter().filter(|s| s.feasible).collect();
    if feasible.is_empty() {
        return RankingDecision::NoEligible;
    }

    if explicit_pin {
        let chosen = feasible[0];
        return RankingDecision::Selected {
            asset_id: chosen.asset_id.clone(),
            strategy: chosen.strategy,
            uncertain: chosen.is_primary_unknown(objective),
            decision_reason: "explicit_pin".to_owned(),
        };
    }

    if feasible.len() == 1 {
        let chosen = feasible[0];
        return RankingDecision::Selected {
            asset_id: chosen.asset_id.clone(),
            strategy: chosen.strategy,
            uncertain: chosen.is_primary_unknown(objective),
            decision_reason: "sole_eligible".to_owned(),
        };
    }

    let any_primary_unknown = feasible.iter().any(|s| s.is_primary_unknown(objective));
    if any_primary_unknown {
        if let Some(pid) = primary_asset_id
            && let Some(primary) = feasible.iter().find(|s| s.asset_id == pid)
        {
            return RankingDecision::PrimaryFallback {
                asset_id: primary.asset_id.clone(),
                strategy: primary.strategy,
                decision_reason: "primary_fallback".to_owned(),
            };
        }
        return RankingDecision::PinRequired {
            decision_reason: "pin_required".to_owned(),
        };
    }

    let winner = feasible
        .into_iter()
        .min_by(|a, b| compare_strategies(objective, a, b))
        .expect("non-empty feasible list");
    let decision_reason = match objective {
        Objective::Auto => "lowest_estimated_ms",
        Objective::Bandwidth => "lowest_wire_bytes",
    };
    RankingDecision::Selected {
        asset_id: winner.asset_id.clone(),
        strategy: winner.strategy,
        uncertain: false,
        decision_reason: decision_reason.to_owned(),
    }
}

fn cmp_opt_u64(a: Option<u64>, b: Option<u64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_f64(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::identity::StoreBackend;

    #[test]
    fn budget_exceeded_marks_strategy_infeasible() {
        let snap = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        let est = estimate_strategy(
            Objective::Auto,
            &snap,
            &StrategyInput {
                asset_id: "a".into(),
                strategy: ReadStrategy::FullRead,
                phases: vec![PhaseWork::known(1, 1024)],
                decoded_bytes: Some(2048),
                gathered_bytes: Some(512),
                peak_bytes: Some(5000),
                memory_budget_bytes: 4096,
                full_coverage: true,
                partial_addressable: true,
                preview_requests: 0,
                preview_bytes: 0,
            },
        );
        assert!(!est.feasible);
        assert_eq!(est.reason, "budget_exceeded");
        assert_eq!(est.estimated_ms, None);
    }

    #[test]
    fn secondary_unknown_does_not_force_fallback_under_bandwidth() {
        let snap = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        let a = estimate_strategy(
            Objective::Bandwidth,
            &snap,
            &StrategyInput {
                asset_id: "a".into(),
                strategy: ReadStrategy::ExactRanges,
                phases: vec![PhaseWork::known(2, 1000)],
                decoded_bytes: None, // Unknown CPU metric -> estimated_ms is None.
                gathered_bytes: None,
                peak_bytes: Some(1024),
                memory_budget_bytes: 1_000_000,
                full_coverage: false,
                partial_addressable: true,
                preview_requests: 1,
                preview_bytes: 64,
            },
        );
        let b = estimate_strategy(
            Objective::Bandwidth,
            &snap,
            &StrategyInput {
                asset_id: "b".into(),
                strategy: ReadStrategy::FullRead,
                phases: vec![PhaseWork::known(1, 5000)],
                decoded_bytes: Some(5000),
                gathered_bytes: Some(5000),
                peak_bytes: Some(1024),
                memory_budget_bytes: 1_000_000,
                full_coverage: false,
                partial_addressable: true,
                preview_requests: 0,
                preview_bytes: 0,
            },
        );
        assert_eq!(a.estimated_ms, None);
        assert!(!a.uncertain); // Bandwidth primary score IS known!
        assert!(!a.is_primary_unknown(Objective::Bandwidth));
        assert!(a.is_primary_unknown(Objective::Auto));

        assert_eq!(
            rank_asset_winners(Objective::Bandwidth, &[b.clone(), a.clone()], None, false),
            RankingDecision::Selected {
                asset_id: "a".into(),
                strategy: ReadStrategy::ExactRanges,
                uncertain: false,
                decision_reason: "lowest_wire_bytes".into(),
            }
        );
        // Under Auto, estimated_ms is unknown for `a`, so without primary it requires pin!
        assert_eq!(
            rank_asset_winners(Objective::Auto, &[b, a], None, false),
            RankingDecision::PinRequired {
                decision_reason: "pin_required".into(),
            }
        );
    }

    #[test]
    fn range_merge_respects_objective_and_free_request_reduction() {
        let p50 = CostProfileSnapshot::fixed(1, 50.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let p1 = CostProfileSnapshot::fixed(2, 1.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);

        // Exact: 2 requests, 1000 B. Merged: 1 request, 1000 B (adjacent, zero extra bytes).
        assert!(should_merge_ranges(Objective::Bandwidth, &p50, 2, 1000, 1, 1000));
        assert!(should_merge_ranges(Objective::Auto, &p1, 2, 1000, 1, 1000));

        // Adding 1 MiB gap saves 1 request: never merges under Bandwidth; under Auto depends on latency!
        assert!(!should_merge_ranges(
            Objective::Bandwidth,
            &p50,
            2,
            1000,
            1,
            1000 + 1024 * 1024
        ));
        assert!(should_merge_ranges(
            Objective::Auto,
            &p50,
            2,
            1000,
            1,
            1000 + 1024 * 1024
        ));
        assert!(!should_merge_ranges(
            Objective::Auto,
            &p1,
            2,
            1000,
            1,
            1000 + 1024 * 1024
        ));
    }

    #[test]
    fn single_asset_unknown_cost_fallback_rules() {
        let snap = CostProfileSnapshot::bootstrap(StoreBackend::Gcs, 8);
        let make = |strategy, full_coverage, partial_addressable| {
            estimate_strategy(
                Objective::Auto,
                &snap,
                &StrategyInput {
                    asset_id: "only".into(),
                    strategy,
                    phases: vec![PhaseWork::unknown_bytes(1)],
                    decoded_bytes: None,
                    gathered_bytes: None,
                    peak_bytes: Some(100),
                    memory_budget_bytes: 1_000_000,
                    full_coverage,
                    partial_addressable,
                    preview_requests: 0,
                    preview_bytes: 0,
                },
            )
        };
        // Full coverage prefers FullRead.
        let full_choice = select_best_strategy_for_asset(
            Objective::Auto,
            &[
                make(ReadStrategy::ExactRanges, true, true),
                make(ReadStrategy::FullRead, true, true),
            ],
        )
        .unwrap();
        assert_eq!(full_choice.strategy, ReadStrategy::FullRead);

        // Sparse addressable prefers ExactRanges.
        let sparse_choice = select_best_strategy_for_asset(
            Objective::Auto,
            &[
                make(ReadStrategy::FullRead, false, true),
                make(ReadStrategy::ExactRanges, false, true),
            ],
        )
        .unwrap();
        assert_eq!(sparse_choice.strategy, ReadStrategy::ExactRanges);

        // Sparse non-addressable falls back to FullRead.
        let non_addr = select_best_strategy_for_asset(
            Objective::Auto,
            &[
                make(ReadStrategy::ExactRanges, false, false),
                make(ReadStrategy::FullRead, false, false),
            ],
        )
        .unwrap();
        assert_eq!(non_addr.strategy, ReadStrategy::FullRead);
    }
}
