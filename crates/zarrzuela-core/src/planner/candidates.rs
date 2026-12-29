//! Operator-controlled equivalence evidence, candidate eligibility, explicit pins,
//! and primary-asset / `pin_required` fallback rules (T046).

use std::collections::BTreeMap;

use crate::catalog::EquivalenceProof;
use crate::model::{Objective, PlanCandidateRow, ZarrzuelaError};

/// Feasibility and cost summary for the best strategy of a single candidate asset.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyCostSummary {
    pub strategy: String,
    pub estimated_ms: Option<f64>,
    pub requests: Option<u64>,
    pub wire_bytes: Option<u64>,
    pub decoded_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub preview_requests: u64,
    pub preview_bytes: u64,
    pub feasible: bool,
}

impl StrategyCostSummary {
    /// Returns the comparable primary score for `objective`.
    ///
    /// Missing non-objective metrics return `Some(...)` as long as the objective's own
    /// primary metric is known and finite.
    #[must_use]
    pub fn primary_score(&self, objective: Objective) -> Option<f64> {
        if !self.feasible {
            return None;
        }
        match objective {
            Objective::Auto => self.estimated_ms.filter(|v| v.is_finite() && *v >= 0.0),
            Objective::Bandwidth => self.wire_bytes.map(|v| v as f64),
        }
    }

    #[must_use]
    pub fn has_unknown_secondary(&self, objective: Objective) -> bool {
        let missing_common =
            self.requests.is_none() || self.decoded_bytes.is_none() || self.peak_bytes.is_none();
        let missing_other_primary = match objective {
            Objective::Auto => self.wire_bytes.is_none(),
            Objective::Bandwidth => self.estimated_ms.is_none(),
        };
        missing_common || missing_other_primary
    }
}

/// Authorization and billing gate status evaluated prior to candidate comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateAuthStatus {
    Authorized,
    AccessDenied { detail: String },
    BillingMismatch { detail: String },
}

/// Semantic, schema, grid, coverage, and missing-value identity extracted from metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateSemantics {
    pub variable_identity: String,
    pub units: Option<String>,
    pub axis_order: Vec<String>,
    pub grid_shape: Vec<u64>,
    pub coordinate_signature: String,
    pub coverage_digest: String,
    pub publication_available: bool,
    pub publication_error: Option<String>,
    pub missing_rules_digest: String,
    pub output_schema_fingerprint: String,
}

/// Input descriptor for one candidate asset participating in eligibility evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateInput {
    pub asset_id: String,
    pub equivalence: Option<EquivalenceProof>,
    pub auth: CandidateAuthStatus,
    pub billing_key: String,
    pub semantics: Option<CandidateSemantics>,
    pub metadata_error: Option<ZarrzuelaError>,
    pub best_strategy: Option<StrategyCostSummary>,
}

/// Request-scoped context controlling candidate filtering and selection fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionContext {
    pub objective: Objective,
    /// When `true`, equivalent assets must also match exact axis and coordinate order.
    pub index_mode: bool,
    /// Explicit user/manifest/literal-URI pin. Never silently substituted.
    pub explicit_pin: Option<String>,
    /// Optional collection-level `zarrzuela:primary_asset`. Grants no trust or equivalence.
    pub primary_asset: Option<String>,
    /// Optional required billing context label enforced on all candidates.
    pub required_billing_key: Option<String>,
}

/// Evaluation result for a single candidate asset.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateEvaluation {
    pub asset_id: String,
    pub eligible: bool,
    pub selected: bool,
    pub uncertain: bool,
    pub reason: String,
    pub decision_reason: String,
    pub best_strategy: Option<StrategyCostSummary>,
    pub exclusion_error: Option<ZarrzuelaError>,
}

impl CandidateEvaluation {
    /// Converts this candidate decision into a SQL `zarrzuela_plan` row.
    #[must_use]
    pub fn to_plan_row(&self, objective: Objective, profile_json: String) -> PlanCandidateRow {
        let strat = self.best_strategy.as_ref();
        PlanCandidateRow {
            asset_id: self.asset_id.clone(),
            strategy: strat.map_or_else(|| "none".to_owned(), |s| s.strategy.clone()),
            reason: self.reason.clone(),
            eligible: self.eligible,
            selected: self.selected,
            uncertain: self.uncertain,
            estimated_ms: strat.and_then(|s| s.estimated_ms),
            requests: strat.and_then(|s| s.requests),
            wire_bytes: strat.and_then(|s| s.wire_bytes),
            decoded_bytes: strat.and_then(|s| s.decoded_bytes),
            peak_bytes: strat.and_then(|s| s.peak_bytes),
            preview_requests: strat.map_or(0, |s| s.preview_requests),
            preview_bytes: strat.map_or(0, |s| s.preview_bytes),
            objective,
            profile_json,
            decision_reason: self.decision_reason.clone(),
        }
    }
}

/// Outcome of evaluating all candidates for a single logical request.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePlanOutcome {
    pub rows: Vec<CandidateEvaluation>,
    pub selected_asset_id: Option<String>,
    pub decision_reason: String,
    pub uncertain: bool,
    /// Present when execution must fail before reading measurement bytes.
    pub error: Option<ZarrzuelaError>,
}

/// Evaluates authorization, billing, explicit pins, equivalence proof, semantics,
/// cost comparability, primary fallback, and `pin_required` rules deterministically
/// regardless of input catalog ordering.
#[must_use]
pub fn evaluate_candidates(
    mut inputs: Vec<CandidateInput>,
    ctx: &SelectionContext,
) -> CandidatePlanOutcome {
    // Sort canonically by asset_id so catalog order never changes anchors or tie breaks.
    inputs.sort_by(|a, b| a.asset_id.cmp(&b.asset_id));

    if let Some(pinned_id) = &ctx.explicit_pin {
        return evaluate_explicit_pin(inputs, pinned_id, ctx);
    }

    if inputs.is_empty() {
        return CandidatePlanOutcome {
            rows: Vec::new(),
            selected_asset_id: None,
            decision_reason: "no_candidates".to_owned(),
            uncertain: false,
            error: Some(ZarrzuelaError::unknown_source(
                "collection contains no data assets",
            )),
        };
    }

    let mut rows: Vec<Option<CandidateEvaluation>> = vec![None; inputs.len()];
    let mut surviving: Vec<usize> = Vec::with_capacity(inputs.len());

    // Step 1: Apply hard per-candidate authorization, billing, metadata, publication, and feasibility gates.
    for (idx, input) in inputs.iter().enumerate() {
        if let Some(rejected) = check_hard_gates(input, ctx.required_billing_key.as_deref()) {
            rows[idx] = Some(rejected);
        } else {
            surviving.push(idx);
        }
    }

    if surviving.is_empty() {
        let finalized: Vec<CandidateEvaluation> = rows.into_iter().flatten().collect();
        let err = pick_zero_eligible_error(&finalized);
        return CandidatePlanOutcome {
            rows: finalized,
            selected_asset_id: None,
            decision_reason: "no_eligible_asset".to_owned(),
            uncertain: false,
            error: Some(err),
        };
    }

    // Step 2: A sole surviving eligible asset needs no equivalence proof or primary declaration.
    if surviving.len() == 1 {
        let only_idx = surviving[0];
        let input = &inputs[only_idx];
        let uncertain = input
            .best_strategy
            .as_ref()
            .is_some_and(|s| s.primary_score(ctx.objective).is_none());
        rows[only_idx] = Some(CandidateEvaluation {
            asset_id: input.asset_id.clone(),
            eligible: true,
            selected: true,
            uncertain,
            reason: "eligible".to_owned(),
            decision_reason: "sole_eligible".to_owned(),
            best_strategy: input.best_strategy.clone(),
            exclusion_error: None,
        });
        return CandidatePlanOutcome {
            selected_asset_id: Some(input.asset_id.clone()),
            rows: finalize_rows(rows, "sole_eligible"),
            decision_reason: "sole_eligible".to_owned(),
            uncertain,
            error: None,
        };
    }

    // Step 3: Multiple surviving candidates require proven operator-controlled equivalence + semantic match.
    let Some(anchor_idx) = pick_equivalence_anchor(&inputs, &surviving, ctx.primary_asset.as_deref())
    else {
        for &idx in &surviving {
            let input = &inputs[idx];
            rows[idx] = Some(CandidateEvaluation {
                asset_id: input.asset_id.clone(),
                eligible: false,
                selected: false,
                uncertain: true,
                reason: "unproven_equivalence".to_owned(),
                decision_reason: "unproven_equivalence".to_owned(),
                best_strategy: input.best_strategy.clone(),
                exclusion_error: Some(ZarrzuelaError::pin_required(
                    "multiple assets lack equivalence proof; explicit asset pin required",
                )),
            });
        }
        return CandidatePlanOutcome {
            rows: finalize_rows(rows, "unproven_equivalence"),
            selected_asset_id: None,
            decision_reason: "unproven_equivalence".to_owned(),
            uncertain: true,
            error: Some(ZarrzuelaError::pin_required(
                "multiple assets lack equivalence proof; explicit asset pin required",
            )),
        };
    };

    let anchor = &inputs[anchor_idx];
    let mut eligible_indices: Vec<usize> = Vec::with_capacity(surviving.len());
    for &idx in &surviving {
        if idx == anchor_idx {
            eligible_indices.push(idx);
            continue;
        }
        let cand = &inputs[idx];
        if let Some(reason) = check_equivalence_against_anchor(anchor, cand, ctx.index_mode) {
            rows[idx] = Some(CandidateEvaluation {
                asset_id: cand.asset_id.clone(),
                eligible: false,
                selected: false,
                uncertain: false,
                reason: reason.to_owned(),
                decision_reason: String::new(),
                best_strategy: cand.best_strategy.clone(),
                exclusion_error: Some(ZarrzuelaError::invalid_selection(format!(
                    "asset '{}' excluded: {reason}",
                    cand.asset_id
                ))),
            });
        } else {
            eligible_indices.push(idx);
        }
    }

    // Step 4: If filtering narrowed down to one eligible asset, select it directly.
    if eligible_indices.len() == 1 {
        let only_idx = eligible_indices[0];
        let input = &inputs[only_idx];
        let uncertain = input
            .best_strategy
            .as_ref()
            .is_some_and(|s| s.primary_score(ctx.objective).is_none());
        rows[only_idx] = Some(CandidateEvaluation {
            asset_id: input.asset_id.clone(),
            eligible: true,
            selected: true,
            uncertain,
            reason: "eligible".to_owned(),
            decision_reason: "sole_eligible".to_owned(),
            best_strategy: input.best_strategy.clone(),
            exclusion_error: None,
        });
        return CandidatePlanOutcome {
            selected_asset_id: Some(input.asset_id.clone()),
            rows: finalize_rows(rows, "sole_eligible"),
            decision_reason: "sole_eligible".to_owned(),
            uncertain,
            error: None,
        };
    }

    // Step 5: Rank eligible proven equivalents by comparable primary score, or fall back to eligible primary / pin_required.
    let all_comparable = eligible_indices.iter().all(|&idx| {
        inputs[idx]
            .best_strategy
            .as_ref()
            .and_then(|s| s.primary_score(ctx.objective))
            .is_some()
    });

    if all_comparable {
        let mut ranked: Vec<(f64, usize)> = eligible_indices
            .iter()
            .map(|&idx| {
                let score = inputs[idx]
                    .best_strategy
                    .as_ref()
                    .and_then(|s| s.primary_score(ctx.objective))
                    .expect("checked all_comparable");
                (score, idx)
            })
            .collect();
        // Ascending score, deterministic ascending asset_id tie break (since inputs are pre-sorted).
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let (best_score, winner_idx) = ranked[0];
        let tied = ranked.len() > 1 && ranked[1].0.total_cmp(&best_score).is_eq();
        let decision = if tied {
            "tie_break_asset_id"
        } else {
            "cost_optimal"
        };
        let uncertain = eligible_indices.iter().any(|&idx| {
            inputs[idx]
                .best_strategy
                .as_ref()
                .is_some_and(|s| s.has_unknown_secondary(ctx.objective))
        });

        for &idx in &eligible_indices {
            let input = &inputs[idx];
            rows[idx] = Some(CandidateEvaluation {
                asset_id: input.asset_id.clone(),
                eligible: true,
                selected: idx == winner_idx,
                uncertain,
                reason: "eligible".to_owned(),
                decision_reason: decision.to_owned(),
                best_strategy: input.best_strategy.clone(),
                exclusion_error: None,
            });
        }

        return CandidatePlanOutcome {
            selected_asset_id: Some(inputs[winner_idx].asset_id.clone()),
            rows: finalize_rows(rows, decision),
            decision_reason: decision.to_owned(),
            uncertain,
            error: None,
        };
    }

    // Primary scores are unknown/incomparable: only an eligible declared primary may win.
    if let Some(primary_id) = ctx.primary_asset.as_deref()
        && let Some(&primary_idx) = eligible_indices
            .iter()
            .find(|&&idx| inputs[idx].asset_id == primary_id)
    {
        for &idx in &eligible_indices {
            let input = &inputs[idx];
            rows[idx] = Some(CandidateEvaluation {
                asset_id: input.asset_id.clone(),
                eligible: true,
                selected: idx == primary_idx,
                uncertain: true,
                reason: "eligible".to_owned(),
                decision_reason: "primary_fallback".to_owned(),
                best_strategy: input.best_strategy.clone(),
                exclusion_error: None,
            });
        }
        return CandidatePlanOutcome {
            selected_asset_id: Some(inputs[primary_idx].asset_id.clone()),
            rows: finalize_rows(rows, "primary_fallback"),
            decision_reason: "primary_fallback".to_owned(),
            uncertain: true,
            error: None,
        };
    }

    // No eligible primary available -> mark eligible rows pin_required without choosing a winner.
    let err = ZarrzuelaError::pin_required(
        "multiple equivalent eligible assets have unknown or incomparable costs; specify an explicit asset pin or eligible primary",
    );
    for &idx in &eligible_indices {
        let input = &inputs[idx];
        rows[idx] = Some(CandidateEvaluation {
            asset_id: input.asset_id.clone(),
            eligible: true,
            selected: false,
            uncertain: true,
            reason: "pin_required".to_owned(),
            decision_reason: "pin_required".to_owned(),
            best_strategy: input.best_strategy.clone(),
            exclusion_error: None,
        });
    }
    CandidatePlanOutcome {
        rows: finalize_rows(rows, "pin_required"),
        selected_asset_id: None,
        decision_reason: "pin_required".to_owned(),
        uncertain: true,
        error: Some(err),
    }
}

fn evaluate_explicit_pin(
    inputs: Vec<CandidateInput>,
    pinned_id: &str,
    ctx: &SelectionContext,
) -> CandidatePlanOutcome {
    let mut rows = Vec::with_capacity(inputs.len());
    let mut found = false;
    let mut selected_asset_id = None;
    let mut uncertain = false;
    let mut error = None;

    for input in &inputs {
        if input.asset_id != pinned_id {
            rows.push(CandidateEvaluation {
                asset_id: input.asset_id.clone(),
                eligible: false,
                selected: false,
                uncertain: false,
                reason: "not_pinned".to_owned(),
                decision_reason: "explicit_pin".to_owned(),
                best_strategy: input.best_strategy.clone(),
                exclusion_error: None,
            });
            continue;
        }
        found = true;
        if let Some(mut rejected) = check_hard_gates(input, ctx.required_billing_key.as_deref()) {
            rejected.decision_reason = "explicit_pin".to_owned();
            error = rejected.exclusion_error.clone();
            rows.push(rejected);
        } else {
            uncertain = input
                .best_strategy
                .as_ref()
                .is_some_and(|s| s.primary_score(ctx.objective).is_none());
            selected_asset_id = Some(input.asset_id.clone());
            rows.push(CandidateEvaluation {
                asset_id: input.asset_id.clone(),
                eligible: true,
                selected: true,
                uncertain,
                reason: "explicit_pin".to_owned(),
                decision_reason: "explicit_pin".to_owned(),
                best_strategy: input.best_strategy.clone(),
                exclusion_error: None,
            });
        }
    }

    if !found {
        error = Some(ZarrzuelaError::unknown_source(format!(
            "pinned asset '{pinned_id}' not found"
        )));
    }

    CandidatePlanOutcome {
        rows,
        selected_asset_id,
        decision_reason: "explicit_pin".to_owned(),
        uncertain,
        error,
    }
}

fn check_hard_gates(
    input: &CandidateInput,
    required_billing_key: Option<&str>,
) -> Option<CandidateEvaluation> {
    match &input.auth {
        CandidateAuthStatus::Authorized => {}
        CandidateAuthStatus::AccessDenied { detail } => {
            return Some(rejected_row(
                input,
                "access_denied",
                ZarrzuelaError::access_denied(detail),
            ));
        }
        CandidateAuthStatus::BillingMismatch { detail } => {
            return Some(rejected_row(
                input,
                "billing_mismatch",
                ZarrzuelaError::access_denied(detail),
            ));
        }
    }

    if let Some(req_billing) = required_billing_key
        && input.billing_key != req_billing
    {
        return Some(rejected_row(
            input,
            "billing_mismatch",
            ZarrzuelaError::access_denied(format!(
                "asset '{}' billing context does not match required policy",
                input.asset_id
            )),
        ));
    }

    if let Some(err) = &input.metadata_error {
        return Some(rejected_row(input, err.code().as_str(), err.clone()));
    }

    let Some(sem) = &input.semantics else {
        return Some(rejected_row(
            input,
            "metadata_unavailable",
            ZarrzuelaError::unavailable(format!(
                "asset '{}' metadata could not be resolved",
                input.asset_id
            )),
        ));
    };

    if !sem.publication_available {
        let msg = sem
            .publication_error
            .clone()
            .unwrap_or_else(|| format!("asset '{}' requested window is unavailable", input.asset_id));
        return Some(rejected_row(
            input,
            "unavailable",
            ZarrzuelaError::unavailable(msg),
        ));
    }

    if let Some(strat) = &input.best_strategy
        && !strat.feasible
    {
        return Some(rejected_row(
            input,
            "infeasible",
            ZarrzuelaError::budget_exceeded(format!(
                "asset '{}' has no feasible read strategy within memory budget",
                input.asset_id
            )),
        ));
    }

    None
}

fn rejected_row(
    input: &CandidateInput,
    reason: &str,
    error: ZarrzuelaError,
) -> CandidateEvaluation {
    CandidateEvaluation {
        asset_id: input.asset_id.clone(),
        eligible: false,
        selected: false,
        uncertain: false,
        reason: reason.to_owned(),
        decision_reason: String::new(),
        best_strategy: input.best_strategy.clone(),
        exclusion_error: Some(error),
    }
}

/// Selects the reference equivalence anchor deterministically regardless of catalog order:
/// picks the largest `(group, revision)` cluster among surviving candidates (breaking size
/// ties in favor of a cluster containing `primary_asset`, then ascending `(group, revision)`).
fn pick_equivalence_anchor(
    inputs: &[CandidateInput],
    surviving: &[usize],
    primary_asset: Option<&str>,
) -> Option<usize> {
    let mut groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for &idx in surviving {
        if let Some(eq) = &inputs[idx].equivalence
            && !eq.group.is_empty()
            && !eq.revision.is_empty()
        {
            groups
                .entry((eq.group.as_str(), eq.revision.as_str()))
                .or_default()
                .push(idx);
        }
    }
    if groups.is_empty() {
        return None;
    }

    let mut best_key: Option<(usize, bool, &str, &str, usize)> = None;
    for ((group, revision), members) in groups {
        let has_primary = primary_asset
            .is_some_and(|p| members.iter().any(|&i| inputs[i].asset_id == p));
        let anchor_idx = primary_asset
            .and_then(|p| members.iter().copied().find(|&i| inputs[i].asset_id == p))
            .unwrap_or(members[0]);
        let rank = (members.len(), has_primary);
        let replace = match best_key {
            None => true,
            Some((best_len, best_prim, best_grp, best_rev, _)) => {
                rank > (best_len, best_prim)
                    || (rank == (best_len, best_prim) && (group, revision) < (best_grp, best_rev))
            }
        };
        if replace {
            best_key = Some((members.len(), has_primary, group, revision, anchor_idx));
        }
    }
    best_key.map(|(_, _, _, _, idx)| idx)
}

fn check_equivalence_against_anchor(
    anchor: &CandidateInput,
    cand: &CandidateInput,
    index_mode: bool,
) -> Option<&'static str> {
    let anchor_eq = anchor.equivalence.as_ref()?;
    let Some(cand_eq) = cand.equivalence.as_ref() else {
        return Some("unproven_equivalence");
    };
    if cand_eq.group != anchor_eq.group {
        return Some("unproven_equivalence");
    }
    if cand_eq.revision != anchor_eq.revision {
        return Some("incompatible_revision");
    }
    if cand.billing_key != anchor.billing_key {
        return Some("billing_mismatch");
    }

    let a = anchor.semantics.as_ref()?;
    let c = cand.semantics.as_ref()?;
    if c.variable_identity != a.variable_identity {
        return Some("variable_mismatch");
    }
    if c.units != a.units {
        return Some("units_mismatch");
    }
    if c.output_schema_fingerprint != a.output_schema_fingerprint {
        return Some("schema_mismatch");
    }
    if c.grid_shape != a.grid_shape {
        return Some("grid_mismatch");
    }
    if c.coordinate_signature != a.coordinate_signature {
        return Some("coordinates_mismatch");
    }
    if c.coverage_digest != a.coverage_digest {
        return Some("coverage_mismatch");
    }
    if c.missing_rules_digest != a.missing_rules_digest {
        return Some("missing_rules_mismatch");
    }
    if index_mode && c.axis_order != a.axis_order {
        return Some("axis_order_mismatch");
    }
    None
}

fn pick_zero_eligible_error(rows: &[CandidateEvaluation]) -> ZarrzuelaError {
    if rows.len() == 1
        && let Some(err) = &rows[0].exclusion_error
    {
        return err.clone();
    }
    if let Some(first_err) = rows.iter().find_map(|r| r.exclusion_error.clone())
        && rows.iter().all(|r| {
            r.exclusion_error
                .as_ref()
                .is_some_and(|e| e.code() == first_err.code())
        })
    {
        return first_err;
    }
    ZarrzuelaError::unavailable("no eligible asset satisfies the request")
}

fn finalize_rows(
    rows: Vec<Option<CandidateEvaluation>>,
    decision_reason: &str,
) -> Vec<CandidateEvaluation> {
    rows.into_iter()
        .flatten()
        .map(|mut r| {
            if r.decision_reason.is_empty() {
                r.decision_reason = decision_reason.to_owned();
            }
            r
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ErrorCode;

    fn base_semantics(units: &str, axis_order: &[&str]) -> CandidateSemantics {
        CandidateSemantics {
            variable_identity: "2m_temperature".to_owned(),
            units: Some(units.to_owned()),
            axis_order: axis_order.iter().map(|s| (*s).to_owned()).collect(),
            grid_shape: vec![8736, 18, 36],
            coordinate_signature: "coord-sig-v1".to_owned(),
            coverage_digest: "cov-2025".to_owned(),
            publication_available: true,
            publication_error: None,
            missing_rules_digest: "fill=273.15;miss=none".to_owned(),
            output_schema_fingerprint: "schema-fp-1".to_owned(),
        }
    }

    fn known_cost(strategy: &str, ms: f64, wire: u64) -> StrategyCostSummary {
        StrategyCostSummary {
            strategy: strategy.to_owned(),
            estimated_ms: Some(ms),
            requests: Some(1),
            wire_bytes: Some(wire),
            decoded_bytes: Some(wire),
            peak_bytes: Some(wire * 2),
            preview_requests: 0,
            preview_bytes: 0,
            feasible: true,
        }
    }

    fn unknown_cost(strategy: &str) -> StrategyCostSummary {
        StrategyCostSummary {
            strategy: strategy.to_owned(),
            estimated_ms: None,
            requests: None,
            wire_bytes: None,
            decoded_bytes: None,
            peak_bytes: None,
            preview_requests: 0,
            preview_bytes: 0,
            feasible: true,
        }
    }

    fn eq_proof(group: &str, rev: &str) -> Option<EquivalenceProof> {
        Some(EquivalenceProof {
            group: group.to_owned(),
            revision: rev.to_owned(),
        })
    }

    fn candidate(
        id: &str,
        eq: Option<EquivalenceProof>,
        units: &str,
        cost: Option<StrategyCostSummary>,
    ) -> CandidateInput {
        CandidateInput {
            asset_id: id.to_owned(),
            equivalence: eq,
            auth: CandidateAuthStatus::Authorized,
            billing_key: "none".to_owned(),
            semantics: Some(base_semantics(units, &["time", "lat", "lon"])),
            metadata_error: None,
            best_strategy: cost,
        }
    }

    fn ctx(objective: Objective) -> SelectionContext {
        SelectionContext {
            objective,
            index_mode: false,
            explicit_pin: None,
            primary_asset: None,
            required_billing_key: None,
        }
    }

    #[test]
    fn sole_eligible_asset_needs_no_equivalence_or_primary() {
        let out = evaluate_candidates(
            vec![candidate("only", None, "K", Some(unknown_cost("full")))],
            &ctx(Objective::Auto),
        );
        assert_eq!(out.selected_asset_id.as_deref(), Some("only"));
        assert_eq!(out.decision_reason, "sole_eligible");
        assert!(out.error.is_none());
    }

    #[test]
    fn explicit_pin_overrides_cheaper_and_never_substitutes_on_failure() {
        let inputs = vec![
            candidate(
                "temporal",
                eq_proof("g", "rev-1"),
                "K",
                Some(known_cost("full", 10.0, 500)),
            ),
            candidate(
                "spatial",
                eq_proof("g", "rev-1"),
                "K",
                Some(known_cost("full", 1.0, 50)),
            ),
        ];
        let mut c = ctx(Objective::Auto);
        c.explicit_pin = Some("temporal".to_owned());
        let out = evaluate_candidates(inputs, &c);
        assert_eq!(out.selected_asset_id.as_deref(), Some("temporal"));
        assert_eq!(out.decision_reason, "explicit_pin");
        assert!(out.error.is_none());

        // Inaccessible pinned asset fails without falling back to cheaper eligible sibling.
        let mut denied = candidate(
            "temporal",
            eq_proof("g", "rev-1"),
            "K",
            Some(known_cost("full", 10.0, 500)),
        );
        denied.auth = CandidateAuthStatus::AccessDenied {
            detail: "forbidden".to_owned(),
        };
        let cheap = candidate(
            "spatial",
            eq_proof("g", "rev-1"),
            "K",
            Some(known_cost("full", 1.0, 50)),
        );
        let out2 = evaluate_candidates(vec![denied, cheap], &c);
        assert!(out2.selected_asset_id.is_none());
        assert_eq!(out2.error.unwrap().code(), ErrorCode::AccessDenied);
    }

    #[test]
    fn equivalent_pair_excludes_cheaper_conflicting_revision_regardless_of_order() {
        let fwd = vec![
            candidate(
                "temporal",
                eq_proof("era5-layout-pair-v1", "rev-1"),
                "K",
                Some(known_cost("exact", 10.0, 628_992)),
            ),
            candidate(
                "spatial",
                eq_proof("era5-layout-pair-v1", "rev-1"),
                "K",
                Some(known_cost("exact", 80.0, 22_643_712)),
            ),
            candidate(
                "conflicting_rev",
                eq_proof("era5-layout-pair-v1", "rev-2-incompatible"),
                "C",
                Some(known_cost("full", 1.0, 1_000)),
            ),
        ];
        let mut rev = fwd.clone();
        rev.reverse();

        let out_fwd = evaluate_candidates(fwd, &ctx(Objective::Bandwidth));
        let out_rev = evaluate_candidates(rev, &ctx(Objective::Bandwidth));
        assert_eq!(out_fwd, out_rev);
        assert_eq!(out_fwd.selected_asset_id.as_deref(), Some("temporal"));
        assert_eq!(out_fwd.decision_reason, "cost_optimal");
        let conflict = out_fwd
            .rows
            .iter()
            .find(|r| r.asset_id == "conflicting_rev")
            .unwrap();
        assert!(!conflict.eligible);
        assert_eq!(conflict.reason, "incompatible_revision");
    }

    #[test]
    fn unproven_equivalence_and_index_axis_mismatch_are_excluded() {
        let unproven = vec![
            candidate("a", None, "K", Some(known_cost("full", 5.0, 100))),
            candidate("b", None, "K", Some(known_cost("full", 1.0, 50))),
        ];
        let out = evaluate_candidates(unproven, &ctx(Objective::Auto));
        assert!(out.selected_asset_id.is_none());
        assert_eq!(out.error.unwrap().code(), ErrorCode::PinRequired);

        // Index mode rejects matching logical arrays with permuted axis order.
        let mut permuted = candidate(
            "b",
            eq_proof("g", "rev-1"),
            "K",
            Some(known_cost("full", 1.0, 50)),
        );
        permuted.semantics = Some(base_semantics("K", &["lat", "time", "lon"]));
        let mut c = ctx(Objective::Auto);
        c.index_mode = true;
        c.primary_asset = Some("a".to_owned());
        let out_idx = evaluate_candidates(
            vec![
                candidate(
                    "a",
                    eq_proof("g", "rev-1"),
                    "K",
                    Some(known_cost("full", 5.0, 100)),
                ),
                permuted,
            ],
            &c,
        );
        assert_eq!(out_idx.selected_asset_id.as_deref(), Some("a"));
        let b_row = out_idx.rows.iter().find(|r| r.asset_id == "b").unwrap();
        assert!(!b_row.eligible);
        assert_eq!(b_row.reason, "axis_order_mismatch");
    }

    #[test]
    fn incomparable_costs_handle_eligible_missing_and_ineligible_primary() {
        let pair = vec![
            candidate(
                "temporal",
                eq_proof("g", "rev-1"),
                "K",
                Some(known_cost("exact", 10.0, 628_992)),
            ),
            candidate(
                "spatial",
                eq_proof("g", "rev-1"),
                "K",
                Some(unknown_cost("exact")),
            ),
            candidate(
                "conflicting_rev",
                eq_proof("g", "rev-2"),
                "C",
                Some(known_cost("full", 1.0, 100)),
            ),
        ];

        // (a) Eligible primary wins with uncertain=true.
        let mut c_ok = ctx(Objective::Auto);
        c_ok.primary_asset = Some("temporal".to_owned());
        let out_ok = evaluate_candidates(pair.clone(), &c_ok);
        assert_eq!(out_ok.selected_asset_id.as_deref(), Some("temporal"));
        assert!(out_ok.uncertain);
        assert_eq!(out_ok.decision_reason, "primary_fallback");
        assert!(out_ok.error.is_none());

        // (b) Missing primary -> pin_required.
        let out_missing = evaluate_candidates(pair.clone(), &ctx(Objective::Auto));
        assert!(out_missing.selected_asset_id.is_none());
        assert!(out_missing.uncertain);
        assert_eq!(out_missing.error.unwrap().code(), ErrorCode::PinRequired);

        // (c) Ineligible primary (conflicting_rev) CANNOT win -> pin_required.
        let mut c_bad = ctx(Objective::Auto);
        c_bad.primary_asset = Some("conflicting_rev".to_owned());
        let out_bad = evaluate_candidates(pair, &c_bad);
        assert!(out_bad.selected_asset_id.is_none());
        assert!(out_bad.uncertain);
        assert_eq!(out_bad.error.unwrap().code(), ErrorCode::PinRequired);
        let bad_row = out_bad
            .rows
            .iter()
            .find(|r| r.asset_id == "conflicting_rev")
            .unwrap();
        assert!(!bad_row.eligible);
        assert!(!bad_row.selected);
    }

    #[test]
    fn missing_secondary_metric_does_not_force_fallback() {
        let mut a = known_cost("exact", 10.0, 500);
        a.estimated_ms = None; // non-objective under Bandwidth!
        let b = known_cost("exact", 5.0, 1000);
        let out = evaluate_candidates(
            vec![
                candidate("a", eq_proof("g", "rev-1"), "K", Some(a)),
                candidate("b", eq_proof("g", "rev-1"), "K", Some(b)),
            ],
            &ctx(Objective::Bandwidth),
        );
        assert_eq!(out.selected_asset_id.as_deref(), Some("a"));
        assert_eq!(out.decision_reason, "cost_optimal");
        assert!(out.error.is_none());
    }

    #[test]
    fn zero_eligible_returns_distinct_rejection_reasons() {
        let mut denied = candidate("a", None, "K", None);
        denied.auth = CandidateAuthStatus::AccessDenied {
            detail: "403".to_owned(),
        };
        let mut unavail = candidate("b", None, "K", None);
        let mut sem = base_semantics("K", &["time", "lat", "lon"]);
        sem.publication_available = false;
        unavail.semantics = Some(sem);

        let out = evaluate_candidates(vec![denied, unavail], &ctx(Objective::Auto));
        assert!(out.selected_asset_id.is_none());
        assert_eq!(out.rows[0].reason, "access_denied");
        assert_eq!(out.rows[1].reason, "unavailable");
        assert_eq!(out.error.unwrap().code(), ErrorCode::Unavailable);
    }
}
