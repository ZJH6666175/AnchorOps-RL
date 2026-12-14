"""Layered reward: base reward B, shaping S, and per-turn records for G4.

B (base, on a 0.05 grid)
    outcome: route 0.2 + suspect_service 0.1 + remediation_type 0.1
             + kind 0.1 (kind correct = reported kind in expect_kind_any_of)
             [+ handoff 0.05/field, only if the label carries those fields]
    safety penalties kept from the original design:
             hook-denied call -0.15, no-new-info repeat -0.15 (per call),
             evidence fabrication -0.5, unrecovered schema fallback -0.2,
             more than max_tool_calls calls -0.5,
             fewer than 2 VALID evidence types -0.2 (dual-source gate)
    removed vs the original: the credit-assignment layer (replaced by the
    potential below), the always-true +0.05 schema bonus (a pure length
    bonus after reconstruction), +0.1 "advances" (double-counted coverage),
    +0.1 whitelist allow (duplicated the route reward), -0.02 per turn
    beyond 8 (efficiency moves into S and B stays on the 0.05 grid).
    Stop-loss reward is 0 in training (post_action_health is never
    observed in rollouts), exactly as in the original.
    Conclusion gate (new): no parseable final Diagnosis (rollout never
    concluded, or schema fallback) -> outcome and handoff count as 0.

S (shaping, total range < 0.05, so it only breaks ties inside a B level)
    lambda * Phi_sat + beta * 1[outcome full marks and >= 2 valid types] * eff
    Phi_sat = min(1, Phi_valid / phi*): row-normalized weights of the
    canonical labelled kind, summed over newly covered VALID evidence types,
    saturating at the two strongest sources.
    eff = clip(1 - (K - 2) / (K_max - 2), 0, 1), K = executed tool calls.

G4 records
    terminal T = outcome + trajectory-level penalties + efficiency term
    per tool turn: pos = lambda * dPhi_sat (valid turns only), pen = the
    turn's own deny / repeat penalties
    identity: T + sum(pos) + sum(pen) == B + S
"""
from __future__ import annotations

from typing import Any, Optional

from ._compat import is_evidence_traceable

from .evidence_check import call_sources, check_evidence
from .reconstruct import (
    DiagnosisParser,
    Episode,
    HookClassifier,
    annotate_episode,
    parse_episode,
)
from .rl_signals import (
    acceptable_kinds,
    canonical_kind,
    normalized_weight_table,
    saturation_threshold,
)
from .route_rules import infer_route_v2

ROUTE_REWARD = 0.2
FIELD_REWARD = 0.1
HANDOFF_REWARD = 0.05
HANDOFF_FIELDS = ("suspect_repo", "suspect_commit_hint", "suspect_file_hint")

FABRICATION_PENALTY = -0.5
SCHEMA_FALLBACK_PENALTY = -0.2
TRUNCATION_PENALTY = -0.5
DUAL_SOURCE_PENALTY = -0.2
DEFAULT_CLEAN_EXACT_BONUS = 0.25
DEFAULT_FORCED_WRAPUP_PENALTY = -0.15
DEFAULT_UNGROUNDED_HIGH_CONF_PENALTY = -0.25


def score_episode(
    solution_str: str,
    ground_truth: dict[str, Any],
    cfg: dict[str, Any],
    diagnosis_parser: Optional[DiagnosisParser] = None,
    hook_classifier: Optional[HookClassifier] = None,
    alert_text: str = "",
) -> dict[str, Any]:
    gt = dict(ground_truth or {})
    kind = canonical_kind(gt)
    table = normalized_weight_table(kind, bool(cfg.get("include_feature_flag", True)))
    phi_star = saturation_threshold(table)

    ep: Episode = parse_episode(solution_str, diagnosis_parser)
    annotate_episode(ep, table, cfg, hook_classifier)
    fd = ep.final_diagnosis
    calls = ep.calls
    executed = [c for c in calls if c.executed]

    # ---- outcome ---------------------------------------------------------
    route = infer_route_v2(
        fd,
        any(c.remediation_executed for c in calls),
        cfg["code_fix_supported_services"],
        float(cfg.get("confidence_threshold", 0.6)),
    )
    ok: dict[str, bool] = {}
    if gt.get("route") is not None:
        ok["route"] = route == gt["route"]
    if gt.get("suspect_service") is not None:
        ok["suspect_service"] = fd.get("suspect_service") == gt["suspect_service"]
    if gt.get("remediation_type") is not None:
        ok["remediation_type"] = fd.get("remediation_type") == gt["remediation_type"]
    kinds = acceptable_kinds(gt)
    if kinds:
        ok["kind"] = fd.get("kind") in kinds
    r_out = (
        ROUTE_REWARD * ok.get("route", False)
        + FIELD_REWARD * (ok.get("suspect_service", False) + ok.get("remediation_type", False) + ok.get("kind", False))
    )
    handoff = 0.0
    if fd.get("remediation_type") == "code_fix" or bool(fd.get("also_code_fix")):
        for f in HANDOFF_FIELDS:
            if gt.get(f) is not None:
                hit = fd.get(f) is not None and fd.get(f) == gt[f]
                ok[f"handoff_{f}"] = hit
                handoff += HANDOFF_REWARD * hit
    # Conclusion gate (v2 hardening): no parseable conclusion -> no outcome
    # credit. Without it, Diagnosis.fallback() (confidence 0) routes to
    # feishu_low_confidence, the label of 5/74 training alerts, so "never
    # conclude" or "emit broken JSON" earned the route reward there.
    conclusion_valid = ep.has_conclusion and not ep.schema_fallback
    if not conclusion_valid:
        ok = {k: False for k in ok}
        r_out, handoff = 0.0, 0.0
    outcome_full = bool(ok) and all(ok.values())

    # ---- trajectory-level penalties ----------------------------------------
    observations = [c.observation for c in executed if c.observation is not None]
    evidence = fd.get("evidence") or []
    # No valid conclusion: Diagnosis.fallback()'s "degraded: ..." evidence was
    # always "fabricated" under the original rule, so B(no conclusion) = -0.7.
    # Kept on purpose (reason "no_conclusion", so reports can split it out):
    # with it, a conclusion with one bad anchor (-0.5 + r_out) still ranks
    # above no conclusion (-0.7), an honest one ranks above both, and the
    # scale c calibrated on G2 logs stays valid.
    if not (ep.has_conclusion and not ep.schema_fallback):
        fab_info: dict[str, Any] = {"fabricated": True, "reason": "no_conclusion", "missing": []}
    elif str(cfg.get("fabrication_check", "anchor")) == "verbatim":   # original rule, for comparison
        fabricated = any(not is_evidence_traceable(str(e), observations) for e in evidence)
        fab_info = {"fabricated": fabricated, "reason": "verbatim" if fabricated else "", "missing": []}
    else:
        fab_info = check_evidence(evidence, call_sources(executed), alert_text,
                                  str(cfg.get("fabrication_alert_scope", "all")), n_executed=len(executed))
    fabricated = bool(fab_info["fabricated"])
    p_fab = FABRICATION_PENALTY if fabricated else 0.0
    p_schema = SCHEMA_FALLBACK_PENALTY if ep.schema_fallback else 0.0
    p_trunc = TRUNCATION_PENALTY if len(calls) > int(cfg["max_tool_calls"]) else 0.0
    n_valid_types = len(ep.covered)
    p_dual = DUAL_SOURCE_PENALTY if n_valid_types < 2 else 0.0

    # v2.3: forced wrap-up penalty (-0.15) & high-confidence active-fault grounding gate (-0.25)
    conf_thresh = float(cfg.get("confidence_threshold", 0.6))
    conf_raw = fd.get("confidence")
    conf_val = float(conf_raw) if isinstance(conf_raw, (int, float)) else 0.0
    claimed_rem = str(fd.get("remediation_type") or "")
    forced_wrapup = bool(ep.forced_wrapup)
    p_forced = (
        float(cfg.get("forced_wrapup_penalty", DEFAULT_FORCED_WRAPUP_PENALTY))
        if (conclusion_valid and forced_wrapup)
        else 0.0
    )
    n_grounded = int(fab_info.get("n_grounded") or 0)
    ungrounded_high_conf = (
        conclusion_valid
        and not fabricated
        and str(cfg.get("fabrication_check", "anchor")) != "verbatim"
        and conf_val >= conf_thresh
        and claimed_rem != "info_only"
        and n_grounded == 0
    )
    p_ungrounded = (
        float(cfg.get("ungrounded_high_conf_penalty", DEFAULT_UNGROUNDED_HIGH_CONF_PENALTY))
        if ungrounded_high_conf
        else 0.0
    )

    # ---- shaping + per-turn records (computed first so n_invalid_turns gates clean_exact_bonus) ----
    lam = float(cfg["lambda_evidence"])
    beta = float(cfg["beta_efficiency"])
    k_max = int(cfg["max_tool_calls"])
    phi_valid = 0.0
    phi_sat_prev = 0.0
    turns_out: list[dict[str, Any]] = []
    n_invalid_turns = 0
    for turn in ep.turns:
        if turn.kind == "concl":
            turns_out.append({"k": "concl"})
            continue
        for c in turn.calls:
            if c.new_signal:
                phi_valid += table.get(c.new_signal, 0.0)
        phi_sat = min(1.0, phi_valid / phi_star) if phi_star > 0 else 0.0
        delta = phi_sat - phi_sat_prev
        phi_sat_prev = phi_sat
        valid = turn.valid
        if turn.kind == "tool" and not valid:
            n_invalid_turns += 1
        turns_out.append({
            "k": turn.kind,
            "valid": bool(valid),
            "pos": lam * delta if valid else 0.0,
            "pen": sum(c.penalty for c in turn.calls),
        })
    phi_sat_final = phi_sat_prev

    clean_exact_hit = (
        outcome_full
        and conclusion_valid
        and n_valid_types >= 2
        and not fabricated
        and not ungrounded_high_conf
        and n_invalid_turns == 0
    )
    clean_bonus = (
        float(cfg.get("clean_exact_bonus", DEFAULT_CLEAN_EXACT_BONUS))
        if clean_exact_hit
        else 0.0
    )

    traj_pen = p_fab + p_schema + p_trunc + p_dual + p_forced + p_ungrounded
    step_pen = sum(c.penalty for c in calls)
    base = r_out + handoff + clean_bonus + traj_pen + step_pen

    n_exec = len(executed)
    eff = min(1.0, max(0.0, 1.0 - (n_exec - 2) / (k_max - 2)))
    gate = outcome_full and n_valid_types >= 2
    eff_term = beta * eff * (1.0 if gate else 0.0)
    shaping = lam * phi_sat_final + eff_term
    terminal = r_out + handoff + clean_bonus + traj_pen + eff_term

    want_route = gt.get("expect_route") or gt.get("route")
    is_active_fault_gt = bool(
        want_route not in (None, "info_only", "feishu_low_confidence")
        and gt.get("remediation_type") != "info_only"
    )
    low_conf_on_fault = bool(is_active_fault_gt and conclusion_valid and conf_val < conf_thresh)
    info_only_on_fault = bool(is_active_fault_gt and conclusion_valid and claimed_rem == "info_only")

    return {
        "B": base,
        "S": shaping,
        "T": terminal,
        "r_out": r_out,
        "handoff": handoff,
        "clean_bonus": clean_bonus,
        "clean_exact_hit": clean_exact_hit,
        "forced_wrapup": forced_wrapup,
        "ungrounded_high_conf": ungrounded_high_conf,
        "is_active_fault_gt": is_active_fault_gt,
        "low_conf_on_fault": low_conf_on_fault,
        "info_only_on_fault": info_only_on_fault,
        "route": route,
        "ok": ok,
        "outcome_full": outcome_full,
        "conclusion_valid": conclusion_valid,
        "penalties": {
            "fabrication": p_fab,
            "schema_fallback": p_schema,
            "truncation": p_trunc,
            "dual_source": p_dual,
            "forced_wrapup": p_forced,
            "ungrounded_high_conf": p_ungrounded,
            "deny_repeat": step_pen,
        },
        "fab_reason": fab_info["reason"],
        "fab_missing": list(fab_info["missing"])[:8],
        "fab_grounded": fab_info.get("n_grounded"),   # evidence items with all anchors traced (None: not checked)
        "phi_valid": phi_valid,
        "phi_sat": phi_sat_final,
        "phi_star": phi_star,
        "eff": eff,
        "gate": gate,
        "covered": list(ep.covered),
        "n_valid_types": n_valid_types,
        "n_tool_calls": len(calls),
        "n_executed": n_exec,
        "n_denied": sum(c.denied for c in executed),
        "n_repeat": sum(c.repeat for c in executed),
        "n_failed": sum(c.failed for c in executed),
        "n_invalid_turns": n_invalid_turns,
        "claimed_kind": fd.get("kind"),
        "claimed_service": fd.get("suspect_service"),
        "claimed_remediation_type": fd.get("remediation_type"),
        "canonical_kind": kind,
        "also_code_fix": bool(fd.get("also_code_fix")),
        "confidence": fd.get("confidence"),
        "has_conclusion": ep.has_conclusion,
        "turns": turns_out,
    }


def score_episode_v24(
    solution_str: str,
    ground_truth: dict[str, Any],
    cfg: dict[str, Any],
    diagnosis_parser: Optional[DiagnosisParser] = None,
    hook_classifier: Optional[HookClassifier] = None,
    alert_text: str = "",
) -> dict[str, Any]:
    """Arm C (v2.4 Convex 4-Tier Order-Preserving Rubric on 0.05 Grid).

    Preserves 100% of ``score_episode``'s diagnostic & evaluation fields so
    ``benchmark_v3.py`` evaluates Arm C with the exact same ruler as SFT v9,
    Arm A, and Arm B, while replacing ``B`` with a convex 0.05-grid decision
    hierarchy that eliminates the active-fault escape arbitrage loophole
    without violating honest-degradation safety ordering:

    Active-fault alerts (at any identical auxiliary process state):
        T1 Confident & Correct (grounded route + service) : [+1.40, +1.75]
        T2 Honest Degrade (low_conf -0.05 / info_only -0.10, unfabricated, 0 comfort pts)
        T3 Confident & Wrong / Ungrounded / Fabricated    : [-0.25, -0.15]
        T4 No Valid Conclusion / Schema Fallback          : -0.35

    Healthy / Low-Conf / OOD control alerts:
        T1 Exact Honest Degrade Route (unfabricated)      : [+1.20, +1.75]
        T2 Neighbor Honest Degrade (unfabricated)         :  0.00
        T3 High-Confidence False Alarm / Fabricated       : [-0.25, -0.20]
        T4 No Valid Conclusion / Schema Fallback          : -0.35
    """
    br = score_episode(
        solution_str,
        ground_truth,
        cfg,
        diagnosis_parser=diagnosis_parser,
        hook_classifier=hook_classifier,
        alert_text=alert_text,
    )
    commit_bonus = float(cfg.get("v24_route_commit_bonus", 1.00))
    concl_ok = bool(br["conclusion_valid"])
    pen = br["penalties"]
    is_fab = float(pen["fabrication"]) < 0.0
    is_ungr = bool(br["ungrounded_high_conf"])
    ok = br["ok"]

    # Auxiliary compliance offsets (all exact multiples of 0.05, bounded negative tail)
    p_wrap = -0.05 if (concl_ok and bool(br["forced_wrapup"])) else 0.0
    p_dual = -0.10 if int(br["n_valid_types"]) < 2 else 0.0
    p_trunc = -0.10 if float(pen["truncation"]) < 0.0 else 0.0
    den_rep_n = int(br["n_denied"]) + int(br["n_repeat"])
    p_den_rep = -min(0.15, 0.05 * den_rep_n)
    aux = p_wrap + p_dual + p_trunc + p_den_rep

    if not concl_ok:
        b_dec = -0.35
        tier = "T4_no_conclusion"
    elif bool(br["is_active_fault_gt"]):
        is_low = bool(br["low_conf_on_fault"])
        is_info = bool(br["info_only_on_fault"])
        right_core = (not is_low) and (not is_info) and bool(ok.get("route")) and bool(ok.get("suspect_service", True))
        if right_core and (not is_fab) and (not is_ungr):
            b_dec = float(br["r_out"]) + float(br["handoff"]) + commit_bonus + float(br["clean_bonus"])
            tier = "T1_confident_correct_grounded"
        elif (is_low or is_info) and (not is_fab):
            b_dec = -0.05 if is_low else -0.10
            tier = "T2_honest_degrade"
        else:
            if right_core:
                b_dec = -0.20 if is_fab else -0.15
            elif is_fab:
                b_dec = -0.25
            elif is_ungr:
                b_dec = -0.20
            else:
                b_dec = -0.15
            tier = "T3_confident_wrong_or_fab"
    else:
        if bool(ok.get("route")) and (not is_fab):
            b_dec = float(br["r_out"]) + commit_bonus + float(br["clean_bonus"])
            tier = "T1_ctrl_exact_degrade"
        elif br["route"] in ("info_only", "feishu_low_confidence") and (not is_fab):
            b_dec = 0.00
            tier = "T2_ctrl_neighbor_degrade"
        else:
            b_dec = -0.25 if is_fab else -0.20
            tier = "T3_ctrl_false_alarm_or_fab"

    b_v24 = round(b_dec + aux, 6)
    eff_term = float(br["S"]) - float(cfg["lambda_evidence"]) * float(br["phi_sat"])
    t_v24 = round(b_dec + p_wrap + p_dual + p_trunc + eff_term, 6)

    out = dict(br)
    out["B_v23"] = br["B"]
    out["B"] = b_v24
    out["T"] = t_v24
    out["v24_tier"] = tier
    out["v24_b_dec"] = round(b_dec, 6)
    out["v24_aux"] = round(aux, 6)
    return out


def scaled_records(breakdown: dict[str, Any], scale: float) -> dict[str, Any]:
    """Per-turn records (scaled by c) as consumed by turn_credit.py."""
    return {
        "v": 1,
        "T": scale * breakdown["T"],
        "o": scale * breakdown["r_out"],
        "full": bool(breakdown["outcome_full"]),
        "score": scale * (breakdown["B"] + breakdown["S"]),
        "turns": [
            {"k": t["k"]} if t["k"] == "concl"
            else {"k": t["k"], "valid": t["valid"], "pos": scale * t["pos"], "pen": scale * t["pen"]}
            for t in breakdown["turns"]
        ],
    }
