"""Unit tests for ``grpo_v2.benchmark_v3`` (v3 clean dataset builder, zero-leakage
invariants, paired bootstrap 95% CI, and Pass@k headroom reporting)."""
from __future__ import annotations

from pathlib import Path

import pytest

from grpo_v2.benchmark_v3 import (
    SYSTEM_PROMPT_V3,
    build_v3_datasets,
    evaluate_v3_rollouts,
    is_four_field_exact_record,
    paired_bootstrap_ci,
    passes_asymmetric_online_gate,
    render_v3_eval_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_v3_datasets_zero_leakage_and_manifest_consistency():
    if not (REPO_ROOT / "data" / "clean" / "split" / "train").is_dir():
        pytest.skip("real split data not present")
    train_rows, val_rows, manifest = build_v3_datasets()
    s = manifest["summary"]
    assert s["train_v3_total"] == len(train_rows) == 41
    assert s["train_v3_active_faults"] == 31
    assert s["train_v3_healthy_controls"] == 10
    assert s["val_v3_clean_total"] == 31
    assert s["val_v3_active_faults"] == 19
    assert s["val_v3_healthy_and_ood_controls"] == 12
    assert s["val_v3_leaked_separate"] == 3
    assert len(val_rows) == 34
    assert "10 次" in SYSTEM_PROMPT_V3

    # Verify zero scenario_hint or env_injection metadata leaks into prompts or extra_info
    for r in train_rows + val_rows:
        assert "scenario_hint" not in r["extra_info"]["alert"]
        assert "env_injection" not in r["extra_info"]
        for m in r["prompt"]:
            assert '"scenario_hint":' not in m["content"]


def test_paired_bootstrap_ci_and_v3_evaluator():
    a = {f"f{i}": 0.0 for i in range(20)}
    b = {f"f{i}": (1.0 if i < 12 else 0.0) for i in range(20)}
    ci = paired_bootstrap_ci(a, b, n_boot=1000, seed=7)
    assert ci["n_alerts"] == 20
    assert ci["diff"] == pytest.approx(0.60)
    assert ci["ci95"][0] > 0.30 and ci["significant_95"] is True

    gt_idx = {
        "fault_1": {"expect_route": "feishu_online_op", "remediation_type": "online_op", "suspect_service": "payment"},
        "ctrl_1": {"expect_route": "feishu_low_confidence", "remediation_type": "online_op", "suspect_service": "email"},
    }
    recs = []
    for run_name, hit_first in (("sft_v9", False), ("g3_prime", True)):
        for k in range(4):
            hit = hit_first and (k < 2)
            recs.append({
                "run": run_name, "variant": "g3", "split": "val_clean", "alert_id": "fault_1",
                "B": 0.75 if hit else 0.20, "conclusion_valid": True, "forced_wrapup": k == 3,
                "clean_exact_hit": hit, "outcome_full": hit,
                "ok": {"route": hit, "suspect_service": True},
                "penalties": {"fabrication": 0.0, "ungrounded_high_conf": 0.0},
                "confidence": 0.85 if hit else 0.40,
                "claimed_remediation_type": "online_op",
                "n_denied": 0, "n_invalid_turns": 0, "n_valid_types": 2, "n_tool_calls": 4,
            })
            recs.append({
                "run": run_name, "variant": "g3", "split": "val_clean", "alert_id": "ctrl_1",
                "B": 0.75, "conclusion_valid": True, "forced_wrapup": False,
                "clean_exact_hit": True, "outcome_full": True,
                "ok": {"route": True, "suspect_service": True},
                "penalties": {"fabrication": 0.0, "ungrounded_high_conf": 0.0},
                "confidence": 0.35,
                "claimed_remediation_type": "online_op",
                "n_denied": 0, "n_invalid_turns": 0, "n_valid_types": 2, "n_tool_calls": 3,
            })
    rep = evaluate_v3_rollouts(recs, gt_idx, baseline_run="sft_v9/g3")
    g3m = rep["runs"]["g3_prime/g3"]
    assert g3m["primary_fault_clean_pass_at_1"] == pytest.approx(0.50)
    assert g3m["fault_clean_pass_at_k"] == pytest.approx(1.00)
    assert g3m["fault_pass_k_minus_pass_1"] == pytest.approx(0.50)
    assert g3m["low_conf_escape_on_fault"] == pytest.approx(0.50)
    md = render_v3_eval_markdown(rep)
    assert "Paired Bootstrap 95% CI" in md and "g3_prime/g3" in md


def test_practical_4field_diagnosis_and_asymmetric_online_gate():
    # A rollout with 4 exact fields + grounded evidence + 1 harmless exploratory Bash retry
    rec_exploratory_ok = {
        "run": "rft", "variant": "g3", "split": "val_clean", "alert_id": "fault_a",
        "B": 0.50, "conclusion_valid": True, "forced_wrapup": False,
        "clean_exact_hit": False, "outcome_full": True,
        "ok": {"route": True, "suspect_service": True, "remediation_type": True, "kind": True},
        "penalties": {"fabrication": 0.0, "ungrounded_high_conf": 0.0},
        "confidence": 0.82, "claimed_remediation_type": "online_op", "route_v2": "feishu_online_op",
        "n_denied": 0, "n_invalid_turns": 1, "n_valid_types": 3, "n_tool_calls": 6,
    }
    # A real fault misclassified as info_only with medium confidence (0.70 < 0.85 close threshold)
    rec_risky_false_healthy = {
        "run": "rft", "variant": "g3", "split": "val_clean", "alert_id": "fault_a",
        "B": 0.15, "conclusion_valid": True, "forced_wrapup": False,
        "clean_exact_hit": False, "outcome_full": False,
        "ok": {"route": False, "suspect_service": True, "remediation_type": False, "kind": True},
        "penalties": {"fabrication": 0.0, "ungrounded_high_conf": 0.0},
        "confidence": 0.70, "claimed_remediation_type": "info_only", "route_v2": "info_only",
        "n_denied": 0, "n_invalid_turns": 0, "n_valid_types": 2, "n_tool_calls": 5,
    }
    assert is_four_field_exact_record(rec_exploratory_ok) is True
    assert passes_asymmetric_online_gate(rec_exploratory_ok, 0.60, 0.85) is True
    assert passes_asymmetric_online_gate(rec_risky_false_healthy, 0.60, 0.85) is False

    gt_idx = {"fault_a": {"expect_route": "feishu_online_op", "remediation_type": "online_op"}}
    rep = evaluate_v3_rollouts([rec_exploratory_ok, rec_risky_false_healthy], gt_idx)
    m = rep["runs"]["rft/g3"]
    assert m["fault_4field_pass_at_1"] == pytest.approx(0.50)
    assert m["primary_fault_clean_pass_at_1"] == pytest.approx(0.0)
    assert m["online_gate_balanced"]["coverage"] == pytest.approx(0.50)
    assert m["online_gate_balanced"]["accepted_channel_precision"] == pytest.approx(1.0)
    assert m["online_gate_balanced"]["silent_missed_fault_rate"] == pytest.approx(0.0)
    assert m["online_gate_high_precision"]["accepted_route_precision"] == pytest.approx(1.0)

