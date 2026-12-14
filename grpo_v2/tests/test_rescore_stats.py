"""offline_rescore statistics found missing in the v2.2 trial (2026-12-09)."""
from __future__ import annotations

from grpo_v2 import offline_rescore as off
from helpers import GT_DEP, JAEGER, LOGS, diag, rollout

ORIG = {"orig_outcome": 0.4, "orig_credit": 3.0, "orig_step": 1.5, "orig_dual_source": 0.5,
        "orig_turn_penalty": -0.1, "orig_truncation": 0.0}


def _row(valid, kind):
    return {"n_tool_calls": 2, "n_valid_types": 2, "n_invalid_turns": 0, "n_denied": 0, "r_out": 0.0, "B": 0.0,
            "outcome_full": False, "conclusion_valid": valid, "penalties": {"fabrication": 0.0},
            "claimed_kind": kind, "confidence": 0.5, "also_code_fix": False, "ground_truth": dict(GT_DEP),
            "records": {"turns": [{"k": "tool", "valid": True}]}}


def test_rescore_keeps_the_original_reward_components():
    rec = {"run": "g2", "variant": "g2", "split": "train", "group_key": "train:0:0", "alert_id": "a0",
           "ground_truth": dict(GT_DEP), "score": 5.0,
           "solution_str": rollout([(JAEGER, "trace 503"), (LOGS, "ERROR x")], diag()), **ORIG}
    out = off.rescore([rec], simple_parser=True)
    assert len(out) == 1 and "error" not in out[0], out
    assert {k: out[0][k] for k in ORIG} == ORIG


def test_claimed_kind_counts_valid_conclusions_only():
    rows = [_row(False, "config")] * 8 + [_row(True, "dependency")] * 2
    q = off.quartile_stats(rows, {}, set())
    assert q["claimed_kind"] == {"dependency": 1.0}
    assert off.quartile_stats([_row(False, "config")], {}, set())["claimed_kind"] == {}
