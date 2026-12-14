"""offline_rescore: calibration, misspecification metrics, G4 preconditions,
drift, and the CLI on logs produced by the real entry points."""
from __future__ import annotations

import json

import pytest

import grpo_v2.compute as compute
from grpo_v2 import offline_rescore as off
from grpo_v2.config import load_config
from helpers import GT_DEP, HOOK, JAEGER, LOGS, PARSER, PROM, bash, diag, rollout


def R(group, r_out, B, S=0.0, score=None, variant="g3", calls=2, turns=None, **kw):
    rec = {"run": "t", "variant": variant, "pid": 1, "group_key": f"train:{group}:0", "split": "train",
           "r_out": r_out, "B": B, "S": S, "score": B + S if score is None else score, "scale": 1.0,
           "n_tool_calls": calls, "n_valid_types": 2, "n_invalid_turns": 0, "n_denied": 0,
           "outcome_full": r_out >= 0.5, "conclusion_valid": True, "penalties": {"fabrication": 0.0},
           "claimed_kind": "dependency", "confidence": 0.9, "also_code_fix": False, "ts_ns": 0,
           "ground_truth": dict(GT_DEP), "records": {"turns": turns or [{"k": "tool", "valid": True}, {"k": "concl"}]}}
    rec.update(kw)
    return rec


def test_calibrate_uses_non_degenerate_groups():
    recs = [R(0, 0, b) for b in (0.0, 0.5, 0.5, 0.0)] + [R(1, 0, 0.3) for _ in range(4)]
    res = off.calibrate(recs)
    assert res["frac_degenerate_groups"] == pytest.approx(0.5)
    assert res["suggested_reward_scale"] == pytest.approx(round(1 / 0.288675, 2))


def test_inversion_and_spray_top_detect_the_original_reward():
    # group: correct+precise vs wrong+spray; the original reward prefers the spray
    recs = [R(0, 0.5, 0.5, 0.04, score=3.4, variant="g2", calls=2),
            R(0, 0.0, 0.0, 0.03, score=7.0, variant="g2", calls=6)]
    g = off.train_groups(recs)
    assert off.inversion_rate(g, off.SCORES["orig"])["rate"] == 1.0
    assert off.inversion_rate(g, off.SCORES["B+S"])["rate"] == 0.0
    assert off.spray_top_rate(g, off.SCORES["orig"])["rate"] == 1.0
    assert off.spray_top_rate(g, off.SCORES["B+S"])["rate"] == 0.0


def test_variance_decomposition_of_the_original_reward():
    comp = dict(orig_dual_source=0.0, orig_turn_penalty=0.0, orig_truncation=0.0)
    recs = [R(0, 0.5, 0.5, score=3.4, variant="g2", orig_outcome=0.5, orig_credit=2.7, orig_step=0.2, **comp),
            R(0, 0.0, 0.0, score=7.0, variant="g2", orig_outcome=0.0, orig_credit=5.9, orig_step=1.1, **comp)]
    vs = off.variance_decomposition(off.train_groups(recs))
    sh = vs["share"]
    assert sum(sh.values()) == pytest.approx(1.0) and sh["residual"] == pytest.approx(0.0)
    assert sh["credit"] > 0.8 and sh["outcome"] < 0   # within-group signal anti-correlated with outcome


def test_tie_break_coverage():
    recs = [R(0, 0.5, 0.5, 0.045), R(0, 0.5, 0.5, 0.039), R(1, 0.5, 0.5, 0.03), R(1, 0.5, 0.5, 0.03)]
    tb = off.tie_break_coverage(off.train_groups(recs))
    assert tb["frac_B_constant"] == 1.0 and tb["frac_rescued_by_S"] == 0.5


def test_g4_preconditions_and_verdict():
    bad = [{"k": "tool", "valid": True}, {"k": "tool", "valid": False}, {"k": "concl"}]
    recs = [R(0, 0.5, 0.35, turns=bad), R(0, 0.0, 0.0),                       # blocked turn in the winner
            R(1, 0.0, -0.2, 0.03), R(1, 0.0, -0.2, 0.01)]                     # all-fail, S differs
    p = off.g4_preconditions(off.train_groups(recs))
    assert p["frac_invalid_turns_pushed_up"] == 1.0
    assert p["all_fail_groups"] == 1 and p["frac_all_fail_groups_with_conclusion_advantage"] == 1.0
    assert "run G4" in off.g4_verdict(p)


def test_drift_tracks_hybrid_flag_and_overconfidence():
    gt_index = {
        "hyb": {"remediation_type": "online_op", "expect_also_code_fix": True, "suspect_service": "ad",
                "expect_route": "auto_remediated", "expect_kind_any_of": ["config"]},
        "low": {"remediation_type": "online_op", "suspect_service": "cart",
                "expect_route": "feishu_low_confidence", "expect_kind_any_of": ["resource"]},
    }
    hybrids = off.nonrec_hybrid_ids(gt_index)
    assert hybrids == {"hyb"}
    recs = []
    for k in range(8):
        recs.append(R(k, 0.5, 0.5, alert_id="hyb", also_code_fix=k < 4, ts_ns=k, claimed_kind="config"))
        recs.append(R(k, 0.2, 0.2, alert_id="low", confidence=0.9 if k >= 4 else 0.3, ts_ns=k, claimed_kind="resource"))
    q = off.drift(recs, gt_index, hybrids)
    assert q[0]["hybrid_flag_rate"] == 1.0 and q[3]["hybrid_flag_rate"] == 0.0
    assert q[0]["overconfidence_rate"] == 0.0 and q[3]["overconfidence_rate"] == 1.0
    assert q[0]["kind_acc"] == 1.0


def test_cli_on_logs_from_the_real_entry_points(tmp_path, monkeypatch):
    monkeypatch.setenv("AIOPS_REWARD_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("AIOPS_RUN_NAME", "smoke")
    load_config(refresh=True)
    compute.set_parsers(PARSER, HOOK)
    compute.reset_state()
    try:
        n = load_config()["rollout_n"]
        blocked = bash("docker restart redis")
        base_sols = [
            rollout([(JAEGER, "trace 503"), (LOGS, "ERROR x")], diag()),
            rollout([(JAEGER, "trace 503"), (blocked, "PreToolUse hook 拒绝执行"), (LOGS, "ERROR x")], diag()),
            rollout([(JAEGER, "t"), (LOGS, "l"), (PROM, "p")], diag(suspect_service="cart")),
            rollout([(JAEGER, "t")], diag()),
            rollout([(JAEGER, "t"), (LOGS, "l")], None),
            rollout([(LOGS, "l"), (JAEGER, "t")], diag(kind="config")),
        ]
        sols = [base_sols[i % len(base_sols)] for i in range(n)]
        for idx in range(3):
            for s in sols:
                compute.compute_score_g3("aiops_diagnosis", s, GT_DEP, {"split": "train", "index": idx, "alert_id": f"a{idx}"})
                compute.compute_score_g4("aiops_diagnosis", s, GT_DEP, {"split": "train", "index": idx, "alert_id": f"a{idx}"})
        pattern = str(tmp_path / "logs" / "*.jsonl")
        assert off.main(["calibrate", "--logs", pattern]) == 0
        out_md, out_json = tmp_path / "r.md", tmp_path / "r.json"
        assert off.main(["report", "--logs", pattern, "--gt-dir", str(tmp_path / "none"),
                         "--out", str(out_md), "--json", str(out_json)]) == 0
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert set(rep["runs"]) == {"smoke/g3", "smoke/g4"}
        e = rep["runs"]["smoke/g3"]
        assert e["n_groups"] == 3 and e["n_errors"] == 0
        assert e["g4_preconditions"]["frac_invalid_turns"] > 0
        share = e["variance_share"]["share"]
        assert sum(share.values()) == pytest.approx(1.0) and abs(share["residual"]) < 1e-9
        assert "G4 preconditions" in out_md.read_text(encoding="utf-8")
        assert off.main(["rescore", "--logs", pattern, "--out", str(tmp_path / "re.jsonl"), "--simple-parser"]) == 0
        re_recs = [json.loads(x) for x in (tmp_path / "re.jsonl").read_text(encoding="utf-8").splitlines()]
        assert re_recs and all("error" not in r and "B" in r for r in re_recs)
    finally:
        compute.set_parsers(None, None)
        compute.reset_state()
        monkeypatch.delenv("AIOPS_REWARD_LOG_DIR")
        monkeypatch.delenv("AIOPS_RUN_NAME")
        load_config(refresh=True)
