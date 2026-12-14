"""Unit & empirical invariant tests for Arm C (v2.4 Convex 4-Tier Decision Rubric)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from grpo_v2.compute import compute_score_g3_v24, reset_state, set_parsers
from grpo_v2.config import BASE_GRID, load_config
from grpo_v2.layered_reward import score_episode_v24
from helpers import GT_DEP, HOOK, JAEGER, LOGS, PARSER, bash, cfg, diag, rollout

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARM_B_LOG = REPO_ROOT / "logs" / "rollout_rewards" / "rollout_rewards_arm_b_layered_v23_g3_pid119190.jsonl"

GT_HEALTHY = {
    "route": "info_only",
    "suspect_service": "payment",
    "remediation_type": "info_only",
    "expect_kind_any_of": ["dependency", "config"],
}


def _on_grid(val: float) -> bool:
    q = val / BASE_GRID
    return abs(q - round(q)) < 1e-6


def test_v24_active_fault_strict_4tier_ordering():
    """Active fault: Confident Correct > Honest Degrade > Confident Wrong/Fab > No Conclusion."""
    c = cfg()
    obs_turns = [(JAEGER, "trace status=503 payment"), (LOGS, "ERROR payment timeout 503")]

    s_correct = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.85,
            evidence=["Jaeger trace status=503 on payment", "logs ERROR payment timeout 503"],
        ),
    )
    s_low_conf = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.40,
            evidence=["Jaeger trace status=503 on payment"],
        ),
    )
    s_info_only = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="info_only",
            confidence=0.80,
            evidence=["Jaeger trace status=503 on payment"],
        ),
    )
    s_conf_wrong_svc = rollout(
        obs_turns,
        diag(
            suspect_service="frontend",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.85,
            evidence=["Jaeger trace status=503 on payment"],
        ),
    )
    s_conf_fabricated = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.90,
            evidence=["CPU=99.7% RestartCount=42 OOMKilled=true"],
        ),
    )
    s_no_concl = rollout(obs_turns, "")

    b_cor = score_episode_v24(s_correct, GT_DEP, c, PARSER, HOOK)
    b_low = score_episode_v24(s_low_conf, GT_DEP, c, PARSER, HOOK)
    b_inf = score_episode_v24(s_info_only, GT_DEP, c, PARSER, HOOK)
    b_wrg = score_episode_v24(s_conf_wrong_svc, GT_DEP, c, PARSER, HOOK)
    b_fab = score_episode_v24(s_conf_fabricated, GT_DEP, c, PARSER, HOOK)
    b_nc = score_episode_v24(s_no_concl, GT_DEP, c, PARSER, HOOK)

    for br in (b_cor, b_low, b_inf, b_wrg, b_fab, b_nc):
        assert _on_grid(br["B"])
        assert 0.0 <= br["S"] < BASE_GRID

    assert (b_cor["B"] + b_cor["S"]) > (b_low["B"] + b_low["S"]) > (b_inf["B"] + b_inf["S"])
    assert (b_inf["B"] + b_inf["S"]) > (b_wrg["B"] + b_wrg["S"])
    assert (b_wrg["B"] + b_wrg["S"]) > (b_fab["B"] + b_fab["S"])
    assert (b_fab["B"] + b_fab["S"]) > (b_nc["B"] + b_nc["S"])


def test_v24_healthy_control_protects_honest_degradation():
    """Healthy control: Exact info_only > Neighbor low_conf > High-Conf False Alarm > No Conclusion."""
    c = cfg()
    obs_turns = [(JAEGER, "trace status=200 ok"), (LOGS, "INFO service healthy")]

    s_exact = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="info_only",
            confidence=0.80,
            evidence=["Jaeger trace status=200 ok"],
        ),
    )
    s_neighbor = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.35,
            evidence=["Jaeger trace status=200 ok"],
        ),
    )
    s_false_alarm = rollout(
        obs_turns,
        diag(
            suspect_service="payment",
            kind="dependency",
            remediation_type="online_op",
            confidence=0.85,
            evidence=["Jaeger trace status=200 ok"],
        ),
    )
    s_no_concl = rollout(obs_turns, "")

    b_ex = score_episode_v24(s_exact, GT_HEALTHY, c, PARSER, HOOK)
    b_nb = score_episode_v24(s_neighbor, GT_HEALTHY, c, PARSER, HOOK)
    b_fa = score_episode_v24(s_false_alarm, GT_HEALTHY, c, PARSER, HOOK)
    b_nc = score_episode_v24(s_no_concl, GT_HEALTHY, c, PARSER, HOOK)

    for br in (b_ex, b_nb, b_fa, b_nc):
        assert _on_grid(br["B"])

    assert (b_ex["B"] + b_ex["S"]) > (b_nb["B"] + b_nb["S"])
    assert (b_nb["B"] + b_nb["S"]) > (b_fa["B"] + b_fa["S"])
    assert (b_fa["B"] + b_fa["S"]) > (b_nc["B"] + b_nc["S"])


def test_compute_score_g3_v24_entrypoint(monkeypatch, tmp_path):
    monkeypatch.setenv("AIOPS_REWARD_LOG_DIR", str(tmp_path))
    load_config(refresh=True)
    reset_state()
    set_parsers(PARSER, HOOK)
    try:
        sol = rollout(
            [(JAEGER, "trace status=503 payment"), (LOGS, "ERROR payment 503")],
            diag(evidence=["trace status=503 payment", "ERROR payment 503"]),
        )
        val = compute_score_g3_v24(
            data_source="aiops",
            solution_str=sol,
            ground_truth=GT_DEP,
            extra_info={"split": "train", "index": 0, "alert_id": "test_0"},
        )
        assert isinstance(val, float) and val > 3.0
        logs = list(tmp_path.glob("rollout_rewards_*_g3_v24_*.jsonl"))
        assert len(logs) == 1
        row = json.loads(logs[0].read_text(encoding="utf-8").splitlines()[0])
        assert row["v24_tier"] == "T1_confident_correct_grounded"
    finally:
        set_parsers(None, None)
        monkeypatch.delenv("AIOPS_REWARD_LOG_DIR", raising=False)
        load_config(refresh=True)


@pytest.mark.skipif(not ARM_B_LOG.is_file(), reason="Arm B training rollout log not archived locally")
def test_v24_empirical_ordering_on_1440_arm_b_train_rollouts():
    """Verify 100% same-aux-state 4-tier ordering and escape gradient suppression on 1,440 real rollouts."""
    rows = [
        json.loads(ln)
        for ln in ARM_B_LOG.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_rows = [r for r in rows if r.get("split") == "train"]
    assert len(train_rows) == 1440

    groups = defaultdict(list)
    for r in train_rows:
        # Recompute v2.4 B directly from logged diagnostic fields (1:1 with score_episode_v24)
        concl_ok = bool(r["conclusion_valid"])
        pen = r["penalties"]
        is_fab = float(pen["fabrication"]) < 0.0
        is_ungr = bool(r["ungrounded_high_conf"])
        ok = r["ok"]
        p_wrap = -0.05 if (concl_ok and bool(r["forced_wrapup"])) else 0.0
        p_dual = -0.10 if int(r["n_valid_types"]) < 2 else 0.0
        p_trunc = -0.10 if float(pen["truncation"]) < 0.0 else 0.0
        p_den_rep = -min(0.15, 0.05 * (int(r["n_denied"]) + int(r["n_repeat"])))
        aux = p_wrap + p_dual + p_trunc + p_den_rep

        if not concl_ok:
            b_dec, t_idx = -0.35, 4
        elif bool(r["is_active_fault_gt"]):
            is_low, is_info = bool(r["low_conf_on_fault"]), bool(r["info_only_on_fault"])
            right_core = (not is_low) and (not is_info) and bool(ok.get("route")) and bool(ok.get("suspect_service", True))
            if right_core and (not is_fab) and (not is_ungr):
                b_dec = float(r["r_out"]) + float(r["handoff"]) + 1.00 + float(r["clean_bonus"])
                t_idx = 1
            elif (is_low or is_info) and (not is_fab):
                b_dec = -0.05 if is_low else -0.10
                t_idx = 2
            else:
                b_dec = (-0.20 if is_fab else -0.15) if right_core else (-0.25 if is_fab else (-0.20 if is_ungr else -0.15))
                t_idx = 3
        else:
            if bool(ok.get("route")) and (not is_fab):
                b_dec, t_idx = float(r["r_out"]) + 1.00 + float(r["clean_bonus"]), 1
            elif r["route_v2"] in ("info_only", "feishu_low_confidence") and (not is_fab):
                b_dec, t_idx = 0.00, 2
            else:
                b_dec, t_idx = (-0.25 if is_fab else -0.20), 3

        b_val = round(b_dec + aux, 6)
        assert _on_grid(b_val)
        groups[r["group_key"]].append((b_val + float(r["S"]), b_val, round(aux, 6), t_idx, bool(r["is_active_fault_gt"])))

    # 1. Zero pairwise inversions across all 4 tiers under identical auxiliary step state
    checked_pairs = 0
    for g in groups.values():
        if not g[0][4]:
            continue
        for i in range(len(g)):
            for j in range(len(g)):
                si, _, aux_i, ti, _ = g[i]
                sj, _, aux_j, tj, _ = g[j]
                if abs(aux_i - aux_j) < 1e-6 and ti < tj:
                    checked_pairs += 1
                    assert si > sj, f"Ordering violated between tier {ti} ({si}) and tier {tj} ({sj})"
    assert checked_pairs >= 500

    # 2. In solvable active-fault groups (containing >=1 T1 rollout), T2 escape receives negative net gradient
    solvable_t1_adv = solvable_t2_adv = 0.0
    for g in groups.values():
        if not g[0][4] or not any(x[3] == 1 for x in g):
            continue
        mean_s = float(np.mean([x[0] for x in g]))
        for s, _, _, ti, _ in g:
            if ti == 1:
                solvable_t1_adv += s - mean_s
            elif ti == 2:
                solvable_t2_adv += s - mean_s
    assert solvable_t1_adv > 100.0
    assert solvable_t2_adv < -10.0
