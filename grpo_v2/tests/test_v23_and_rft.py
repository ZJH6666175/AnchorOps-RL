"""Unit tests for v2.3 reward extensions (+0.25 clean exact-match bonus,
-0.15 forced wrap-up penalty, -0.25 ungrounded high-confidence active-fault
gate, protocol footer stripping), 4-row counterfactual dead-group rates,
11-class badcase classification, and Second-Loop RFT ``export-sft``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import grpo_v2.compute as compute
from grpo_v2 import offline_rescore as off
from grpo_v2.badcases_and_rft import (
    BADCASE_CLASSES,
    analyze_badcases,
    classify_badcase,
    counterfactual_dirty_backflow,
    export_sft_backflow,
)
from grpo_v2.config import BASE_GRID, load_config
from grpo_v2.layered_reward import score_episode
from helpers import FLAG, GIT, GT_DEP, HOOK, JAEGER, KSTAT, LOGS, PARSER, PROM, RAG, bash, cfg, diag, rollout

STEPS = [(JAEGER, "trace: frontend -> payment 503\n[调用进度 1/10]"), (LOGS, "ERROR connection refused to payment:8080\n[调用进度 2/10]")]


def score(sol, gt=GT_DEP, **over):
    return score_episode(sol, gt, cfg(**over), PARSER, HOOK)


def test_protocol_footer_stripping_preserves_exit_codes_and_detects_forced_wrapup():
    failed_step = (JAEGER, "curl: (7) Failed to connect\n(exit_code=7)\n[调用进度 1/10]")
    ok_step = (LOGS, "ERROR connection refused to payment:8080\n[调用进度 2/10]")
    r = score(rollout([failed_step, ok_step], diag(evidence=["payment:8080"])))
    assert r["n_failed"] == 1
    assert r["forced_wrapup"] is False
    assert r["penalties"]["forced_wrapup"] == 0.0

    # Forced wrap-up marker in 10th tool response triggers -0.15 penalty while keeping B on 0.05 grid
    forced_steps = [
        (JAEGER, "trace: frontend -> payment 503\n[调用进度 9/10]"),
        (LOGS, "ERROR connection refused to payment:8080\n[强制收尾] 已达 10 次工具调用上限。现有观测是否已经足够收敛？请输出最终结构化 Diagnosis JSON（严格符合 Diagnosis schema）。"),
    ]
    rf = score(rollout(forced_steps, diag(evidence=["payment 503", "payment:8080"])))
    rv = score(rollout(STEPS, diag(evidence=["payment 503", "payment:8080"])))
    assert rf["forced_wrapup"] is True
    assert rf["penalties"]["forced_wrapup"] == pytest.approx(-0.15)
    assert rv["B"] == pytest.approx(0.75)
    assert rf["B"] == pytest.approx(0.60)
    assert rv["B"] > rf["B"]


def test_v23_full_score_ladder_and_ungrounded_high_conf_gate():
    # 1. Voluntary clean exact hit -> +0.50 + 0.25 = +0.75
    clean_vol = score(rollout(STEPS, diag(evidence=["payment 503", "payment:8080"])))
    # 2. Forced wrap-up clean exact hit -> +0.75 - 0.15 = +0.60
    forced_clean = score(rollout(
        [(JAEGER, "trace: payment 503"), (LOGS, "ERROR payment:8080\n[强制收尾] 已达工具调用上限")],
        diag(evidence=["payment 503"]),
    ))
    # 3. High-confidence active fault with vague prose (0 anchors, >=2 calls) -> -0.25 ungrounded penalty, no clean bonus -> 0.50 - 0.25 = +0.25
    vague_high_conf = score(rollout(STEPS, diag(confidence=0.85, evidence=["日志和调用链存在明显依赖错误"])))
    # 4. Fabricated anchor -> 0.50 - 0.50 = 0.00 (no double penalty from ungrounded_high_conf)
    fabricated = score(rollout(STEPS, diag(confidence=0.85, evidence=["payment 返回 HTTP 599 错误"])))
    # 5. No conclusion -> -0.70
    no_concl = score(rollout(STEPS, None))

    assert clean_vol["B"] == pytest.approx(0.75) and clean_vol["clean_exact_hit"] is True
    assert forced_clean["B"] == pytest.approx(0.60)
    assert vague_high_conf["ungrounded_high_conf"] is True
    assert vague_high_conf["penalties"]["ungrounded_high_conf"] == pytest.approx(-0.25)
    assert vague_high_conf["B"] == pytest.approx(0.25)
    assert fabricated["penalties"]["fabrication"] == pytest.approx(-0.50)
    assert fabricated["penalties"]["ungrounded_high_conf"] == 0.0
    assert fabricated["B"] == pytest.approx(0.00)
    assert no_concl["B"] == pytest.approx(-0.70)
    assert clean_vol["B"] > forced_clean["B"] > vague_high_conf["B"] > fabricated["B"] > no_concl["B"]

    # Honest low-confidence (<0.6) and info_only are exempt from ungrounded_high_conf penalty
    gt_low = {"route": "feishu_low_confidence", "suspect_service": "payment", "remediation_type": "online_op", "expect_kind_any_of": ["dependency"]}
    honest_low = score(rollout(STEPS, diag(confidence=0.35, evidence=["未发现异常指标或错误日志"])), gt=gt_low)
    assert honest_low["penalties"]["ungrounded_high_conf"] == 0.0
    assert honest_low["clean_exact_hit"] is True

    gt_info = {"route": "info_only", "suspect_service": "payment", "remediation_type": "info_only", "expect_kind_any_of": ["config"]}
    honest_info = score(rollout(STEPS, diag(kind="config", remediation_type="info_only", confidence=0.85, evidence=["当前服务健康无需处置"])), gt=gt_info)
    assert honest_info["penalties"]["ungrounded_high_conf"] == 0.0
    assert honest_info["clean_exact_hit"] is True

    # Conservation and grid checks for all cases
    for r in (clean_vol, forced_clean, vague_high_conf, fabricated, no_concl, honest_low, honest_info):
        assert abs(r["B"] / BASE_GRID - round(r["B"] / BASE_GRID)) < 1e-6
        tot = r["T"] + sum(t.get("pos", 0.0) + t.get("pen", 0.0) for t in r["turns"])
        assert tot == pytest.approx(r["B"] + r["S"], abs=1e-9)


def test_g3_std_entrypoint_and_escape_monitoring(tmp_path, monkeypatch):
    monkeypatch.setenv("AIOPS_REWARD_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("AIOPS_RUN_NAME", "arm2_test")
    load_config(refresh=True)
    compute.set_parsers(PARSER, HOOK)
    compute.reset_state()
    try:
        sol_low_escape = rollout(STEPS, diag(confidence=0.30, evidence=["未确认"]))
        val = compute.compute_score_g3_std("aiops_diagnosis", sol_low_escape, GT_DEP, {"split": "train", "index": 0, "alert_id": "a0"})
        log_files = list(tmp_path.glob("*.jsonl"))
        assert len(log_files) == 1
        rec = json.loads(log_files[0].read_text(encoding="utf-8").splitlines()[0])
        assert rec["variant"] == "g3_std" and rec["scale"] == 1.0
        assert val == pytest.approx(rec["B"] + rec["S"])
        assert rec["is_active_fault_gt"] is True and rec["low_conf_on_fault"] is True
    finally:
        compute.set_parsers(None, None)
        compute.reset_state()
        monkeypatch.delenv("AIOPS_REWARD_LOG_DIR")
        monkeypatch.delenv("AIOPS_RUN_NAME")
        load_config(refresh=True)


def test_badcases_11_classes_and_4row_dead_groups_and_export_sft(tmp_path, monkeypatch):
    monkeypatch.setenv("AIOPS_REWARD_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("AIOPS_RUN_NAME", "rft_test")
    monkeypatch.setenv("AIOPS_ROLLOUT_N", "4")
    load_config(refresh=True)
    compute.set_parsers(PARSER, HOOK)
    compute.reset_state()
    try:
        gt_dir = tmp_path / "gt"
        alerts_dir = tmp_path / "train_alerts"
        gt_dir.mkdir()
        alerts_dir.mkdir()
        gt_obj = {
            "remediation_type": "online_op",
            "suspect_service": "payment",
            "expect_route": "feishu_online_op",
            "expect_kind_any_of": ["dependency", "config"],
        }
        (gt_dir / "seed_rft_1.json").write_text(json.dumps(gt_obj), encoding="utf-8")
        (alerts_dir / "seed_rft_1.json").write_text(
            json.dumps({"alertname": "DepFail", "service": "payment", "annotations": {"summary": "payment fail"}}),
            encoding="utf-8",
        )

        # Group of 4 for seed_rft_1: 1 clean hit (p = 0.25 -> in (0, 0.5) RFT window!) + 3 badcases
        clean_sol = rollout(
            [(JAEGER, "trace payment 503"), (LOGS, "ERROR payment connection refused 8080")],
            diag(remediation_detail="manual check", evidence=["trace payment 503", "ERROR payment connection refused 8080"]),
        )
        spray_wrong = rollout(
            [(JAEGER, "t"), (LOGS, "l"), (PROM, "p"), (KSTAT, "k"), (GIT, "g"), (RAG, "r")],
            diag(suspect_service="cart", kind="resource", evidence=["599 fake"]),
        )
        denied_sol = rollout(
            [(JAEGER, "trace 503"), (bash("docker restart redis"), "PreToolUse hook 拒绝执行")],
            diag(evidence=["503"]),
        )
        no_concl_sol = rollout([(JAEGER, "trace 503")], None)

        for idx_s, s in enumerate((clean_sol, spray_wrong, denied_sol, no_concl_sol)):
            r = score_episode(s, GT_DEP, load_config(), PARSER, HOOK)
            # Log as g2 with synthetic high orig score on spray_wrong to verify H5 dirty-backflow counterfactual
            rec = {
                "ts_ns": idx_s, "pid": 1, "seq_idx": idx_s, "variant": "g2", "run": "rft_test",
                "split": "train", "index": 0, "alert_id": "seed_rft_1", "group_key": "train:0:0",
                "ground_truth": dict(GT_DEP), "solution_str": s,
                "score": 7.5 if idx_s == 1 else 2.0,
                "orig_outcome": 0.0, "orig_credit": 6.0, "orig_step": 1.5,
                "orig_dual_source": 0.0, "orig_turn_penalty": 0.0, "orig_truncation": 0.0,
                "scale": 5.0,
                **compute._summary(r, 5.0),
            }
            compute._write_log(rec, load_config())

        # Also log a leaked held_out record with 0.25 pass rate to ensure export-sft NEVER touches non-train splits!
        (gt_dir / "seed_leaked_val.json").write_text(json.dumps(gt_obj), encoding="utf-8")
        r_val = score_episode(clean_sol, GT_DEP, load_config(), PARSER, HOOK)
        compute._write_log({
            "ts_ns": 99, "pid": 1, "seq_idx": 99, "variant": "g2", "run": "rft_test",
            "split": "held_out_clean", "index": 1, "alert_id": "seed_leaked_val", "group_key": "val:1:0",
            "ground_truth": dict(GT_DEP), "solution_str": clean_sol, "score": 3.0, "scale": 5.0,
            **compute._summary(r_val, 5.0),
        }, load_config())

        recs, _ = off.load_logs([str(tmp_path / "logs" / "*.jsonl")])
        rep = off.build_report(recs, off.load_gt_index(str(gt_dir)))
        run_rep = rep["runs"]["rft_test/g2"]
        assert set(run_rep["dead_groups"]) == {"orig", "r_out", "B", "B+S"}

        bc_rep = analyze_badcases(recs, off.load_gt_index(str(gt_dir)), set())
        assert len(BADCASE_CLASSES) == 11
        assert bc_rep["summary"]["rft_routing_counts"]["rft_backflow_0_lt_p_lt_0.5"] == 1
        assert "seed_leaked_val" not in bc_rep["alerts"]

        base_sft = tmp_path / "base_sft.jsonl"
        base_sft.write_text('{"conversations": [{"from": "human", "value": "h"}, {"from": "gpt", "value": "g"}]}\n', encoding="utf-8")
        out_sft = tmp_path / "sft_v10.jsonl"
        stats = export_sft_backflow(
            recs,
            gt_dir=gt_dir,
            train_alerts_dir=alerts_dir,
            base_sft_jsonl=base_sft,
            out_sft_jsonl=out_sft,
            out_traj_dir=tmp_path / "accepted_trajs",
            diagnosis_parser=PARSER,
            hook_classifier=HOOK,
        )
        assert stats["n_selected_trajectories"] == 1
        assert stats["selected_alerts"][0]["alert_id"] == "seed_rft_1"
        assert stats["n_base_sft_subsamples"] == 1
        assert stats["n_new_sft_subsamples"] >= 2
        assert stats["counterfactual_orig_top1_dirty_backflow"]["dirty_rate"] == 1.0
        assert (tmp_path / "accepted_trajs" / "seed_rft_1.json").is_file()
    finally:
        compute.set_parsers(None, None)
        compute.reset_state()
        for k in ("AIOPS_REWARD_LOG_DIR", "AIOPS_RUN_NAME", "AIOPS_ROLLOUT_N"):
            monkeypatch.delenv(k, raising=False)
        load_config(refresh=True)
