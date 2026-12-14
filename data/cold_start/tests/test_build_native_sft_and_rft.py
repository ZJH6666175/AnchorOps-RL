"""Unit and end-to-end dataset integrity tests for ``build_native_sft_and_rft.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
COLD_START_DIR = REPO_ROOT / "data" / "cold_start"
for _p in (str(REPO_ROOT), str(COLD_START_DIR), str(REPO_ROOT / "AIops-agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_native_sft_and_rft as builder  # noqa: E402
from grpo_v2.badcases_and_rft import POLLUTION_PATTERNS  # noqa: E402
from grpo_v2.benchmark import _load_diagnosis_json_schema  # noqa: E402
from grpo_v2.benchmark_v3 import SYSTEM_PROMPT_V3  # noqa: E402


def test_five_tool_schema_matches_verl_tool_config() -> None:
    tools_str = builder.load_verl_five_tools_json_str()
    assert isinstance(tools_str, str)
    parsed = json.loads(tools_str)
    assert tuple(t["name"] for t in parsed) == builder.ALLOWED_VERL_TOOLS
    for t in parsed:
        assert set(t.keys()) == {"name", "description", "parameters"}
        assert t["parameters"]["type"] == "object"


def test_trajectory_conversion_strips_hint_skill_structured_output_and_footers() -> None:
    tools_str = builder.load_verl_five_tools_json_str()
    synthetic_traj = {
        "alert_id": "unit_test_001",
        "alert": {
            "alertname": "ServiceErrorSpike",
            "service": "checkout",
            "scenario_hint": "LEAKED_ANSWER_HINT_MUST_BE_REMOVED",
            "annotations": {"summary": "checkout error rate high", "description": "desc"},
        },
        "steps": [
            {
                "tool_name": "Skill",
                "tool_input": {"skill": "dependency-error"},
                "observation": "skill manual loaded",
            },
            {
                "tool_name": "search_past_incidents",
                "tool_input": {"query": "checkout payment unreachable", "top_k": "3", "undeclared_extra": "drop_me"},
                "observation": "Ticket #12: paymentUnreachable=true\n\n[调用进度 1/10：若已取得 ≥2 类独立有效证据足以定位根因，请主动停止]",
            },
            {
                "tool_name": "Bash",
                "tool_input": {"command": "docker ps --filter name=payment", "description": "claude_sdk_leftover"},
                "observation": "payment Up 2 hours\n[强制收尾] 已达 10 次工具调用上限。现有观测是否已经足够收敛？请输出最终结构化 Diagnosis JSON（严格符合 Diagnosis schema）。",
            },
            {
                "tool_name": "StructuredOutput",
                "tool_input": {"summary": "virtual"},
                "observation": "ok",
            },
        ],
        "final_diagnosis": {
            "summary": "paymentUnreachable=true 导致 checkout 报错",
            "kind": "config",
            "suspect_service": "payment",
            "suspect_repo": None,
            "suspect_commit_hint": None,
            "suspect_file_hint": None,
            "remediation_type": "online_op",
            "remediation_detail": "将 paymentUnreachable 恢复为 false，交人工执行。",
            "confidence": 0.85,
            "evidence": [
                "历史工单检索提示 paymentUnreachable=true",
                "docker ps 显示 payment Up 2 hours",
            ],
            "time_window": {"from": "2026-07-01T00:00:00Z", "to": None},
            "also_code_fix": False,
            "executed_actions": [],
            "schema_fallback_triggered": False,
        },
    }

    row = builder.trajectory_to_sharegpt_row(synthetic_traj, tools_json_str=tools_str)
    blob = json.dumps(row, ensure_ascii=False)
    conv_blob = json.dumps(row["conversations"], ensure_ascii=False)
    assert "LEAKED_ANSWER_HINT_MUST_BE_REMOVED" not in blob
    assert "scenario_hint" not in blob
    assert "[调用进度" not in conv_blob
    assert "[强制收尾]" not in conv_blob
    assert "10 次工具调用上限" not in conv_blob

    convs = row["conversations"]
    # human + (fc1, obs1) + (fc2, obs2) + gpt = 6 turns (Skill & StructuredOutput dropped)
    assert [c["from"] for c in convs] == [
        "human",
        "function_call",
        "observation",
        "function_call",
        "observation",
        "gpt",
    ]
    fc1 = json.loads(convs[1]["value"])
    assert fc1["name"] == "mcp__aiops_rag__search_past_incidents"
    diag = json.loads(convs[-1]["value"])
    assert "executed_actions" not in diag
    assert diag["time_window"] is None


def test_leakage_guard_rejects_frozen_val_id_if_injected(tmp_path: Path) -> None:
    if not builder.DEFAULT_VAL_FROZEN_PATH.is_file():
        pytest.skip("Local val_v3_frozen.jsonl artifact not bundled in public core package")
    val_ids, _ = builder.load_frozen_val_guard()
    assert len(val_ids) == 34
    leaked_id = sorted(val_ids)[0]
    fake_log = tmp_path / "rollout_rewards_fake.jsonl"
    fake_log.write_text(
        json.dumps({
            "split": "train",
            "run": "fake",
            "pid": 1,
            "seq_idx": 1,
            "alert_id": leaked_id,
            "conclusion_valid": True,
            "outcome_full": True,
            "n_valid_types": 2,
            "n_denied": 0,
            "penalties": {"fabrication": 0.0, "ungrounded_high_conf": 0.0},
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        builder.mine_rft_backflow_rows([fake_log])


def test_generated_sft_and_rft_files_pass_100_percent_integrity_gates() -> None:
    sft_path = COLD_START_DIR / "aiops_sft_native_clean.jsonl"
    rft_path = COLD_START_DIR / "aiops_rft_native_clean.jsonl"
    report_path = COLD_START_DIR / "_native_sft_rft_build_report.json"
    if not (sft_path.is_file() and rft_path.is_file()):
        pytest.skip("Generated SFT/RFT JSONL datasets not bundled in public core package")
    assert sft_path.is_file() and rft_path.is_file() and report_path.is_file()

    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rft_rows = [json.loads(ln) for ln in rft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert len(sft_rows) == 63
    assert len(rft_rows) > len(sft_rows)
    assert len(rft_rows) == 63 + report["rft_native"]["n_grpo_backflow_rows"]

    schema_keys = set(_load_diagnosis_json_schema()["properties"].keys())
    val_ids, val_fps = builder.load_frozen_val_guard()

    # Verify 0 leakage of val_v3_frozen in backflow solved IDs & fingerprints
    solved_bf_ids = set(report["backflow_mining_stats"]["solved_train_alert_ids"])
    assert solved_bf_ids.isdisjoint(val_ids)

    for ds_name, rows in (("sft_native", sft_rows), ("rft_native", rft_rows)):
        for idx, r in enumerate(rows):
            builder.validate_sharegpt_row(r, alert_id=f"{ds_name}_{idx}")
            assert r["system"] == SYSTEM_PROMPT_V3
            diag = json.loads(r["conversations"][-1]["value"])
            assert set(diag.keys()) == schema_keys
            # Verify 0 pollution patterns in any non-system conversation turn
            conv_blob = json.dumps(r["conversations"][1:], ensure_ascii=False)
            for pat in POLLUTION_PATTERNS:
                assert pat not in conv_blob, f"Pollution pattern {pat!r} found in {ds_name} row {idx}"

    # Verify backflow rows specifically have 0 overlap with all 34 val_v3_frozen alert prompts
    val_prompts = {
        json.loads(ln)["prompt"][1]["content"]
        for ln in (REPO_ROOT / "grpo" / "verl_data" / "val_v3_frozen.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    for idx, r in enumerate(rft_rows[63:], start=63):
        assert r["conversations"][0]["value"] not in val_prompts, f"Backflow row {idx} prompt matches val_v3_frozen!"

    # Verify honest low-confidence degradation coverage was restored (not starved to 0)
    bf_low_conf = sum(
        float(json.loads(r["conversations"][-1]["value"])["confidence"]) < 0.6
        for r in rft_rows[63:]
    )
    assert bf_low_conf >= 10, f"Expected >= 10 honest low-confidence backflow rows, got {bf_low_conf}"


def test_disable_progress_footer_switch_and_five_way_report_dryrun(monkeypatch: pytest.MonkeyPatch) -> None:
    from grpo_v2.benchmark_v3 import evaluate_v3_rollouts, render_v3_eval_markdown
    from verl_adapter.env_coordinator import AIOPS_DISABLE_PROGRESS_FOOTER_ENV, format_convergence_footer

    monkeypatch.delenv(AIOPS_DISABLE_PROGRESS_FOOTER_ENV, raising=False)
    assert "[调用进度 3/10" in format_convergence_footer(3, 10)
    assert "[强制收尾]" in format_convergence_footer(10, 10)

    monkeypatch.setenv(AIOPS_DISABLE_PROGRESS_FOOTER_ENV, "1")
    assert format_convergence_footer(3, 10) == ""
    assert format_convergence_footer(10, 10) == ""

    gt_dir = COLD_START_DIR / "ground_truth"
    gt_index = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))}
    val_logs = sorted((REPO_ROOT / "logs" / "rollout_rewards").glob("*.jsonl"))
    if not val_logs:
        return
    rows = []
    seen = set()
    for f in val_logs:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "error" in r or r.get("split") == "train":
                continue
            k = (r.get("run"), r.get("pid"), r.get("seq_idx"))
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    rep = evaluate_v3_rollouts(rows, gt_index=gt_index, baseline_run="gate1a_sft_v9_val/g3")
    md = render_v3_eval_markdown(rep)
    assert "gate1a_sft_v9_val/g3" in md
    assert "route_accuracy_all_31" in next(iter(rep["paired_bootstrap_vs_baseline"].values()))
