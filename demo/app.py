"""Hugging Face Spaces Gradio App: AnchorOps-RL Trajectory & Verifiable Reward Sandbox.

Zero-GPU interactive showcase for:
1) 3-Model Live Container Rollout Comparison (Untrained Base vs Unclipped GRPO vs Final Multi-Turn RFT)
2) Interactive Key-Field Anti-Hallucination & Clipped Process Reward Evaluator (2c < Delta)
3) 31-Alert Held-Out Evaluation Table (Paired Bootstrap 95% CI)

Run locally:
    pip install gradio
    python demo/app.py
"""
from __future__ import annotations

import copy
import html
import json
from pathlib import Path
from typing import Any

from anchor_judge import score_diagnosis_interactive

CASES_PATH = Path(__file__).resolve().parent / "sample_cases.json"
CASES: list[dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))
CASE_BY_TITLE: dict[str, dict[str, Any]] = {c["title"]: c for c in CASES}
CASE_TITLES: list[str] = [c["title"] for c in CASES]


def format_alert_banner(case: dict[str, Any]) -> str:
    gt = case["ground_truth"]
    kinds = ", ".join(gt.get("expect_kind_any_of") or [])
    alert_preview = (case.get("alert_text") or "").strip()
    if len(alert_preview) > 700:
        alert_preview = alert_preview[:700] + " ..."
    return (
        f"### `{case['alert_id']}` — {case['summary']}\n"
        f"- **Ground Truth Label**: `suspect_service = {gt['suspect_service']}` · "
        f"`remediation_type = {gt['remediation_type']}` · `route = {gt['route']}` · "
        f"`acceptable_kinds = [{kinds}]`\n\n"
        f"<details><summary><b>📄 View Raw OpenTelemetry Alert Payload</b></summary>\n\n"
        f"```text\n{alert_preview}\n```\n</details>"
    )


def format_rollout_column(title: str, subtitle: str, m: dict[str, Any], gt: dict[str, Any]) -> str:
    clean = m.get("clean_exact_hit", False)
    badge = "🟢 PASS@1 HIT (Exact & Grounded)" if clean else "🔴 FAIL / MISSED FAULT"
    stop_mode = "⚠️ Hit Turn-Limit Wrap-up Prompt" if m.get("forced_wrapup") else "✅ Self-Stopped"
    route_ok = "✅" if m.get("route_v2") == gt.get("route") else "❌"
    fab = m.get("fab_info") or {}
    fab_str = (
        f"❌ Hallucinated ({', '.join(fab.get('missing') or []) or fab.get('reason')})"
        if fab.get("fabricated")
        else f"✅ Verified ({fab.get('n_grounded', 0)} Grounded Claims)"
    )

    lines = [
        f"### {title}",
        f"*{subtitle}*",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Diagnosis Result** | **{badge}** |",
        f"| **Verifiable Reward** | `{m['total_reward']:+.3f}` (`Outcome/Pen={m['B']:+.2f}, Process={m['S']:+.3f}`) |",
        f"| **Action Route** | `{m.get('route_v2')}` {route_ok} |",
        f"| **Tool Calls / Blocked** | `{m['n_tool_calls']}` calls · `{m['n_denied']}` blocked by safety hook |",
        f"| **Stopping Behavior** | {stop_mode} |",
        f"| **Fact Grounding Check** | {fab_str} |",
        f"| **Observed Signal Types** | `{', '.join(m.get('covered_signals') or []) or 'none'}` |",
        "",
        "#### Multi-Turn Tool Trajectory (Logs Filtered to `t ≥ T0`)",
    ]

    for st in m.get("steps") or []:
        hook_tag = "🛑 BLOCKED (-0.15)" if st.get("denied") else "🟢 Hook ALLOW"
        if st.get("repeat"):
            hook_tag += " · 🔁 Repeat (-0.15)"
        sigs = f" `[{', '.join(st['signals'])}]`" if st.get("signals") else ""
        cmd = json.dumps(st.get("tool_input") or {}, ensure_ascii=False)
        if len(cmd) > 160:
            cmd = cmd[:157] + "..."
        obs = (st.get("observation") or "(empty)").strip()
        if len(obs) > 360:
            obs = obs[:357] + " ..."
        lines.append(
            f"<details {'open' if st['step'] <= 3 else ''}>"
            f"<summary><b>Turn {st['step']}</b> · <code>{html.escape(st['tool_name'])}</code> · {hook_tag}{sigs}</summary>\n\n"
            f"**Input:** `{cmd}`\n\n"
            f"```text\n{obs}\n```\n"
            f"</details>\n"
        )

    fd_json = json.dumps(m.get("final_diagnosis") or {}, ensure_ascii=False, indent=2)
    lines.append("#### Final Diagnosis JSON")
    lines.append(f"```json\n{fd_json}\n```")
    return "\n".join(lines)


def on_select_case_explorer(case_title: str) -> tuple[str, str, str, str]:
    case = CASE_BY_TITLE[case_title]
    gt = case["ground_truth"]
    models = case["models"]
    return (
        format_alert_banner(case),
        format_rollout_column(
            "0. Untrained Qwen3.5-9B Base",
            "Zero-shot model (4-Field Pass@1: 23.0%, Service Acc: 72.4%)",
            models["zeroshot_base"],
            gt,
        ),
        format_rollout_column(
            "1. Unclipped GRPO (Reward Hacking)",
            "Unbounded process reward (99.2% group variance dominated by step score)",
            models["arm_a_naive_grpo"],
            gt,
        ),
        format_rollout_column(
            "2. Final Multi-Turn RFT (Ours)",
            "Multi-turn SFT + RFT (4-Field Pass@1: 55.3%, Service: 84.9%, Gated 0% Silent Miss)",
            models["rft_native"],
            gt,
        ),
    )


def format_observations_context(steps: list[dict[str, Any]]) -> str:
    chunks = []
    for st in steps:
        cmd = json.dumps(st.get("tool_input") or {}, ensure_ascii=False)
        obs = (st.get("full_observation") or st.get("observation") or "").strip()
        chunks.append(f"[Turn {st['step']}] {st['tool_name']} {cmd}\n{obs}")
    return "\n\n" + ("\n" + "=" * 64 + "\n").join(chunks)


def build_preset_json(case: dict[str, Any], preset: str) -> tuple[str, str, str]:
    rft = case["models"]["rft_native"]
    aa = case["models"]["arm_a_naive_grpo"]
    diag = copy.deepcopy(rft["final_diagnosis"])
    steps = rft["steps"]

    if preset == "clean":
        note = "✅ Loaded the final RFT model's verified Diagnosis JSON (0 hallucinated fields, Pass@1 hit)."
    elif preset == "fabricated":
        ev = list(diag.get("evidence") or [])
        ev.insert(
            0,
            "Prometheus 实时指标监控: container_cpu_usage=98.7%, RestartCount=6, commit=deadbeef12 —— 容器发生严重 OOM 重启",
        )
        diag["evidence"] = ev
        note = (
            "🚨 Injected 3 fabricated facts (`container_cpu_usage=98.7%`, `RestartCount=6`, `deadbeef12`) "
            "that never appeared in any tool output!"
        )
    elif preset == "paraphrase":
        gt_svc = case["ground_truth"]["suspect_service"]
        ev_orig = list(diag.get("evidence") or [])
        if ev_orig:
            ev_orig[0] = f"归纳总结（非原文子串）：排查确认 {gt_svc} 关联观测指标与开关状态一致，排除无关容器重启干扰"
        diag["evidence"] = ev_orig
        note = (
            "🎯 Rephrased evidence into a natural summary (not an exact substring of raw logs). "
            "Exact substring matching falsely penalizes -0.50, while Key-Field Fact Grounding passes!"
        )
    else:
        diag = copy.deepcopy(aa["final_diagnosis"])
        steps = aa["steps"]
        note = (
            "📉 Loaded Unclipped GRPO rollout: cumulative step rewards inflate the unclipped total score "
            "even though the model missed the true remediation route!"
        )

    return json.dumps(diag, ensure_ascii=False, indent=2), note, format_observations_context(steps)


def evaluate_sandbox(case_title: str, preset_mode: str, diag_json_str: str) -> str:
    case = CASE_BY_TITLE[case_title]
    gt = case["ground_truth"]
    steps = (
        case["models"]["arm_a_naive_grpo"]["steps"]
        if preset_mode == "reward_hack"
        else case["models"]["rft_native"]["steps"]
    )
    try:
        diag = json.loads(diag_json_str)
        if not isinstance(diag, dict):
            raise ValueError("Root JSON must be an object.")
    except Exception as exc:
        return f"### ❌ Invalid Diagnosis JSON\n```text\n{exc}\n```"

    res = score_diagnosis_interactive(diag, gt, steps, case.get("alert_text", ""))
    fh = res["field_hits"]
    ar = res["anchor_report"]

    verdict = "🟢 EXACT MATCH PASS@1" if res["clean_exact_hit"] else "🔴 NOT PASS@1"
    fab_badge = (
        f"🚨 HALLUCINATION DETECTED (`{ar['reason']}`, Penalty `-0.50`)"
        if ar["fabricated"]
        else f"✅ GROUNDED IN TOOL OUTPUTS (`{ar['n_grounded']}` Verified Claims)"
    )
    verbatim_vs_anchor = (
        "⚠️ **Exact Substring Match would FALSELY PENALIZE `-0.50`** (paraphrased summary), "
        "whereas **Key-Field Fact Grounding = `0.00` penalty**!"
        if (ar["verbatim_failed_all"] and not ar["fabricated"])
        else ("❌ Failed both checks (unsupported fact)." if ar["fabricated"] else "✅ Passed.")
    )

    md = [
        f"### Evaluation Verdict: {verdict}",
        "",
        "| Reward Formulation | Equation | Total Score | Diagnosis |",
        "|---|---|---|---|",
        (
            f"| **Outcome-Dominated Clipped (Ours)** | `R = R_out + clip(R_proc, -c, c)` (`2c < 0.05`) | "
            f"**`{res['total_rank_preserving']:+.4f}`** (`Base={res['B']:+.2f}, ClippedProc={res['S']:+.4f}`) | "
            f"Outcome `r_out={res['r_out']:+.2f}`, Exact bonus `{res['clean_bonus']:+.2f}`, "
            f"Hallucination `{res['p_fabrication']:+.2f}`, Unsupported-Conf `{res['p_ungrounded_high_conf']:+.2f}` |"
        ),
        (
            f"| **Unclipped Additive (Baseline)** | `R = r_out + Σ credit_t + r_step` | "
            f"`{res['naive_total']:+.3f}` (Step credit `+{res['naive_cumulative_credit']:.2f}`) | "
            f"Unbounded step score (`99.2%` group variance) overrides outcome accuracy (`47.4%` pair inversions) |"
        ),
        "",
        f"- **Field Accuracy vs Ground Truth**: Route `{res['predicted_route']}` ({'✅' if fh['route'] else '❌'}) · "
        f"Service `{diag.get('suspect_service')}` ({'✅' if fh['suspect_service'] else '❌'}) · "
        f"Remediation `{diag.get('remediation_type')}` ({'✅' if fh['remediation_type'] else '❌'}) · "
        f"Kind `{diag.get('kind')}` ({'✅' if fh['kind'] else '❌'})",
        f"- **Anti-Hallucination Check**: {fab_badge}",
        f"- **Exact Substring vs Key-Field Grounding**: {verbatim_vs_anchor}",
        "",
        "#### Extracted Key Fields Checked Against Tool Outputs (`key=value` · `metric` · `timestamp` · `id` · `sha`)",
    ]

    for it in ar["items"]:
        traced = ", ".join(f"`{t}`" for t in it["traced_anchors"]) or "*none (descriptive summary / negation)*"
        missing = ", ".join(f"**`{m}`**" for m in it["missing_anchors"])
        icon = "❌" if missing else ("✅" if it["traced_anchors"] else "⚪")
        miss_part = f" · 🚨 **Not in Tool Outputs**: {missing}" if missing else ""
        md.append(f"- {icon} **Evidence #{it['index']}**: {it['text']}\n  - Matched in tool observations: {traced}{miss_part}")

    return "\n".join(md)


BENCHMARK_MD = """
### 31-Alert Held-Out Live Evaluation (`248` Container Rollouts / Model)

Evaluated on 31 held-out OpenTelemetry live alerts (`19` active faults + `12` healthy/OOD controls) × `8` rollouts (`temp=0.7`), with **2,000× alert-level paired Bootstrap 95% confidence intervals**.

| Stage / Model | Fault `Kind` | Fault `Service` | **4-Field Exact `Pass@1` (`Pass@8`)** | **Grounded 4-Field `Pass@1` (`Pass@8`)** | Route Acc (31) | Self-Stop / Limit-Prompt | Grounded Rate | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **0. Untrained `Qwen3.5-9B` Base** | 74.3% | 72.4% | **23.0%** (47.4%) | **19.1%** (42.1%) | 33.1% | 8.5% / 81.0% | 75.4% | 13.10 |
| **1. Cold-Start Step-Split SFT** | 77.6% | 75.7% | **32.2%** (63.2%) | **21.7%** (57.9%) | 44.8% | 8.5% / 81.9% | 71.0% | 10.40 |
| **2. Unclipped Dense GRPO (Arm A)** | 78.9% | 75.7% | **26.3%** (57.9%) | **22.4%** (57.9%) | 37.1% (**-7.7pp**) | 5.2% / 85.5% | 75.8% | 10.08 |
| **3. Clipped Process GRPO (Arm B)** | 82.2% | 76.3% | **31.6%** (57.9%) | **23.0%** (52.6%) | 44.4% (**+7.3pp vs 2**) | 9.7% / 81.9% | 73.8% | 10.08 |
| **4. Multi-Turn Aligned SFT** | 88.8% | 76.3% | **48.7%** (68.4%) | **35.5%** (57.9%) | **59.7%** (**+14.9pp vs 1**) | **62.1%** / 33.1% | 71.4% | 9.16 |
| **5. Multi-Turn RFT (Final Model)** | **92.8%** | **84.9%** | **55.3% (78.9%)** | **44.1% (78.9%)** | 56.5% (**+23.4pp vs 0**) | 46.4% / 50.0% | **76.6%** | **8.91** |

> **Statistically Significant Paired Bootstrap 95% CIs & Online Verifiable Triage Gate (`$0.004/alert`, `1/190` Opus Cost):**
> - **End-to-End (`Final RFT` vs `Zero-Shot Base`)**: 4-Field Exact `Pass@1` **+32.2pp** (`[+19.1, +46.7]`), Grounded 4-Field `Pass@1` **+25.0pp** (`[+10.5, +40.1]`), Suspect Service Localization **+12.5pp** (`[+6.6, +19.1]`), Route Accuracy **+23.4pp** (`[+9.3, +37.1]`).
> - **Asymmetric Online Verifiable Gate (`act ≥ 0.60, info_only ≥ 0.85` + Key-Field Fact Check + `≥2` Sources + `0` Hook Blocks)**: Directly closes **`48.8%` (`121/248`)** of alerts at Tier-1 with **`0.0%` (`0/152`) silent missed real faults** (and **`88.7%` accepted route precision** at `act ≥ 0.80`).
> - **Reward Hacking Fix (`Arm B` vs `Arm A`)**: Route Accuracy **+7.3pp** (`[+1.6, +13.7]`); **Multi-Turn SFT Alignment**: 4-Field `Pass@1` **+16.4pp** (`[+5.3, +27.6]`) and Route Accuracy **+14.9pp** (`[+3.2, +27.4]`) on the exact same 63 teacher trajectories.
"""


def build_demo():
    import gradio as gr

    with gr.Blocks(title="AnchorOps-RL · Trajectory & Verifiable Reward Sandbox") as demo:
        gr.Markdown(
            "# 🛠️ AnchorOps-RL: Multi-Turn Trajectory & Verifiable Reward Sandbox\n"
            "**Post-Training `Qwen3.5-9B` (`SFT → GRPO → RFT`) for Cloud-Native Fault Diagnosis on a Live 28-Container OpenTelemetry Cluster (`1×A800-80GB`)**"
        )

        with gr.Tabs():
            with gr.Tab("🔍 1. 3-Model Rollout Comparison"):
                case_dd = gr.Dropdown(
                    choices=CASE_TITLES,
                    value=CASE_TITLES[1],
                    label="Select Held-Out Evaluation Alert (Live 28-Container Rollouts)",
                )
                banner_md = gr.Markdown()
                with gr.Row():
                    col_zs = gr.Markdown()
                    col_aa = gr.Markdown()
                    col_rft = gr.Markdown()

                case_dd.change(
                    fn=on_select_case_explorer,
                    inputs=[case_dd],
                    outputs=[banner_md, col_zs, col_aa, col_rft],
                )
                demo.load(
                    fn=on_select_case_explorer,
                    inputs=[case_dd],
                    outputs=[banner_md, col_zs, col_aa, col_rft],
                )

            with gr.Tab("⚖️ 2. Live Anti-Hallucination & Verifiable Reward Lab"):
                gr.Markdown(
                    "Test our **Rule-Based Verifiable Reward (`2c < Δ`)** and **Tool-Grounded Key-Field Anti-Hallucination Check** live! "
                    "Click a preset below or edit the `Diagnosis JSON` directly (try inventing a fake metric like `CPU=99.1%` or a wrong commit SHA) to see how unsupported claims and process-reward hacking are detected."
                )
                with gr.Row():
                    lab_case_dd = gr.Dropdown(
                        choices=CASE_TITLES,
                        value=CASE_TITLES[1],
                        label="Evaluation Case Context",
                    )
                    preset_state = gr.State("clean")

                with gr.Row():
                    btn_clean = gr.Button("✅ 1. Grounded RFT Output", variant="primary")
                    btn_fab = gr.Button("🚨 2. Inject Hallucinated Metric")
                    btn_para = gr.Button("🎯 3. Paraphrased Summary (Substring vs Key-Field)")
                    btn_hack = gr.Button("📉 4. Unclipped GRPO Reward-Hacking Trace")

                preset_note_md = gr.Markdown()

                with gr.Row():
                    with gr.Column(scale=1):
                        diag_editor = gr.Code(
                            language="json",
                            label="Editable Agent Diagnosis JSON (Try modifying metrics, key=value, or suspect_service!)",
                            lines=18,
                        )
                        btn_judge = gr.Button("⚡ Evaluate Fact Grounding & Reward", variant="primary")
                        obs_box = gr.Textbox(
                            label="Executed Container Tool Outputs (Ground-Truth Observations Seen by Agent)",
                            lines=10,
                            interactive=False,
                        )
                    with gr.Column(scale=1):
                        judge_out_md = gr.Markdown()

                def _apply_preset(case_title: str, mode: str) -> tuple[str, str, str, str, str]:
                    j_str, note, obs_txt = build_preset_json(CASE_BY_TITLE[case_title], mode)
                    report = evaluate_sandbox(case_title, mode, j_str)
                    return mode, j_str, f"> {note}", obs_txt, report

                lab_case_dd.change(
                    fn=lambda ct: _apply_preset(ct, "clean"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )
                btn_clean.click(
                    fn=lambda ct: _apply_preset(ct, "clean"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )
                btn_fab.click(
                    fn=lambda ct: _apply_preset(ct, "fabricated"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )
                btn_para.click(
                    fn=lambda ct: _apply_preset(ct, "paraphrase"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )
                btn_hack.click(
                    fn=lambda ct: _apply_preset(ct, "reward_hack"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )
                btn_judge.click(
                    fn=evaluate_sandbox,
                    inputs=[lab_case_dd, preset_state, diag_editor],
                    outputs=[judge_out_md],
                )
                demo.load(
                    fn=lambda ct: _apply_preset(ct, "clean"),
                    inputs=[lab_case_dd],
                    outputs=[preset_state, diag_editor, preset_note_md, obs_box, judge_out_md],
                )

            with gr.Tab("📊 3. Held-Out Benchmark & 95% Bootstrap CI"):
                gr.Markdown(BENCHMARK_MD)

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
