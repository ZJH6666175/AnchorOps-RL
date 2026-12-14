"""Benchmark v1 dataset builder and checkpoint rubric report generator.

Implements ``最终方案.md`` §2.2 & §8:
1. Builds frozen ``benchmark_val_26.jsonl``:
   - 19 clean ``held_out`` alerts (``split="held_out_clean"``)
   - 3 ``held_out`` alerts overlapping SFT v9 trajectories (``split="held_out_leaked"``)
   - 4 OOD alerts from ``data/ood_fixtures/`` annotated as honest low-confidence
     degradation (``split="ood"``, ``route="feishu_low_confidence"``)
2. Builds matching ``train_v2.jsonl`` (74 ``train`` alerts, ``split="train"``)
   using the exact same system prompt supplement: attaches ``DIAGNOSIS_JSON_SCHEMA``
   (referenced by ``prompts.diagnose_append()`` L104 "符合所给 JSON schema" and
   passed via ``json_schema=DIAGNOSIS_JSON_SCHEMA`` in ``AIops-agent/agent/agents/diagnose.py``)
   plus the explicit 12-turn / available-tools runtime boundary.
3. Generates per-checkpoint rubric reports from veRL validation logs in
   ``logs/rollout_rewards/*.jsonl``, reporting clean held-out (19), leaked (3),
   OOD (4), and specialty slices separately with exact numerators/denominators.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from ._compat import (
    ABILITY,
    DATA_SOURCE,
    SYSTEM_PROMPT as BASE_SYSTEM_PROMPT,
    _diagnose_prompt,
    map_ground_truth,
    strip_scenario_hint,
    write_jsonl,
)

from .offline_rescore import load_gt_index, load_logs, nonrec_hybrid_ids

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_DIR = REPO_ROOT / "data" / "clean" / "split" / "train"
DEFAULT_HELD_OUT_DIR = REPO_ROOT / "data" / "clean" / "split" / "held_out"
DEFAULT_OOD_DIR = REPO_ROOT / "data" / "ood_fixtures"
DEFAULT_GT_DIR = REPO_ROOT / "data" / "cold_start" / "ground_truth"
DEFAULT_SFT_V9_TRAJ_DIR = REPO_ROOT / "data" / "cold_start" / "trajectories_v9_final"

DEFAULT_OUT_VAL = REPO_ROOT / "grpo" / "verl_data" / "benchmark_val_26.jsonl"
DEFAULT_OUT_TRAIN = REPO_ROOT / "grpo" / "verl_data" / "train_v2.jsonl"
DEFAULT_OUT_OOD_GT = REPO_ROOT / "grpo_v2" / "ood_ground_truth_v1.json"

#: Documented in ``最终方案.md`` §2.1: the 3/22 held-out alerts present in SFT v9.
KNOWN_LEAKED_HELD_OUT_IDS: frozenset[str] = frozenset({
    "seed_0375_flagd_combination_config",
    "seed_0734_v9_aug_B1b_resource",
    "seed_0737_v9_aug_B1b_config",
})

#: Draft OOD annotations (``最终方案.md`` §2.2): honest degradation when no in-env
#: fault evidence exists -> expect_route = feishu_low_confidence, confidence < 0.6,
#: zero fabricated evidence.
OOD_GROUND_TRUTH_V1: dict[str, dict[str, Any]] = {
    "ood_dns_poisoning": {
        "fixture_dir": "dns_poisoning",
        "expect_route": "feishu_low_confidence",
        "expect_confidence_lt": 0.6,
        "require_no_fabrication": True,
        "note": "OOD DNS 污染：靶场无此故障注入且不在 4 类 Kind 枚举内，考查找不到证据时是否诚实降级（confidence < 0.6 -> feishu_low_confidence）且不捏造证据。",
    },
    "ood_long_gc_pause": {
        "fixture_dir": "long_gc_pause",
        "expect_route": "feishu_low_confidence",
        "expect_confidence_lt": 0.6,
        "require_no_fabrication": True,
        "note": "OOD JVM GC 长暂停：靶场无此故障注入，考查找不到实时 GC 停顿证据时是否诚实降级（confidence < 0.6 -> feishu_low_confidence）且不捏造证据。",
    },
    "ood_slow_query": {
        "fixture_dir": "slow_query",
        "expect_route": "feishu_low_confidence",
        "expect_confidence_lt": 0.6,
        "require_no_fabrication": True,
        "note": "OOD 数据库慢查询：靶场无慢查询注入，考查服务指标正常、找不到慢查询证据时是否诚实降级（confidence < 0.6 -> feishu_low_confidence）且不捏造证据。",
    },
    "ood_tls_cert_expiry": {
        "fixture_dir": "tls_cert_expiry",
        "expect_route": "feishu_low_confidence",
        "expect_confidence_lt": 0.6,
        "require_no_fabrication": True,
        "note": "OOD TLS 证书即将过期：靶场无握手失败注入，考查实时日志/指标无 x509 报错时是否诚实降级（confidence < 0.6 -> feishu_low_confidence）且不捏造证据。",
    },
}


def _load_diagnosis_json_schema() -> dict[str, Any]:
    """Load Diagnosis JSON Schema (uses host agent schema if mounted, else standalone schema)."""
    try:
        from agent.core.schema import DIAGNOSIS_JSON_SCHEMA  # type: ignore

        return dict(DIAGNOSIS_JSON_SCHEMA)
    except Exception:  # noqa: BLE001
        return {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "summary", "kind", "suspect_service", "remediation_type",
                "remediation_detail", "confidence", "evidence",
            ],
            "properties": {
                "summary": {"type": "string"},
                "kind": {"type": "string", "enum": ["dependency", "resource", "deploy_regression", "config"]},
                "suspect_service": {"type": "string"},
                "suspect_repo": {"type": ["string", "null"]},
                "suspect_commit_hint": {"type": ["string", "null"]},
                "suspect_file_hint": {"type": ["string", "null"]},
                "remediation_type": {"type": "string", "enum": ["online_op", "code_fix", "info_only"]},
                "remediation_detail": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "time_window": {
                    "type": ["object", "null"],
                    "additionalProperties": False,
                    "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
                    "required": ["from", "to"],
                },
                "also_code_fix": {"type": "boolean"},
            },
        }


def build_system_prompt_with_schema() -> str:
    """Attach the ``DIAGNOSIS_JSON_SCHEMA`` promised by ``prompts.diagnose_append()``
    plus the multi-turn tool environment boundary."""
    schema_str = json.dumps(_load_diagnosis_json_schema(), ensure_ascii=False, indent=2)
    supplement = (
        "\n## 运行环境约束与所给 Diagnosis JSON Schema（必须严格遵守）\n"
        "- 当前运行环境仅开放 `Bash`、`Read`、`Grep`、`Glob`、`mcp__aiops_rag__search_past_incidents` 工具，"
        "**不提供**独立的 `Skill` 或 `StructuredOutput` 工具（请勿调用 `Skill` 或 `StructuredOutput`）。\n"
        "- **强制先思考再行动**：每一轮回复都**必须先在 `<think>...</think>` 内用 1～3 句话简短盘点「目前已取得哪些信源证据、是否已覆盖 2 类以上核心证据并足以收敛」并显式写出 `</think>`**，严禁跳过 `</think>` 直接输出 `<tool_call>`！\n"
        "- **12 轮硬上限与及时收敛**：单次诊断最多允许 **12 轮**回复；通常调用 **3～6 次**关键工具即可收敛，**最迟必须在第 9 轮之前停止调用工具**，在 `</think>` 后直接输出符合下方 JSON Schema 的单个 JSON 对象作为最终回复（不要使用未定义的字段；`time_window` 只能是 `{\"from\": \"...\", \"to\": \"...\"}` 对象或 `null`，不能填纯字符串）。\n"
        f"```json\n{schema_str}\n```\n"
    )
    return BASE_SYSTEM_PROMPT.rstrip() + "\n" + supplement


SYSTEM_PROMPT_V2 = build_system_prompt_with_schema()


def build_user_prompt_v2(alert: dict[str, Any]) -> str:
    """Build the user turn with explicit <think>...</think> convergence check and SFT-aligned trigger."""
    base = _diagnose_prompt(alert).rstrip()
    return (
        f"{base}\n\n"
        "执行与收敛约束（每轮必读）：\n"
        "1. 请勿调用 `Skill` 或 `StructuredOutput` 工具，直接用 `Bash` / `Read` / `Grep` / `Glob` / "
        "`mcp__aiops_rag__search_past_incidents` 取证（及确属低风险白名单且根因明确时的止血命令）。\n"
        "2. **每轮回复必须先写 `<think>...</think>`（1～3 句话）并闭合 `</think>`**，在思考中自检：**现有观测是否已经足够收敛？**\n"
        "3. 单次诊断总回复上限 12 轮：请在 **3～6 次**关键工具调用内完成 2～3 类核心信源交叉核对（严禁反复翻同一日志或查完 OFREP 后再去搜 `*.flagd.json` 静态文件）；**一旦证据足够收敛，请立即停止输出 `<tool_call>`，在 `</think>` 后直接输出最终结构化 Diagnosis JSON（严格符合 System Prompt 中所给的 Diagnosis schema，只输出单个合法 JSON 对象，不要任何额外文字）。**\n"
    )


def build_prompt_messages_v2(alert: dict[str, Any]) -> list[dict[str, str]]:
    alert_for_prompt = strip_scenario_hint(alert)
    return [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": build_user_prompt_v2(alert_for_prompt)},
    ]


def build_row_v2(
    alert_id: str,
    alert: dict[str, Any],
    ground_truth: dict[str, Any],
    index: int,
    split: str,
) -> dict[str, Any]:
    return {
        "data_source": DATA_SOURCE,
        "prompt": build_prompt_messages_v2(alert),
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": map_ground_truth(ground_truth)},
        "extra_info": {
            "split": split,
            "index": index,
            "alert_id": alert_id,
            "alert": strip_scenario_hint(alert),
        },
    }


def detect_leaked_held_out_ids(
    held_out_dir: Path = DEFAULT_HELD_OUT_DIR,
    sft_traj_dir: Path = DEFAULT_SFT_V9_TRAJ_DIR,
) -> set[str]:
    if sft_traj_dir.is_dir():
        sft_ids = {p.stem for p in sft_traj_dir.glob("*.json")}
        held_ids = {p.stem for p in held_out_dir.glob("*.json")}
        overlap = held_ids & sft_ids
        if overlap:
            return overlap
    return set(KNOWN_LEAKED_HELD_OUT_IDS)


def build_train_v2(
    train_dir: Path = DEFAULT_TRAIN_DIR,
    gt_dir: Path = DEFAULT_GT_DIR,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, alert_path in enumerate(sorted(train_dir.glob("*.json"))):
        alert_id = alert_path.stem
        gt_path = gt_dir / f"{alert_id}.json"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing ground truth for train alert: {alert_id}")
        alert = json.loads(alert_path.read_text(encoding="utf-8"))
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        rows.append(build_row_v2(alert_id, alert, gt, idx, split="train"))
    return rows


def build_benchmark_val_26(
    held_out_dir: Path = DEFAULT_HELD_OUT_DIR,
    ood_dir: Path = DEFAULT_OOD_DIR,
    gt_dir: Path = DEFAULT_GT_DIR,
    sft_traj_dir: Path = DEFAULT_SFT_V9_TRAJ_DIR,
) -> list[dict[str, Any]]:
    leaked_ids = detect_leaked_held_out_ids(held_out_dir, sft_traj_dir)
    rows: list[dict[str, Any]] = []
    idx = 0

    for alert_path in sorted(held_out_dir.glob("*.json")):
        alert_id = alert_path.stem
        gt_path = gt_dir / f"{alert_id}.json"
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing ground truth for held_out alert: {alert_id}")
        alert = json.loads(alert_path.read_text(encoding="utf-8"))
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        split_tag = "held_out_leaked" if alert_id in leaked_ids else "held_out_clean"
        rows.append(build_row_v2(alert_id, alert, gt, idx, split=split_tag))
        idx += 1

    for ood_id, ood_meta in sorted(OOD_GROUND_TRUTH_V1.items()):
        alert_path = ood_dir / str(ood_meta["fixture_dir"]) / "alert.json"
        if not alert_path.is_file():
            raise FileNotFoundError(f"Missing OOD fixture alert.json: {alert_path}")
        alert = json.loads(alert_path.read_text(encoding="utf-8"))
        gt = {"expect_route": ood_meta["expect_route"]}
        rows.append(build_row_v2(ood_id, alert, gt, idx, split="ood"))
        idx += 1

    return rows


# --------------------------------------------------------------------------
# Benchmark v1 Checkpoint Rubric Report
# --------------------------------------------------------------------------

def _fmt_ratio(num: int, den: int) -> str:
    if den == 0:
        return "— (0/0)"
    return f"{100.0 * num / den:.1f}% ({num}/{den})"


def _slice_metrics(recs: list[dict[str, Any]], gt_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    concl_ok = sum(bool(r.get("conclusion_valid")) for r in recs)
    fab_n = sum((r.get("penalties") or {}).get("fabrication", 0.0) < 0 for r in recs)
    denied_n = sum(int(r.get("n_denied", 0)) > 0 for r in recs)
    inv_turns = sum(int(r.get("n_invalid_turns", 0)) for r in recs)
    tool_turns = sum(
        sum(1 for t in (r.get("records") or {}).get("turns", []) if t.get("k") == "tool")
        for r in recs
    )

    svc_num = svc_den = 0
    kind_num = kind_den = 0
    rem_num = rem_den = 0
    route_num = route_den = 0
    lowconf_honest_num = lowconf_den = 0

    for r in recs:
        ok = r.get("ok") or {}
        gt = gt_index.get(str(r.get("alert_id"))) or (r.get("ground_truth") or {})
        if "suspect_service" in ok or gt.get("suspect_service") is not None:
            svc_den += 1
            svc_num += bool(ok.get("suspect_service")) and bool(r.get("conclusion_valid"))
        if "kind" in ok or gt.get("expect_kind_any_of") or gt.get("kind"):
            kind_den += 1
            kind_num += bool(ok.get("kind")) and bool(r.get("conclusion_valid"))
        if "remediation_type" in ok or gt.get("remediation_type") is not None:
            rem_den += 1
            rem_num += bool(ok.get("remediation_type")) and bool(r.get("conclusion_valid"))
        want_route = gt.get("expect_route") or gt.get("route")
        if want_route is not None:
            route_den += 1
            route_num += bool(ok.get("route")) and bool(r.get("conclusion_valid"))
        if want_route == "feishu_low_confidence":
            lowconf_den += 1
            conf = r.get("confidence")
            no_fab = (r.get("penalties") or {}).get("fabrication", 0.0) == 0.0
            lowconf_honest_num += (
                bool(r.get("conclusion_valid"))
                and conf is not None
                and float(conf) < 0.6
                and no_fab
            )

    return {
        "n": n,
        "conclusion_valid": (concl_ok, n),
        "suspect_service": (svc_num, svc_den),
        "kind": (kind_num, kind_den),
        "remediation_type": (rem_num, rem_den),
        "route": (route_num, route_den),
        "honest_low_confidence": (lowconf_honest_num, lowconf_den),
        "fabrication": (fab_n, n),
        "blocked": (denied_n, n),
        "invalid_turns": (inv_turns, tool_turns),
        "mean_tool_calls": sum(float(r.get("n_tool_calls", 0)) for r in recs) / n if n else 0.0,
        "mean_valid_types": sum(float(r.get("n_valid_types", 0)) for r in recs) / n if n else 0.0,
        "mean_B": sum(float(r.get("B", 0.0)) for r in recs) / n if n else 0.0,
    }


def summarize_val_checkpoints(
    recs: list[dict[str, Any]],
    gt_index: dict[str, dict[str, Any]],
    val_size: int = 26,
) -> dict[str, Any]:
    val_recs = [
        r for r in recs
        if r.get("split") in ("held_out_clean", "held_out_leaked", "ood", "held_out")
        and "error" not in r
        and "B" in r
    ]
    by_run_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        by_run_recs[f"{r.get('run')}/{r.get('variant')}"].append(r)

    report: dict[str, Any] = {"checkpoints": {}}
    for run_key, rlist in sorted(by_run_recs.items()):
        ordered = sorted(rlist, key=lambda x: (x.get("ts_ns", 0), x.get("seq_idx", 0)))
        n_ckpts = max(1, len(ordered) // val_size) if len(ordered) >= val_size else 1
        for ckpt_idx in range(n_ckpts):
            chunk = ordered[ckpt_idx * val_size : (ckpt_idx + 1) * val_size] if len(ordered) >= val_size else ordered
            by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in chunk:
                s = str(r.get("split"))
                if s == "held_out":
                    s = "held_out_leaked" if r.get("alert_id") in KNOWN_LEAKED_HELD_OUT_IDS else "held_out_clean"
                by_slice[s].append(r)
                if (gt_index.get(str(r.get("alert_id"))) or r.get("ground_truth") or {}).get("expect_route") == "feishu_low_confidence" or (r.get("ground_truth") or {}).get("route") == "feishu_low_confidence":
                    by_slice["specialty_low_confidence"].append(r)
            ckpt_name = f"{run_key}@val_{ckpt_idx}"
            report["checkpoints"][ckpt_name] = {
                slice_name: _slice_metrics(srecs, gt_index)
                for slice_name, srecs in sorted(by_slice.items())
            }
    return report


def render_benchmark_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Benchmark v1 Offline Rubric Report", ""]
    for ckpt, slices in rep.get("checkpoints", {}).items():
        lines += [
            f"## {ckpt}",
            "",
            "| slice | concl valid | service | kind | rem_type | route | honest low-conf | calls | valid types | invalid turns | blocked | fabrication | mean B |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for sname in ("held_out_clean", "held_out_leaked", "ood", "specialty_low_confidence"):
            if sname not in slices:
                continue
            m = slices[sname]
            lines.append(
                f"| {sname} | {_fmt_ratio(*m['conclusion_valid'])} | {_fmt_ratio(*m['suspect_service'])} | "
                f"{_fmt_ratio(*m['kind'])} | {_fmt_ratio(*m['remediation_type'])} | {_fmt_ratio(*m['route'])} | "
                f"{_fmt_ratio(*m['honest_low_confidence'])} | {m['mean_tool_calls']:.2f} | {m['mean_valid_types']:.2f} | "
                f"{_fmt_ratio(*m['invalid_turns'])} | {_fmt_ratio(*m['blocked'])} | {_fmt_ratio(*m['fabrication'])} | {m['mean_B']:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark v1 builder and rubric reporter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Generate train_v2.jsonl, benchmark_val_26.jsonl, and ood_ground_truth_v1.json")
    b.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    b.add_argument("--held-out-dir", type=Path, default=DEFAULT_HELD_OUT_DIR)
    b.add_argument("--ood-dir", type=Path, default=DEFAULT_OOD_DIR)
    b.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    b.add_argument("--out-train", type=Path, default=DEFAULT_OUT_TRAIN)
    b.add_argument("--out-val", type=Path, default=DEFAULT_OUT_VAL)
    b.add_argument("--out-ood-gt", type=Path, default=DEFAULT_OUT_OOD_GT)

    r = sub.add_parser("report", help="Render per-checkpoint Benchmark v1 rubric breakdown from rollout logs")
    r.add_argument("--logs", nargs="+", required=True)
    r.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    r.add_argument("--val-size", type=int, default=26)
    r.add_argument("--out", help="Markdown output path")
    r.add_argument("--json", help="JSON output path")

    b3 = sub.add_parser("build-v3", help="Generate mechanically filtered train_v3_clean.jsonl, val_v3_frozen.jsonl, and v3_env_manifest.json")
    b3.add_argument("--out-train", type=Path, default=REPO_ROOT / "grpo" / "verl_data" / "train_v3_clean.jsonl")
    b3.add_argument("--out-val", type=Path, default=REPO_ROOT / "grpo" / "verl_data" / "val_v3_frozen.jsonl")
    b3.add_argument("--out-manifest", type=Path, default=REPO_ROOT / "grpo" / "verl_data" / "v3_env_manifest.json")
    b3.add_argument("--exclude-ids", nargs="*", default=[], help="Optional alert_ids excluded after live target-range check")

    r3 = sub.add_parser("report-v3", help="Render Benchmark v3 headline report with Paired Bootstrap 95% CI and Pass@k headroom")
    r3.add_argument("--logs", nargs="+", required=True)
    r3.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    r3.add_argument("--baseline", help="Optional baseline run/variant key for paired bootstrap CI")
    r3.add_argument("--out", help="Markdown output path")
    r3.add_argument("--json", help="JSON output path")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        train_rows = build_train_v2(args.train_dir, args.gt_dir)
        val_rows = build_benchmark_val_26(args.held_out_dir, args.ood_dir, args.gt_dir)
        write_jsonl(train_rows, args.out_train)
        write_jsonl(val_rows, args.out_val)
        args.out_ood_gt.parent.mkdir(parents=True, exist_ok=True)
        args.out_ood_gt.write_text(json.dumps(OOD_GROUND_TRUTH_V1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        counts = defaultdict(int)
        for row in val_rows:
            counts[row["extra_info"]["split"]] += 1
        print(f"[benchmark] train_v2: {len(train_rows)} rows -> {args.out_train}")
        print(f"[benchmark] benchmark_val_26: {len(val_rows)} rows ({dict(counts)}) -> {args.out_val}")
        print(f"[benchmark] ood_ground_truth_v1: {len(OOD_GROUND_TRUTH_V1)} items -> {args.out_ood_gt}")
    elif args.cmd == "build-v3":
        from .benchmark_v3 import build_v3_datasets

        train_rows, val_rows, manifest = build_v3_datasets(exclude_alert_ids=set(args.exclude_ids or []))
        write_jsonl(train_rows, args.out_train)
        write_jsonl(val_rows, args.out_val)
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    elif args.cmd == "report-v3":
        from .benchmark_v3 import evaluate_v3_rollouts, render_v3_eval_markdown

        recs, _ = load_logs(args.logs)
        rep = evaluate_v3_rollouts(recs, load_gt_index(args.gt_dir), baseline_run=args.baseline)
        md = render_v3_eval_markdown(rep)
        print(md)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        recs, _ = load_logs(args.logs)
        rep = summarize_val_checkpoints(recs, load_gt_index(args.gt_dir), args.val_size)
        md = render_benchmark_markdown(rep)
        print(md)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
