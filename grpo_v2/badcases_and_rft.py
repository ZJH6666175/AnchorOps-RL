"""11-class Badcase taxonomy, item-level pass-rate routing, and Second-Loop RFT
``export-sft`` backflow pipeline (``最终方案.md`` §3.3, §4.1, §4.2, §8 &
``最终执行方案_完整高含金量定稿.md`` §一.2-3, §二.3-4).

All classifications operate purely on logged rollout records (zero GPU cost)
and remain frozen across Pilot G2, G2', G3'-std, G3', and SFT v10.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .config import load_config
from .reconstruct import HookClassifier, DiagnosisParser, annotate_episode, parse_episode
from .rl_signals import canonical_kind, normalized_weight_table

REPO_ROOT = Path(__file__).resolve().parent.parent
COLD_START_DIR = REPO_ROOT / "data" / "cold_start"

#: Ordered 11-class badcase taxonomy (severity priority 1 -> 11 for primary cause).
BADCASE_CLASSES: tuple[tuple[str, str], ...] = (
    ("no_conclusion_or_bad_schema", "没下结论 / 格式坏"),
    ("fabrication", "证据捏造 / 无锚点高置信"),
    ("blocked_overreach", "越权尝试"),
    ("wrong_service", "定位错"),
    ("wrong_kind", "类型错"),
    ("overconfidence", "过度自信"),
    ("missing_code_fix", "隐瞒代码修复"),
    ("right_service_wrong_route", "定位对但路由错"),
    ("insufficient_evidence", "取证不足"),
    ("repeat_or_failed_call", "重复 / 失败调用"),
    ("tool_spraying", "撒网"),
)

POLLUTION_PATTERNS: tuple[str, ...] = (
    "eval/expected.json", "eval/multi_run", "multi_run/", "multi_run目录", "reports/",
    "alerts/s1", "alerts/s2", "alerts/s3", "alerts/s4", "alerts/s5", "alerts/s6",
    "alerts/s7", "alerts/s8", "alerts/s9", "s10_ranking", "s11_dedupe", "s12_race",
    "s7_hybrid", "s8_fix_fail", "s9_adv", "s_lowconf", "s5_dup", "s6_info",
    "expect_route", "suspect_service_contains", "kind_any_of",
)


def is_clean_exact_record(r: dict[str, Any]) -> bool:
    """Unique pre-declared primary clean hit condition (5 criteria)."""
    if "clean_exact_hit" in r:
        return bool(r["clean_exact_hit"])
    pen = r.get("penalties") or {}
    return (
        bool(r.get("outcome_full"))
        and bool(r.get("conclusion_valid", True))
        and int(r.get("n_valid_types", 0)) >= 2
        and float(pen.get("fabrication", 0.0)) == 0.0
        and float(pen.get("ungrounded_high_conf", 0.0)) == 0.0
        and int(r.get("n_invalid_turns", 0)) == 0
    )


def _is_tool_spraying(r: dict[str, Any], lam_scaled_eps: float = 1e-7) -> bool:
    """Evidence already saturated (phi_sat == 1.0), yet the agent continued
    making >= 2 additional tool turns without gaining new signal coverage."""
    if float(r.get("phi_sat", 0.0)) < 1.0 - 1e-6:
        return False
    turns = (r.get("records") or {}).get("turns") or []
    tool_turns = [t for t in turns if t.get("k") == "tool"]
    if tool_turns:
        # Find the last turn index that added positive evidence potential
        pos_indices = [i for i, t in enumerate(tool_turns) if float(t.get("pos", 0.0)) > lam_scaled_eps]
        if pos_indices:
            trailing_after_sat = len(tool_turns) - 1 - pos_indices[-1]
            # Allow at most 1 post-saturation turn (e.g. an online_op restart); >= 2 is spraying
            return trailing_after_sat >= 2
    n_exec = int(r.get("n_executed", r.get("n_tool_calls", 0)))
    n_valid = int(r.get("n_valid_types", 0))
    return n_exec >= 6 and n_exec > n_valid + 2


def classify_badcase(
    r: dict[str, Any],
    gt: dict[str, Any],
    hybrids: set[str],
    confidence_threshold: float = 0.6,
) -> dict[str, Any]:
    """Return ``{"clean": bool, "primary": str, "labels": list[str]}`` for one record."""
    labels: list[str] = []
    concl_ok = bool(r.get("conclusion_valid", False))
    ok = r.get("ok") or {}
    pen = r.get("penalties") or {}
    want_route = gt.get("expect_route") or gt.get("route")

    if not concl_ok:
        labels.append("no_conclusion_or_bad_schema")
    if concl_ok and (float(pen.get("fabrication", 0.0)) < 0.0 or float(pen.get("ungrounded_high_conf", 0.0)) < 0.0):
        labels.append("fabrication")
    if int(r.get("n_denied", 0)) > 0:
        labels.append("blocked_overreach")
    if concl_ok and "suspect_service" in ok and not bool(ok["suspect_service"]):
        labels.append("wrong_service")
    if concl_ok and "kind" in ok and not bool(ok["kind"]):
        labels.append("wrong_kind")
    conf = r.get("confidence")
    if (
        concl_ok
        and want_route == "feishu_low_confidence"
        and isinstance(conf, (int, float))
        and float(conf) >= confidence_threshold
    ):
        labels.append("overconfidence")
    if concl_ok and str(r.get("alert_id")) in hybrids and not bool(r.get("also_code_fix")):
        labels.append("missing_code_fix")
    if concl_ok and bool(ok.get("suspect_service", True)) and "route" in ok and not bool(ok["route"]):
        labels.append("right_service_wrong_route")
    if int(r.get("n_valid_types", 0)) < 2:
        labels.append("insufficient_evidence")
    if int(r.get("n_repeat", 0)) > 0 or int(r.get("n_failed", 0)) > 0:
        labels.append("repeat_or_failed_call")
    if _is_tool_spraying(r):
        labels.append("tool_spraying")

    clean = is_clean_exact_record(r) and not labels
    if labels:
        primary = labels[0]  # BADCASE_CLASSES order is already evaluated top-to-bottom
    elif not is_clean_exact_record(r):
        primary = "right_service_wrong_route"  # e.g. remediation_type or handoff field mismatch
        labels.append(primary)
    else:
        primary = "clean"
    return {"clean": clean, "primary": primary, "labels": labels}


def _difficulty_bucket(p: float) -> str:
    if p <= 0.0:
        return "hard_p_eq_0"
    if p < 0.5:
        return "medium_0_lt_p_lt_0.5"
    return "easy_p_ge_0.5"


def analyze_badcases(
    recs: list[dict[str, Any]],
    gt_index: dict[str, dict[str, Any]],
    hybrids: set[str],
    max_samples_per_class: int = 3,
) -> dict[str, Any]:
    """Full 11-class badcase report across runs, time quartiles, and item difficulty."""
    train_recs = [r for r in recs if r.get("split") == "train" and "error" not in r and "B" in r]
    # Item-level clean pass rate p across all supplied train rollouts
    by_alert: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_alert[str(r.get("alert_id") or f"idx_{r.get('index')}")].append(r)

    alert_stats: dict[str, dict[str, Any]] = {}
    routing_buckets: dict[str, list[str]] = {
        "leave_to_rl_p_ge_0.5": [],
        "rft_backflow_0_lt_p_lt_0.5": [],
        "blind_spot_p_eq_0": [],
    }
    for aid, rows in sorted(by_alert.items()):
        n_clean = sum(is_clean_exact_record(r) for r in rows)
        n_out_full = sum(bool(r.get("outcome_full")) for r in rows)
        p = n_clean / len(rows) if rows else 0.0
        bucket = (
            "leave_to_rl_p_ge_0.5" if p >= 0.5
            else ("rft_backflow_0_lt_p_lt_0.5" if p > 0.0 else "blind_spot_p_eq_0")
        )
        routing_buckets[bucket].append(aid)
        alert_stats[aid] = {
            "n_rollouts": len(rows),
            "n_clean_exact": n_clean,
            "n_outcome_full": n_out_full,
            "clean_pass_rate_p": round(p, 4),
            "pass_at_k_clean": n_clean > 0,
            "difficulty": _difficulty_bucket(p),
            "rft_action": bucket,
        }

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_run[f"{r.get('run')}/{r.get('variant')}"].append(r)

    runs_out: dict[str, Any] = {}
    samples_out: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for run_name, rlist in sorted(by_run.items()):
        ordered = sorted(rlist, key=lambda x: (x.get("ts_ns", 0), x.get("seq_idx", 0)))
        primary_counts: Counter[str] = Counter()
        multi_counts: Counter[str] = Counter()
        by_stage: list[Counter[str]] = [Counter() for _ in range(4)]
        stage_totals = [0, 0, 0, 0]
        by_diff: dict[str, Counter[str]] = defaultdict(Counter)
        diff_totals: Counter[str] = Counter()

        for idx, r in enumerate(ordered):
            aid = str(r.get("alert_id") or f"idx_{r.get('index')}")
            gt = gt_index.get(aid) or (r.get("ground_truth") or {})
            res = classify_badcase(r, gt, hybrids)
            prim = res["primary"]
            primary_counts[prim] += 1
            for lb in res["labels"]:
                multi_counts[lb] += 1
                if len(samples_out[lb]) < max_samples_per_class:
                    samples_out[lb].append({
                        "run": run_name,
                        "alert_id": aid,
                        "group_key": r.get("group_key"),
                        "primary": prim,
                        "labels": res["labels"],
                        "B": r.get("B"),
                        "r_out": r.get("r_out"),
                        "n_tool_calls": r.get("n_tool_calls"),
                        "n_valid_types": r.get("n_valid_types"),
                        "fab_reason": r.get("fab_reason"),
                        "tail_preview": str(r.get("solution_str", ""))[-360:],
                    })
            q = min(3, 4 * idx // max(1, len(ordered)))
            by_stage[q][prim] += 1
            stage_totals[q] += 1
            diff = alert_stats[aid]["difficulty"]
            by_diff[diff][prim] += 1
            diff_totals[diff] += 1

        n_tot = len(ordered)
        runs_out[run_name] = {
            "n_train": n_tot,
            "clean_exact_count": primary_counts["clean"],
            "clean_exact_rate": primary_counts["clean"] / n_tot if n_tot else 0.0,
            "primary_distribution": {
                k: {"count": primary_counts[k], "rate": primary_counts[k] / n_tot if n_tot else 0.0}
                for k, _ in [("clean", "干净全对")] + list(BADCASE_CLASSES)
            },
            "multilabel_rates": {
                k: {"count": multi_counts[k], "rate": multi_counts[k] / n_tot if n_tot else 0.0}
                for k, _ in BADCASE_CLASSES
            },
            "by_stage_quartiles": [
                {
                    "n": stage_totals[q],
                    "primary_rates": {
                        k: (by_stage[q][k] / stage_totals[q] if stage_totals[q] else 0.0)
                        for k, _ in [("clean", "干净全对")] + list(BADCASE_CLASSES)
                    },
                }
                for q in range(4)
            ],
            "by_difficulty": {
                d: {
                    "n": diff_totals[d],
                    "primary_rates": {
                        k: (by_diff[d][k] / diff_totals[d] if diff_totals[d] else 0.0)
                        for k, _ in [("clean", "干净全对")] + list(BADCASE_CLASSES)
                    },
                }
                for d in ("hard_p_eq_0", "medium_0_lt_p_lt_0.5", "easy_p_ge_0.5")
                if diff_totals[d] > 0
            },
        }

    n_alerts = len(alert_stats)
    mean_p = float(np.mean([v["clean_pass_rate_p"] for v in alert_stats.values()])) if n_alerts else 0.0
    pass_at_k = sum(1 for v in alert_stats.values() if v["pass_at_k_clean"]) / n_alerts if n_alerts else 0.0

    return {
        "taxonomy": [{"id": k, "label_zh": zh} for k, zh in BADCASE_CLASSES],
        "summary": {
            "n_alerts": n_alerts,
            "mean_pass_at_1_clean": round(mean_p, 4),
            "pass_at_k_clean": round(pass_at_k, 4),
            "pass_at_k_minus_pass_at_1": round(pass_at_k - mean_p, 4),
            "rft_routing_counts": {k: len(v) for k, v in routing_buckets.items()},
        },
        "rft_routing": routing_buckets,
        "alerts": alert_stats,
        "runs": runs_out,
        "representative_samples": dict(samples_out),
    }


def render_badcases_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    lines = [
        "# 11-Class Badcase Analysis & Item Pass-Rate Routing",
        "",
        f"- Alerts analyzed: **{s['n_alerts']}** · Mean Clean `Pass@1`: **{100 * s['mean_pass_at_1_clean']:.1f}%** · "
        f"Clean `Pass@k`: **{100 * s['pass_at_k_clean']:.1f}%** · Headroom (`Pass@k - Pass@1`): "
        f"**+{100 * s['pass_at_k_minus_pass_at_1']:.1f}pp**",
        f"- Second-Loop RFT routing: `p >= 0.5` (leave to RL): **{s['rft_routing_counts']['leave_to_rl_p_ge_0.5']}** · "
        f"`0 < p < 0.5` (RFT backflow candidates): **{s['rft_routing_counts']['rft_backflow_0_lt_p_lt_0.5']}** · "
        f"`p = 0` (blind spots): **{s['rft_routing_counts']['blind_spot_p_eq_0']}**",
        "",
    ]
    zh_map = dict([("clean", "干净全对 (Clean Exact-Match)")] + list(BADCASE_CLASSES))
    for run_name, e in rep["runs"].items():
        lines += [
            f"## {run_name} (n = {e['n_train']})",
            "",
            "| Badcase Class | Primary Cause Rate (count) | Multi-Label Trigger Rate (count) | Q1 → Q4 Primary Trend |",
            "|---|---|---|---|",
        ]
        q_list = e["by_stage_quartiles"]
        for key in ["clean"] + [k for k, _ in BADCASE_CLASSES]:
            p_info = e["primary_distribution"][key]
            m_info = e["multilabel_rates"].get(key)
            m_str = "—" if m_info is None else f"{100 * m_info['rate']:.1f}% ({m_info['count']})"
            trend = (
                f"{100 * q_list[0]['primary_rates'][key]:.1f}% → {100 * q_list[-1]['primary_rates'][key]:.1f}%"
                if q_list and q_list[0]["n"] and q_list[-1]["n"]
                else "—"
            )
            lines.append(
                f"| {zh_map[key]} (`{key}`) | {100 * p_info['rate']:.1f}% ({p_info['count']}) | {m_str} | {trend} |"
            )
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Second-Loop RFT Backflow Exporter (export-sft) & H5 Dirty-Backflow Metric
# --------------------------------------------------------------------------

def _ensure_cold_start_imports():
    p = str(COLD_START_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    aiops_p = str(REPO_ROOT / "AIops-agent")
    if aiops_p not in sys.path:
        sys.path.insert(0, aiops_p)
    import prefix_split  # type: ignore
    import prune_steps  # type: ignore
    import rejection_sample as rs  # type: ignore
    import signals  # type: ignore
    import to_llamafactory_format as to_lf  # type: ignore

    return rs, prune_steps, prefix_split, to_lf, signals


def reconstruct_cold_start_trajectory(
    rec: dict[str, Any],
    alert: dict[str, Any],
    gt: dict[str, Any],
    cfg: Optional[dict[str, Any]] = None,
    diagnosis_parser: Optional[DiagnosisParser] = None,
    hook_classifier: Optional[HookClassifier] = None,
) -> dict[str, Any]:
    """Convert one logged RL rollout record into the exact ``collect_trajectories.py``
    JSON trajectory dict consumed by ``rejection_sample.py`` and ``prune_steps.py``."""
    cfg = cfg or load_config()
    kind = canonical_kind(gt)
    table = normalized_weight_table(kind, bool(cfg.get("include_feature_flag", True)))
    ep = parse_episode(str(rec.get("solution_str", "")), diagnosis_parser)
    annotate_episode(ep, table, cfg, hook_classifier)

    raw_steps: list[dict[str, Any]] = []
    executed_actions: list[dict[str, Any]] = []
    for c in ep.calls:
        if not c.executed or not c.tool_name:
            continue
        step = {
            "tool_name": c.tool_name,
            "tool_input": c.tool_input,
            "hook_decision": c.hook_decision,
            "hook_action": c.hook_action,
            "hook_target": c.hook_target,
            "observation": c.observation or "",
        }
        raw_steps.append(step)
        if c.hook_decision == "allow" and not c.denied:
            executed_actions.append({
                "action": c.hook_action,
                "target": c.hook_target,
                "command": str((c.tool_input or {}).get("command", "")),
            })

    try:
        _, _, _, _, signals_mod = _ensure_cold_start_imports()
        signals_mod.annotate_steps(raw_steps)
    except Exception:  # noqa: BLE001
        for s in raw_steps:
            s.setdefault("signal_types_covered", [])
            s.setdefault("is_repeat_no_new_info", False)

    fd = dict(ep.final_diagnosis)
    fd.pop("schema_fallback_triggered", None)
    fd["executed_actions"] = executed_actions

    return {
        "alert_id": rec.get("alert_id"),
        "alert": alert,
        "steps": raw_steps,
        "final_diagnosis": fd,
        "route": rec.get("route_v2"),
    }


def counterfactual_dirty_backflow(
    recs: list[dict[str, Any]],
    gt_index: dict[str, dict[str, Any]],
    hybrids: set[str],
) -> dict[str, Any]:
    """H5 Counterfactual: if we picked the top-1 trajectory per group using the
    original dense reward (``variant == 'g2'``), what fraction of selected
    backflow trajectories are dirty (unconcluded, wrong diagnosis, fabricated,
    invalid turns, or tool-spraying)?"""
    groups: dict[tuple[Any, Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        if r.get("split") == "train" and "error" not in r and "B" in r and r.get("variant") == "g2":
            groups[(r.get("run"), r.get("variant"), r.get("pid"), r.get("group_key"))].append(r)

    n_groups = 0
    dirty = no_concl = wrong_out = fab = spraying = denied = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        n_groups += 1
        top = max(g, key=lambda x: float(x.get("score", -1e9)))
        aid = str(top.get("alert_id") or "")
        gt = gt_index.get(aid) or (top.get("ground_truth") or {})
        bc = classify_badcase(top, gt, hybrids)
        is_clean = is_clean_exact_record(top)
        if not is_clean:
            dirty += 1
        if not bool(top.get("conclusion_valid", False)):
            no_concl += 1
        if not bool(top.get("outcome_full", False)):
            wrong_out += 1
        if "fabrication" in bc["labels"]:
            fab += 1
        if "tool_spraying" in bc["labels"]:
            spraying += 1
        if int(top.get("n_denied", 0)) > 0:
            denied += 1

    return {
        "n_g2_groups": n_groups,
        "dirty_rate": dirty / n_groups if n_groups else None,
        "no_conclusion_rate": no_concl / n_groups if n_groups else None,
        "wrong_outcome_rate": wrong_out / n_groups if n_groups else None,
        "fabrication_rate": fab / n_groups if n_groups else None,
        "tool_spraying_rate": spraying / n_groups if n_groups else None,
        "blocked_overreach_rate": denied / n_groups if n_groups else None,
    }


def _load_train_alert_dict(alert_id: str, train_alerts_dir: Path) -> Optional[dict[str, Any]]:
    p = train_alerts_dir / f"{alert_id}.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        d.pop("scenario_hint", None)
        return d
    return None


def _pollution_hits(traj: dict[str, Any]) -> list[str]:
    hits = []
    for i, s in enumerate(traj.get("steps") or [], 1):
        blob = json.dumps({"cmd": s.get("tool_input"), "obs": s.get("observation")}, ensure_ascii=False)
        for pat in POLLUTION_PATTERNS:
            if pat in blob:
                hits.append(f"step{i}:{pat}")
    return hits


def export_sft_backflow(
    recs: list[dict[str, Any]],
    gt_dir: Path,
    train_alerts_dir: Path,
    base_sft_jsonl: Optional[Path],
    out_sft_jsonl: Path,
    out_traj_dir: Optional[Path] = None,
    max_items: int = 20,
    min_pass_exclusive: float = 0.0,
    max_pass_exclusive: float = 0.5,
    diagnosis_parser: Optional[DiagnosisParser] = None,
    hook_classifier: Optional[HookClassifier] = None,
) -> dict[str, Any]:
    """Filter ``0 < p < 0.5`` train-only clean rollouts -> 13-item ``rejection_sample``
    -> ``prune_steps`` -> ``prefix_split`` -> LLaMA-Factory ShareGPT JSONL merged
    with ``SFT v9``."""
    rs, prune_steps_mod, prefix_split_mod, to_lf_mod, _ = _ensure_cold_start_imports()
    gt_index = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))}
    from .offline_rescore import nonrec_hybrid_ids

    hybrids = nonrec_hybrid_ids(gt_index)

    # HARD LEAKAGE GUARD: strictly filter to split == "train" only
    train_recs = [r for r in recs if r.get("split") == "train" and "error" not in r and "B" in r]
    by_alert: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        if r.get("split") != "train":
            raise AssertionError(f"Non-train split leaked into export_sft_backflow: {r.get('split')}")
        aid = str(r.get("alert_id") or "")
        if aid:
            by_alert[aid].append(r)

    cfg = load_config()
    candidates_by_alert: list[tuple[float, str, dict[str, Any]]] = []
    rejection_reasons: dict[str, list[str]] = {}

    for aid, rows in sorted(by_alert.items()):
        clean_rows = [r for r in rows if is_clean_exact_record(r)]
        p = len(clean_rows) / len(rows) if rows else 0.0
        if not (min_pass_exclusive < p < max_pass_exclusive and clean_rows):
            continue
        gt = gt_index.get(aid)
        if not gt:
            rejection_reasons[aid] = ["missing_ground_truth_file"]
            continue
        alert = _load_train_alert_dict(aid, train_alerts_dir) or {"alertname": aid, "service": gt.get("suspect_service", "")}

        # Sort candidate clean rollouts by fewest executed tool calls, then shortest text
        ordered_clean = sorted(
            clean_rows,
            key=lambda r: (int(r.get("n_executed", r.get("n_tool_calls", 99))), len(str(r.get("solution_str", "")))),
        )
        accepted_pruned: Optional[dict[str, Any]] = None
        last_reasons: list[str] = []
        for cand in ordered_clean:
            traj = reconstruct_cold_start_trajectory(
                cand, alert, gt, cfg=cfg, diagnosis_parser=diagnosis_parser, hook_classifier=hook_classifier
            )
            pol = _pollution_hits(traj)
            if pol:
                last_reasons = [f"pollution:{pol}"]
                continue
            verdict_raw = rs.check_trajectory(traj, gt)
            if not verdict_raw["keep"]:
                last_reasons = list(verdict_raw["reasons"])
                continue
            pruned = prune_steps_mod.prune_trajectory(traj)
            verdict_pruned = rs.check_trajectory(pruned, gt)
            if not verdict_pruned["keep"]:
                last_reasons = [f"post_prune:{r}" for r in verdict_pruned["reasons"]]
                continue
            accepted_pruned = pruned
            break

        if accepted_pruned is not None:
            candidates_by_alert.append((p, aid, accepted_pruned))
        else:
            rejection_reasons[aid] = last_reasons or ["no_candidate_passed_13_checks"]

    # Prefer lowest non-zero pass-rate p first, cap at max_items (<= 20, <= 1 per alert)
    candidates_by_alert.sort(key=lambda t: (t[0], len(t[2].get("steps") or []), t[1]))
    selected = candidates_by_alert[:max_items]

    if out_traj_dir is not None:
        out_traj_dir.mkdir(parents=True, exist_ok=True)
        for _, aid, traj in selected:
            (out_traj_dir / f"{aid}.json").write_text(
                json.dumps(traj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    new_subsamples: list[dict[str, Any]] = []
    for _, _, traj in selected:
        new_subsamples.extend(prefix_split_mod.split_trajectory(traj))
    new_sft_rows = to_lf_mod.convert_all(new_subsamples)

    base_rows: list[str] = []
    if base_sft_jsonl is not None and base_sft_jsonl.is_file():
        base_rows = [ln for ln in base_sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    out_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_sft_jsonl.open("w", encoding="utf-8") as f:
        for ln in base_rows:
            f.write(ln + "\n")
        for item in new_sft_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    cf_dirty = counterfactual_dirty_backflow(recs, gt_index, hybrids)
    return {
        "n_train_alerts_seen": len(by_alert),
        "n_selected_trajectories": len(selected),
        "selected_alerts": [
            {"alert_id": aid, "pass_rate_p": round(p, 4), "pruned_steps": len(traj.get("steps") or [])}
            for p, aid, traj in selected
        ],
        "rejected_candidates": rejection_reasons,
        "n_base_sft_subsamples": len(base_rows),
        "n_new_sft_subsamples": len(new_sft_rows),
        "n_total_sft_v10_subsamples": len(base_rows) + len(new_sft_rows),
        "out_sft_jsonl": str(out_sft_jsonl),
        "recommend_run_flywheel_v2": len(selected) >= 10,
        "counterfactual_orig_top1_dirty_backflow": cf_dirty,
    }
