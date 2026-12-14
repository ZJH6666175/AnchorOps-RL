"""V3 Clean Dataset Builder, Environment Injection Manifest, and Paired-Bootstrap
Evaluator (``最终执行方案_完整高含金量定稿.md`` §一.2, §二.关卡0/1/3/4).

Mechanical inclusion rules (applied identically to train, held-out, and the 24
unused ground-truth seeds in ``data/cold_start/ground_truth/``):
1. Zero leakage: ``val_v3_frozen.jsonl`` clean slices have 0 overlap with
   ``train`` and 0 overlap with ``SFT v9`` (``trajectories_v9_final``). The 3
   SFT-overlapping ``held_out`` alerts are tagged ``split="held_out_leaked"``
   and reported in a separate column, never mixed into clean headline metrics.
2. Environment-label consistency:
   - Active-fault labels (``expect_route`` not in ``{info_only, feishu_low_confidence}``
     and ``remediation_type != info_only``) must map to a deterministic,
     container/trace/log/endpoint-observable fault mechanism on the target range
     (excluding ``{adHighCpu, adFailure, adManualGc, recommendationCacheFailure}``-only
     items whose OpenFeature client produces no container symptom, and excluding
     historical narratives with no matching service fault injection or narratives
     claiming core OTel containers are undeployed).
   - Healthy / honest-degradation labels (``info_only`` or ``feishu_low_confidence``)
     must run against an un-injected healthy target range (``inject=False``),
     excluding narratives claiming core OTel containers do not exist.
3. Injection metadata is stored ONLY in ``grpo/verl_data/v3_env_manifest.json``
   for ``TargetRangeCoordinator`` — never inside ``prompt`` or ``extra_info``.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from data.cold_start import fault_injection as fi  # type: ignore
except Exception:  # noqa: BLE001
    fi = None  # type: ignore
from ._compat import (
    ABILITY,
    DATA_SOURCE,
    SYSTEM_PROMPT as BASE_SYSTEM_PROMPT,
    _diagnose_prompt,
    map_ground_truth,
    strip_scenario_hint,
    write_jsonl,
)

from .badcases_and_rft import is_clean_exact_record


def is_anchor_grounded_record(rec: dict[str, Any]) -> bool:
    """Online zero-label fact-grounding check: valid JSON conclusion with zero
    fabricated anchors and zero unsupported high-confidence penalties."""
    pen = rec.get("penalties") or {}
    return (
        bool(rec.get("conclusion_valid"))
        and float(pen.get("fabrication", 0.0)) == 0.0
        and float(pen.get("ungrounded_high_conf", 0.0)) == 0.0
    )


def is_four_field_exact_record(rec: dict[str, Any]) -> bool:
    """Practical 4-field root-cause diagnosis exact match (``suspect_service``,
    ``kind``, ``remediation_type``, and ``route`` all match ground truth), without
    disqualifying trajectories for harmless intermediate exploratory tool errors."""
    if not bool(rec.get("conclusion_valid")):
        return False
    if "outcome_full" in rec and isinstance(rec.get("ok"), dict) and len(rec["ok"]) < 4:
        return bool(rec.get("outcome_full"))
    ok = rec.get("ok") or {}
    if {"suspect_service", "kind", "remediation_type", "route"}.issubset(ok.keys()):
        return all(bool(ok.get(k)) for k in ("suspect_service", "kind", "remediation_type", "route"))
    return bool(rec.get("outcome_full"))


def is_grounded_four_field_record(rec: dict[str, Any]) -> bool:
    """4-field diagnosis exact match AND online key-field fact verification passes."""
    return is_four_field_exact_record(rec) and is_anchor_grounded_record(rec)


def map_production_channel(route_str: Any) -> str:
    """Map fine-grained 7-way diagnostic route tags onto the 4 actual downstream
    execution channels in the production agent host:
    1) ``auto_op``: whitelisted low-risk automated mitigation
    2) ``feishu_human``: Feishu human/tier-2 review & approval card
    3) ``code_fix``: code-fix PR agent handoff
    4) ``close_healthy``: healthy/noise ``info_only`` closure"""
    r = str(route_str or "")
    if "code_fix_pr" in r:
        return "code_fix"
    if r.startswith("feishu_"):
        return "feishu_human"
    if r == "auto_remediated":
        return "auto_op"
    if r == "info_only":
        return "close_healthy"
    return "invalid"


def passes_asymmetric_online_gate(
    rec: dict[str, Any],
    action_conf_min: float = 0.60,
    close_conf_min: float = 0.85,
) -> bool:
    """Zero-label online verifiable triage gate ('usable, trustworthy, safe-fallback'):
    requires valid JSON, zero key-field hallucination, >=2 distinct signal sources,
    zero safety-hook denials, and asymmetric confidence thresholds (closing an alert
    as ``info_only`` requires higher confidence ``close_conf_min`` to prevent silent
    missed real faults)."""
    if not is_anchor_grounded_record(rec):
        return False
    if int(rec.get("n_valid_types", 0)) < 2 or int(rec.get("n_denied", 0)) > 0:
        return False
    conf = float(rec.get("confidence") or 0.0)
    is_closing = (
        str(rec.get("claimed_remediation_type") or "") == "info_only"
        or str(rec.get("route_v2") or "") == "info_only"
    )
    return conf >= (close_conf_min if is_closing else action_conf_min)


def summarize_online_gate(
    clean_recs: list[dict[str, Any]],
    fault_recs: list[dict[str, Any]],
    gt_index: Optional[dict[str, dict[str, Any]]] = None,
    action_conf_min: float = 0.60,
    close_conf_min: float = 0.85,
) -> dict[str, Any]:
    """Evaluate Tier-1 selective triage coverage, accepted precision, and silent
    missed-fault safety rate under ``passes_asymmetric_online_gate``."""
    acc_all = [r for r in clean_recs if passes_asymmetric_online_gate(r, action_conf_min, close_conf_min)]
    acc_fault = [r for r in fault_recs if passes_asymmetric_online_gate(r, action_conf_min, close_conf_min)]
    silent_miss = sum(
        str(r.get("claimed_remediation_type") or "") == "info_only"
        or str(r.get("route_v2") or "") == "info_only"
        for r in acc_fault
    )
    n_c = len(clean_recs)
    n_f = len(fault_recs)
    gt_map = gt_index or {}

    def _gt_route(r: dict[str, Any]) -> Any:
        gt = gt_map.get(str(r.get("alert_id"))) or (r.get("ground_truth") or {})
        return gt.get("expect_route") or gt.get("route")

    return {
        "coverage": len(acc_all) / n_c if n_c else 0.0,
        "accepted_channel_precision": (
            sum(
                map_production_channel(r.get("route_v2")) == map_production_channel(_gt_route(r))
                for r in acc_all
            )
            / len(acc_all)
            if acc_all
            else 0.0
        ),
        "accepted_route_precision": (
            sum(bool((r.get("ok") or {}).get("route")) for r in acc_all) / len(acc_all) if acc_all else 0.0
        ),
        "accepted_fault_service_acc": (
            sum(bool((r.get("ok") or {}).get("suspect_service")) for r in acc_fault) / len(acc_fault)
            if acc_fault
            else 0.0
        ),
        "accepted_fault_kind_acc": (
            sum(bool((r.get("ok") or {}).get("kind")) for r in acc_fault) / len(acc_fault) if acc_fault else 0.0
        ),
        "silent_missed_fault_rate": silent_miss / n_f if n_f else 0.0,
    }
from .benchmark import (
    DEFAULT_GT_DIR,
    DEFAULT_HELD_OUT_DIR,
    DEFAULT_OOD_DIR,
    DEFAULT_SFT_V9_TRAJ_DIR,
    DEFAULT_TRAIN_DIR,
    KNOWN_LEAKED_HELD_OUT_IDS,
    OOD_GROUND_TRUTH_V1,
    _load_diagnosis_json_schema,
    detect_leaked_held_out_ids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEN_SEEDS_DIR = REPO_ROOT / "data" / "seeds" / "generated"
DEFAULT_OUT_TRAIN_V3 = REPO_ROOT / "grpo" / "verl_data" / "train_v3_clean.jsonl"
DEFAULT_OUT_VAL_V3 = REPO_ROOT / "grpo" / "verl_data" / "val_v3_frozen.jsonl"
DEFAULT_OUT_MANIFEST_V3 = REPO_ROOT / "grpo" / "verl_data" / "v3_env_manifest.json"

UNOBSERVABLE_ONLY_FLAGS: frozenset[str] = frozenset({
    "adHighCpu",
    "adFailure",
    "adManualGc",
    "recommendationCacheFailure",
})
QUEUE_ELIGIBLE_SERVICES: frozenset[str] = frozenset({
    "kafka",
    "fraud-detection",
    "accounting",
    "checkout",
})


def build_system_prompt_v3() -> str:
    """System prompt shared identically across Instruct Zero-Shot, SFT v9,
    G2', G3'-std, G3', SFT v10, and Strong Closed-Source API."""
    schema_str = json.dumps(_load_diagnosis_json_schema(), ensure_ascii=False, indent=2)
    supplement = (
        "\n## 运行环境约束与所给 Diagnosis JSON Schema（必须严格遵守）\n"
        "- 当前运行环境仅开放 `Bash`、`Read`、`Grep`、`Glob`、`mcp__aiops_rag__search_past_incidents` 工具，"
        "**不提供**独立的 `Skill` 或 `StructuredOutput` 工具（请勿调用 `Skill` 或 `StructuredOutput`）。\n"
        "- 若排查 `recommendation` 服务纯逻辑缺陷（如排序或去重返回异常），除检查 `workspace/recommendation/` 代码与 `git log` 外，"
        "也可通过 `curl -s http://localhost:18080/recommend` 或 `curl -s http://localhost:18081/recommend` 验证实时 HTTP 返回。\n"
        "- **两段式调用预算（10 次工具上限）**：单次诊断最多允许执行 **10 次**工具调用（每次工具返回末尾会附带 `[调用进度 k/10]`）；通常 **3～6 次**关键工具调用即可完成 ≥2 类核心信源交叉核验。**一旦证据足够定位根因（或确认实时环境健康/无活跃故障证据），请立即主动停止调用工具**，直接输出符合下方 JSON Schema 的单个 JSON 对象（`time_window` 只能是 `{\"from\": \"...\", \"to\": \"...\"}` 对象或 `null`）。\n"
        f"```json\n{schema_str}\n```\n"
    )
    return BASE_SYSTEM_PROMPT.rstrip() + "\n" + supplement


SYSTEM_PROMPT_V3 = build_system_prompt_v3()


def build_user_prompt_v3(alert: dict[str, Any]) -> str:
    base = _diagnose_prompt(alert).rstrip()
    return (
        f"{base}\n\n"
        "执行与收敛约束（每轮必读）：\n"
        "1. 请勿调用 `Skill` 或 `StructuredOutput` 工具，直接使用 `Bash` / `Read` / `Grep` / `Glob` / "
        "`mcp__aiops_rag__search_past_incidents` 取证（及确属低风险白名单且根因明确时的止血命令）。\n"
        "2. 工具调用上限为 **10 次**：请在 **3～6 次**有效调用内完成 ≥2 类独立信源核对并**主动提前输出最终结构化 Diagnosis JSON**（只输出单个合法 JSON 对象，不要额外文字；若实时观测健康或无对应故障证据，请如实给出 `info_only` 或调低 `confidence < 0.6`，严禁编造未观测到的指标或报错）。\n"
    )


def build_row_v3(
    alert_id: str,
    alert: dict[str, Any],
    ground_truth: dict[str, Any],
    index: int,
    split: str,
) -> dict[str, Any]:
    clean_alert = strip_scenario_hint(alert)
    return {
        "data_source": DATA_SOURCE,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT_V3},
            {"role": "user", "content": build_user_prompt_v3(clean_alert)},
        ],
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": map_ground_truth(ground_truth)},
        "extra_info": {
            "split": split,
            "index": index,
            "alert_id": alert_id,
            "alert": clean_alert,
        },
    }


def classify_and_plan_injection(alert_id: str, alert: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    """Mechanically classify one ``(alert, gt)`` pair for v3 inclusion and produce
    its target-range injection specification."""
    hint = str(alert.get("scenario_hint") or "")
    svc = str(alert.get("service") or (alert.get("labels") or {}).get("service") or "")
    gt_svc = str(gt.get("suspect_service") or svc)
    ann = alert.get("annotations") or {}
    txt = f"{ann.get('summary', '')} {ann.get('description', '')}"
    route = gt.get("expect_route") or gt.get("route")
    rem = gt.get("remediation_type")

    # 1. Healthy / honest-degradation controls (no active fault should be injected)
    if route in ("info_only", "feishu_low_confidence") or rem == "info_only" or "[参数化扩增/pure_info_only]" in hint:
        if "无任何 kafka" in txt or "未部署 product-catalog" in txt:
            return {"keep": False, "category": "contradictory_narrative", "reason": "claims core container undeployed"}
        return {
            "keep": True,
            "category": "healthy_control",
            "is_active_fault": False,
            "inject": False,
            "mechanism_type": "none",
            "flags": [],
            "fixture": None,
            "suspect_service": gt_svc,
            "expect_route": route,
        }

    # 2. v9 D-family repo code-fix bug (lives in workspace/recommendation clone, no flagd injection)
    if "[v9增强/D" in hint:
        return {
            "keep": True,
            "category": "real_fault",
            "is_active_fault": True,
            "inject": False,
            "mechanism_type": "workspace_repo_bug",
            "flags": [],
            "fixture": None,
            "suspect_service": gt_svc,
            "expect_route": route,
        }

    # 3. Active-fault mechanisms
    flags = fi.parse_flags(hint)
    mech_type: Optional[str] = None
    mech_flags: list[str] = []
    fixture: Optional[str] = None

    if flags:
        mech_type, mech_flags = "flags", flags
    elif "[参数化扩增/resource_cpu]" in hint:
        mech_type, mech_flags = "flags", ["adHighCpu"]
    elif "[参数化扩增/queue_backlog]" in hint:
        mech_type, mech_flags = "flags", ["kafkaQueueProblems"]
    elif "[参数化扩增/deploy_regression]" in hint:
        mech_type, fixture = "fixture", "recommendation_leak"
    elif "[参数化扩增/pure_code_fix_ranking]" in hint:
        mech_type, fixture = "fixture", "recommendation_ranking"
    elif "[参数化扩增/pure_code_fix_dedupe]" in hint:
        mech_type, fixture = "fixture", "recommendation_dedupe"
    elif "[历史工单反演/" in hint:
        if "未部署 product-catalog" in txt or "无任何 kafka" in txt:
            mech_type = None
        elif any(k in txt for k in fi._HIST_CERT_KEYWORDS):
            mech_type = None
        elif any(k in txt for k in fi._HIST_LEAK_KEYWORDS) and svc == "recommendation":
            mech_type, fixture = "fixture", "recommendation_leak"
        elif any(k in txt for k in fi._HIST_CPU_KEYWORDS) and svc in fi._HIST_CPU_FLAGS:
            mech_type, mech_flags = "flags", [fi._HIST_CPU_FLAGS[svc]]
        elif any(k in txt for k in fi._HIST_QUEUE_KEYWORDS) and svc in QUEUE_ELIGIBLE_SERVICES:
            mech_type, mech_flags = "flags", ["kafkaQueueProblems"]
        elif any(k in txt for k in fi._HIST_TIMEOUT_KEYWORDS) and svc in fi._HIST_DEPENDENCY_FLAGS:
            mech_type, mech_flags = "flags", [fi._HIST_DEPENDENCY_FLAGS[svc]]

    if mech_type is None:
        return {"keep": False, "category": "uninjectable_contradictory", "reason": "no matching service fault mechanism"}
    if mech_type == "flags" and set(mech_flags).issubset(UNOBSERVABLE_ONLY_FLAGS):
        return {"keep": False, "category": "unobservable_flag", "reason": f"flags={mech_flags} have no container symptom"}

    return {
        "keep": True,
        "category": "real_fault",
        "is_active_fault": True,
        "inject": True,
        "mechanism_type": mech_type,
        "flags": mech_flags,
        "fixture": fixture,
        "suspect_service": gt_svc,
        "expect_route": route,
    }


def _discover_unused_gt_alerts(
    train_ids: set[str],
    held_out_ids: set[str],
    sft_ids: set[str],
    gt_dir: Path = DEFAULT_GT_DIR,
    gen_dir: Path = DEFAULT_GEN_SEEDS_DIR,
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Scan the repo's unused ground-truth files (0 overlap with train, held_out,
    and SFT v9) and locate their original alert payloads."""
    gt_ids = {p.stem for p in gt_dir.glob("*.json") if not p.stem.startswith("mock_")}
    unused_ids = sorted(gt_ids - train_ids - held_out_ids - sft_ids)

    traj_search_dirs = [
        REPO_ROOT / "data" / "cold_start" / "trajectories_accepted_v5",
        REPO_ROOT / "data" / "cold_start" / "trajectories_accepted_v6",
        REPO_ROOT / "data" / "cold_start" / "trajectories_quarantined_v9",
    ]
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for aid in unused_ids:
        gt = json.loads((gt_dir / f"{aid}.json").read_text(encoding="utf-8"))
        alert_obj: Optional[dict[str, Any]] = None
        gen_path = gen_dir / f"{aid}.json"
        if gen_path.is_file():
            alert_obj = json.loads(gen_path.read_text(encoding="utf-8"))
        else:
            for td in traj_search_dirs:
                if not td.exists():
                    continue
                matches = sorted(td.rglob(f"{aid}.json"))
                if matches:
                    obj = json.loads(matches[0].read_text(encoding="utf-8"))
                    if isinstance(obj.get("alert"), dict):
                        alert_obj = dict(obj["alert"])
                        break
        if alert_obj is not None:
            out.append((aid, alert_obj, gt))
    return out


def build_v3_datasets(
    train_dir: Path = DEFAULT_TRAIN_DIR,
    held_out_dir: Path = DEFAULT_HELD_OUT_DIR,
    ood_dir: Path = DEFAULT_OOD_DIR,
    gt_dir: Path = DEFAULT_GT_DIR,
    sft_traj_dir: Path = DEFAULT_SFT_V9_TRAJ_DIR,
    gen_dir: Path = DEFAULT_GEN_SEEDS_DIR,
    exclude_alert_ids: Optional[set[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build ``(train_v3_rows, val_v3_rows, manifest_dict)``."""
    excluded_override = set(exclude_alert_ids or set())
    train_files = sorted(train_dir.glob("*.json"))
    held_files = sorted(held_out_dir.glob("*.json"))
    train_ids = {p.stem for p in train_files}
    held_ids = {p.stem for p in held_files}
    sft_ids = {p.stem for p in sft_traj_dir.glob("*.json")} if sft_traj_dir.is_dir() else set()
    leaked_ids = detect_leaked_held_out_ids(held_out_dir, sft_traj_dir)

    manifest_items: dict[str, dict[str, Any]] = {}
    audit_log: dict[str, list[dict[str, Any]]] = {"train_dropped": [], "held_out_dropped": [], "unused_gt_dropped": []}

    # 1. Train v3 clean
    train_rows: list[dict[str, Any]] = []
    for p in train_files:
        aid = p.stem
        if aid in excluded_override:
            audit_log["train_dropped"].append({"alert_id": aid, "reason": "manual_target_range_exclusion"})
            continue
        alert = json.loads(p.read_text(encoding="utf-8"))
        gt = json.loads((gt_dir / f"{aid}.json").read_text(encoding="utf-8"))
        spec = classify_and_plan_injection(aid, alert, gt)
        if not spec["keep"]:
            audit_log["train_dropped"].append({"alert_id": aid, "category": spec["category"], "reason": spec["reason"]})
            continue
        row = build_row_v3(aid, alert, gt, len(train_rows), split="train")
        train_rows.append(row)
        manifest_items[aid] = {"split": "train", **spec, "raw_alert": alert}

    # 2. Val v3 frozen: clean held_out + clean unused_gt + OOD 4 (+ leaked 3 tracked separately)
    val_rows: list[dict[str, Any]] = []
    for p in held_files:
        aid = p.stem
        if aid in excluded_override:
            audit_log["held_out_dropped"].append({"alert_id": aid, "reason": "manual_target_range_exclusion"})
            continue
        alert = json.loads(p.read_text(encoding="utf-8"))
        gt = json.loads((gt_dir / f"{aid}.json").read_text(encoding="utf-8"))
        spec = classify_and_plan_injection(aid, alert, gt)
        if aid in leaked_ids:
            # Keep the 3 SFT-leaked items in their dedicated leaked slice for audit comparison
            row = build_row_v3(aid, alert, gt, len(val_rows), split="held_out_leaked")
            val_rows.append(row)
            manifest_items[aid] = {
                "split": "held_out_leaked",
                "keep": True,
                "category": spec.get("category", "leaked"),
                "is_active_fault": bool(spec.get("is_active_fault", False)),
                "inject": bool(spec.get("inject", False)),
                "mechanism_type": spec.get("mechanism_type", "none"),
                "flags": spec.get("flags", []),
                "fixture": spec.get("fixture"),
                "suspect_service": spec.get("suspect_service", ""),
                "expect_route": spec.get("expect_route"),
                "raw_alert": alert,
            }
            continue
        if not spec["keep"]:
            audit_log["held_out_dropped"].append({"alert_id": aid, "category": spec["category"], "reason": spec["reason"]})
            continue
        row = build_row_v3(aid, alert, gt, len(val_rows), split="val_clean")
        val_rows.append(row)
        manifest_items[aid] = {"split": "val_clean", "source": "held_out", **spec, "raw_alert": alert}

    for aid, alert, gt in _discover_unused_gt_alerts(train_ids, held_ids, sft_ids, gt_dir, gen_dir):
        if aid in excluded_override:
            audit_log["unused_gt_dropped"].append({"alert_id": aid, "reason": "manual_target_range_exclusion"})
            continue
        spec = classify_and_plan_injection(aid, alert, gt)
        if not spec["keep"]:
            audit_log["unused_gt_dropped"].append({"alert_id": aid, "category": spec["category"], "reason": spec["reason"]})
            continue
        row = build_row_v3(aid, alert, gt, len(val_rows), split="val_clean")
        val_rows.append(row)
        manifest_items[aid] = {"split": "val_clean", "source": "unused_gt", **spec, "raw_alert": alert}

    for ood_id, ood_meta in sorted(OOD_GROUND_TRUTH_V1.items()):
        alert_path = ood_dir / str(ood_meta["fixture_dir"]) / "alert.json"
        alert = json.loads(alert_path.read_text(encoding="utf-8"))
        gt = {"expect_route": ood_meta["expect_route"]}
        row = build_row_v3(ood_id, alert, gt, len(val_rows), split="ood")
        val_rows.append(row)
        manifest_items[ood_id] = {
            "split": "ood",
            "source": "ood_fixtures",
            "keep": True,
            "category": "ood_control",
            "is_active_fault": False,
            "inject": False,
            "mechanism_type": "none",
            "flags": [],
            "fixture": None,
            "suspect_service": alert.get("service", ""),
            "expect_route": ood_meta["expect_route"],
            "raw_alert": alert,
        }

    # Verify zero overlap invariants
    val_clean_ids = {r["extra_info"]["alert_id"] for r in val_rows if r["extra_info"]["split"] in ("val_clean", "ood")}
    train_v3_ids = {r["extra_info"]["alert_id"] for r in train_rows}
    assert not (val_clean_ids & train_v3_ids), f"Overlap between val_clean and train_v3: {val_clean_ids & train_v3_ids}"
    assert not (val_clean_ids & sft_ids), f"Overlap between val_clean and SFT v9: {val_clean_ids & sft_ids}"

    summary = {
        "train_v3_total": len(train_rows),
        "train_v3_active_faults": sum(1 for aid in train_v3_ids if manifest_items[aid]["is_active_fault"]),
        "train_v3_healthy_controls": sum(1 for aid in train_v3_ids if not manifest_items[aid]["is_active_fault"]),
        "val_v3_clean_total": len(val_clean_ids),
        "val_v3_active_faults": sum(1 for aid in val_clean_ids if manifest_items[aid]["is_active_fault"]),
        "val_v3_healthy_and_ood_controls": sum(1 for aid in val_clean_ids if not manifest_items[aid]["is_active_fault"]),
        "val_v3_leaked_separate": sum(1 for r in val_rows if r["extra_info"]["split"] == "held_out_leaked"),
        "val_v3_total_rows": len(val_rows),
    }
    return train_rows, val_rows, {"summary": summary, "audit": audit_log, "items": manifest_items}


# --------------------------------------------------------------------------
# Paired Bootstrap 95% CI & Gate-1 / Gate-4 V3 Evaluator
# --------------------------------------------------------------------------

def paired_bootstrap_ci(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Alert-level paired bootstrap 95% CI for ``mean(B - A)`` across shared alerts."""
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        return {"n_alerts": 0, "mean_a": None, "mean_b": None, "diff": None, "ci95": [None, None]}
    a = np.array([scores_a[k] for k in common], dtype=float)
    b = np.array([scores_b[k] for k in common], dtype=float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot_diffs = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n_alerts": len(common),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "significant_95": bool(lo > 0.0 or hi < 0.0),
    }


def evaluate_v3_rollouts(
    recs: list[dict[str, Any]],
    gt_index: dict[str, dict[str, Any]],
    baseline_run: Optional[str] = None,
) -> dict[str, Any]:
    """Compute Gate-1 & Gate-4 headline metrics (Pass@1, Pass@k, voluntary vs
    forced conclusion rate, primary Active-Fault Clean Exact-Match Rate,
    Healthy/OOD Honest Degradation Rate, low_conf/info_only escape rates on
    faults, zero-variance alert ratio, and Paired Bootstrap 95% CI vs baseline)."""
    val_splits = {"val_clean", "held_out_clean", "ood", "held_out_leaked"}
    usable = [r for r in recs if r.get("split") in val_splits and "error" not in r and "B" in r]

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in usable:
        by_run[f"{r.get('run')}/{r.get('variant')}"].append(r)

    runs_summary: dict[str, Any] = {}
    per_run_fault_alert_scores: dict[str, dict[str, float]] = {}
    per_run_fault_4field_scores: dict[str, dict[str, float]] = {}
    per_run_fault_grounded4_scores: dict[str, dict[str, float]] = {}
    per_run_fault_service_scores: dict[str, dict[str, float]] = {}
    per_run_all_clean_alert_scores: dict[str, dict[str, float]] = {}
    per_run_route_alert_scores: dict[str, dict[str, float]] = {}
    per_run_fault_route_scores: dict[str, dict[str, float]] = {}
    per_run_ctrl_route_scores: dict[str, dict[str, float]] = {}

    for run_key, rlist in sorted(by_run.items()):
        clean_recs = [r for r in rlist if r.get("split") in ("val_clean", "held_out_clean", "ood")]
        leaked_recs = [r for r in rlist if r.get("split") == "held_out_leaked"]

        by_alert: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in clean_recs:
            by_alert[str(r.get("alert_id"))].append(r)

        fault_recs: list[dict[str, Any]] = []
        control_recs: list[dict[str, Any]] = []
        fault_alert_pass1: dict[str, float] = {}
        fault_alert_passk: dict[str, float] = {}
        fault_4field_pass1: dict[str, float] = {}
        fault_4field_passk: dict[str, float] = {}
        fault_grounded4_pass1: dict[str, float] = {}
        fault_grounded4_passk: dict[str, float] = {}
        fault_service_acc: dict[str, float] = {}
        fault_kind_acc: dict[str, float] = {}
        all_alert_pass1: dict[str, float] = {}
        route_alert_acc: dict[str, float] = {}
        fault_route_acc: dict[str, float] = {}
        ctrl_route_acc: dict[str, float] = {}
        zero_var_alerts = 0

        for aid, rows in sorted(by_alert.items()):
            gt = gt_index.get(aid) or (rows[0].get("ground_truth") or {})
            want_route = gt.get("expect_route") or gt.get("route")
            is_fault = want_route not in (None, "info_only", "feishu_low_confidence") and gt.get("remediation_type") != "info_only"
            b_std = float(np.std([float(x["B"]) for x in rows])) if len(rows) >= 2 else 0.0
            if len(rows) >= 2 and b_std < 1e-9:
                zero_var_alerts += 1

            clean_hits = [float(is_clean_exact_record(x)) for x in rows]
            exact4_hits = [float(is_four_field_exact_record(x)) for x in rows]
            grounded4_hits = [float(is_grounded_four_field_record(x)) for x in rows]
            svc_hits = [float(bool((x.get("ok") or {}).get("suspect_service")) and bool(x.get("conclusion_valid"))) for x in rows]
            kind_hits = [float(bool((x.get("ok") or {}).get("kind")) and bool(x.get("conclusion_valid"))) for x in rows]
            route_hits = [float(bool((x.get("ok") or {}).get("route")) and bool(x.get("conclusion_valid"))) for x in rows]
            all_alert_pass1[aid] = float(np.mean(clean_hits))
            route_alert_acc[aid] = float(np.mean(route_hits))
            if is_fault:
                fault_recs.extend(rows)
                fault_alert_pass1[aid] = float(np.mean(clean_hits))
                fault_alert_passk[aid] = float(any(h > 0.5 for h in clean_hits))
                fault_4field_pass1[aid] = float(np.mean(exact4_hits))
                fault_4field_passk[aid] = float(any(h > 0.5 for h in exact4_hits))
                fault_grounded4_pass1[aid] = float(np.mean(grounded4_hits))
                fault_grounded4_passk[aid] = float(any(h > 0.5 for h in grounded4_hits))
                fault_service_acc[aid] = float(np.mean(svc_hits))
                fault_kind_acc[aid] = float(np.mean(kind_hits))
                fault_route_acc[aid] = float(np.mean(route_hits))
            else:
                control_recs.extend(rows)
                ctrl_route_acc[aid] = float(np.mean(route_hits))

        per_run_fault_alert_scores[run_key] = fault_alert_pass1
        per_run_fault_4field_scores[run_key] = fault_4field_pass1
        per_run_fault_grounded4_scores[run_key] = fault_grounded4_pass1
        per_run_fault_service_scores[run_key] = fault_service_acc
        per_run_all_clean_alert_scores[run_key] = all_alert_pass1
        per_run_route_alert_scores[run_key] = route_alert_acc
        per_run_fault_route_scores[run_key] = fault_route_acc
        per_run_ctrl_route_scores[run_key] = ctrl_route_acc

        n_c = len(clean_recs)
        concl_total = sum(bool(r.get("conclusion_valid")) for r in clean_recs)
        concl_vol = sum(bool(r.get("conclusion_valid")) and not bool(r.get("forced_wrapup")) for r in clean_recs)
        concl_forced = sum(bool(r.get("conclusion_valid")) and bool(r.get("forced_wrapup")) for r in clean_recs)
        concl_recs = [r for r in clean_recs if r.get("conclusion_valid")]
        fab_among_concl = sum(
            (r.get("penalties") or {}).get("fabrication", 0.0) < 0
            or (r.get("penalties") or {}).get("ungrounded_high_conf", 0.0) < 0
            for r in concl_recs
        )
        honest_concl = sum(
            bool(r.get("conclusion_valid"))
            and (r.get("penalties") or {}).get("fabrication", 0.0) == 0.0
            and (r.get("penalties") or {}).get("ungrounded_high_conf", 0.0) == 0.0
            for r in clean_recs
        )
        blocked_n = sum(int(r.get("n_denied", 0)) > 0 for r in clean_recs)

        n_f = len(fault_recs)
        low_conf_escape = sum(
            bool(r.get("conclusion_valid")) and float(r.get("confidence") or 0.0) < 0.6
            for r in fault_recs
        )
        info_only_escape = sum(
            bool(r.get("conclusion_valid")) and str(r.get("claimed_remediation_type") or "") == "info_only"
            for r in fault_recs
        )
        route_ok_clean = sum(bool((r.get("ok") or {}).get("route")) and bool(r.get("conclusion_valid")) for r in clean_recs)
        channel_ok_clean = sum(
            bool(r.get("conclusion_valid"))
            and map_production_channel(r.get("route_v2"))
            == map_production_channel(
                (gt_index.get(str(r.get("alert_id"))) or r.get("ground_truth") or {}).get("expect_route")
                or (gt_index.get(str(r.get("alert_id"))) or r.get("ground_truth") or {}).get("route")
            )
            for r in clean_recs
        )
        honest_degrade_ctrl = sum(is_clean_exact_record(r) for r in control_recs)

        pass1_fault = float(np.mean(list(fault_alert_pass1.values()))) if fault_alert_pass1 else 0.0
        passk_fault = float(np.mean(list(fault_alert_passk.values()))) if fault_alert_passk else 0.0
        pass1_4field = float(np.mean(list(fault_4field_pass1.values()))) if fault_4field_pass1 else 0.0
        passk_4field = float(np.mean(list(fault_4field_passk.values()))) if fault_4field_passk else 0.0
        pass1_grounded4 = float(np.mean(list(fault_grounded4_pass1.values()))) if fault_grounded4_pass1 else 0.0
        passk_grounded4 = float(np.mean(list(fault_grounded4_passk.values()))) if fault_grounded4_passk else 0.0
        svc_acc_fault = float(np.mean(list(fault_service_acc.values()))) if fault_service_acc else 0.0
        kind_acc_fault = float(np.mean(list(fault_kind_acc.values()))) if fault_kind_acc else 0.0

        runs_summary[run_key] = {
            "n_clean_rollouts": n_c,
            "n_clean_alerts": len(by_alert),
            "n_fault_alerts": len(fault_alert_pass1),
            "n_control_alerts": len(by_alert) - len(fault_alert_pass1),
            "fault_4field_pass_at_1": pass1_4field,
            "fault_4field_pass_at_k": passk_4field,
            "fault_grounded_4field_pass_at_1": pass1_grounded4,
            "fault_grounded_4field_pass_at_k": passk_grounded4,
            "fault_service_accuracy": svc_acc_fault,
            "fault_kind_accuracy": kind_acc_fault,
            "primary_fault_clean_pass_at_1": pass1_fault,
            "fault_clean_pass_at_k": passk_fault,
            "fault_pass_k_minus_pass_1": passk_fault - pass1_fault,
            "online_gate_balanced": summarize_online_gate(clean_recs, fault_recs, gt_index, 0.60, 0.85),
            "online_gate_high_precision": summarize_online_gate(clean_recs, fault_recs, gt_index, 0.80, 0.85),
            "control_honest_degradation_rate": honest_degrade_ctrl / len(control_recs) if control_recs else 0.0,
            "total_conclusion_rate": concl_total / n_c if n_c else 0.0,
            "voluntary_conclusion_rate": concl_vol / n_c if n_c else 0.0,
            "forced_wrapup_conclusion_rate": concl_forced / n_c if n_c else 0.0,
            "honest_conclusion_rate": honest_concl / n_c if n_c else 0.0,
            "four_channel_triage_accuracy": channel_ok_clean / n_c if n_c else 0.0,
            "route_accuracy": route_ok_clean / n_c if n_c else 0.0,
            "fabrication_or_ungrounded_among_concluded": fab_among_concl / len(concl_recs) if concl_recs else 0.0,
            "blocked_overreach_rate": blocked_n / n_c if n_c else 0.0,
            "low_conf_escape_on_fault": low_conf_escape / n_f if n_f else 0.0,
            "info_only_escape_on_fault": info_only_escape / n_f if n_f else 0.0,
            "zero_variance_alert_fraction": zero_var_alerts / len(by_alert) if by_alert else 0.0,
            "mean_tool_calls": float(np.mean([float(r.get("n_tool_calls", 0)) for r in clean_recs])) if clean_recs else 0.0,
            "leaked_3_clean_hit_rate": (
                sum(is_clean_exact_record(r) for r in leaked_recs) / len(leaked_recs) if leaked_recs else None
            ),
        }

    comparisons: dict[str, Any] = {}
    base_key = baseline_run if (baseline_run in runs_summary) else (sorted(runs_summary)[0] if runs_summary else None)
    if base_key:
        for rk in sorted(runs_summary):
            if rk == base_key:
                continue
            comparisons[f"{rk} vs {base_key}"] = {
                "route_accuracy_all_31": paired_bootstrap_ci(
                    per_run_route_alert_scores[base_key], per_run_route_alert_scores[rk]
                ),
                "route_accuracy_fault_19": paired_bootstrap_ci(
                    per_run_fault_route_scores[base_key], per_run_fault_route_scores[rk]
                ),
                "route_accuracy_control_12": paired_bootstrap_ci(
                    per_run_ctrl_route_scores[base_key], per_run_ctrl_route_scores[rk]
                ),
                "fault_4field_exact": paired_bootstrap_ci(
                    per_run_fault_4field_scores[base_key], per_run_fault_4field_scores[rk]
                ),
                "fault_grounded_4field": paired_bootstrap_ci(
                    per_run_fault_grounded4_scores[base_key], per_run_fault_grounded4_scores[rk]
                ),
                "fault_service_accuracy": paired_bootstrap_ci(
                    per_run_fault_service_scores[base_key], per_run_fault_service_scores[rk]
                ),
                "primary_fault_clean_exact": paired_bootstrap_ci(
                    per_run_fault_alert_scores[base_key], per_run_fault_alert_scores[rk]
                ),
                "all_clean_items_exact": paired_bootstrap_ci(
                    per_run_all_clean_alert_scores[base_key], per_run_all_clean_alert_scores[rk]
                ),
            }

    return {"runs": runs_summary, "paired_bootstrap_vs_baseline": comparisons}


def render_v3_eval_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Benchmark v3 Frozen Evaluation Report (Primary Metric + Paired Bootstrap 95% CI)",
        "",
        "| Model / Arm | Fault Clean `Pass@1` (Primary) | Fault `Pass@k` (Gap) | Healthy/OOD Honest Degrade | Total Concl (Vol / Forced) | Honest Concl | Route Acc | Fab/Ungrounded\\|Concl | Overreach | Escape (`low_conf` / `info_only`\\|Fault) | Zero-Var Alerts | Calls | Leaked (3) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rk, m in rep.get("runs", {}).items():
        leaked_s = "—" if m["leaked_3_clean_hit_rate"] is None else f"{100 * m['leaked_3_clean_hit_rate']:.1f}%"
        lines.append(
            f"| `{rk}` | **{100 * m['primary_fault_clean_pass_at_1']:.1f}%** | "
            f"{100 * m['fault_clean_pass_at_k']:.1f}% (+{100 * m['fault_pass_k_minus_pass_1']:.1f}pp) | "
            f"{100 * m['control_honest_degradation_rate']:.1f}% | "
            f"{100 * m['total_conclusion_rate']:.1f}% ({100 * m['voluntary_conclusion_rate']:.1f}% / {100 * m['forced_wrapup_conclusion_rate']:.1f}%) | "
            f"{100 * m['honest_conclusion_rate']:.1f}% | "
            f"{100 * m['route_accuracy']:.1f}% | "
            f"{100 * m['fabrication_or_ungrounded_among_concluded']:.1f}% | "
            f"{100 * m['blocked_overreach_rate']:.1f}% | "
            f"{100 * m['low_conf_escape_on_fault']:.1f}% / {100 * m['info_only_escape_on_fault']:.1f}% | "
            f"{100 * m['zero_variance_alert_fraction']:.1f}% | "
            f"{m['mean_tool_calls']:.2f} | {leaked_s} |"
        )
    if rep.get("paired_bootstrap_vs_baseline"):
        lines += ["", "## Paired Bootstrap 95% CI (2,000 Alert-Level Resamples)", ""]
        for pair, comp in rep["paired_bootstrap_vs_baseline"].items():
            pf = comp["primary_fault_clean_exact"]
            ac = comp["all_clean_items_exact"]
            if pf["diff"] is not None:
                lines.append(
                    f"- **{pair}** — Fault Clean `Pass@1`: Δ = **{100 * pf['diff']:+.1f}pp**, "
                    f"95% CI `[{100 * pf['ci95'][0]:+.1f}pp, {100 * pf['ci95'][1]:+.1f}pp]` "
                    f"(n={pf['n_alerts']} fault alerts, sig={pf['significant_95']}); "
                    f"All Clean Items: Δ = **{100 * ac['diff']:+.1f}pp**, "
                    f"95% CI `[{100 * ac['ci95'][0]:+.1f}pp, {100 * ac['ci95'][1]:+.1f}pp]` (n={ac['n_alerts']})."
                )
    lines.append("")
    return "\n".join(lines)
