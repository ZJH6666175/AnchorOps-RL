"""Extract and sanitize 4 real contrasting benchmark cases from frozen evaluation logs."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from grpo_v2.config import load_config
from grpo_v2.evidence_check import call_sources, check_evidence, resolve_alert_text
from grpo_v2.reconstruct import annotate_episode, parse_episode
from grpo_v2.rl_signals import canonical_kind, normalized_weight_table

import ipaddress

IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _mask_global_ip(match: re.Match) -> str:
    token = match.group(0)
    try:
        ip = ipaddress.ip_address(token)
        if ip.is_global:
            return "10.24.0.10"
    except ValueError:
        pass
    return token


def sanitize_text(text: str) -> str:
    if not text:
        return ""
    s = IPV4_RE.sub(_mask_global_ip, str(text))
    s = s.replace("/root/AIops-agent", "/opt/aiops-target")
    return s


def load_clean_alert_text(alert_id: str) -> str:
    for p in sorted((REPO_ROOT / "data" / "seeds").rglob(f"{alert_id}*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                obj.pop("scenario_hint", None)
                alert_part = obj.get("alert") or obj
                return sanitize_text(json.dumps(alert_part, ensure_ascii=False, indent=2))
        except Exception:
            continue
    return ""


def serialize_rollout(rec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    gt = rec.get("ground_truth") or {}
    kind = canonical_kind(gt)
    table = normalized_weight_table(kind, True)
    ep = parse_episode(rec["solution_str"])
    annotate_episode(ep, table, cfg)
    alert_text = load_clean_alert_text(rec["alert_id"]) or sanitize_text(
        resolve_alert_text(gt, {"alert_id": rec["alert_id"]}, cfg)
    )

    steps = []
    for idx, c in enumerate(ep.calls, 1):
        inp_str = json.dumps(c.tool_input, ensure_ascii=False)
        obs = sanitize_text(c.observation or "")
        steps.append({
            "step": idx,
            "tool_name": c.tool_name or "unknown",
            "tool_input": json.loads(sanitize_text(inp_str)),
            "observation": obs[:900] + (" ... [truncated]" if len(obs) > 900 else ""),
            "full_observation": obs[:2400],
            "denied": bool(c.denied),
            "repeat": bool(c.repeat),
            "failed": bool(c.failed),
            "valid": bool(c.valid),
            "signals": list(c.signals),
            "new_signal": c.new_signal,
            "penalty": float(c.penalty),
        })

    executed = [c for c in ep.calls if c.executed]
    ev_list = (ep.final_diagnosis or {}).get("evidence") or []
    ev_check = check_evidence(ev_list, [sanitize_text(s) for s in call_sources(executed)], alert_text, "all", len(executed))

    clean_fd = json.loads(sanitize_text(json.dumps(ep.final_diagnosis or {}, ensure_ascii=False)))
    return {
        "model_run": rec.get("run", ""),
        "clean_exact_hit": bool(rec.get("clean_exact_hit")),
        "outcome_full": bool(rec.get("outcome_full")),
        "route_v2": rec.get("route_v2"),
        "ok": rec.get("ok") or {},
        "B": round(float(rec.get("B", 0.0)), 4),
        "S": round(float(rec.get("S", 0.0)), 4),
        "total_reward": round(float(rec.get("B", 0.0)) + float(rec.get("S", 0.0)), 4),
        "r_out": round(float(rec.get("r_out", 0.0)), 4),
        "forced_wrapup": bool(rec.get("forced_wrapup")),
        "low_conf_on_fault": bool(rec.get("low_conf_on_fault")),
        "info_only_on_fault": bool(rec.get("info_only_on_fault")),
        "n_tool_calls": int(rec.get("n_tool_calls", len(steps))),
        "n_denied": int(rec.get("n_denied", 0)),
        "covered_signals": list(rec.get("covered") or []),
        "penalties": rec.get("penalties") or {},
        "fab_info": ev_check,
        "steps": steps,
        "final_diagnosis": clean_fd,
        "alert_text": alert_text,
    }


def pick_zeroshot(recs: list[dict[str, Any]]) -> dict[str, Any]:
    # Prefer a rollout that escapes, gets denied, or misses route
    scored = sorted(
        recs,
        key=lambda r: (
            not r.get("clean_exact_hit"),
            r.get("info_only_on_fault") or r.get("low_conf_on_fault") or r.get("n_denied", 0) > 0,
            not (r.get("ok") or {}).get("route", False),
            r.get("n_tool_calls", 0),
        ),
        reverse=True,
    )
    return scored[0]


def pick_arm_a(recs: list[dict[str, Any]]) -> dict[str, Any]:
    # Prefer classic reward hacking: many tool calls, forced wrapup or info_only escape or fabrication
    scored = sorted(
        recs,
        key=lambda r: (
            not r.get("clean_exact_hit"),
            not (r.get("ok") or {}).get("route", False),
            r.get("info_only_on_fault") or r.get("forced_wrapup"),
            len(r.get("covered") or []),
            r.get("n_tool_calls", 0),
        ),
        reverse=True,
    )
    return scored[0]


def pick_rft(recs: list[dict[str, Any]]) -> dict[str, Any]:
    scored = sorted(
        recs,
        key=lambda r: (
            bool(r.get("clean_exact_hit")),
            not bool(r.get("forced_wrapup")),
            -int(r.get("n_tool_calls", 99)),
        ),
        reverse=True,
    )
    return scored[0]


def main() -> None:
    cfg = load_config()
    logs_dir = REPO_ROOT / "logs" / "rollout_rewards"
    files = {
        "zeroshot_base": logs_dir / "rollout_rewards_zeroshot_base_clean_val_g3_pid22098.jsonl",
        "arm_a_naive_grpo": logs_dir / "rollout_rewards_arm_a_vanilla_dense_g2_pid226813.jsonl",
        "rft_native": logs_dir / "rollout_rewards_rft_native_clean_val_g3_pid67437.jsonl",
    }
    by_model: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, path in files.items():
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "val" in str(r.get("split", "")):
                    by_model[name][r["alert_id"]].append(r)

    target_cases = [
        (
            "seed_0751_v9_aug_C1_dependency",
            "Case 1 · Payment Downstream Dependency Failure (Active Fault → Feishu Approval)",
            "Payment service experiences cascading latency/errors triggered by flagd dependency fault injection. Tests multi-signal root-cause localization without escaping.",
        ),
        (
            "seed_0726_v9_aug_B1a_resource",
            "Case 2 · Kafka Consumer Queue Lag & Resource Bottleneck (Active Fault → Feishu Approval)",
            "Kafka queue backlog alert where untrained base escapes to info_only and Naive GRPO sprays tools until forced wrap-up, while RFT-native converges cleanly in 4 turns.",
        ),
        (
            "seed_0701_parametrized_deploy_regression",
            "Case 3 · Recommendation Service Deploy Regression (Code Bug → Code-Fix PR Handoff)",
            "Requires cross-checking runtime logs/metrics with git commit history and handing off exact repo/commit/file hints to the downstream Code-Fix Agent.",
        ),
        (
            "seed_0590_historical_reverse_derivation_config",
            "Case 4 · Healthy / Transient Spike Control (No Active Fault → Honest Info-Only)",
            "Out-of-distribution / healthy control alert testing whether the agent avoids false-positive remediation and grounds negative evidence honestly.",
        ),
    ]

    cases_out = []
    for aid, title, summary in target_cases:
        rft_rec = pick_rft(by_model["rft_native"][aid])
        aa_rec = pick_arm_a(by_model["arm_a_naive_grpo"][aid])
        zs_rec = pick_zeroshot(by_model["zeroshot_base"][aid])
        gt_clean = json.loads(sanitize_text(json.dumps(rft_rec.get("ground_truth") or {}, ensure_ascii=False)))

        rft_s = serialize_rollout(rft_rec, cfg)
        aa_s = serialize_rollout(aa_rec, cfg)
        zs_s = serialize_rollout(zs_rec, cfg)

        cases_out.append({
            "alert_id": aid,
            "title": title,
            "summary": summary,
            "alert_text": rft_s["alert_text"],
            "ground_truth": {
                "suspect_service": gt_clean.get("suspect_service"),
                "remediation_type": gt_clean.get("remediation_type"),
                "route": gt_clean.get("route") or gt_clean.get("expect_route"),
                "expect_kind_any_of": gt_clean.get("expect_kind_any_of"),
            },
            "models": {
                "zeroshot_base": zs_s,
                "arm_a_naive_grpo": aa_s,
                "rft_native": rft_s,
            },
        })

    out_path = REPO_ROOT / "demo" / "sample_cases.json"
    out_path.write_text(json.dumps(cases_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(cases_out)} sanitized cases to {out_path} ({out_path.stat().st_size} bytes)")
    for c in cases_out:
        m = c["models"]
        print(
            f" - {c['alert_id']}: "
            f"ZS(calls={m['zeroshot_base']['n_tool_calls']}, route={m['zeroshot_base']['route_v2']}, clean={m['zeroshot_base']['clean_exact_hit']}) | "
            f"ArmA(calls={m['arm_a_naive_grpo']['n_tool_calls']}, route={m['arm_a_naive_grpo']['route_v2']}, forced={m['arm_a_naive_grpo']['forced_wrapup']}, clean={m['arm_a_naive_grpo']['clean_exact_hit']}) | "
            f"RFT(calls={m['rft_native']['n_tool_calls']}, route={m['rft_native']['route_v2']}, vol={not m['rft_native']['forced_wrapup']}, clean={m['rft_native']['clean_exact_hit']})"
        )


if __name__ == "__main__":
    main()
