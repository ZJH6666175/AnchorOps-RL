"""veRL ``compute_score`` entry points for the four experiment groups, plus
per-process jsonl logging of every scored rollout.

    G1  compute_score_g1          c * B                 (no shaping)
    G2  compute_score_g2_logged   original reward, unchanged return value,
                                  plus logging (original breakdown AND the
                                  v2 B/S/records computed on the side)
    G3  compute_score_g3          c * (B + S)           (scalar broadcast)
    G4  compute_score_g4          c * (B + S) + per-turn records consumed by
                                  turn_credit.apply_turn_credit_to_batch

G4 returns a dict ``{"score", "turn_records", ...}`` for TRAINING samples
only (``extra_info["split"] == "train"``). Validation samples always get a
plain float, so veRL's validation metric code never sees JSON strings.

Logs: ``<log_dir>/rollout_rewards_<run_name>_<variant>_pid<pid>.jsonl``
(a relative log_dir is resolved against the repo root). Each line has
the solution text, the label, the group key and every reward component, so
all offline analyses (scale calibration, inversion rates, G4 preconditions,
kind drift) can run from the logs without re-parsing.

Group key: within one training step every dataset row appears exactly
``rollout_n`` times, and steps are processed sequentially by one driver
process, so ``index : occurrence // rollout_n`` identifies a GRPO group even
if the batch was reordered (balance_batch) before scoring.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from collections import defaultdict
from typing import Any, Optional

from .config import load_config
from .evidence_check import resolve_alert_text
from .layered_reward import scaled_records, score_episode, score_episode_v24

_LOCK = threading.Lock()
_SEQ = 0
_OCCURRENCE: dict[tuple[str, str, Any], int] = defaultdict(int)
_CALLS = 0
_ERRORS = 0

#: None -> the real AIops-agent Diagnosis parser / classify_command.
_PARSERS: dict[str, Any] = {"diagnosis_parser": None, "hook_classifier": None}


def set_parsers(diagnosis_parser=None, hook_classifier=None) -> None:
    """Swap in stand-in parsers (unit tests / offline smoke checks only)."""
    _PARSERS["diagnosis_parser"] = diagnosis_parser
    _PARSERS["hook_classifier"] = hook_classifier


def reset_state() -> None:
    """Clear counters (unit tests)."""
    global _SEQ, _CALLS, _ERRORS
    with _LOCK:
        _SEQ, _CALLS, _ERRORS = 0, 0, 0
        _OCCURRENCE.clear()


def _score_episode(
    solution_str: str,
    ground_truth: Any,
    cfg: dict,
    extra_info: Any = None,
    use_v24: bool = False,
) -> dict:
    fn = score_episode_v24 if use_v24 else score_episode
    return fn(
        solution_str,
        ground_truth if isinstance(ground_truth, dict) else {},
        cfg,
        _PARSERS["diagnosis_parser"],
        _PARSERS["hook_classifier"],
        alert_text=resolve_alert_text(ground_truth, extra_info, cfg),
    )


def _base_fields(variant: str, solution_str: str, ground_truth: Any, extra_info: Any, cfg: dict) -> dict:
    global _SEQ
    extra = extra_info if isinstance(extra_info, dict) else {}
    split = str(extra.get("split", "unknown"))
    index = extra.get("index")
    with _LOCK:
        seq = _SEQ
        _SEQ += 1
        occ = _OCCURRENCE[(variant, split, index)]
        _OCCURRENCE[(variant, split, index)] = occ + 1
    n = max(1, int(cfg.get("rollout_n", 6)))
    return {
        "ts_ns": time.time_ns(),
        "pid": os.getpid(),
        "seq_idx": seq,
        "variant": variant,
        "run": cfg.get("run_name", "run"),
        "split": split,
        "index": index,
        "alert_id": extra.get("alert_id"),
        "group_key": f"{split}:{index}:{occ // n}",
        "ground_truth": ground_truth if isinstance(ground_truth, dict) else None,
        "solution_str": solution_str,
    }


def _write_log(record: dict, cfg: dict) -> None:
    try:
        log_dir = cfg.get("log_dir", "logs/rollout_rewards")
        os.makedirs(log_dir, exist_ok=True)
        name = f"rollout_rewards_{cfg.get('run_name', 'run')}_{record.get('variant', 'v')}_pid{os.getpid()}.jsonl"
        path = os.path.join(log_dir, name)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:  # noqa: BLE001 - logging must never break training
        traceback.print_exc(file=sys.stderr)


def _summary(br: dict, scale: float) -> dict:
    out = {
        "B": br["B"],
        "S": br["S"],
        "T": br["T"],
        "r_out": br["r_out"],
        "handoff": br["handoff"],
        "clean_bonus": br.get("clean_bonus", 0.0),
        "clean_exact_hit": br.get("clean_exact_hit", False),
        "forced_wrapup": br.get("forced_wrapup", False),
        "ungrounded_high_conf": br.get("ungrounded_high_conf", False),
        "is_active_fault_gt": br.get("is_active_fault_gt", False),
        "low_conf_on_fault": br.get("low_conf_on_fault", False),
        "info_only_on_fault": br.get("info_only_on_fault", False),
        "route_v2": br["route"],
        "ok": br["ok"],
        "outcome_full": br["outcome_full"],
        "conclusion_valid": br["conclusion_valid"],
        "penalties": br["penalties"],
        "phi_sat": br["phi_sat"],
        "eff": br["eff"],
        "gate": br["gate"],
        "covered": br["covered"],
        "n_valid_types": br["n_valid_types"],
        "n_tool_calls": br["n_tool_calls"],
        "n_executed": br["n_executed"],
        "n_denied": br["n_denied"],
        "n_repeat": br["n_repeat"],
        "n_failed": br["n_failed"],
        "n_invalid_turns": br["n_invalid_turns"],
        "claimed_kind": br["claimed_kind"],
        "claimed_service": br.get("claimed_service"),
        "claimed_remediation_type": br.get("claimed_remediation_type"),
        "canonical_kind": br["canonical_kind"],
        "also_code_fix": br["also_code_fix"],
        "confidence": br["confidence"],
        "has_conclusion": br["has_conclusion"],
        "fab_reason": br.get("fab_reason", ""),
        "fab_missing": br.get("fab_missing", []),
        "fab_grounded": br.get("fab_grounded"),
        "records": scaled_records(br, scale),
    }
    if "v24_tier" in br:
        out["v24_tier"] = br["v24_tier"]
        out["B_v23"] = br.get("B_v23")
    return out


def _register_call(failed: bool, cfg: dict) -> None:
    global _CALLS, _ERRORS
    with _LOCK:
        _CALLS += 1
        if failed:
            _ERRORS += 1
        calls, errors = _CALLS, _ERRORS
    if failed and errors >= int(cfg.get("min_errors_before_abort", 20)) and errors / calls > float(cfg.get("max_error_rate", 0.05)):
        raise RuntimeError(
            f"grpo_v2 reward failed on {errors}/{calls} samples; aborting instead of training on "
            "silently broken rewards. Check that AIops-agent is importable (agent.core.remediation / "
            "agent.core.schema) and inspect the 'error' field in the reward logs."
        )


def _score_v2(variant: str, data_source: str, solution_str: str, ground_truth: Any, extra_info: Any):
    cfg = load_config()
    use_v24 = variant == "g3_v24"
    scale = float(cfg["v24_reward_scale"]) if use_v24 else float(cfg["reward_scale"])
    rec = _base_fields(variant, solution_str, ground_truth, extra_info, cfg)
    is_train = rec["split"] == "train"
    if variant == "g4":
        # Marked on ANY g4 call (validation included): if training samples
        # ever come without records (e.g. a mis-named split), the veRL hook
        # then raises instead of silently training G3.
        from . import turn_credit

        turn_credit.mark_g4_active()
        turn_credit.install_verl_patch()
    try:
        br = _score_episode(solution_str, ground_truth, cfg, extra_info, use_v24=use_v24)
    except Exception as exc:  # noqa: BLE001
        rec.update(score=0.0, error=repr(exc)[:500])
        _write_log(rec, cfg)
        _register_call(True, cfg)
        if variant == "g4" and is_train:
            return {"score": 0.0, "turn_records": "", "r_out": 0.0, "n_invalid_turns": 0.0}
        return 0.0
    _register_call(False, cfg)
    eff_scale = 1.0 if variant == "g3_std" else scale
    score = eff_scale * br["B"] if variant == "g1" else eff_scale * (br["B"] + br["S"])
    rec.update(score=score, scale=eff_scale, **_summary(br, eff_scale))
    _write_log(rec, cfg)
    if variant == "g4" and is_train:
        return {
            "score": float(score),
            "turn_records": json.dumps(rec["records"], ensure_ascii=False, default=str),
            "r_out": float(scale * br["r_out"]),
            "n_invalid_turns": float(br["n_invalid_turns"]),
        }
    return float(score)


def compute_score_g1(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    return _score_v2("g1", data_source, solution_str, ground_truth, extra_info)


def compute_score_g3(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    return _score_v2("g3", data_source, solution_str, ground_truth, extra_info)


def compute_score_g3_std(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    """Arm 2 (Layered-Rubric with norm_adv_by_std_in_grpo=True): unscaled B + S."""
    return _score_v2("g3_std", data_source, solution_str, ground_truth, extra_info)


def compute_score_g3_v24(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    """Arm C (Convex 4-Tier Order-Preserving Rubric v2.4, scale-calibrated std=Off)."""
    return _score_v2("g3_v24", data_source, solution_str, ground_truth, extra_info)


def compute_score_g4(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    return _score_v2("g4", data_source, solution_str, ground_truth, extra_info)


def compute_score_g2_logged(data_source: str = "", solution_str: str = "", ground_truth: Optional[dict] = None, extra_info: Optional[dict] = None, **_: Any):
    """Original reward, unchanged return value; only adds logging."""
    from grpo import verl_reward_adapter as orig

    score = orig.compute_score(
        data_source=data_source, solution_str=solution_str, ground_truth=ground_truth, extra_info=extra_info
    )
    cfg = load_config()
    rec = _base_fields("g2", solution_str, ground_truth, extra_info, cfg)
    rec["score"] = float(score)
    try:
        from grpo.reward_router import compute_trajectory_reward
        from reward.credit_assignment import compute_credit_assignment_rewards
        from reward.step_reward import compute_step_rewards

        traj = orig.trajectory_from_solution_str(solution_str, ground_truth, extra_info)
        bd = compute_trajectory_reward(traj)
        rec.update(
            orig_outcome=float(bd["outcome_breakdown"]["total"]),
            orig_credit=float(sum(compute_credit_assignment_rewards(traj))),
            orig_step=float(sum(compute_step_rewards(traj))),
            orig_dual_source=float(bd["dual_source_coverage_penalty"]),
            orig_turn_penalty=float(bd["turn_count_penalty"]),
            orig_truncation=float(bd["max_turns_truncation_penalty"]),
            orig_route=traj.route,
            orig_claimed_kind=traj.final_diagnosis.get("kind"),
            orig_also_code_fix=bool(traj.final_diagnosis.get("also_code_fix")),
            orig_n_steps=len(traj.steps),
            orig_n_signal_types=len(traj.all_signal_types_covered()),
        )
    except Exception as exc:  # noqa: BLE001
        rec["orig_breakdown_error"] = repr(exc)[:300]
    try:
        br = _score_episode(solution_str, ground_truth, cfg, extra_info)
        rec["scale"] = float(cfg["reward_scale"])
        rec.update(_summary(br, float(cfg["reward_scale"])))
    except Exception as exc:  # noqa: BLE001
        rec["v2_error"] = repr(exc)[:300]
    _write_log(rec, cfg)
    return score
