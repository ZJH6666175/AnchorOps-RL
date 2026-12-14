"""Configuration for grpo_v2.

Values live in ``reward_config.json`` next to this file, so the scale ``c``
can be updated after calibration (``offline_rescore.py --calibrate``)
without touching code. A few ``AIOPS_*`` environment variables override the
file when set (useful for one-off runs); file-based values are the reliable
path because Ray workers do not always inherit ad-hoc shell variables.

Invariant checked at load time: ``lambda_evidence + beta_efficiency < 0.05``.
The base reward B lives on a 0.05 grid (route 0.2, each root-cause field
0.1, penalties 0.15 / 0.2 / 0.5), so keeping the whole shaping term S below
0.05 guarantees S can only break ties between trajectories with the same B.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
CONFIG_PATH = _HERE / "reward_config.json"

#: Grid resolution of the base reward B (see module docstring).
BASE_GRID = 0.05

_DEFAULTS: dict[str, Any] = {
    "reward_scale": 5.0,
    "lambda_evidence": 0.03,
    "beta_efficiency": 0.015,
    "max_tool_calls": 12,
    "include_feature_flag": True,
    "code_fix_supported_services": ["recommendation"],
    "confidence_threshold": 0.6,
    "rollout_n": 6,
    "log_dir": "logs/rollout_rewards",
    "run_name": "run",
    "denial_patterns": ["PreToolUse", "拒绝执行", "denied by PreToolUse hook"],
    "max_error_rate": 0.05,
    "min_errors_before_abort": 20,
    # evidence fabrication check (see evidence_check.py)
    "fabrication_check": "anchor",          # "anchor" (rule v2.2/v2.3) | "verbatim" (original whole-string rule)
    "fabrication_alert_scope": "all",       # the alert is in the prompt: a source for every item | "cited"
    "alert_glob": "",                       # e.g. "data/clean/split/*/{alert_id}*.json" (repo-relative)
    # v2.3 grid-aligned extensions (all exact multiples of BASE_GRID = 0.05)
    "clean_exact_bonus": 0.25,              # +0.25 when outcome_full + valid concl + >=2 valid types + 0 fab/ungrounded + 0 invalid turns
    "forced_wrapup_penalty": -0.15,         # -0.15 when conclusion required Turn-11 forced wrap-up trigger
    "ungrounded_high_conf_penalty": -0.25,  # -0.25 when claiming high-conf (>=0.6) active fault (!= info_only) with 0 grounded anchors
    # v2.4 convex 4-tier decision-order rubric (Arm C single-variable fix)
    "v24_route_commit_bonus": 1.00,         # +1.00 convex upside bonus for grounded correct route (exact 0.05 multiple)
    "v24_reward_scale": 2.68,               # 1 / E[std_g(B_v24)] calibrated strictly on 180 train groups (zero val touch)
}

_ENV_OVERRIDES = {
    "AIOPS_REWARD_SCALE": ("reward_scale", float),
    "AIOPS_V24_REWARD_SCALE": ("v24_reward_scale", float),
    "AIOPS_RUN_NAME": ("run_name", str),
    "AIOPS_REWARD_LOG_DIR": ("log_dir", str),
    "AIOPS_ROLLOUT_N": ("rollout_n", int),
    "AIOPS_MAX_TOOL_CALLS": ("max_tool_calls", int),
}

_CACHE: dict[str, Any] | None = None


def load_config(refresh: bool = False) -> dict[str, Any]:
    """Return the merged configuration (defaults <- json file <- env)."""
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE
    cfg = dict(_DEFAULTS)
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for env_key, (cfg_key, cast) in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_key)
        if raw:
            cfg[cfg_key] = cast(raw)
    if not os.environ.get("AIOPS_RUN_NAME") and os.environ.get("EXPERIMENT_NAME"):
        cfg["run_name"] = os.environ["EXPERIMENT_NAME"]  # train_grpo.sh's own name
    log_dir = Path(str(cfg["log_dir"]))
    if not log_dir.is_absolute():  # Ray workers may not share the launch cwd
        log_dir = _HERE.parent / log_dir
    cfg["log_dir"] = str(log_dir)
    shaping_range = float(cfg["lambda_evidence"]) + float(cfg["beta_efficiency"])
    if not shaping_range < BASE_GRID:
        raise ValueError(
            f"lambda_evidence + beta_efficiency = {shaping_range:.4f} must stay below the "
            f"base-reward grid {BASE_GRID}; otherwise shaping can flip base-reward orderings."
        )
    if float(cfg["reward_scale"]) <= 0 or float(cfg["v24_reward_scale"]) <= 0:
        raise ValueError("reward_scale and v24_reward_scale must be positive")
    for grid_key in ("clean_exact_bonus", "forced_wrapup_penalty", "ungrounded_high_conf_penalty", "v24_route_commit_bonus"):
        val = float(cfg.get(grid_key, 0.0))
        if abs(val / BASE_GRID - round(val / BASE_GRID)) > 1e-6:
            raise ValueError(f"{grid_key} = {val} must lie on the {BASE_GRID} base-reward grid")
    cfg["code_fix_supported_services"] = frozenset(cfg["code_fix_supported_services"])
    _CACHE = cfg
    return cfg
