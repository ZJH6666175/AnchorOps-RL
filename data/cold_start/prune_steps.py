"""Standalone trajectory step pruning for failed and duplicate tool turns."""
from __future__ import annotations

import copy
from typing import Any

from grpo_v2.rl_signals import is_execution_failure, looks_denied, normalize_call

_DENY_HINTS = ("PreToolUse", "拒绝执行", "Blocked")


def prune_trajectory(traj: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(traj)
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for st in out.get("steps") or []:
        tname = str(st.get("tool_name") or "")
        tinp = st.get("tool_input") if isinstance(st.get("tool_input"), dict) else {}
        obs = str(st.get("observation") or "")
        if looks_denied(obs, _DENY_HINTS) or is_execution_failure(obs):
            continue
        key = normalize_call(tname, tinp)
        if key in seen:
            continue
        seen.add(key)
        kept.append(st)
    out["steps"] = kept
    return out
