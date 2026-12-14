"""Standalone cold-start step validation and prefix splitting utilities."""
from __future__ import annotations

import json
from typing import Any


def _is_malformed_step(step: dict[str, Any]) -> bool:
    if not isinstance(step, dict):
        return True
    tname = step.get("tool_name")
    tinp = step.get("tool_input")
    if not tname or not isinstance(tinp, dict):
        return True
    if tname == "Bash" and not str(tinp.get("command", "")).strip():
        return True
    return False


def split_trajectory(traj: dict[str, Any]) -> list[dict[str, Any]]:
    steps = [s for s in (traj.get("steps") or []) if not _is_malformed_step(s)]
    alert = traj.get("alert") or {}
    fd = traj.get("final_diagnosis") or {}
    out: list[dict[str, Any]] = []
    for i, st in enumerate(steps):
        out.append({"kind": "tool", "alert": alert, "history": steps[:i], "target_step": st})
    out.append({"kind": "diagnosis", "alert": alert, "history": steps, "final_diagnosis": fd})
    return out
