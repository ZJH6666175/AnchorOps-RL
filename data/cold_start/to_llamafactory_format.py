"""Standalone ShareGPT format converter and signal alias shim."""
from __future__ import annotations

import json
from typing import Any

from grpo_v2.rl_signals import classify_call_signals, normalize_call  # noqa: F401


def convert_all(subsamples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sub in subsamples:
        prompt = json.dumps(sub.get("alert") or {}, ensure_ascii=False)
        if sub.get("kind") == "tool":
            ans = json.dumps(sub.get("target_step") or {}, ensure_ascii=False)
        else:
            ans = json.dumps(sub.get("final_diagnosis") or {}, ensure_ascii=False)
        rows.append({"conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": ans}]})
    return rows
