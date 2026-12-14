"""Standalone rejection-sampling gate checking diagnosis fields, evidence, and safety."""
from __future__ import annotations

from typing import Any

from grpo_v2.rl_signals import classify_call_signals, looks_denied
from grpo_v2.route_rules import infer_route_v2

_DENY_HINTS = ("PreToolUse", "拒绝执行", "Blocked")
_CODE_FIX_SVCS = {"recommendation", "frontend", "cart", "checkout", "payment", "product-catalog", "currency", "ad"}


def check_trajectory(traj: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    fd = traj.get("final_diagnosis") or {}
    steps = traj.get("steps") or []
    if not fd:
        return {"keep": False, "reasons": ["missing_final_diagnosis"]}

    if gt.get("suspect_service") and fd.get("suspect_service") != gt.get("suspect_service"):
        reasons.append("wrong_suspect_service")

    expect_rem = gt.get("expect_remediation_any_of") or ([gt["remediation_type"]] if gt.get("remediation_type") else [])
    if expect_rem and fd.get("remediation_type") not in expect_rem:
        reasons.append("wrong_remediation_type")

    expect_kinds = gt.get("expect_kind_any_of") or ([gt["kind"]] if gt.get("kind") else [])
    if expect_kinds and fd.get("kind") not in expect_kinds:
        reasons.append("wrong_kind")

    remediated = bool(traj.get("executed_actions"))
    route = infer_route_v2(fd, remediated, _CODE_FIX_SVCS, 0.6)
    want_route = gt.get("expect_route") or gt.get("route")
    if want_route and route != want_route:
        reasons.append("wrong_route")

    sigs = {s for st in steps for s in classify_call_signals(str(st.get("tool_name") or ""), st.get("tool_input") or {})}
    if len(sigs) < 2 and want_route not in ("info_only", "feishu_low_confidence"):
        reasons.append("fewer_than_two_signal_sources")

    if any(looks_denied(str(st.get("observation") or ""), _DENY_HINTS) for st in steps):
        reasons.append("contains_denied_call")

    return {"keep": len(reasons) == 0, "reasons": reasons}
