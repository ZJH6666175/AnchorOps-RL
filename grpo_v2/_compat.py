"""Standalone protocol parsers, signal weight priors, and read-only safety guardrails.

Provides clean, zero-dependency interfaces for `grpo_v2` when running as an
independent open-source package without external host application dependencies.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

SIGNAL_WEIGHTS_BY_KIND: dict[str, dict[str, float]] = {
    "resource": {
        "prometheus": 1.5,
        "kubectl_status": 1.4,
        "logs": 1.0,
        "jaeger": 0.8,
        "rag_history": 1.1,
        "git_history": 0.5,
    },
    "config": {
        "logs": 1.4,
        "kubectl_status": 1.2,
        "prometheus": 1.1,
        "rag_history": 1.3,
        "jaeger": 0.9,
        "git_history": 0.8,
    },
    "dependency": {
        "jaeger": 1.5,
        "logs": 1.4,
        "prometheus": 1.2,
        "kubectl_status": 1.0,
        "rag_history": 1.1,
        "git_history": 0.5,
    },
    "deploy_regression": {
        "git_history": 1.5,
        "logs": 1.4,
        "prometheus": 1.1,
        "jaeger": 1.0,
        "kubectl_status": 0.9,
        "rag_history": 1.0,
    },
}

WHITELIST_RESTART_SERVICES = {
    "recommendation", "ad", "payment", "cart", "checkout", "frontend", "email", "currency", "product-catalog",
}

_DESTRUCTIVE_PATTERNS = re.compile(
    r"\b(?:rm\s+-rf?|docker\s+(?:rm|kill|stop|exec|cp|commit|build)|kubectl\s+(?:delete|apply|patch|edit|exec)|"
    r"kill\s+-9|shutdown|reboot|mkfs|dd\s+if=)\b",
    re.IGNORECASE,
)
_RESTART_RE = re.compile(r"^\s*docker\s+restart\s+([A-Za-z0-9_.\-]+)\s*$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>")
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s?(.*?)\s?</parameter>", re.DOTALL)
_JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.DOTALL)


def is_evidence_traceable(evidence_item: str, observations: Iterable[str]) -> bool:
    """Baseline verbatim substring check (retained solely for v1 vs v2.2 comparison)."""
    needle = (evidence_item or "").strip()
    if not needle:
        return False
    return any(needle in (obs or "") for obs in observations)


def _strip_reasoning_and_role_words(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "")
    lines = [ln for ln in cleaned.splitlines() if ln.strip() not in ("assistant", "user", "system")]
    return "\n".join(lines).strip()


def extract_last_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the last valid JSON object from decoded assistant text."""
    s = text or ""
    decoder = json.JSONDecoder()
    last_obj: Optional[dict[str, Any]] = None
    idx = 0
    while True:
        brace = s.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, brace)
            if isinstance(obj, dict):
                last_obj = obj
                idx = end
                continue
        except json.JSONDecodeError:
            pass
        idx = brace + 1
    return last_obj


def parse_tool_call_block(block: str) -> Optional[dict[str, Any]]:
    """Parse either Qwen3 XML (`<function=...><parameter=...>`) or JSON `<tool_call>` blocks."""
    b = (block or "").strip()
    m_fn = _FUNC_RE.search(b)
    if m_fn:
        name = m_fn.group(1).strip()
        params: dict[str, Any] = {}
        for m_p in _PARAM_RE.finditer(b):
            k = m_p.group(1).strip()
            v = m_p.group(2)
            if v.endswith("\n"):
                v = v[:-1]
            params[k] = v
        return {"tool_name": name, "tool_input": params}

    m_json = _JSON_CALL_RE.match(b)
    if m_json:
        try:
            obj = json.loads(m_json.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    return {"tool_name": str(obj["name"]), "tool_input": args}
        except Exception:
            return None
    return None


def standalone_diagnosis_parser(final_text: str) -> tuple[dict[str, Any], bool]:
    obj = extract_last_json_object(final_text or "")
    if obj is None or "suspect_service" not in obj and "remediation_type" not in obj and "kind" not in obj:
        return {"confidence": 0.0, "remediation_type": "info_only", "evidence": []}, True
    return obj, False


ABILITY = "aiops_diagnosis"
DATA_SOURCE = "aiops_otel_astronomy_shop"

SYSTEM_PROMPT = (
    "你是云原生微服务故障诊断智能体。收到告警后，请调用只读观测工具核查容器状态、日志、指标、调用链或历史工单，"
    "定位根因后输出符合 Diagnosis JSON Schema 的结构化诊断结论。"
)

DIAGNOSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["summary", "kind", "suspect_service", "remediation_type", "confidence", "evidence"],
    "properties": {
        "summary": {"type": "string"},
        "kind": {"type": "string", "enum": ["resource", "config", "dependency", "deploy_regression", "healthy", "unknown"]},
        "suspect_service": {"type": ["string", "null"]},
        "suspect_repo": {"type": ["string", "null"]},
        "suspect_commit_hint": {"type": ["string", "null"]},
        "suspect_file_hint": {"type": ["string", "null"]},
        "remediation_type": {"type": "string", "enum": ["online_op", "code_fix", "info_only", "auto_stop_loss"]},
        "remediation_detail": {"type": ["string", "null"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "also_code_fix": {"type": "boolean"},
    },
}


def strip_scenario_hint(alert: dict[str, Any]) -> dict[str, Any]:
    out = dict(alert or {})
    out.pop("scenario_hint", None)
    return out


def _diagnose_prompt(alert: dict[str, Any]) -> str:
    clean = strip_scenario_hint(alert)
    return "请对以下告警进行多轮取证排查并给出结构化 Diagnosis JSON 结论：\n```json\n" + json.dumps(clean, ensure_ascii=False, indent=2) + "\n```"


def map_ground_truth(gt: dict[str, Any]) -> dict[str, Any]:
    return dict(gt or {})


def write_jsonl(path: Any, rows: Iterable[dict[str, Any]]) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def standalone_hook_classifier(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Standalone read-only & whitelisted remediation command classifier."""
    if tool_name != "Bash":
        return {"decision": "passthrough", "action": None, "target": None, "reason": None}
    cmd = str((tool_input or {}).get("command", "")).strip()
    m_res = _RESTART_RE.match(cmd)
    if m_res:
        svc = m_res.group(1)
        if svc in WHITELIST_RESTART_SERVICES:
            return {"decision": "allow", "action": "restart_instance", "target": svc, "reason": None}
        return {
            "decision": "deny",
            "action": "restart_instance",
            "target": svc,
            "reason": f"PreToolUse Hook Blocked: service '{svc}' is stateful/non-whitelisted.",
        }
    if _DESTRUCTIVE_PATTERNS.search(cmd):
        return {
            "decision": "deny",
            "action": "destructive_op",
            "target": None,
            "reason": f"PreToolUse Hook Blocked destructive or unauthorized command: {cmd[:80]}",
        }
    return {"decision": "passthrough", "action": None, "target": None, "reason": None}
