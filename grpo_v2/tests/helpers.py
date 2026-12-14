"""Builders for synthetic rollouts in the exact text format veRL decodes
(qwen3 XML tool calls + chat-template tool responses, special tokens
stripped), plus dependency-free stand-ins for the AIops-agent hook and
Diagnosis parser."""
from __future__ import annotations

import json
from typing import Any

from grpo_v2.config import load_config
from grpo_v2.reconstruct import simple_diagnosis_parser

ALLOWED_RESTART_TARGETS = {"recommendation", "ad", "payment", "cart", "checkout", "frontend", "email"}


def tool_call(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def tool_response(obs: str) -> str:
    return f"\nuser\n<tool_response>\n{obs}\n</tool_response>\nassistant\n"


def bash(cmd: str) -> str:
    return tool_call("Bash", command=cmd)


def rollout(steps: list[tuple[str, str]], diagnosis: dict[str, Any] | None, think: bool = True) -> str:
    """steps: [(tool_call_text, observation)], then the final diagnosis JSON."""
    out = "<think>plan</think>\n" if think else ""
    for call, obs in steps:
        out += call + tool_response(obs)
    if diagnosis is not None:
        out += "<think>conclude</think>\n诊断结论如下：\n" + json.dumps(diagnosis, ensure_ascii=False)
    return out


def fake_hook(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Stand-in for remediation.classify_command: `docker restart X` is a
    whitelisted restart (allow if X is an allowed target, else deny)."""
    if tool_name != "Bash":
        return {"decision": "passthrough", "action": None, "target": None}
    cmd = str(tool_input.get("command", "")).strip()
    if cmd.startswith("docker restart "):
        target = cmd.split()[-1]
        decision = "allow" if target in ALLOWED_RESTART_TARGETS else "deny"
        return {"decision": decision, "action": "restart_instance", "target": target}
    return {"decision": "passthrough", "action": None, "target": None}


def cfg(**overrides: Any) -> dict[str, Any]:
    c = dict(load_config(refresh=True))
    c.update(overrides)
    return c


PARSER = simple_diagnosis_parser
HOOK = fake_hook

# Typical calls (signal type in comment)
JAEGER = bash("curl -s 'http://jaeger:16686/api/traces?service=payment&limit=5'")   # jaeger
LOGS = bash("docker logs payment --tail 80")                                       # logs
PROM = bash("curl -s 'http://prometheus:9090/api/v1/query?query=up'")              # prometheus
KSTAT = bash("docker ps --format '{{.Names}} {{.Status}}'")                       # kubectl_status
GIT = bash("git log --oneline -5")                                                # git_history
RAG = tool_call("mcp__aiops__search_past_incidents", query="payment unreachable")  # rag_history
FLAG = bash("curl -s http://flagd:8016/ofrep/v1/evaluate/flags/paymentFailure -d '{}'")  # feature_flag

GT_DEP = {
    "route": "feishu_online_op",
    "suspect_service": "payment",
    "remediation_type": "online_op",
    "expect_kind_any_of": ["dependency", "config"],
}


def diag(**kw: Any) -> dict[str, Any]:
    d = {
        "summary": "s",
        "kind": "dependency",
        "suspect_service": "payment",
        "remediation_type": "online_op",
        "confidence": 0.9,
        "evidence": [],
        "also_code_fix": False,
    }
    d.update(kw)
    return d
