"""Standalone tool-execution data structures and safety hook router for `verl_adapter`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

from grpo_v2._compat import standalone_hook_classifier

AIOPS_TUNNEL_HOST_ENV = "AIOPS_TUNNEL_HOST"
AIOPS_TUNNEL_PORT_ENV = "AIOPS_TUNNEL_PORT"
AIOPS_TUNNEL_USER_ENV = "AIOPS_TUNNEL_USER"
AIOPS_MAC_REPO_ROOT_ENV = "AIOPS_MAC_REPO_ROOT"
AIOPS_MAC_AGENT_DIR_ENV = "AIOPS_MAC_AGENT_DIR"
AIOPS_MAC_PYTHON_ENV = "AIOPS_MAC_PYTHON"
AIOPS_MAC_BRIDGE_PATH_ENV = "AIOPS_MAC_BRIDGE_PATH"
AIOPS_RAG_SERVICE_PORT_ENV = "AIOPS_RAG_SERVICE_PORT"

RAG_TOOL_NAME = "mcp__aiops_rag__search_past_incidents"

BashExecutor = Callable[..., Tuple[str, str, int]]
McpExecutor = Callable[..., str]


@dataclass
class SampledToolCall:
    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str = ""


@dataclass
class ToolResponseShim:
    text: str


@dataclass
class ToolResult:
    observation: str
    hook_decision: str = "passthrough"
    hook_action: Optional[str] = None
    hook_target: Optional[str] = None
    denied_reason: Optional[str] = None
    exit_code: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class observation_packer:
    @staticmethod
    def pack_bash_exec_result(stdout: str, stderr: str, exit_code: int, max_chars: int = 4096) -> str:
        return pack_bash_exec_result(stdout, stderr, exit_code, max_chars)

    @staticmethod
    def pack_hook_denied_result(reason: str) -> str:
        msg = (reason or "denied by PreToolUse Hook").strip()
        if "PreToolUse" not in msg and "Blocked" not in msg and "拒绝" not in msg:
            msg = f"[PreToolUse Hook Denied] {msg}"
        return msg

    @staticmethod
    def pack_mcp_result(raw_mcp: Any, max_chars: int = 4096) -> str:
        s = str(raw_mcp or "").strip()
        if not s:
            return "(empty mcp result)"
        return s[:max_chars]


def pack_bash_exec_result(stdout: str, stderr: str, exit_code: int, max_chars: int = 4096) -> str:
    combined = ((stdout or "") + ("\n" + stderr if stderr else "")).strip()
    if not combined:
        return f"(no output; exit_code={exit_code})"
    if len(combined) > max_chars:
        half = max_chars // 2
        combined = combined[:half] + "\n...[truncated]...\n" + combined[-half:]
    if exit_code != 0:
        return f"{combined}\n(exit_code={exit_code})"
    return combined


async def route_through_real_hook(call: SampledToolCall) -> dict[str, Any]:
    return standalone_hook_classifier(call.tool_name, call.tool_input)
