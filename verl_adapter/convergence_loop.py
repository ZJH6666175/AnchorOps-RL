"""Custom ``veRL`` ``AgentLoop`` wrapper for AIOps v3 training & evaluation:
1. Enters ``TargetRangeCoordinator.episode_context(alert_id)`` around every
   trajectory so all ``n=8`` rollouts of one alert share a single live fault
   injection + ``T0``, while cross-alert transitions reset cleanly.
2. Enforces the Two-Stage Convergence Protocol at Turn 11: after 10 tool turns
   (``assistant_turns >= 10``), disables ``tool_schemas`` for the 11th assistant
   turn so the model must emit its final Diagnosis JSON after receiving the
   Turn-10 ``[强制收尾]`` SFT wrap-up trigger.

Contains zero top-level ``verl`` imports when imported in a no-veRL dev box;
``register_with_verl()`` dynamically subclasses & registers ``"aiops_tool_agent"``
when ``verl`` is installed on the GPU box.
"""
from __future__ import annotations

import os
from typing import Any, Optional

from verl_adapter.env_coordinator import (
    AIOPS_MAX_TOOL_CALLS_ENV,
    SFT_FORCED_WRAPUP_PROMPT,
    TargetRangeCoordinator,
    get_global_coordinator,
)


def extract_alert_id_from_kwargs(kwargs: dict[str, Any]) -> str:
    """Extract ``alert_id`` from veRL's ``AgentLoop.run(**kwargs)`` row payload."""
    if not isinstance(kwargs, dict):
        return "unknown_alert"
    if kwargs.get("alert_id"):
        return str(kwargs["alert_id"])
    extra = kwargs.get("extra_info")
    if isinstance(extra, dict) and extra.get("alert_id"):
        return str(extra["alert_id"])
    return "unknown_alert"


def build_convergence_loop_subclass(
    base_cls: type,
    coordinator_getter: Any = get_global_coordinator,
) -> type:
    """Build a ``ToolAgentLoop`` subclass that wraps ``run()`` in per-alert
    fault injection + ``T0`` context and disables tool schemas once the tool-call
    budget (default 10) is exhausted so Turn 11 outputs final Diagnosis JSON."""

    class AIOpsConvergenceToolAgentLoop(base_cls):  # type: ignore[misc,valid-type]
        async def run(self, sampling_params: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            alert_id = extract_alert_id_from_kwargs(kwargs)
            coord: TargetRangeCoordinator = coordinator_getter()
            async with coord.episode_context(alert_id=alert_id):
                return await super().run(sampling_params, *args, **kwargs)

        async def _handle_processing_tools_state(self, agent_data: Any) -> Any:
            state = await super()._handle_processing_tools_state(agent_data)
            max_calls = int(os.environ.get(AIOPS_MAX_TOOL_CALLS_ENV) or 10)
            assistant_turns = int(getattr(agent_data, "assistant_turns", 0) or 0)
            state_name = getattr(state, "name", str(state))
            if (
                assistant_turns >= max_calls
                and "TERMINATED" not in state_name
                and hasattr(self, "ct_merge_context_msg")
                and hasattr(agent_data, "messages")
            ):
                prev_messages = list(agent_data.messages)
                agent_data.messages.append({"role": "user", "content": SFT_FORCED_WRAPUP_PROMPT})
                schemas = getattr(agent_data, "_active_tool_schemas", getattr(self, "tool_schemas", None))
                merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
                    prev_messages,
                    agent_data.messages,
                    agent_data.prompt_ids,
                    agent_data.response_mask,
                    agent_data.response_logprobs if getattr(agent_data, "response_logprobs", None) else None,
                    tools=schemas,
                )
                resp_len = getattr(self, "response_length", None)
                if resp_len and len(response_mask) >= resp_len:
                    return state
                if getattr(agent_data, "routed_experts", None) is not None and getattr(
                    merge_result, "removed_prefix_token_count", 0
                ):
                    prefix_len = len(agent_data.prompt_ids) - merge_result.removed_prefix_token_count
                    agent_data.routed_experts = agent_data.routed_experts[:prefix_len]
                agent_data.prompt_ids = merge_result.token_ids
                agent_data.response_mask = response_mask
                if getattr(agent_data, "response_logprobs", None):
                    agent_data.response_logprobs = response_logprobs or []
            return state

        async def _handle_generating_state(
            self, agent_data: Any, sampling_params: dict[str, Any], ignore_termination: bool = False
        ) -> Any:
            max_calls = int(os.environ.get(AIOPS_MAX_TOOL_CALLS_ENV) or 10)
            assistant_turns = int(getattr(agent_data, "assistant_turns", 0) or 0)
            if assistant_turns >= max_calls:
                forbid_tc = os.environ.get("AIOPS_TURN11_FORBID_TOOL_CALL", "1").strip().lower() not in (
                    "0",
                    "false",
                    "no",
                )
                if forbid_tc:
                    existing_bw = list(sampling_params.get("bad_words") or [])
                    for tok_str in ("<tool_call>", "<function="):
                        if tok_str not in existing_bw:
                            existing_bw.append(tok_str)
                    sampling_params = {**sampling_params, "bad_words": existing_bw}
                if hasattr(agent_data, "_active_tools"):
                    # Real veRL AgentData: isolate tool disabling per-coroutine without mutating shared self.tool_schemas
                    saved_tools = getattr(agent_data, "_active_tools", None)
                    saved_active_schemas = getattr(agent_data, "_active_tool_schemas", None)
                    try:
                        agent_data._active_tools = {}
                        agent_data._active_tool_schemas = None
                        return await super()._handle_generating_state(
                            agent_data, sampling_params, ignore_termination=ignore_termination
                        )
                    finally:
                        agent_data._active_tools = saved_tools
                        agent_data._active_tool_schemas = saved_active_schemas
                elif hasattr(self, "tool_schemas"):
                    # Unit-test stub fallback (DummyBaseLoop with SimpleNamespace)
                    saved_schemas = self.tool_schemas
                    try:
                        self.tool_schemas = None
                        return await super()._handle_generating_state(
                            agent_data, sampling_params, ignore_termination=ignore_termination
                        )
                    finally:
                        self.tool_schemas = saved_schemas
            return await super()._handle_generating_state(
                agent_data, sampling_params, ignore_termination=ignore_termination
            )

    AIOpsConvergenceToolAgentLoop.__module__ = __name__
    AIOpsConvergenceToolAgentLoop.__qualname__ = "AIOpsConvergenceToolAgentLoop"
    return AIOpsConvergenceToolAgentLoop


AIOpsConvergenceToolAgentLoop: Optional[type] = None
_REGISTERED_CLS: Optional[type] = None


def register_with_verl() -> Optional[type]:
    """Register ``aiops_tool_agent`` in ``verl.experimental.agent_loop`` when
    ``verl`` is importable on the GPU training machine."""
    global AIOpsConvergenceToolAgentLoop, _REGISTERED_CLS
    if _REGISTERED_CLS is not None:
        return _REGISTERED_CLS
    try:
        from verl.experimental.agent_loop.agent_loop import register  # type: ignore
        from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop  # type: ignore
    except ImportError:
        return None

    cls = build_convergence_loop_subclass(ToolAgentLoop)
    AIOpsConvergenceToolAgentLoop = cls
    globals()["AIOpsConvergenceToolAgentLoop"] = cls
    _REGISTERED_CLS = register("aiops_tool_agent")(cls)
    return _REGISTERED_CLS


# Auto-register on import if running inside the veRL GPU environment
register_with_verl()
