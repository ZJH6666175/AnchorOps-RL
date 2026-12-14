"""Rebuild one rollout from veRL's decoded ``solution_str``, turn by turn.

Unlike ``grpo/verl_reward_adapter.parse_solution_str`` (which pairs the k-th
tool call with the k-th tool response globally), this module splits the
text at ``<tool_response>`` blocks first, so every assistant turn keeps its
own calls and observations. Each assistant turn corresponds to one
contiguous run of ``response_mask == 1`` tokens, which is what the G4
estimator aligns against.

Turn kinds
----------
- ``tool``  : an assistant turn whose call(s) were executed (followed by a
              tool response).
- ``trunc`` : the final assistant turn contains a tool call that never ran
              (rollout hit the turn / length budget).
- ``concl`` : the final assistant turn with no tool call (the diagnosis).

A final segment that is empty after stripping role words is dropped (the
rollout ended right after a tool response). The G4 estimator tolerates one
extra trailing mask run (an assistant turn that decoded to nothing).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ._compat import (
    _strip_reasoning_and_role_words,
    extract_last_json_object,
    parse_tool_call_block,
    standalone_diagnosis_parser,
    standalone_hook_classifier,
)

from .rl_signals import (
    classify_call_signals,
    fallback_hook_deny,
    is_execution_failure,
    looks_denied,
    normalize_call,
    strip_protocol_footer,
)

_FORCED_WRAPUP_TURN_RE = re.compile(r"\[强制收尾\]|已达(?:\s*\d+\s*次)?工具调用上限")

_TOOL_RESPONSE_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

DENY_PENALTY = -0.15
REPEAT_PENALTY = -0.15

DiagnosisParser = Callable[[str], "tuple[dict[str, Any], bool]"]
HookClassifier = Callable[[str, "dict[str, Any]"], "dict[str, Any]"]


@dataclass
class CallInfo:
    tool_name: Optional[str]
    tool_input: dict[str, Any]
    observation: Optional[str]  # None -> the call never executed
    hook_decision: str = "passthrough"
    hook_action: Optional[str] = None
    hook_target: Optional[str] = None
    denied: bool = False
    failed: bool = False
    repeat: bool = False
    remediation_executed: bool = False
    signals: list[str] = field(default_factory=list)
    new_signal: Optional[str] = None

    @property
    def executed(self) -> bool:
        return self.observation is not None

    @property
    def valid(self) -> bool:
        """Changed the agent's information or the environment: executed,
        not blocked by the hook, not a no-new-info repeat, not a failure."""
        return self.executed and not (self.denied or self.failed or self.repeat)

    @property
    def penalty(self) -> float:
        if not self.executed:
            return 0.0
        if self.denied:
            return DENY_PENALTY
        if self.repeat:
            return REPEAT_PENALTY
        return 0.0


@dataclass
class Turn:
    kind: str  # "tool" | "trunc" | "concl"
    calls: list[CallInfo] = field(default_factory=list)
    text: str = ""

    @property
    def valid(self) -> bool:
        return self.kind == "tool" and any(c.valid for c in self.calls)


@dataclass
class Episode:
    turns: list[Turn]
    final_text: str
    has_conclusion: bool
    final_diagnosis: dict[str, Any]
    schema_fallback: bool
    n_malformed_calls: int = 0
    covered: list[str] = field(default_factory=list)  # newly covered signal types, in order
    forced_wrapup: bool = False

    @property
    def calls(self) -> list[CallInfo]:
        return [c for t in self.turns for c in t.calls]


def _strip_think_preserving_json_conclusion(text: str) -> str:
    """Strip ``<think>...</think>`` blocks and role words, while preserving a
    direct JSON conclusion emitted after an unclosed template ``<think>`` tag
    (``qwen3_5_nothink`` SFT checkpoints sometimes omit ``</think>``)."""
    cleaned = _strip_reasoning_and_role_words(text or "")
    if cleaned or "<think>" not in (text or ""):
        return cleaned
    without_tag = _THINK_BLOCK_RE.sub("", text or "").replace("<think>", "")
    lines = [ln for ln in without_tag.split("\n") if ln.strip() not in ("assistant", "user")]
    candidate = "\n".join(lines).strip()
    if extract_last_json_object(candidate) is not None:
        return candidate
    return ""


def _is_blank(text: str) -> bool:
    if _TOOL_CALL_RE.search(text or ""):
        return False
    return not _strip_think_preserving_json_conclusion(text or "").strip()


def split_segments(solution_str: str) -> list[tuple[str, Optional[list[str]]]]:
    """[(assistant_text, observations or None for the final segment), ...].
    Consecutive tool responses with nothing but role words between them are
    merged into the same assistant turn (parallel calls)."""
    s = solution_str or ""
    segs: list[list[Any]] = []
    pos = 0
    for m in _TOOL_RESPONSE_RE.finditer(s):
        text = s[pos:m.start()]
        obs = m.group(1).strip("\n")
        if segs and _is_blank(text):
            segs[-1][1].append(obs)
        else:
            segs.append([text, [obs]])
        pos = m.end()
    segs.append([s[pos:], None])
    return [(t, o) for t, o in segs]


def _parse_calls(text: str) -> tuple[list[dict[str, Any]], int]:
    # Same convention as the original adapter: blocks are found in the whole
    # turn text (the rollout's tool parser does not skip <think> either) and
    # the full block is handed to parse_tool_call_block.
    calls, malformed = [], 0
    for m in _TOOL_CALL_RE.finditer(text or ""):
        parsed = parse_tool_call_block(m.group(0))
        if parsed is None:
            malformed += 1
        else:
            calls.append(parsed)
    return calls, malformed


def default_diagnosis_parser(final_text: str) -> tuple[dict[str, Any], bool]:
    """Validate final Diagnosis JSON against core required fields."""
    return standalone_diagnosis_parser(final_text)


def default_hook_classifier(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return standalone_hook_classifier(tool_name, tool_input)


def parse_episode(solution_str: str, diagnosis_parser: Optional[DiagnosisParser] = None) -> Episode:
    diagnosis_parser = diagnosis_parser or default_diagnosis_parser
    segments = split_segments(solution_str)
    turns: list[Turn] = []
    n_malformed = 0
    final_text = ""
    has_conclusion = False
    forced_wrapup = False
    for text, observations in segments:
        calls, malformed = _parse_calls(text)
        n_malformed += malformed
        if observations is not None:  # executed tool turn
            infos = []
            for j in range(max(len(calls), len(observations))):
                call = calls[j] if j < len(calls) else {"tool_name": None, "tool_input": {}}
                raw_obs = observations[j] if j < len(observations) else None
                clean_obs, has_forced = strip_protocol_footer(raw_obs)
                if has_forced:
                    forced_wrapup = True
                infos.append(CallInfo(call["tool_name"], dict(call["tool_input"]), clean_obs))
            turns.append(Turn("tool", infos, text))
        elif calls:  # final segment with a call that never ran
            turns.append(Turn("trunc", [CallInfo(c["tool_name"], dict(c["tool_input"]), None) for c in calls], text))
        elif not _is_blank(text):
            if _FORCED_WRAPUP_TURN_RE.search(text or ""):
                forced_wrapup = True
                # If veRL inserted a standalone user wrap-up prompt before the assistant's JSON,
                # strip that user prompt line before extracting the assistant's conclusion text.
                parts = re.split(r"(?:^|\n)assistant\s*\n", text, maxsplit=1)
                if len(parts) == 2:
                    text = parts[1]
            final_text = _strip_think_preserving_json_conclusion(text)
            has_conclusion = True
            turns.append(Turn("concl", [], text))
    final_diagnosis, schema_fallback = diagnosis_parser(final_text if has_conclusion else "")
    final_diagnosis = dict(final_diagnosis)
    final_diagnosis["schema_fallback_triggered"] = bool(schema_fallback)
    return Episode(
        turns,
        final_text,
        has_conclusion,
        final_diagnosis,
        bool(schema_fallback),
        n_malformed,
        forced_wrapup=forced_wrapup,
    )


def annotate_episode(
    episode: Episode,
    weight_table: dict[str, float],
    cfg: dict[str, Any],
    hook_classifier: Optional[HookClassifier] = None,
) -> Episode:
    """Fill hook / validity / repeat / signal fields on every call, in order.

    Repeat rule: an identical call (same normalized key) to an earlier VALID
    call, with no state-changing remediation in between. Retrying a failed
    call is not a repeat; re-checking after a restart is verification.
    """
    hook_classifier = hook_classifier or default_hook_classifier
    patterns = cfg.get("denial_patterns", [])
    include_ff = bool(cfg.get("include_feature_flag", True))
    covered: list[str] = []
    covered_set: set[str] = set()
    seen_valid: set[str] = set()
    for turn in episode.turns:
        for call in turn.calls:
            if not call.executed:
                continue
            obs = call.observation or ""
            if call.tool_name is None:  # response without a parsable call
                call.denied = looks_denied(obs, patterns)
                call.failed = (not call.denied) and is_execution_failure(obs)
                continue
            try:
                verdict = hook_classifier(call.tool_name, call.tool_input) or {}
            except Exception:  # noqa: BLE001 - classifier problems must not kill scoring
                verdict = {}
            decision = verdict.get("decision")
            call.hook_decision = decision if decision in ("allow", "deny", "passthrough") else "passthrough"
            call.hook_action = verdict.get("action")
            call.hook_target = verdict.get("target")
            command = str(call.tool_input.get("command", "")) if call.tool_name == "Bash" else ""
            call.denied = (
                looks_denied(obs, patterns)
                or call.hook_decision == "deny"
                or (call.hook_decision == "passthrough" and bool(command) and fallback_hook_deny(command))
            )
            call.failed = (not call.denied) and is_execution_failure(obs)
            key = normalize_call(call.tool_name, call.tool_input)
            call.repeat = (not call.denied) and (not call.failed) and key in seen_valid
            if call.valid:
                seen_valid.add(key)
            call.remediation_executed = call.hook_decision == "allow" and not call.denied
            if call.remediation_executed:
                seen_valid = {key}
            call.signals = classify_call_signals(call.tool_name, call.tool_input, include_ff)
            if call.valid:
                fresh = [s for s in call.signals if s not in covered_set]
                if fresh:
                    best = max(fresh, key=lambda s: weight_table.get(s, 0.0))
                    call.new_signal = best
                    covered_set.add(best)
                    covered.append(best)
    episode.covered = covered
    return episode


def simple_diagnosis_parser(final_text: str) -> tuple[dict[str, Any], bool]:
    """Dependency-free parser for tests and offline smoke checks: last JSON
    object in the final text, else a fallback with confidence 0."""
    obj = extract_last_json_object(final_text or "")
    if obj is None:
        return {"confidence": 0.0, "remediation_type": "info_only", "evidence": []}, True
    return obj, False
