"""Evidence signals and the execution-validity gate used by the RL reward.

Differences from ``data/cold_start/signals.py`` (which stays untouched
because cold-start data collection still uses it):

1. Signals are matched on ``tool_name + tool_input`` ONLY. The original
   also searched the observation text, so an error message or a past ticket
   that merely mentioned "prometheus" or "历史工单" counted as coverage.
2. A seventh type, ``feature_flag`` (flagd / OFREP), is available. In this
   OpenTelemetry-demo environment a large share of faults are driven by
   flagd switches, and querying the flag state is the decisive evidence.
3. Coverage only counts for calls that actually executed and returned
   usable output (see ``is_execution_failure`` / ``looks_denied``), and a
   single call can add at most ONE new type (anti keyword-stuffing).
4. Weight tables are row-normalized (each kind's table sums to 1), so the
   evidence potential lives in [0, 1] and kinds with larger raw totals no
   longer pay more.

Execution failure is read from the exit-code marker that
``verl_adapter/observation_packer.pack_bash_exec_result`` appends, never
from words like "error" in the output: application logs are full of ERROR
lines and those are evidence, not failures.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

from ._compat import SIGNAL_WEIGHTS_BY_KIND

FEATURE_FLAG = "feature_flag"
ORIGINAL_SIGNAL_TYPES: tuple[str, ...] = (
    "prometheus", "jaeger", "logs", "kubectl_status", "git_history", "rag_history",
)

#: Patterns are searched in ``f"{tool_name} {json.dumps(tool_input)}"``.
SIGNAL_KEYWORDS_RL: dict[str, list[str]] = {
    "prometheus": [r"prometheus", r":9090\b", r"/api/v1/query"],
    "jaeger": [r"jaeger", r":16686\b", r"/api/traces"],
    "logs": [r"kubectl\s+logs", r"docker\s+logs", r"\.log\b", r"deploys\.log"],
    "kubectl_status": [r"kubectl\s+(get|describe|top)\b", r"docker\s+(ps|stats|inspect)\b"],
    "git_history": [r"git\s+(log|show|diff|blame)\b"],
    "rag_history": [r"search_past_incidents", r"past_incidents"],
    FEATURE_FLAG: [r"ofrep", r"flagd", r"evaluate/flags", r"feature[-_]?flags?"],
}
_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in SIGNAL_KEYWORDS_RL.items()}

_EXIT_MARK_RE = re.compile(r"\(exit_code=(-?\d+)\)\s*$")
_NO_OUTPUT_RE = re.compile(r"^\(no output; exit_code=(-?\d+)\)\s*$")
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\)")
_PROTOCOL_FOOTER_RE = re.compile(
    r"(?:\r?\n)+\[(?:调用进度\s+\d+/\d+|强制收尾)[^\n]*\]\s*(?:已达[^\n]*Diagnosis schema[）)。.\s]*)?$",
    re.DOTALL,
)
_FORCED_WRAPUP_RE = re.compile(r"\[强制收尾\]|已达(?:\s*\d+\s*次)?工具调用上限")


def strip_protocol_footer(observation: Optional[str]) -> tuple[Optional[str], bool]:
    """Strip two-stage convergence footers appended to tool responses so exit-code
    markers and anchor checks see the exact raw tool output. Returns
    ``(clean_observation, has_forced_wrapup_marker)``."""
    if observation is None:
        return None, False
    forced = bool(_FORCED_WRAPUP_RE.search(observation))
    cleaned = _PROTOCOL_FOOTER_RE.sub("", observation)
    return cleaned, forced


def call_text(tool_name: str, tool_input: dict[str, Any]) -> str:
    return f"{tool_name} {json.dumps(tool_input or {}, ensure_ascii=False, sort_keys=True, default=str)}"


def classify_call_signals(
    tool_name: str, tool_input: dict[str, Any], include_feature_flag: bool = True
) -> list[str]:
    """Signal types a call targets, judged from the call itself (not its output)."""
    text = call_text(tool_name, tool_input)
    out = []
    for sig, patterns in _COMPILED.items():
        if sig == FEATURE_FLAG and not include_feature_flag:
            continue
        if any(p.search(text) for p in patterns):
            out.append(sig)
    return out


def normalize_call(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Comparable key for repeat detection (port of signals.normalize_call)."""
    if tool_name == "Bash":
        command = re.sub(r"\s+", " ", str((tool_input or {}).get("command", "")).strip())
        return f"Bash:{command}"
    return f"{tool_name}:{json.dumps(tool_input or {}, sort_keys=True, ensure_ascii=False, default=str)}"


def is_execution_failure(observation: Optional[str]) -> bool:
    """True when the tool ran but failed (non-zero exit with error output).

    - ``(no output; exit_code=0)`` -> valid (empty result).
    - ``(no output; exit_code=1)`` -> valid: grep / test style "no match",
      i.e. legitimate negative evidence ("未找到报错").
    - ``(no output; exit_code>=2)`` -> failure.
    - ``<text>\\n(exit_code=N)`` with N != 0 -> failure (the text is stderr).
    - a Python traceback from a tool wrapper -> failure.
    - anything else (normal output, logs with ERROR lines, JSON) -> valid.
    """
    if observation is None:
        return False
    clean_obs, _ = strip_protocol_footer(observation)
    s = (clean_obs or "").strip()
    m = _NO_OUTPUT_RE.match(s)
    if m:
        return int(m.group(1)) not in (0, 1)
    m = _EXIT_MARK_RE.search(s)
    if m:
        return int(m.group(1)) != 0
    return bool(_TRACEBACK_RE.search(s))


def looks_denied(observation: Optional[str], patterns: Iterable[str]) -> bool:
    """The real PreToolUse hook returns its reason text as the observation of
    a denied call (the command never runs). Only the head of the observation
    is checked so that reading hooks.py source code does not count."""
    if not observation:
        return False
    head = observation.strip()[:200]
    return any(p and p in head for p in patterns)


_HOOKS_MODULE: Any = None
_HOOKS_TRIED = False


def fallback_hook_deny(command: str) -> bool:
    """Apply AIops-agent's ``_READONLY_DENY`` / ``_WRITE_FALLBACK_DENY``
    fallback lists when the module is importable (the original adapter's
    ``classify_command`` recompute misses this layer, e.g. ``docker exec``).
    Tolerates regex objects, iterables of patterns, or plain strings.
    Returns False when the module is unavailable."""
    global _HOOKS_MODULE, _HOOKS_TRIED
    if not _HOOKS_TRIED:
        _HOOKS_TRIED = True
        try:
            from agent.core import hooks as _hooks  # type: ignore

            _HOOKS_MODULE = _hooks
        except Exception:  # noqa: BLE001
            _HOOKS_MODULE = None
    if _HOOKS_MODULE is None or not command:
        return False
    for attr in ("_READONLY_DENY", "_WRITE_FALLBACK_DENY"):
        pat = getattr(_HOOKS_MODULE, attr, None)
        if pat is None:
            continue
        candidates = pat if isinstance(pat, (list, tuple, set, frozenset)) else [pat]
        for p in candidates:
            try:
                if hasattr(p, "search"):
                    if p.search(command):
                        return True
                elif isinstance(p, str) and re.search(p, command):
                    return True
            except re.error:
                continue
    return False


def canonical_kind(ground_truth: dict[str, Any]) -> Optional[str]:
    """First element of ``expect_kind_any_of`` (annotation report: the first
    entry is the decision-table canonical kind); falls back to ``kind``."""
    kinds = ground_truth.get("expect_kind_any_of") or []
    if kinds and kinds[0] in SIGNAL_WEIGHTS_BY_KIND:
        return kinds[0]
    k = ground_truth.get("kind")
    return k if k in SIGNAL_WEIGHTS_BY_KIND else None


def acceptable_kinds(ground_truth: dict[str, Any]) -> list[str]:
    kinds = list(ground_truth.get("expect_kind_any_of") or [])
    if not kinds and ground_truth.get("kind"):
        kinds = [ground_truth["kind"]]
    return kinds


def normalized_weight_table(kind: Optional[str], include_feature_flag: bool = True) -> dict[str, float]:
    """Row-normalized evidence weights for the canonical kind.

    ``feature_flag`` gets the kind's top raw weight before normalization
    (flag state is decisive for flag-driven faults of every kind). Unknown
    kind -> uniform weights, so the table can never be chosen by the model.
    """
    raw = dict(SIGNAL_WEIGHTS_BY_KIND.get(kind) or {t: 1.0 for t in ORIGINAL_SIGNAL_TYPES})
    if include_feature_flag:
        raw[FEATURE_FLAG] = max(raw.values())
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def saturation_threshold(table: dict[str, float]) -> float:
    """phi*: sum of the two largest weights among the six classic sources
    (two strong, independent sources = the design doc's dual-source
    cross-validation rule). ``feature_flag`` is excluded from phi* on
    purpose: it carries a top weight, so "flag state + one strong source"
    also saturates, but a non-flag fault (e.g. a deploy regression) can still
    saturate with its own two strongest classic sources."""
    top = sorted((v for k, v in table.items() if k != FEATURE_FLAG), reverse=True)[:2]
    return float(sum(top))
