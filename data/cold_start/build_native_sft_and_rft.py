"""Build native multi-turn ShareGPT datasets for final post-training closure:
1. ``aiops_sft_native_clean.jsonl`` (63 governed cold-start teacher trajectories):
   - Strips ``scenario_hint`` shortcut leakage from every alert before building prompts;
   - Expands each trajectory into a single native multi-turn ShareGPT conversation
     (``human -> function_call -> observation -> ... -> gpt``), removing legacy
     ``prefix_split`` single-turn flattening and synthetic step/wrap-up prompts;
   - Aligns system prompt, user prompt, 5-tool schema (``Bash``, ``Read``, ``Grep``,
     ``Glob``, ``mcp__aiops_rag__search_past_incidents``), and strict 12-field
     ``Diagnosis`` JSON output 1:1 with live ``veRL`` evaluation (``val_v3_frozen.jsonl``).
2. ``aiops_rft_native_clean.jsonl`` (``SFT-native`` 63 + clean GRPO backflow trajectories):
   - Mines ``Arm A + Arm B + Arm C`` train-only rollouts under triple zero-leakage gates
     (``split == 'train'``, 0 ID/fingerprint overlap with all 34 ``val_v3_frozen`` items,
     0 ``POLLUTION_PATTERNS`` hits) and five quality hard gates (``conclusion_valid &
     outcome_full``, ``n_valid_types >= 2``, ``evidence_check`` 0 fabrication & 0
     ungrounded_high_conf before & after pruning, 0 denied Hook calls, ``prune_steps``
     + full 13-item ``rejection_sample.check_trajectory`` pass);
   - Strips ``[调用进度...]`` / ``[强制收尾]...`` footers, drops independent wrap-up user
     turns and ``<think>`` blocks, prioritizes voluntary early-stop concise paths, and
     caps at Top-2 distinct tool paths per solved training alert.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

for _p in (str(REPO_ROOT), str(HERE), str(REPO_ROOT / "AIops-agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prefix_split  # type: ignore  # noqa: E402
import prune_steps  # type: ignore  # noqa: E402
import rejection_sample as rs  # type: ignore  # noqa: E402
from grpo_v2.badcases_and_rft import (  # noqa: E402
    POLLUTION_PATTERNS,
    _load_train_alert_dict,
    reconstruct_cold_start_trajectory,
)
from grpo_v2.benchmark import _load_diagnosis_json_schema  # noqa: E402
from grpo_v2.benchmark_v3 import SYSTEM_PROMPT_V3, build_user_prompt_v3  # noqa: E402
from grpo_v2.config import load_config  # noqa: E402
from grpo_v2.evidence_check import call_sources, check_evidence  # noqa: E402
from grpo_v2.reconstruct import CallInfo, parse_episode  # noqa: E402
from grpo_v2.rl_signals import (  # noqa: E402
    classify_call_signals,
    is_execution_failure,
    looks_denied,
    normalize_call,
    strip_protocol_footer,
)

ALLOWED_VERL_TOOLS: tuple[str, ...] = (
    "Bash",
    "Read",
    "Grep",
    "Glob",
    "mcp__aiops_rag__search_past_incidents",
)
REQUIRED_TOOL_PARAMS: dict[str, tuple[str, ...]] = {
    "Bash": ("command",),
    "Read": ("file_path",),
    "Grep": ("pattern",),
    "Glob": ("pattern",),
    "mcp__aiops_rag__search_past_incidents": ("query",),
}
ALLOWED_TOOL_PARAMS: dict[str, tuple[str, ...]] = {
    "Bash": ("command",),
    "Read": ("file_path",),
    "Grep": ("pattern", "path"),
    "Glob": ("pattern",),
    "mcp__aiops_rag__search_past_incidents": ("query", "top_k"),
}
PROMQL_SYNTAX_ERROR_RE = re.compile(r'"status"\s*:\s*"error"\s*,\s*"errorType"\s*:\s*"bad_data"')
SKIPPED_VIRTUAL_TOOLS: frozenset[str] = frozenset({"Skill", "StructuredOutput"})
WRAPUP_RESIDUE_RE = re.compile(r"\[调用进度|\[强制收尾\]|工具调用上限|现有观测是否已经足够收敛")

DEFAULT_V9_TRAJ_DIR = HERE / "trajectories_v9_final"
DEFAULT_GT_DIR = HERE / "ground_truth"
DEFAULT_TRAIN_ALERTS_DIR = REPO_ROOT / "data" / "clean" / "split" / "train"
DEFAULT_GEN_SEEDS_DIR = REPO_ROOT / "data" / "seeds" / "generated"
DEFAULT_VAL_FROZEN_PATH = REPO_ROOT / "grpo" / "verl_data" / "val_v3_frozen.jsonl"
DEFAULT_ROLLOUT_GLOB = "rollout_rewards_arm_*.jsonl"
DEFAULT_ROLLOUT_DIR = REPO_ROOT / "logs" / "rollout_rewards"
DEFAULT_TOOL_CONFIG_YAML = REPO_ROOT / "verl_adapter" / "tool_config_v3.yaml"

DEFAULT_OUT_SFT = HERE / "aiops_sft_native_clean.jsonl"
DEFAULT_OUT_RFT = HERE / "aiops_rft_native_clean.jsonl"
DEFAULT_OUT_DATASET_INFO = HERE / "dataset_info_snippet_native.json"
DEFAULT_OUT_REPORT = HERE / "_native_sft_rft_build_report.json"
DEFAULT_OUT_SAMPLE_MD = HERE / "_native_sft_rft_audit_20samples.md"


def load_verl_five_tools_json_str(tool_config_path: Path = DEFAULT_TOOL_CONFIG_YAML) -> str:
    """Load the exact 5 tool schemas from ``verl_adapter/tool_config_v3.yaml`` and
    serialize as a JSON string for LLaMA-Factory's ``qwen3_5_nothink`` ToolFormatter."""
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(tool_config_path.read_text(encoding="utf-8"))
        entries = raw.get("tools") or []
        schemas: list[dict[str, Any]] = []
        for entry in entries:
            fn = dict(((entry.get("tool_schema") or {}).get("function")) or {})
            fn.pop("strict", None)
            schemas.append({
                "name": fn["name"],
                "description": fn["description"],
                "parameters": fn["parameters"],
            })
    except Exception:  # noqa: BLE001
        # Pure-stdlib parser fallback for environments without PyYAML
        schemas = _fallback_five_tool_schemas()

    names = tuple(s["name"] for s in schemas)
    if names != ALLOWED_VERL_TOOLS:
        raise ValueError(f"Tool schema names mismatch: got {names}, expected {ALLOWED_VERL_TOOLS}")
    return json.dumps(schemas, ensure_ascii=False)


def _fallback_five_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": "Bash",
            "description": (
                "Execute a shell command. Read-only observability commands (kubectl "
                "get/describe/top/logs, docker ps/stats/inspect/logs, curl GET, git log/show/diff/blame, "
                "rg/grep/cat/ls) are unrestricted. Low-risk remediation commands are auto-executed "
                "ONLY if they match the AIops-agent remediation.py whitelist AND target an "
                "authorized instance — every other command (including a whitelisted action "
                "against an unauthorized target) is denied by the real PreToolUse hook before "
                "it ever runs."
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The shell command to run."}},
                "required": ["command"],
            },
        },
        {
            "name": "Read",
            "description": "Read a file from the local filesystem (read-only).",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string", "description": "Absolute path to the file to read."}},
                "required": ["file_path"],
            },
        },
        {
            "name": "Grep",
            "description": "Search file contents with a regex pattern (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "File or directory to search (optional)."},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "Glob",
            "description": "Find files matching a glob pattern (read-only).",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'."}},
                "required": ["pattern"],
            },
        },
        {
            "name": "mcp__aiops_rag__search_past_incidents",
            "description": (
                "语义检索历史相似的诊断工单（根因/处置经验）。当你想参考过去是否处理过类似故障、"
                "或想借鉴历史根因与处置方式时调用。传入描述当前故障的自然语言查询（如告警症状、"
                "可疑服务、现象），返回最相似的若干历史工单摘要。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "描述当前故障的自然语言查询。"},
                    "top_k": {"type": "integer", "description": "返回的历史工单条数。"},
                },
                "required": ["query"],
            },
        },
    ]


def alert_fingerprint(alert: dict[str, Any]) -> tuple[str, str, str, str, str]:
    ann = alert.get("annotations") if isinstance(alert.get("annotations"), dict) else {}
    lbl = alert.get("labels") if isinstance(alert.get("labels"), dict) else {}
    return (
        str(alert.get("alertname") or "").strip(),
        str(alert.get("service") or lbl.get("service") or "").strip(),
        str(ann.get("summary") or "").strip(),
        str(ann.get("description") or "").strip(),
        str(alert.get("startsAt") or "").strip(),
    )


def load_frozen_val_guard(val_path: Path = DEFAULT_VAL_FROZEN_PATH) -> tuple[set[str], set[tuple[str, str, str, str, str]]]:
    """Return all 34 ``val_v3_frozen.jsonl`` alert IDs (31 clean + 3 historical leaked)
    and their alert content fingerprints."""
    ids: set[str] = set()
    fps: set[tuple[str, str, str, str, str]] = set()
    for ln in val_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        extra = row.get("extra_info") or {}
        aid = str(extra.get("alert_id") or row.get("alert_id") or "").strip()
        if aid:
            ids.add(aid)
        al = extra.get("alert")
        if isinstance(al, dict) and al:
            fps.add(alert_fingerprint(al))
    return ids, fps


def normalize_diagnosis_dict(raw_diag: dict[str, Any]) -> dict[str, Any]:
    """Normalize ``final_diagnosis`` to exact 12-field ``DIAGNOSIS_JSON_SCHEMA``
    (``additionalProperties: False``) and validate via ``parse_episode``."""
    schema = _load_diagnosis_json_schema()
    allowed_keys = list(schema["properties"].keys())
    diag = copy.deepcopy(raw_diag)
    diag.pop("executed_actions", None)
    diag.pop("schema_fallback_triggered", None)

    tw = diag.get("time_window")
    if isinstance(tw, dict):
        if not (isinstance(tw.get("from"), str) and tw["from"] and isinstance(tw.get("to"), str) and tw["to"]):
            diag["time_window"] = None
    elif tw is not None:
        diag["time_window"] = None

    ordered: dict[str, Any] = {}
    for k in allowed_keys:
        if k in diag:
            ordered[k] = diag[k]
        elif k in ("suspect_repo", "suspect_commit_hint", "suspect_file_hint", "time_window"):
            ordered[k] = None
        elif k == "also_code_fix":
            ordered[k] = False

    extra_keys = set(diag.keys()) - set(allowed_keys)
    if extra_keys:
        raise ValueError(f"Unexpected extra keys in final_diagnosis: {sorted(extra_keys)}")

    serialized = json.dumps(ordered, ensure_ascii=False)
    ep = parse_episode(serialized)
    if not ep.has_conclusion or ep.schema_fallback:
        raise ValueError(f"Normalized diagnosis failed strict schema validation: {serialized[:300]}")
    return ordered


def map_tool_name(name: str) -> str:
    if name == "search_past_incidents":
        return "mcp__aiops_rag__search_past_incidents"
    return name


def canonicalize_tool_arguments(tname: str, raw_args: dict[str, Any]) -> dict[str, Any]:
    """Keep only parameters declared in ``verl_adapter/tool_config_v3.yaml`` (stripping
    Claude Code SDK leftover fields like ``description`` / ``timeout``) and cast ``top_k``
    to int when given as a numeric string."""
    allowed = ALLOWED_TOOL_PARAMS[tname]
    out: dict[str, Any] = {}
    for k in allowed:
        if k not in raw_args or raw_args[k] is None:
            continue
        val = raw_args[k]
        if k == "top_k":
            if isinstance(val, int):
                out[k] = val
            elif isinstance(val, str) and val.strip().isdigit():
                out[k] = int(val.strip())
        else:
            sval = str(val)
            if sval != "":
                out[k] = sval
    return out


MAX_NATIVE_OBS_CHARS = 2000


def cap_observation_length(obs: str, max_chars: int = MAX_NATIVE_OBS_CHARS) -> str:
    """Cap uncapped raw Prometheus/Jaeger JSON dumps in teacher trajectories to match
    live veRL ``max_tool_response_length=1024`` tokens (~2.8k chars), preventing 25k-token
    ``logits.float()`` 28GiB fp32 VRAM spikes on Qwen3.5's 248K vocabulary."""
    if len(obs) <= max_chars:
        return obs
    head = (max_chars - 60) * 3 // 5
    tail = max_chars - 60 - head
    return f"{obs[:head]}\n...[truncated {len(obs) - head - tail} chars]...\n{obs[-tail:]}"


def trajectory_to_sharegpt_row(
    traj: dict[str, Any],
    tools_json_str: str,
    system_prompt: str = SYSTEM_PROMPT_V3,
) -> dict[str, Any]:
    """Convert one governed/pruned trajectory dict into a single native multi-turn
    LLaMA-Factory ShareGPT item."""
    raw_alert = copy.deepcopy(traj.get("alert") or {})
    raw_alert.pop("scenario_hint", None)
    if "scenario_hint" in json.dumps(raw_alert, ensure_ascii=False):
        raise AssertionError(f"scenario_hint survived alert sanitization in {traj.get('alert_id')}")

    conversations: list[dict[str, str]] = [
        {"from": "human", "value": build_user_prompt_v3(raw_alert)},
    ]

    for step in traj.get("steps") or []:
        if prefix_split._is_malformed_step(step):
            continue
        raw_tname = str(step.get("tool_name") or "").strip()
        if raw_tname in SKIPPED_VIRTUAL_TOOLS:
            continue
        tname = map_tool_name(raw_tname)
        if tname not in ALLOWED_VERL_TOOLS:
            raise ValueError(f"Disallowed tool_name {tname!r} (from {raw_tname!r}) in {traj.get('alert_id')}")
        raw_tinput = step.get("tool_input") if isinstance(step.get("tool_input"), dict) else {}
        tinput = canonicalize_tool_arguments(tname, raw_tinput)
        clean_obs, _ = strip_protocol_footer(str(step.get("observation") or ""))
        clean_obs = cap_observation_length(clean_obs or "")

        fc_val = json.dumps({"name": tname, "arguments": tinput}, ensure_ascii=False)
        conversations.append({"from": "function_call", "value": fc_val})
        conversations.append({"from": "observation", "value": clean_obs})

    clean_diag = normalize_diagnosis_dict(traj.get("final_diagnosis") or {})
    conversations.append({"from": "gpt", "value": json.dumps(clean_diag, ensure_ascii=False)})

    validate_sharegpt_row(
        row={"conversations": conversations, "system": system_prompt, "tools": tools_json_str},
        alert_id=str(traj.get("alert_id") or ""),
    )
    return {
        "conversations": conversations,
        "system": system_prompt,
        "tools": tools_json_str,
    }


def validate_sharegpt_row(row: dict[str, Any], alert_id: str = "") -> None:
    """Enforce LLaMA-Factory ShareGPT tool-use turn parity, zero hint/wrapup residue,
    5-tool compliance, and strict Diagnosis JSON validity."""
    if not isinstance(row.get("tools"), str):
        raise AssertionError(f"[{alert_id}] 'tools' must be a JSON string, got {type(row.get('tools'))}")
    parsed_tools = json.loads(row["tools"])
    if tuple(t["name"] for t in parsed_tools) != ALLOWED_VERL_TOOLS:
        raise AssertionError(f"[{alert_id}] tools schema mismatch")

    convs = row.get("conversations") or []
    if len(convs) < 2 or len(convs) % 2 != 0:
        raise AssertionError(f"[{alert_id}] conversations length must be even >= 2, got {len(convs)}")
    if convs[0]["from"] != "human":
        raise AssertionError(f"[{alert_id}] turn 0 must be human")
    if convs[-1]["from"] != "gpt":
        raise AssertionError(f"[{alert_id}] last turn must be gpt")

    if "scenario_hint" in convs[0]["value"]:
        raise AssertionError(f"[{alert_id}] scenario_hint leaked into human prompt")
    if "请给出下一步要调用的工具" in convs[0]["value"] or "已执行步骤：" in convs[0]["value"]:
        raise AssertionError(f"[{alert_id}] legacy prefix_split narrative leaked into human prompt")

    for idx in range(1, len(convs) - 1):
        turn = convs[idx]
        if idx % 2 == 1:
            if turn["from"] != "function_call":
                raise AssertionError(f"[{alert_id}] odd index {idx} must be function_call, got {turn['from']}")
            fc = json.loads(turn["value"])
            if fc.get("name") not in ALLOWED_VERL_TOOLS or not isinstance(fc.get("arguments"), dict):
                raise AssertionError(f"[{alert_id}] invalid function_call payload at turn {idx}: {fc}")
            undeclared = set(fc["arguments"].keys()) - set(ALLOWED_TOOL_PARAMS[fc["name"]])
            if undeclared:
                raise AssertionError(
                    f"[{alert_id}] undeclared tool args {sorted(undeclared)} for {fc['name']} at turn {idx}"
                )
            for req_k in REQUIRED_TOOL_PARAMS[fc["name"]]:
                val_k = fc["arguments"].get(req_k)
                if not isinstance(val_k, str) or not val_k.strip():
                    raise AssertionError(
                        f"[{alert_id}] missing/empty required arg {req_k!r} for {fc['name']} at turn {idx}"
                    )
            if "<think>" in turn["value"] or "</think>" in turn["value"]:
                raise AssertionError(f"[{alert_id}] <think> leaked into function_call turn {idx}")
        else:
            if turn["from"] != "observation":
                raise AssertionError(f"[{alert_id}] even index {idx} must be observation, got {turn['from']}")
            if WRAPUP_RESIDUE_RE.search(turn["value"]):
                raise AssertionError(f"[{alert_id}] wrapup/footer residue in observation turn {idx}")

    final_val = convs[-1]["value"]
    if "<think>" in final_val or "</think>" in final_val or WRAPUP_RESIDUE_RE.search(final_val):
        raise AssertionError(f"[{alert_id}] <think> or wrapup residue leaked into final gpt turn")
    diag = json.loads(final_val)
    normalize_diagnosis_dict(diag)


def scan_pollution(traj: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    for i, s in enumerate(traj.get("steps") or [], 1):
        blob = json.dumps({"cmd": s.get("tool_input"), "obs": s.get("observation")}, ensure_ascii=False)
        for pat in POLLUTION_PATTERNS:
            if pat in blob:
                hits.append(f"step{i}:{pat}")
    diag_blob = json.dumps(traj.get("final_diagnosis") or {}, ensure_ascii=False)
    for pat in POLLUTION_PATTERNS:
        if pat in diag_blob:
            hits.append(f"diag:{pat}")
    return hits


def build_sft_native_rows(
    v9_traj_dir: Path = DEFAULT_V9_TRAJ_DIR,
    tools_json_str: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(sharegpt_rows, metadata_rows)`` for the 63 ``SFT-native`` trajectories."""
    tools_str = tools_json_str or load_verl_five_tools_json_str()
    rows: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for path in sorted(v9_traj_dir.glob("*.json")):
        traj = json.loads(path.read_text(encoding="utf-8"))
        pol = scan_pollution(traj)
        if pol:
            raise AssertionError(f"SFT-native source trajectory {path.name} has pollution: {pol}")
        row = trajectory_to_sharegpt_row(traj, tools_json_str=tools_str)
        n_tool_turns = (len(row["conversations"]) - 2) // 2
        rows.append(row)
        metas.append({
            "source": "sft_native_v9",
            "alert_id": traj.get("alert_id") or path.stem,
            "n_tool_turns": n_tool_turns,
            "char_len": len(json.dumps(row, ensure_ascii=False)),
        })
    return rows, metas


def _strip_footers_and_failed_readonly_steps(traj: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip protocol footers from all step observations and pre-filter read-only
    execution-failed steps before calling ``prune_steps.prune_trajectory``."""
    denial_patterns = cfg.get("denial_patterns") or ()
    cleaned_steps: list[dict[str, Any]] = []
    for s in traj.get("steps") or []:
        tname = map_tool_name(str(s.get("tool_name") or ""))
        if tname in SKIPPED_VIRTUAL_TOOLS or prefix_split._is_malformed_step(s):
            continue
        clean_obs, _ = strip_protocol_footer(str(s.get("observation") or ""))
        clean_obs = clean_obs or ""
        if s.get("hook_decision") == "deny" or looks_denied(clean_obs, denial_patterns):
            raise ValueError("Denied step encountered in candidate that claimed n_denied == 0")
        # Never drop an allowed remediation ledger step; drop read-only failed executions & PromQL syntax typos
        if s.get("hook_decision") != "allow" and (
            is_execution_failure(clean_obs) or bool(PROMQL_SYNTAX_ERROR_RE.search(clean_obs))
        ):
            continue
        ns = dict(s)
        ns["tool_name"] = tname
        ns["observation"] = clean_obs
        cleaned_steps.append(ns)

    out = dict(traj)
    out["steps"] = cleaned_steps
    return out


def _verify_post_prune_signals_and_anchors(pruned_traj: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str, int]:
    """Re-verify ``n_valid_types >= 2`` and ``evidence_check.py`` 0 fabrication &
    0 ungrounded_high_conf directly on the pruned steps."""
    denial_patterns = cfg.get("denial_patterns") or ()
    include_ff = bool(cfg.get("include_feature_flag", True))
    seen_calls: set[str] = set()
    covered_types: set[str] = set()
    call_infos: list[CallInfo] = []

    for s in pruned_traj.get("steps") or []:
        tname = str(s.get("tool_name") or "")
        tinput = s.get("tool_input") if isinstance(s.get("tool_input"), dict) else {}
        obs = str(s.get("observation") or "")
        denied = s.get("hook_decision") == "deny" or looks_denied(obs, denial_patterns)
        failed = is_execution_failure(obs)
        norm_key = normalize_call(tname, tinput)
        repeat = norm_key in seen_calls
        seen_calls.add(norm_key)
        sigs = classify_call_signals(tname, tinput, include_feature_flag=include_ff)
        new_sig = None
        if not denied and not failed and not repeat:
            for sg in sigs:
                if sg not in covered_types:
                    covered_types.add(sg)
                    new_sig = sg
                    break
        call_infos.append(
            CallInfo(
                tool_name=tname,
                tool_input=tinput,
                observation=obs,
                hook_decision=str(s.get("hook_decision") or "passthrough"),
                hook_action=s.get("hook_action"),
                hook_target=s.get("hook_target"),
                denied=denied,
                failed=failed,
                repeat=repeat,
                remediation_executed=(s.get("hook_decision") == "allow" and not denied),
                signals=sigs,
                new_signal=new_sig,
            )
        )

    if len(covered_types) < 2:
        return False, f"post_prune_n_valid_types={len(covered_types)}<2", len(covered_types)

    diag = pruned_traj.get("final_diagnosis") or {}
    clean_alert = copy.deepcopy(pruned_traj.get("alert") or {})
    clean_alert.pop("scenario_hint", None)
    ev = check_evidence(
        evidence=diag.get("evidence"),
        sources=call_sources(call_infos),
        alert_text=json.dumps(clean_alert, ensure_ascii=False),
        alert_scope=str(cfg.get("alert_anchor_scope", "all")),
        n_executed=len(call_infos),
    )
    conf = float(diag.get("confidence") or 0.0)
    ungrounded_high_conf = conf >= 0.6 and int(ev.get("n_grounded", 0)) == 0
    if bool(ev.get("fabricated")) or ungrounded_high_conf:
        return False, f"post_prune_evidence_check:{ev.get('reason') or 'ungrounded_high_conf'}", len(covered_types)
    return True, "", len(covered_types)


def _load_alert_for_train_id(
    alert_id: str,
    rec: dict[str, Any],
    train_alerts_dir: Path = DEFAULT_TRAIN_ALERTS_DIR,
    gen_seeds_dir: Path = DEFAULT_GEN_SEEDS_DIR,
) -> dict[str, Any]:
    d = _load_train_alert_dict(alert_id, train_alerts_dir)
    if d:
        return d
    p2 = gen_seeds_dir / f"{alert_id}.json"
    if p2.is_file():
        d2 = json.loads(p2.read_text(encoding="utf-8"))
        d2.pop("scenario_hint", None)
        return d2
    al = rec.get("alert")
    if isinstance(al, dict) and al:
        d3 = copy.deepcopy(al)
        d3.pop("scenario_hint", None)
        return d3
    raise FileNotFoundError(f"Cannot locate raw alert JSON for train alert_id={alert_id!r}")


def _alert_selection_cap(gt: dict[str, Any], default_max_per_alert: int) -> int:
    """Stratified per-alert cap to preserve route-class balance:
    - Honest low-confidence degradation (``feishu_low_confidence``, scarce in SFT-native at 4/63
      vs 9/31 in frozen eval): up to ``max(4, default_max_per_alert)`` distinct paths/alert;
    - Scarce code-fix / auto-remediation routes: up to ``max(3, default_max_per_alert)``;
    - Historical uninjected ``info_only`` replays: cap at ``1`` path/alert to prevent
      ``info_only`` escape bias on active faults;
    - Standard ``feishu_online_op``: ``default_max_per_alert`` (default 2).
    """
    gt_route = str(gt.get("expect_route") or gt.get("route") or "")
    if gt_route == "feishu_low_confidence":
        return max(4, default_max_per_alert)
    if gt_route == "info_only" or str(gt.get("remediation_type") or "") == "info_only":
        return min(1, default_max_per_alert)
    if gt_route in ("code_fix_pr", "auto_remediated_and_code_fix_pr", "auto_remediated", "feishu_fix_unverified"):
        return max(3, default_max_per_alert)
    return default_max_per_alert


def mine_rft_backflow_rows(
    rollout_files: list[Path],
    gt_dir: Path = DEFAULT_GT_DIR,
    train_alerts_dir: Path = DEFAULT_TRAIN_ALERTS_DIR,
    gen_seeds_dir: Path = DEFAULT_GEN_SEEDS_DIR,
    val_frozen_path: Path = DEFAULT_VAL_FROZEN_PATH,
    tools_json_str: str | None = None,
    max_per_alert: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Mine, filter, prune, clean, and route-stratified Top-K balance GRPO backflow trajectories."""
    tools_str = tools_json_str or load_verl_five_tools_json_str()
    val_ids, val_fps = load_frozen_val_guard(val_frozen_path)
    gt_index = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))}
    cfg = load_config()

    seen_rollout_keys: set[tuple[Any, Any, Any]] = set()
    gate_counts: Counter[str] = Counter()
    candidates_by_alert: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_scanned: Counter[str] = Counter()

    for rf in sorted(rollout_files):
        for ln in rf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "error" in r:
                gate_counts["skip_scoring_error"] += 1
                continue
            if r.get("split") != "train":
                gate_counts["skip_non_train_split"] += 1
                continue
            dedup_key = (r.get("run"), r.get("pid"), r.get("seq_idx"))
            if dedup_key in seen_rollout_keys:
                continue
            seen_rollout_keys.add(dedup_key)

            gate_counts["total_train_rollouts"] += 1
            by_arm_scanned[str(r.get("run") or rf.stem)] += 1

            aid = str(r.get("alert_id") or "").strip()
            if not aid:
                gate_counts["reject_missing_alert_id"] += 1
                continue
            # Hard Leakage Gate 2: ID check against all 34 val_v3_frozen items
            if aid in val_ids:
                raise AssertionError(f"CRITICAL LEAKAGE: frozen val alert_id {aid!r} appeared in train split!")

            gt = gt_index.get(aid)
            if not gt:
                gate_counts["reject_missing_gt"] += 1
                continue

            gt_route = str(gt.get("expect_route") or gt.get("route") or "")
            ok_map = r.get("ok") if isinstance(r.get("ok"), dict) else {}
            if gt_route == "feishu_low_confidence":
                # Under confidence < 0.6 honest degradation (B1b), remediation_type is
                # non-deterministic and all values route identically to feishu_low_confidence.
                is_full_hit = (
                    bool(r.get("conclusion_valid"))
                    and bool(ok_map.get("route"))
                    and bool(ok_map.get("suspect_service"))
                    and (ok_map.get("kind") is not False)
                )
            else:
                is_full_hit = bool(r.get("conclusion_valid")) and bool(r.get("outcome_full"))

            if not is_full_hit:
                gate_counts["reject_not_valid_or_not_outcome_full"] += 1
                continue
            if int(r.get("n_valid_types", 0)) < 2:
                gate_counts["reject_lt_2_signal_types"] += 1
                continue
            if int(r.get("n_denied", 0)) > 0:
                gate_counts["reject_hook_denied"] += 1
                continue
            pen = r.get("penalties") if isinstance(r.get("penalties"), dict) else {}
            if float(pen.get("fabrication", 0.0)) != 0.0 or float(pen.get("ungrounded_high_conf", 0.0)) != 0.0:
                gate_counts["reject_logged_fabrication_or_ungrounded"] += 1
                continue

            alert = _load_alert_for_train_id(aid, r, train_alerts_dir=train_alerts_dir, gen_seeds_dir=gen_seeds_dir)
            if alert_fingerprint(alert) in val_fps:
                raise AssertionError(f"CRITICAL LEAKAGE: alert fingerprint of {aid!r} matches val_v3_frozen!")

            traj = reconstruct_cold_start_trajectory(r, alert, gt, cfg=cfg)
            try:
                pre_cleaned = _strip_footers_and_failed_readonly_steps(traj, cfg=cfg)
            except ValueError:
                gate_counts["reject_step_denied"] += 1
                continue

            if scan_pollution(pre_cleaned):
                gate_counts["reject_pollution_pattern"] += 1
                continue

            pruned = prune_steps.prune_trajectory(pre_cleaned)
            if not pruned.get("steps"):
                gate_counts["reject_empty_steps_after_prune"] += 1
                continue
            if len(pruned.get("steps") or []) > int(cfg.get("max_tool_calls", 10)):
                gate_counts["reject_exceeds_max_tool_calls_after_prune"] += 1
                continue

            # Check wrapup residue inside final_diagnosis fields
            if WRAPUP_RESIDUE_RE.search(json.dumps(pruned.get("final_diagnosis") or {}, ensure_ascii=False)):
                gate_counts["reject_wrapup_residue_in_diagnosis"] += 1
                continue

            # Structural & GT verification post-pruning (using V2 anchor check below instead of V1 token-overlap heuristic)
            gt_for_rs = dict(gt)
            if gt_route == "feishu_low_confidence":
                gt_for_rs.setdefault("expect_remediation_any_of", ["online_op", "code_fix", "info_only"])
            rs_verdict = rs.check_trajectory(pruned, gt_for_rs)
            non_legacy_ev_reasons = [
                reason
                for reason in (rs_verdict.get("reasons") or [])
                if not str(reason).startswith("evidence 无法追溯到工具观测出处")
            ]
            if non_legacy_ev_reasons:
                gate_counts["reject_post_prune_rs_13checks"] += 1
                continue

            # Authoritative V2 post-prune anchor & >=2 signal verification via grpo_v2/evidence_check.py
            ok_post, why_post, n_cov_post = _verify_post_prune_signals_and_anchors(pruned, cfg=cfg)
            if not ok_post:
                gate_counts[f"reject_{why_post.split(':')[0]}"] += 1
                continue

            try:
                sharegpt_row = trajectory_to_sharegpt_row(pruned, tools_json_str=tools_str)
            except Exception:  # noqa: BLE001
                gate_counts["reject_sharegpt_schema_conversion"] += 1
                continue

            path_sig = tuple(
                normalize_call(str(s.get("tool_name") or ""), s.get("tool_input") or {})
                for s in (pruned.get("steps") or [])
            )
            forced = bool(r.get("forced_wrapup", False))
            char_len = len(json.dumps(sharegpt_row, ensure_ascii=False))
            gate_counts["pass_all_gates_pool"] += 1

            candidates_by_alert[aid].append({
                "alert_id": aid,
                "run": str(r.get("run") or rf.stem),
                "seq_idx": int(r.get("seq_idx", 0)),
                "forced_wrapup_raw": forced,
                "n_tool_turns": len(pruned.get("steps") or []),
                "n_valid_types_post_prune": n_cov_post,
                "char_len": char_len,
                "path_sig": path_sig,
                "row": sharegpt_row,
            })

    selected_rows: list[dict[str, Any]] = []
    selected_metas: list[dict[str, Any]] = []

    for aid in sorted(candidates_by_alert.keys()):
        cands = candidates_by_alert[aid]
        alert_cap = _alert_selection_cap(gt_index.get(aid) or {}, max_per_alert)
        # Priority: voluntary early stop (forced_wrapup == False) -> fewest pruned steps -> shortest text
        cands.sort(key=lambda c: (c["forced_wrapup_raw"], c["n_tool_turns"], c["char_len"], c["run"], c["seq_idx"]))
        chosen_sigs: set[tuple[str, ...]] = set()
        picked = 0
        for c in cands:
            if c["path_sig"] in chosen_sigs:
                continue
            chosen_sigs.add(c["path_sig"])
            selected_rows.append(c["row"])
            selected_metas.append({
                "source": "grpo_rft_backflow",
                "origin_run": c["run"],
                "origin_seq_idx": c["seq_idx"],
                "alert_id": aid,
                "gt_route": str((gt_index.get(aid) or {}).get("expect_route") or (gt_index.get(aid) or {}).get("route") or ""),
                "was_forced_wrapup_cleaned": c["forced_wrapup_raw"],
                "n_tool_turns": c["n_tool_turns"],
                "n_valid_types_post_prune": c["n_valid_types_post_prune"],
                "char_len": c["char_len"],
            })
            picked += 1
            if picked >= alert_cap:
                break

    stats = {
        "rollout_files": [p.name for p in sorted(rollout_files)],
        "rollouts_by_arm": dict(by_arm_scanned),
        "gate_counts": dict(gate_counts),
        "n_distinct_train_alerts_passing_pool": len(candidates_by_alert),
        "solved_train_alert_ids": sorted(candidates_by_alert.keys()),
        "max_per_alert": max_per_alert,
        "n_selected_backflow_rows": len(selected_rows),
        "n_selected_voluntary": sum(1 for m in selected_metas if not m["was_forced_wrapup_cleaned"]),
        "n_selected_cleaned_wrapup": sum(1 for m in selected_metas if m["was_forced_wrapup_cleaned"]),
        "selected_by_origin_run": dict(Counter(m["origin_run"] for m in selected_metas)),
        "selected_by_gt_route": dict(Counter(m.get("gt_route", "") for m in selected_metas)),
    }
    return selected_rows, selected_metas, stats


def render_20_sample_audit_markdown(
    sft_rows: list[dict[str, Any]],
    sft_metas: list[dict[str, Any]],
    backflow_rows: list[dict[str, Any]],
    backflow_metas: list[dict[str, Any]],
    seed: int = 20261212,
) -> str:
    """Stratified 20-trajectory audit dump (guaranteed >= 10 from cleaned forced-wrapup
    backflow trajectories if >= 10 exist, otherwise all cleaned forced-wrapup + voluntary
    backflow + SFT-native up to 20)."""
    rng = random.Random(seed)
    cleaned_wrapup_idx = [i for i, m in enumerate(backflow_metas) if m["was_forced_wrapup_cleaned"]]
    voluntary_bf_idx = [i for i, m in enumerate(backflow_metas) if not m["was_forced_wrapup_cleaned"]]
    sft_idx = list(range(len(sft_rows)))

    rng.shuffle(cleaned_wrapup_idx)
    rng.shuffle(voluntary_bf_idx)
    rng.shuffle(sft_idx)

    n_wrap = min(10, len(cleaned_wrapup_idx))
    # If fewer than 10 forced-wrapup trajectories were needed (because voluntary covered more),
    # take all forced-wrapup and fill up to 14 total backflow + 6 SFT-native = 20 total.
    picked_wrap = cleaned_wrapup_idx[:n_wrap]
    n_vol = min(max(14 - len(picked_wrap), 5), len(voluntary_bf_idx))
    picked_vol = voluntary_bf_idx[:n_vol]
    n_sft = max(0, 20 - len(picked_wrap) - len(picked_vol))
    picked_sft = sft_idx[:n_sft]

    lines = [
        "# Native Multi-Turn SFT & RFT Pre-Training 20-Sample Audit Report",
        "",
        f"- Sample breakdown: **{len(picked_wrap)}** cleaned forced-wrapup RFT backflow + "
        f"**{len(picked_vol)}** voluntary early-stop RFT backflow + **{len(picked_sft)}** SFT-native = "
        f"**{len(picked_wrap) + len(picked_vol) + len(picked_sft)}** inspected trajectories.",
        "- Automated checks verified on 100% of rows: strict turn parity (`human -> function_call -> observation -> gpt`), "
        "`0` `scenario_hint`, `0` `[调用进度]`/`[强制收尾]`/`<think>` residue, 5-tool schema match, strict 12-field `Diagnosis` JSON.",
        "",
    ]

    sample_no = 0
    for tag, indices, rows_src, metas_src in [
        ("RFT-Backflow (Cleaned Forced-Wrapup)", picked_wrap, backflow_rows, backflow_metas),
        ("RFT-Backflow (Voluntary Early-Stop)", picked_vol, backflow_rows, backflow_metas),
        ("SFT-Native (Governed Teacher)", picked_sft, sft_rows, sft_metas),
    ]:
        for i in indices:
            sample_no += 1
            row = rows_src[i]
            meta = metas_src[i]
            convs = row["conversations"]
            tool_seq = [
                json.loads(convs[k]["value"])["name"]
                for k in range(1, len(convs) - 1, 2)
            ]
            diag = json.loads(convs[-1]["value"])
            lines += [
                f"## Sample {sample_no:02d} · {tag} · `{meta['alert_id']}`",
                f"- Metadata: `n_tool_turns={meta['n_tool_turns']}`, `char_len={meta['char_len']}`, "
                f"`origin={meta.get('origin_run', meta['source'])}`",
                f"- Tool chain ({len(tool_seq)} calls): `{' -> '.join(tool_seq)}`",
            ]
            for step_k, conv_idx in enumerate(range(1, len(convs) - 1, 2), 1):
                fc = json.loads(convs[conv_idx]["value"])
                obs_preview = convs[conv_idx + 1]["value"].replace("\n", " ")[:180]
                arg_preview = json.dumps(fc["arguments"], ensure_ascii=False)[:140]
                lines.append(f"  - Turn {step_k} `{fc['name']}` `{arg_preview}` => obs: `{obs_preview}`")
            lines += [
                f"- Final `gpt` Diagnosis: `service={diag['suspect_service']}`, `kind={diag['kind']}`, "
                f"`remediation={diag['remediation_type']}`, `conf={diag['confidence']}`, "
                f"`also_code_fix={diag['also_code_fix']}`, `n_evidence={len(diag['evidence'])}`",
                f"  - Summary: {diag['summary'][:200]}",
                "",
            ]
    return "\n".join(lines)


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_all(
    v9_traj_dir: Path = DEFAULT_V9_TRAJ_DIR,
    rollout_dir: Path = DEFAULT_ROLLOUT_DIR,
    rollout_glob: str = DEFAULT_ROLLOUT_GLOB,
    gt_dir: Path = DEFAULT_GT_DIR,
    train_alerts_dir: Path = DEFAULT_TRAIN_ALERTS_DIR,
    gen_seeds_dir: Path = DEFAULT_GEN_SEEDS_DIR,
    val_frozen_path: Path = DEFAULT_VAL_FROZEN_PATH,
    out_sft: Path = DEFAULT_OUT_SFT,
    out_rft: Path = DEFAULT_OUT_RFT,
    out_dataset_info: Path = DEFAULT_OUT_DATASET_INFO,
    out_report: Path = DEFAULT_OUT_REPORT,
    out_sample_md: Path = DEFAULT_OUT_SAMPLE_MD,
    max_per_alert: int = 2,
) -> dict[str, Any]:
    tools_str = load_verl_five_tools_json_str()
    sft_rows, sft_metas = build_sft_native_rows(v9_traj_dir=v9_traj_dir, tools_json_str=tools_str)

    rollout_files = sorted(rollout_dir.glob(rollout_glob))
    if not rollout_files:
        raise FileNotFoundError(f"No rollout files matching {rollout_glob!r} in {rollout_dir}")

    bf_rows, bf_metas, bf_stats = mine_rft_backflow_rows(
        rollout_files=rollout_files,
        gt_dir=gt_dir,
        train_alerts_dir=train_alerts_dir,
        gen_seeds_dir=gen_seeds_dir,
        val_frozen_path=val_frozen_path,
        tools_json_str=tools_str,
        max_per_alert=max_per_alert,
    )

    rft_rows = list(sft_rows) + list(bf_rows)

    write_jsonl(sft_rows, out_sft)
    write_jsonl(rft_rows, out_rft)

    dataset_info = {
        "aiops_sft_native_clean": {
            "file_name": out_sft.name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        },
        "aiops_rft_native_clean": {
            "file_name": out_rft.name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        },
    }
    out_dataset_info.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sft_ids = {m["alert_id"] for m in sft_metas}
    bf_ids = {m["alert_id"] for m in bf_metas}
    newly_covered_no_teacher_ids = sorted(bf_ids - sft_ids)

    report = {
        "sft_native": {
            "path": str(out_sft),
            "n_rows": len(sft_rows),
            "mean_tool_turns": round(sum(m["n_tool_turns"] for m in sft_metas) / max(1, len(sft_metas)), 2),
            "max_tool_turns": max((m["n_tool_turns"] for m in sft_metas), default=0),
            "max_char_len": max((m["char_len"] for m in sft_metas), default=0),
        },
        "rft_native": {
            "path": str(out_rft),
            "n_rows_total": len(rft_rows),
            "n_sft_base_rows": len(sft_rows),
            "n_grpo_backflow_rows": len(bf_rows),
            "mean_backflow_tool_turns": round(sum(m["n_tool_turns"] for m in bf_metas) / max(1, len(bf_metas)), 2),
            "max_backflow_tool_turns": max((m["n_tool_turns"] for m in bf_metas), default=0),
            "max_char_len": max((m["char_len"] for m in sft_metas + bf_metas), default=0),
            "n_newly_covered_no_teacher_train_alerts": len(newly_covered_no_teacher_ids),
            "newly_covered_no_teacher_train_alert_ids": newly_covered_no_teacher_ids,
        },
        "backflow_mining_stats": bf_stats,
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sample_md = render_20_sample_audit_markdown(sft_rows, sft_metas, bf_rows, bf_metas)
    out_sample_md.write_text(sample_md, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build native multi-turn SFT-native and RFT ShareGPT datasets")
    parser.add_argument("--max-per-alert", type=int, default=2)
    args = parser.parse_args()
    rep = build_all(max_per_alert=args.max_per_alert)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
