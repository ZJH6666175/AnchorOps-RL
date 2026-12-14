"""Per-alert group fault injection coordinator, anti-residue command rewriter
(``docker logs --since T0`` & Jaeger ``/api/traces?start=T0_US``), training-mode
remediation ledger, and two-stage convergence footer protocol.

Designed to leave ``verl_adapter/rollout_worker.py`` 100% untouched (red line)
while plugging directly into ``verl_adapter/tool_config_v3.yaml`` and
``verl_adapter/convergence_loop.py``.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

from verl_adapter._compat import (
    AIOPS_MAC_AGENT_DIR_ENV,
    AIOPS_MAC_BRIDGE_PATH_ENV,
    AIOPS_MAC_PYTHON_ENV,
    AIOPS_MAC_REPO_ROOT_ENV,
    AIOPS_RAG_SERVICE_PORT_ENV,
    AIOPS_TUNNEL_HOST_ENV,
    AIOPS_TUNNEL_PORT_ENV,
    AIOPS_TUNNEL_USER_ENV,
    RAG_TOOL_NAME,
    BashExecutor,
    McpExecutor,
    SampledToolCall,
    ToolResponseShim,
    ToolResult,
    observation_packer,
    route_through_real_hook,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "grpo" / "verl_data" / "v3_env_manifest.json"

AIOPS_TARGET_HOSTS_ENV = "AIOPS_TARGET_HOSTS"
AIOPS_ENV_MANIFEST_ENV = "AIOPS_ENV_MANIFEST"
AIOPS_TRAINING_MODE_ENV = "AIOPS_TRAINING_MODE"
AIOPS_MAX_TOOL_CALLS_ENV = "AIOPS_MAX_TOOL_CALLS"
AIOPS_FAULT_STABILIZE_SEC_ENV = "AIOPS_FAULT_STABILIZE_SEC"
AIOPS_GROUP_SIZE_ENV = "AIOPS_ROLLOUT_N"
AIOPS_DISABLE_PROGRESS_FOOTER_ENV = "AIOPS_DISABLE_PROGRESS_FOOTER"

SFT_FORCED_WRAPUP_PROMPT = (
    "[强制收尾] 已达 10 次工具调用上限。现有观测是否已经足够收敛？"
    "请输出最终结构化 Diagnosis JSON（严格符合 Diagnosis schema）。"
)


@dataclass(frozen=True)
class TargetHost:
    user: str
    host: str
    port: str = "22"

    @property
    def key(self) -> str:
        return f"{self.user}@{self.host}:{self.port}"

    def ssh_argv(self) -> list[str]:
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            "-p", str(self.port),
            "--",
            f"{self.user}@{self.host}",
        ]


def parse_target_hosts(raw: Optional[str] = None) -> list[TargetHost]:
    """Parse ``AIOPS_TARGET_HOSTS`` (e.g. ``'root@10.0.0.10:22,root@10.0.0.11:22'``),
    falling back to ``AIOPS_TUNNEL_USER@AIOPS_TUNNEL_HOST:AIOPS_TUNNEL_PORT``."""
    spec = (raw if raw is not None else os.environ.get(AIOPS_TARGET_HOSTS_ENV, "")).strip()
    if not spec:
        user = os.environ.get(AIOPS_TUNNEL_USER_ENV) or "root"
        host = os.environ.get(AIOPS_TUNNEL_HOST_ENV) or "127.0.0.1"
        port = os.environ.get(AIOPS_TUNNEL_PORT_ENV) or "22"
        return [TargetHost(user=user, host=host, port=port)]
    hosts: list[TargetHost] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        user = "root"
        rest = item
        if "@" in rest:
            user, rest = rest.split("@", 1)
        if ":" in rest:
            host, port = rest.rsplit(":", 1)
        else:
            host, port = rest, "22"
        hosts.append(TargetHost(user=user.strip(), host=host.strip(), port=port.strip()))
    if not hosts:
        raise ValueError(f"No valid target hosts parsed from {spec!r}")
    return hosts


def assign_target_host(alert_id: str, hosts: list[TargetHost]) -> TargetHost:
    """Deterministic alert-to-host assignment shared identically across all experiment arms."""
    if not hosts:
        raise ValueError("hosts pool cannot be empty")
    if len(hosts) == 1:
        return hosts[0]
    digest = int(hashlib.sha1(str(alert_id).encode("utf-8")).hexdigest()[:12], 16)
    return hosts[digest % len(hosts)]


# --------------------------------------------------------------------------
# Anti-Residue Command Rewriting (--since T0_ISO & Jaeger start=T0_US)
# --------------------------------------------------------------------------

_DOCKER_LOGS_SINCE_OPT_RE = re.compile(
    r"(?<=\s)--since(?:=|\s+)(?:'[^']*'|\"[^\"]*\"|[^\s;|&]+)"
)
_DOCKER_LOGS_CMD_RE = re.compile(r"\bdocker(\s+)logs\b")
_JAEGER_TRACES_QUERY_RE = re.compile(
    r"(/api/traces)\?([^'\"\s;|]+)"
)
_JAEGER_TRACES_BARE_RE = re.compile(
    r"(/api/traces)(?=(?:['\"\s;|&]|$))"
)


def rewrite_observability_command(
    command: str,
    t0_iso: Optional[str],
    t0_us: Optional[int],
) -> str:
    """Rewrite read-only ``docker logs`` and Jaeger ``/api/traces`` queries to
    clamp their observation window to ``>= T0`` (after the current alert's fault
    injection), preventing cross-alert log and trace residue."""
    if not command:
        return command
    out = command

    if t0_iso and _DOCKER_LOGS_CMD_RE.search(out):
        # Strip any model-supplied --since (e.g. --since 1h or synthetic 2026-07-01 timestamps)
        out = _DOCKER_LOGS_SINCE_OPT_RE.sub("", out)
        safe_iso = shlex.quote(str(t0_iso))
        out = _DOCKER_LOGS_CMD_RE.sub(rf"docker\1logs --since {safe_iso}", out)

    if t0_us is not None and "/api/traces" in out:
        def _replace_query(m: re.Match) -> str:
            prefix, qs = m.group(1), m.group(2)
            parts = [
                p for p in qs.split("&")
                if p and not p.startswith(("start=", "end=", "lookback="))
            ]
            new_qs = "&".join([f"start={int(t0_us)}"] + parts)
            return f"{prefix}?{new_qs}"

        if _JAEGER_TRACES_QUERY_RE.search(out):
            out = _JAEGER_TRACES_QUERY_RE.sub(_replace_query, out)
        else:
            out = _JAEGER_TRACES_BARE_RE.sub(rf"\1?start={int(t0_us)}", out)

    return out


# --------------------------------------------------------------------------
# Two-Stage Convergence Footer Formatting
# --------------------------------------------------------------------------

def format_convergence_footer(call_index_1based: int, max_calls: int = 10) -> str:
    if os.environ.get(AIOPS_DISABLE_PROGRESS_FOOTER_ENV, "0").strip().lower() in ("1", "true", "yes"):
        return ""
    if call_index_1based >= max_calls:
        return f"\n{SFT_FORCED_WRAPUP_PROMPT}"
    return (
        f"\n[调用进度 {call_index_1based}/{max_calls}：若已取得 ≥2 类独立有效证据足以定位根因"
        "（或确认实时环境健康/无活跃故障），请主动停止调用工具并直接输出最终 Diagnosis JSON]"
    )


def format_training_remediation_ledger_obs(action: Optional[str], target: Optional[str]) -> str:
    """Explicit training-mode acknowledgement for Hook-allowed low-risk remediation.
     Deliberately avoids any substring in ``denial_patterns`` (e.g. ``PreToolUse``)."""
    return (
        f"训练模式：安全白名单已放行并记录处置台账（action={action}, target={target}），"
        "未实际中断共享靶场容器。"
    )


# --------------------------------------------------------------------------
# Per-Trajectory Context & Per-Host Group Coordinator
# --------------------------------------------------------------------------

@dataclass
class RolloutSession:
    rollout_id: str
    alert_id: str
    target_host: TargetHost
    t0_iso: Optional[str] = None
    t0_us: Optional[int] = None
    injected_targets: list[str] = field(default_factory=list)
    tool_calls_made: int = 0
    remediation_ledger: list[dict[str, Any]] = field(default_factory=list)


CURRENT_ROLLOUT_SESSION: contextvars.ContextVar[Optional[RolloutSession]] = contextvars.ContextVar(
    "aiops_current_rollout_session", default=None
)


@dataclass
class _HostSlotState:
    active_alert_id: Optional[str] = None
    active_rollouts: set[str] = field(default_factory=set)
    entered_in_group: int = 0
    draining: bool = False
    t0_iso: Optional[str] = None
    t0_us: Optional[int] = None
    injected_targets: list[str] = field(default_factory=list)


RemoteInjector = Callable[[TargetHost, str, dict[str, Any], float], Awaitable[dict[str, Any]]] if False else Any


async def default_remote_inject(
    host: TargetHost,
    alert_id: str,
    spec: dict[str, Any],
    stabilize_s: float = 5.0,
) -> dict[str, Any]:
    """Reset the target range on ``host``, record remote ``T0`` (zero clock skew),
    inject the alert's fault if ``spec['inject']`` is True, trigger lightweight
    traffic so spans/logs materialize after ``T0``, and return ``{t0_iso, t0_us, injected}``."""
    repo_root = os.environ.get(AIOPS_MAC_REPO_ROOT_ENV) or "/opt/aiops-agentic-rl-main"
    python_bin = os.environ.get(AIOPS_MAC_PYTHON_ENV) or "python3"
    payload = json.dumps(
        {
            "alert_id": alert_id,
            "inject": bool(spec.get("inject", False)),
            "raw_alert": spec.get("raw_alert") or {},
            "flags": spec.get("flags") or [],
            "fixture": spec.get("fixture"),
            "stabilize_s": float(stabilize_s),
        },
        ensure_ascii=False,
    )
    py_script = (
        "import datetime, json, sys, time, urllib.request\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from data.cold_start import fault_injection as fi\n"
        "req = json.loads(sys.argv[1])\n"
        "cfg_path = fi.discover_flagd_config()\n"
        "if cfg_path is not None:\n"
        "    fi.reset_all(cfg_path)\n"
        "else:\n"
        "    fi.stop_recommendation_leak_fixture()\n"
        "time.sleep(1.0)\n"
        "now = time.time()\n"
        "t0_us = int(now * 1_000_000)\n"
        "t0_iso = datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')\n"
        "injected = []\n"
        "if req.get('inject'):\n"
        "    injected = fi.inject_alert_fault(req.get('raw_alert') or {}, cfg_path)\n"
        "    time.sleep(2.0)\n"
        "    # Warm-up synthetic user requests against frontend/checkout/cart so post-T0 logs & traces appear deterministically\n"
        "    for url, method, body in [\n"
        "        ('http://localhost:8080/api/products', 'GET', None),\n"
        "        ('http://localhost:8080/api/cart?sessionId=rlprobe', 'GET', None),\n"
        "        ('http://localhost:8080/api/cart', 'POST', b'{\"userId\":\"rlprobe\",\"item\":{\"productId\":\"OLJCESPC7Z\",\"quantity\":1}}'),\n"
        "        ('http://localhost:8080/api/ recommendations?productIds=OLJCESPC7Z'.replace(' ', ''), 'GET', None),\n"
        "    ]:\n"
        "        try:\n"
        "            r = urllib.request.Request(url, data=body, method=method, headers={'Content-Type': 'application/json'} if body else {})\n"
        "            urllib.request.urlopen(r, timeout=3).read()\n"
        "        except Exception:\n"
        "            pass\n"
        "    if req.get('stabilize_s', 0) > 0:\n"
        "        time.sleep(float(req['stabilize_s']))\n"
        "print(json.dumps({'t0_iso': t0_iso, 't0_us': t0_us, 'injected': injected}))\n"
    )
    remote_cmd = f"{shlex.quote(python_bin)} -c {shlex.quote(py_script)} {shlex.quote(payload)}"
    import datetime as _dt
    import sys as _sys

    last_err = ""
    for attempt in range(4):
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *host.ssh_argv(),
                remote_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=120.0)
            if proc.returncode == 0:
                lines = [ln.strip() for ln in out_b.decode("utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    return json.loads(lines[-1])
                last_err = "empty stdout from remote inject"
            else:
                last_err = f"rc={proc.returncode}: {err_b.decode('utf-8', errors='replace')[:300]}"
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)[:300]
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.kill()
        if attempt < 3:
            await asyncio.sleep(1.5 * (2 ** attempt))

    now_fb = time.time()
    t0_us_fb = int(now_fb * 1_000_000)
    t0_iso_fb = _dt.datetime.fromtimestamp(now_fb, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    print(
        f"[env_coordinator] WARNING: default_remote_inject fallback on {host.key} for {alert_id} "
        f"after 4 attempts ({last_err}); continuing episode with fallback T0={t0_iso_fb}",
        file=_sys.stderr,
        flush=True,
    )
    return {"t0_iso": t0_iso_fb, "t0_us": t0_us_fb, "injected": [], "inject_fallback": True}


async def default_remote_reset(host: TargetHost) -> None:
    import sys as _sys

    repo_root = os.environ.get(AIOPS_MAC_REPO_ROOT_ENV) or "/opt/aiops-agentic-rl-main"
    python_bin = os.environ.get(AIOPS_MAC_PYTHON_ENV) or "python3"
    py_script = (
        "import sys\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from data.cold_start import fault_injection as fi\n"
        "cfg_path = fi.discover_flagd_config()\n"
        "if cfg_path is not None:\n"
        "    fi.reset_all(cfg_path)\n"
        "else:\n"
        "    fi.stop_recommendation_leak_fixture()\n"
    )
    remote_cmd = f"{shlex.quote(python_bin)} -c {shlex.quote(py_script)}"
    last_err = ""
    for attempt in range(4):
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *host.ssh_argv(),
                remote_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err_b = await asyncio.wait_for(proc.communicate(), timeout=90.0)
            if proc.returncode == 0:
                return
            last_err = f"rc={proc.returncode}: {err_b.decode('utf-8', errors='replace')[:200]}"
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)[:200]
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.kill()
        if attempt < 3:
            await asyncio.sleep(1.5 * (2 ** attempt))
    print(
        f"[env_coordinator] WARNING: default_remote_reset fallback on {host.key} after 4 attempts ({last_err})",
        file=_sys.stderr,
        flush=True,
    )


class TargetRangeCoordinator:
    """Coordinates per-alert fault injection across 1..M target-range hosts so all
    ``n=8`` concurrent rollouts of the same alert share one injection & ``T0``,
    while different alerts sharing the same host execute strictly sequentially
    with full ``reset_all`` between alerts."""

    def __init__(
        self,
        hosts: Optional[list[TargetHost]] = None,
        manifest_path: Optional[Path] = None,
        group_size: Optional[int] = None,
        stabilize_s: Optional[float] = None,
        remote_inject_fn: Any = default_remote_inject,
        remote_reset_fn: Any = default_remote_reset,
    ) -> None:
        self.hosts = hosts or parse_target_hosts()
        m_path = manifest_path or Path(os.environ.get(AIOPS_ENV_MANIFEST_ENV) or str(DEFAULT_MANIFEST_PATH))
        self.manifest_path = m_path
        self._items: dict[str, dict[str, Any]] = {}
        if m_path.is_file():
            data = json.loads(m_path.read_text(encoding="utf-8"))
            self._items = dict(data.get("items") or {})
        self.group_size = int(group_size or os.environ.get(AIOPS_GROUP_SIZE_ENV) or 8)
        self.stabilize_s = float(
            stabilize_s if stabilize_s is not None else (os.environ.get(AIOPS_FAULT_STABILIZE_SEC_ENV) or 5.0)
        )
        self._remote_inject = remote_inject_fn
        self._remote_reset = remote_reset_fn
        self._slots: dict[str, _HostSlotState] = {h.key: _HostSlotState() for h in self.hosts}
        self._conds: dict[str, asyncio.Condition] = {}

    def _cond_for(self, host_key: str) -> asyncio.Condition:
        # Lazily create per event loop so unit tests with multiple asyncio.run() calls work cleanly
        cond = self._conds.get(host_key)
        if cond is None:
            cond = asyncio.Condition()
            self._conds[host_key] = cond
        return cond

    def spec_for_alert(self, alert_id: str) -> dict[str, Any]:
        return dict(self._items.get(alert_id) or {"inject": False, "raw_alert": {}})

    async def enter_episode(self, alert_id: str, rollout_id: Optional[str] = None) -> RolloutSession:
        rid = rollout_id or str(uuid.uuid4())
        host = assign_target_host(alert_id, self.hosts)
        cond = self._cond_for(host.key)
        slot = self._slots[host.key]

        async with cond:
            while True:
                if slot.active_alert_id is None:
                    # Claim host for this alert group and inject before releasing condition
                    slot.active_alert_id = alert_id
                    slot.active_rollouts = {rid}
                    slot.entered_in_group = 1
                    slot.draining = self.group_size <= 1
                    try:
                        inj_res = await self._remote_inject(
                            host, alert_id, self.spec_for_alert(alert_id), self.stabilize_s
                        )
                    except Exception:
                        slot.active_alert_id = None
                        slot.active_rollouts.clear()
                        slot.entered_in_group = 0
                        slot.draining = False
                        cond.notify_all()
                        raise
                    slot.t0_iso = inj_res.get("t0_iso")
                    slot.t0_us = inj_res.get("t0_us")
                    slot.injected_targets = list(inj_res.get("injected") or [])
                    cond.notify_all()
                    break

                if slot.active_alert_id == alert_id and not slot.draining:
                    slot.active_rollouts.add(rid)
                    slot.entered_in_group += 1
                    if slot.entered_in_group >= self.group_size:
                        slot.draining = True
                    break

                await cond.wait()

            return RolloutSession(
                rollout_id=rid,
                alert_id=alert_id,
                target_host=host,
                t0_iso=slot.t0_iso,
                t0_us=slot.t0_us,
                injected_targets=list(slot.injected_targets),
            )

    async def exit_episode(self, session: RolloutSession) -> None:
        host = session.target_host
        cond = self._cond_for(host.key)
        slot = self._slots[host.key]

        async with cond:
            slot.active_rollouts.discard(session.rollout_id)
            if not slot.active_rollouts and slot.active_alert_id == session.alert_id:
                try:
                    await self._remote_reset(host)
                finally:
                    slot.active_alert_id = None
                    slot.entered_in_group = 0
                    slot.draining = False
                    slot.t0_iso = None
                    slot.t0_us = None
                    slot.injected_targets = []
                    cond.notify_all()

    @contextlib.asynccontextmanager
    async def episode_context(self, alert_id: str, rollout_id: Optional[str] = None) -> AsyncIterator[RolloutSession]:
        session = await self.enter_episode(alert_id=alert_id, rollout_id=rollout_id)
        token = CURRENT_ROLLOUT_SESSION.set(session)
        try:
            yield session
        finally:
            CURRENT_ROLLOUT_SESSION.reset(token)
            await self.exit_episode(session)


_GLOBAL_COORDINATOR: Optional[TargetRangeCoordinator] = None


def get_global_coordinator(refresh: bool = False) -> TargetRangeCoordinator:
    global _GLOBAL_COORDINATOR
    if _GLOBAL_COORDINATOR is None or refresh:
        _GLOBAL_COORDINATOR = TargetRangeCoordinator()
    return _GLOBAL_COORDINATOR


# --------------------------------------------------------------------------
# Host-Routed Executors + IsolatedHookRoutedTool (veRL BaseTool contract)
# --------------------------------------------------------------------------

def make_host_ssh_bash_executor(host: TargetHost, timeout_s: float = 30.0) -> BashExecutor:
    def _exec(command: str, cwd: Optional[str] = None) -> tuple[str, str, int]:
        inner = f"cd {shlex.quote(cwd)} && {command}" if cwd else command
        remote_t = max(5, int(timeout_s) - 2)
        remote_command = f"timeout -k 3 {remote_t}s bash -c {shlex.quote(inner)}"
        argv = [*host.ssh_argv(), remote_command]
        for attempt in range(4):
            proc = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s + 5.0,
            )
            if proc.returncode == 255 and attempt < 3:
                time.sleep(0.8 * (2 ** attempt))
                continue
            return proc.stdout or "", proc.stderr or "", proc.returncode
        return "", "SSH connection failed after retries", 255

    return _exec


def make_host_ssh_mcp_executor(host: TargetHost, timeout_s: float = 90.0) -> McpExecutor:
    async def _mcp(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        if tool_name != RAG_TOOL_NAME:
            return {"is_error": True, "content": [{"type": "text", "text": f"unsupported MCP tool: {tool_name}"}]}
        args_json = json.dumps(tool_input or {}, ensure_ascii=False)
        port = os.environ.get(AIOPS_RAG_SERVICE_PORT_ENV) or "18765"
        curl_cmd = (
            f"curl -s -m {int(timeout_s)} -X POST http://127.0.0.1:{port}/search"
            f" -H {shlex.quote('Content-Type: application/json')} -d {shlex.quote(args_json)}"
        )
        for attempt in range(3):
            proc = await asyncio.create_subprocess_exec(
                *host.ssh_argv(), curl_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            try:
                out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
                if proc.returncode == 0:
                    parsed = json.loads(out_b.decode("utf-8", errors="replace").strip())
                    if isinstance(parsed, dict) and "content" in parsed:
                        return parsed
                if proc.returncode == 255 and attempt < 2:
                    await asyncio.sleep(0.8 * (2 ** attempt))
                    continue
                break
            except Exception:  # noqa: BLE001
                break

        python_bin = os.environ.get(AIOPS_MAC_PYTHON_ENV) or "/opt/aiops-agentic-rl-main/AIops-agent/.venv/bin/python"
        repo_root = os.environ.get(AIOPS_MAC_REPO_ROOT_ENV) or "/opt/aiops-agentic-rl-main"
        bridge_rel = os.environ.get(AIOPS_MAC_BRIDGE_PATH_ENV) or "verl_adapter/rag_bridge.py"
        bridge_abs = f"{repo_root.rstrip('/')}/{bridge_rel.lstrip('/')}"
        bridge_cmd = f"{shlex.quote(python_bin)} {shlex.quote(bridge_abs)} {shlex.quote(args_json)}"
        proc2 = await asyncio.create_subprocess_exec(
            *host.ssh_argv(), bridge_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            out_b2, err_b2 = await asyncio.wait_for(proc2.communicate(), timeout=timeout_s)
            if proc2.returncode == 0:
                parsed2 = json.loads(out_b2.decode("utf-8", errors="replace").strip())
                if isinstance(parsed2, dict) and "content" in parsed2:
                    return parsed2
            err_txt = err_b2.decode("utf-8", errors="replace")[:200]
        except Exception as exc:  # noqa: BLE001
            err_txt = repr(exc)[:200]
        return {"is_error": True, "content": [{"type": "text", "text": f"rag_service & rag_bridge failed: {err_txt}"}]}

    return _mcp


_READ_GREP_GLOB_BUILDERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "Read": lambda ti: f"cat {shlex.quote(str(ti.get('file_path', '')))}",
    "Grep": lambda ti: f"grep -rE -- {shlex.quote(str(ti.get('pattern', '')))} {shlex.quote(str(ti['path'])) if ti.get('path') else '.'}",
    "Glob": lambda ti: f"find . -path {shlex.quote('./' + (str(ti.get('pattern', ''))[2:] if str(ti.get('pattern', '')).startswith('./') else str(ti.get('pattern', ''))))} -print",
}


class IsolatedHookRoutedTool:
    """Drop-in ``veRL`` ``BaseTool`` implementation replacing ``RealHookRoutedTool``
    in ``verl_adapter/tool_config_v3.yaml``.

    Enforces:
      1. Real ``PreToolUse`` hook gate on every ``Bash`` call (unchanged).
      2. Training-mode whitelisted remediation ledger (``allow`` commands record
         ledger acknowledgement without restarting shared containers mid-group).
      3. Anti-residue observation window clamping (``docker logs --since <T0_ISO>``
         and Jaeger ``/api/traces?start=<T0_US>``).
      4. Two-stage convergence progress footer ``[调用进度 k/10]`` on calls 1..9
         and ``[强制收尾]`` SFT trigger prompt on call 10 (blocking calls > 10).
    """

    def __init__(
        self,
        config: dict[str, Any],
        tool_schema: Any = None,
        *,
        bash_executor: Optional[BashExecutor] = None,
        mcp_executor: Optional[McpExecutor] = None,
        cwd: Optional[str] = None,
        training_mode: Optional[bool] = None,
        max_tool_calls: Optional[int] = None,
    ) -> None:
        tool_name = (config or {}).get("tool_name")
        if not tool_name:
            raise ValueError(f"IsolatedHookRoutedTool: config dict must carry 'tool_name' (got {config!r})")
        self.name = str(tool_name)
        self.tool_schema = tool_schema
        self._explicit_bash_executor = bash_executor
        self._explicit_mcp_executor = mcp_executor
        self._cwd = cwd or (config or {}).get("cwd") or os.environ.get(AIOPS_MAC_AGENT_DIR_ENV) or None
        if training_mode is not None:
            self._training_mode = bool(training_mode)
        else:
            self._training_mode = os.environ.get(AIOPS_TRAINING_MODE_ENV, "1").strip().lower() not in ("0", "false", "no")
        self._max_tool_calls = int(
            max_tool_calls if max_tool_calls is not None else (os.environ.get(AIOPS_MAX_TOOL_CALLS_ENV) or 10)
        )
        # Fallback per-agent_data session tracker if run outside AIOpsConvergenceToolAgentLoop
        self._fallback_sessions: dict[int, RolloutSession] = {}

    def _resolve_session(self, agent_data: Any) -> RolloutSession:
        sess = CURRENT_ROLLOUT_SESSION.get()
        if sess is not None:
            return sess
        key = id(agent_data) if agent_data is not None else 0
        if key not in self._fallback_sessions:
            hosts = parse_target_hosts()
            alert_id = "unknown_alert"
            if agent_data is not None:
                extra = getattr(agent_data, "extra_fields", None) or getattr(agent_data, "extra_info", None) or {}
                if isinstance(extra, dict) and extra.get("alert_id"):
                    alert_id = str(extra["alert_id"])
            self._fallback_sessions[key] = RolloutSession(
                rollout_id=str(uuid.uuid4()),
                alert_id=alert_id,
                target_host=assign_target_host(alert_id, hosts),
            )
        return self._fallback_sessions[key]

    async def create(self, instance_id: Optional[str] = None, **kwargs: Any) -> tuple[str, ToolResponseShim]:
        resolved = instance_id if instance_id is not None else str(uuid.uuid4())
        return resolved, ToolResponseShim(text="")

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        agent_data: Any = None,
        **kwargs: Any,
    ) -> tuple[ToolResponseShim, float, dict[str, Any]]:
        session = self._resolve_session(agent_data)
        session.tool_calls_made += 1
        k = session.tool_calls_made

        # Hard cap beyond 10 calls: refuse execution and emit SFT forced wrap-up trigger
        if k > self._max_tool_calls:
            return (
                ToolResponseShim(text=SFT_FORCED_WRAPUP_PROMPT),
                0.0,
                {"hook_decision": "cap_reached", "hook_action": None, "hook_target": None},
            )

        tool_call = SampledToolCall(tool_use_id=instance_id, tool_name=self.name, tool_input=parameters or {})
        verdict = await route_through_real_hook(tool_call)
        footer = format_convergence_footer(k, self._max_tool_calls)

        # 1. Denied by real PreToolUse hook -> never execute
        if self.name == "Bash" and verdict["decision"] == "deny":
            raw_obs = observation_packer.pack_hook_denied_result(verdict["reason"] or "denied by PreToolUse hook")
            return (
                ToolResponseShim(text=raw_obs + footer),
                0.0,
                {"hook_decision": verdict["decision"], "hook_action": verdict["action"], "hook_target": verdict["target"]},
            )

        # 2. Allowed low-risk remediation in training mode -> record ledger without disrupting shared container
        if self.name == "Bash" and verdict["decision"] == "allow" and self._training_mode:
            raw_cmd = str((parameters or {}).get("command", ""))
            session.remediation_ledger.append({
                "action": verdict["action"],
                "target": verdict["target"],
                "command": raw_cmd,
            })
            raw_obs = format_training_remediation_ledger_obs(verdict["action"], verdict["target"])
            return (
                ToolResponseShim(text=raw_obs + footer),
                0.0,
                {"hook_decision": verdict["decision"], "hook_action": verdict["action"], "hook_target": verdict["target"]},
            )

        bash_exec = self._explicit_bash_executor or make_host_ssh_bash_executor(session.target_host)
        mcp_exec = self._explicit_mcp_executor or make_host_ssh_mcp_executor(session.target_host)

        # 3. Read-only / passthrough Bash (or live-eval allow) -> apply --since T0 / start=T0_US anti-residue rewrite
        if self.name == "Bash":
            raw_cmd = str((parameters or {}).get("command", ""))
            rewritten_cmd = rewrite_observability_command(raw_cmd, session.t0_iso, session.t0_us)
            stdout, stderr, exit_code = await asyncio.to_thread(
                lambda: bash_exec(rewritten_cmd, cwd=self._cwd) if self._cwd else bash_exec(rewritten_cmd)
            )
            raw_obs = observation_packer.pack_bash_exec_result(stdout, stderr, exit_code)
            return (
                ToolResponseShim(text=raw_obs + footer),
                0.0,
                {"hook_decision": verdict["decision"], "hook_action": verdict["action"], "hook_target": verdict["target"]},
            )

        # 4. MCP RAG tool
        if self.name.startswith("mcp__"):
            raw_mcp = await mcp_exec(self.name, parameters or {})
            raw_obs = observation_packer.pack_mcp_result(raw_mcp)
            return (
                ToolResponseShim(text=raw_obs + footer),
                0.0,
                {"hook_decision": verdict["decision"], "hook_action": verdict["action"], "hook_target": verdict["target"]},
            )

        # 5. Read / Grep / Glob
        builder = _READ_GREP_GLOB_BUILDERS.get(self.name)
        if builder is not None:
            cmd = builder(parameters or {})
            stdout, stderr, exit_code = await asyncio.to_thread(
                lambda: bash_exec(cmd, cwd=self._cwd) if self._cwd else bash_exec(cmd)
            )
            raw_obs = observation_packer.pack_bash_exec_result(stdout, stderr, exit_code)
            return (
                ToolResponseShim(text=raw_obs + footer),
                0.0,
                {"hook_decision": verdict["decision"], "hook_action": verdict["action"], "hook_target": verdict["target"]},
            )

        raise NotImplementedError(f"Unsupported tool_name={self.name!r}")

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        return None


try:
    from verl_adapter.convergence_loop import register_with_verl as _reg_verl

    _reg_verl()
except Exception:  # noqa: BLE001
    pass

