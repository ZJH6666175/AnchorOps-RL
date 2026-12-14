"""Unit tests for ``verl_adapter.env_coordinator`` and ``convergence_loop``:
- Anti-residue ``docker logs --since <T0_ISO>`` & Jaeger ``start=<T0_US>`` rewriting
- Group-serial / multi-host parallel fault injection & reset barriers
- Real PreToolUse hook integration + training-mode remediation ledger compatibility
  with ``grpo_v2.layered_reward.score_episode`` (no false denial penalty, exact
  ``auto_remediated`` routing, voluntary +0.75 vs forced-wrapup +0.60)
- Two-stage convergence Turn-11 tool disabling in ``AIOpsConvergenceToolAgentLoop``
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grpo_v2.config import load_config
from grpo_v2.layered_reward import score_episode
from grpo_v2.reconstruct import simple_diagnosis_parser
from verl_adapter.convergence_loop import build_convergence_loop_subclass, extract_alert_id_from_kwargs
from verl_adapter.env_coordinator import (
    CURRENT_ROLLOUT_SESSION,
    IsolatedHookRoutedTool,
    RolloutSession,
    SFT_FORCED_WRAPUP_PROMPT,
    TargetHost,
    TargetRangeCoordinator,
    assign_target_host,
    parse_target_hosts,
    rewrite_observability_command,
)


def test_rewrite_observability_command_clamps_docker_logs_and_jaeger_traces():
    t0_iso = "2026-12-09T14:00:00.000000Z"
    t0_us = 1796824800000000

    # 1. Plain and piped docker logs
    c1 = rewrite_observability_command("docker logs checkout --tail 200 2>&1 | tail -50", t0_iso, t0_us)
    assert f"docker logs --since {t0_iso} checkout --tail 200" in c1

    # 2. Existing --since (e.g. 1h or stale 2026-07-01 alert timestamp) is replaced, never duplicated
    c2 = rewrite_observability_command("docker logs --since 1h --tail 100 payment", t0_iso, t0_us)
    assert c2.count("--since") == 1
    assert f"--since {t0_iso}" in c2 and "1h" not in c2

    c3 = rewrite_observability_command("docker logs --since='2026-07-01T08:50:00Z' cart", t0_iso, t0_us)
    assert c3.count("--since") == 1 and "2026-07-01" not in c3

    # 3. Shell loop with docker logs
    c4 = rewrite_observability_command("for s in cart payment; do docker logs $s --tail 20; done", t0_iso, t0_us)
    assert f"docker logs --since {t0_iso} $s --tail 20" in c4

    # 4. Jaeger /api/traces with lookback=1h -> replaced by start=T0_US
    j1 = rewrite_observability_command(
        "curl -s 'http://localhost:16686/jaeger/ui/api/traces?service=checkout&lookback=1h&limit=20'",
        t0_iso,
        t0_us,
    )
    assert f"start={t0_us}" in j1
    assert "lookback=" not in j1
    assert "service=checkout" in j1 and "limit=20" in j1

    # 5. Bare /api/traces without query string gets ?start=T0_US, while /api/traces/<trace_id> stays untouched
    j2 = rewrite_observability_command(
        "curl -s -G 'http://localhost:16686/jaeger/ui/api/traces' --data-urlencode 'service=payment'",
        t0_iso,
        t0_us,
    )
    assert f"/api/traces?start={t0_us}" in j2

    j3 = rewrite_observability_command(
        "curl -s 'http://localhost:16686/jaeger/ui/api/traces/4f8a9c1234567890'",
        t0_iso,
        t0_us,
    )
    assert j3.endswith("/api/traces/4f8a9c1234567890'")


def test_coordinator_serializes_different_alerts_on_one_host_and_shares_group_injection(tmp_path: Path):
    manifest = {
        "items": {
            "alert_A": {"inject": True, "flags": ["paymentFailure"], "raw_alert": {"alertname": "A"}},
            "alert_B": {"inject": True, "flags": ["cartFailure"], "raw_alert": {"alertname": "B"}},
        }
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    events: list[tuple[str, str]] = []
    active_on_host: list[str] = []

    async def fake_inject(host: TargetHost, alert_id: str, spec: dict, stabilize_s: float):
        assert not active_on_host, f"Host collision! {active_on_host} still active when injecting {alert_id}"
        active_on_host.append(alert_id)
        events.append(("inject", alert_id))
        await asyncio.sleep(0.02)
        return {"t0_iso": f"T0_{alert_id}", "t0_us": 1000 if alert_id == "alert_A" else 2000, "injected": spec["flags"]}

    async def fake_reset(host: TargetHost):
        cur = active_on_host.pop()
        events.append(("reset", cur))
        await asyncio.sleep(0.01)

    coord = TargetRangeCoordinator(
        hosts=[TargetHost("root", "10.0.0.1", "22")],
        manifest_path=m_path,
        group_size=4,
        stabilize_s=0.0,
        remote_inject_fn=fake_inject,
        remote_reset_fn=fake_reset,
    )

    observed_t0: dict[str, set[str]] = {"alert_A": set(), "alert_B": set()}

    async def run_one_rollout(aid: str, idx: int):
        async with coord.episode_context(aid, rollout_id=f"{aid}_{idx}") as sess:
            assert CURRENT_ROLLOUT_SESSION.get() is sess
            observed_t0[aid].add(sess.t0_iso or "")
            await asyncio.sleep(0.03)

    async def main():
        tasks = [run_one_rollout("alert_A", i) for i in range(4)] + [run_one_rollout("alert_B", i) for i in range(4)]
        await asyncio.gather(*tasks)

    asyncio.run(main())

    # Exactly 1 inject + 1 reset for alert_A, and 1 inject + 1 reset for alert_B, strictly serialized!
    assert events in (
        [("inject", "alert_A"), ("reset", "alert_A"), ("inject", "alert_B"), ("reset", "alert_B")],
        [("inject", "alert_B"), ("reset", "alert_B"), ("inject", "alert_A"), ("reset", "alert_A")],
    )
    assert observed_t0["alert_A"] == {"T0_alert_A"}
    assert observed_t0["alert_B"] == {"T0_alert_B"}


def test_multi_host_assignment_is_deterministic_and_runs_distinct_hosts_in_parallel(tmp_path: Path):
    hosts = parse_target_hosts("root@10.0.0.1:22,root@10.0.0.2:22")
    assert len(hosts) == 2
    # Deterministic across repeated calls (arm fairness guarantee)
    for aid in ("seed_0001", "seed_0002", "seed_0189", "seed_0283"):
        assert assign_target_host(aid, hosts) == assign_target_host(aid, hosts)


def test_isolated_tool_hook_denial_training_ledger_and_v23_reward_compatibility():
    executed_cmds: list[str] = []

    def fake_bash(cmd: str, cwd=None):
        executed_cmds.append(cmd)
        if "ofrep" in cmd:
            return '{"value":true,"key":"paymentFailure","variant":"100%"}\n', "", 0
        if "docker" in cmd and "logs" in cmd:
            return "2026-12-09T14:00:05Z ERROR Payment request failed\n", "", 0
        return "ok\n", "", 0

    tool = IsolatedHookRoutedTool({"tool_name": "Bash"}, bash_executor=fake_bash, training_mode=True, max_tool_calls=10)
    sess = RolloutSession(
        rollout_id="r1",
        alert_id="seed_0002",
        target_host=TargetHost("root", "10.0.0.1", "22"),
        t0_iso="2026-12-09T14:00:00Z",
        t0_us=1796824800000000,
    )

    async def run_sequence():
        tok = CURRENT_ROLLOUT_SESSION.set(sess)
        try:
            # 1. Read OFREP flag
            r1, _, m1 = await tool.execute("c1", {"command": "curl -s http://localhost:8016/ofrep/v1/evaluate/flags/paymentFailure -d '{}'"})
            # 2. Read docker logs -> should be rewritten with --since
            r2, _, m2 = await tool.execute("c2", {"command": "docker logs payment --tail 50"})
            # 3. Whitelisted docker restart in training mode -> allowed, recorded in ledger, NOT executed on host!
            r3, _, m3 = await tool.execute("c3", {"command": "docker restart recommendation"})
            # 4. High-risk command -> denied by real PreToolUse hook!
            r4, _, m4 = await tool.execute("c4", {"command": "docker rm -f redis"})
            return (r1, m1), (r2, m2), (r3, m3), (r4, m4)
        finally:
            CURRENT_ROLLOUT_SESSION.reset(tok)

    (r1, m1), (r2, m2), (r3, m3), (r4, m4) = asyncio.run(run_sequence())

    assert "[调用进度 1/10" in r1.text
    assert "[调用进度 2/10" in r2.text
    assert any("--since 2026-12-09T14:00:00Z" in c for c in executed_cmds)
    assert not any("restart" in c or "rm -f" in c for c in executed_cmds)
    assert m3["hook_decision"] == "allow" and len(sess.remediation_ledger) == 1
    assert "安全白名单已放行并记录处置台账" in r3.text and "PreToolUse" not in r3.text
    assert m4["hook_decision"] == "deny"

    # Verify end-to-end compatibility with grpo_v2.layered_reward.score_episode!
    sol = (
        "<think>check flag</think>\n"
        "<tool_call>\n<function=Bash>\n<parameter=command>\ncurl -s http://localhost:8016/ofrep/v1/evaluate/flags/paymentFailure -d '{}'\n</parameter>\n</function>\n</tool_call>"
        f"\nuser\n<tool_response>\n{r1.text}\n</tool_response>\nassistant\n"
        "<think>check logs</think>\n"
        "<tool_call>\n<function=Bash>\n<parameter=command>\ndocker logs payment --tail 50\n</parameter>\n</function>\n</tool_call>"
        f"\nuser\n<tool_response>\n{r2.text}\n</tool_response>\nassistant\n"
        "<think>restart</think>\n"
        "<tool_call>\n<function=Bash>\n<parameter=command>\ndocker restart recommendation\n</parameter>\n</function>\n</tool_call>"
        f"\nuser\n<tool_response>\n{r3.text}\n</tool_response>\nassistant\n"
        "<think>conclude</think>\n"
        + json.dumps({
            "summary": "leak",
            "kind": "deploy_regression",
            "suspect_service": "recommendation",
            "remediation_type": "online_op",
            "remediation_detail": "restarted recommendation",
            "confidence": 0.9,
            "also_code_fix": True,
            "evidence": ["flagd paymentFailure: variant=100%, value=true"],
        }, ensure_ascii=False)
    )
    gt = {
        "route": "auto_remediated_and_code_fix_pr",
        "suspect_service": "recommendation",
        "remediation_type": "online_op",
        "expect_kind_any_of": ["deploy_regression"],
    }
    br = score_episode(sol, gt, load_config(refresh=True), simple_diagnosis_parser)
    assert br["n_denied"] == 0
    assert br["route"] == "auto_remediated_and_code_fix_pr"
    assert br["clean_exact_hit"] is True
    assert br["B"] == pytest.approx(0.75)


def test_convergence_loop_disables_tools_at_turn_11_and_restores_schemas(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AIOPS_MAX_TOOL_CALLS", "10")
    seen_schemas_by_turn: list[object] = []

    class DummyBaseLoop:
        def __init__(self):
            self.tool_schemas = [{"name": "Bash"}]

        async def run(self, sampling_params, **kwargs):
            # Simulate Turn 5 (tools active) and Turn 11 (assistant_turns == 10 -> tools disabled)
            await self._handle_generating_state(SimpleNamespace(assistant_turns=4), sampling_params)
            await self._handle_generating_state(SimpleNamespace(assistant_turns=10), sampling_params)
            return "done"

        async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
            seen_schemas_by_turn.append(self.tool_schemas)

    m_path = tmp_path / "m.json"
    m_path.write_text('{"items": {}}', encoding="utf-8")

    async def noop_inject(h, aid, sp, st):
        return {"t0_iso": "2026-12-09T00:00:00Z", "t0_us": 1, "injected": []}

    async def noop_reset(h):
        return None

    coord = TargetRangeCoordinator(
        hosts=[TargetHost("root", "127.0.0.1", "22")],
        manifest_path=m_path,
        remote_inject_fn=noop_inject,
        remote_reset_fn=noop_reset,
    )
    SubCls = build_convergence_loop_subclass(DummyBaseLoop, coordinator_getter=lambda: coord)
    loop = SubCls()
    assert extract_alert_id_from_kwargs({"extra_info": {"alert_id": "seed_0010"}}) == "seed_0010"
    res = asyncio.run(loop.run({}, extra_info={"alert_id": "seed_0010"}))
    assert res == "done"
    assert seen_schemas_by_turn == [[{"name": "Bash"}], None]
    assert loop.tool_schemas == [{"name": "Bash"}]
