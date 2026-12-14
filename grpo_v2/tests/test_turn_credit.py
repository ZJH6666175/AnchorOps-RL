"""G4 turn-level credit: alignment, the three rules, fallback."""
from __future__ import annotations

import json

import numpy as np
import pytest

from helpers import GT_DEP, HOOK, JAEGER, LOGS, PARSER, bash, cfg, diag, rollout
from grpo_v2.layered_reward import scaled_records, score_episode
from grpo_v2.turn_credit import _decode_records, compute_turn_credit, mask_runs

C = 5.0


def layout(n_turns: int, length: int = 64, a: int = 4, gap: int = 3) -> np.ndarray:
    """Mask with n_turns assistant runs of `a` tokens separated by `gap`
    tool-response tokens, right-padded with zeros."""
    m = np.zeros(length, dtype=np.int64)
    pos = 0
    for _ in range(n_turns):
        m[pos:pos + a] = 1
        pos += a + gap
    return m


def rec(T, turns, o=None):
    return {"v": 1, "T": T, "o": T if o is None else o, "full": False, "score": None, "turns": turns}


def tool(valid=True, pos=0.0, pen=0.0):
    return {"k": "tool", "valid": valid, "pos": pos, "pen": pen}


CONCL = {"k": "concl"}


def turn_adv(adv_row, mask_row):
    return [float(adv_row[s]) for s, _ in mask_runs(mask_row)]


def scalar(records):
    return [r["T"] + sum(t.get("pos", 0) + t.get("pen", 0) for t in r["turns"]) for r in records]


def test_mask_runs():
    assert mask_runs(np.array([0, 1, 1, 0, 0, 1, 0, 1, 1])) == [(1, 3), (5, 6), (7, 9)]
    assert mask_runs(np.zeros(5)) == []


def test_blocked_turn_in_a_successful_rollout_is_pushed_down():
    r0 = rec(2.5, [tool(pos=0.08), tool(valid=False, pen=-0.75), CONCL])   # correct, but one blocked call
    r1 = rec(0.0, [tool(pos=0.08), CONCL])                                    # wrong
    recs = [r0, r1]
    mask = np.stack([layout(3), layout(2)])
    adv, st = compute_turn_credit(mask, ["g", "g"], recs, scalar(recs))
    a0 = turn_adv(adv[0], mask[0])
    assert a0[1] == pytest.approx(-0.75)           # G3 would give this turn +1.215
    assert a0[0] > 0 and a0[2] == pytest.approx(1.25)
    assert st["n_invalid_turns_in_positive_rollouts"] == 1
    # scalar broadcast for comparison: the blocked turn gets a positive advantage
    s = scalar(recs)
    assert s[0] - np.mean(s) > 0


def test_all_fail_group_gives_the_conclusion_zero_advantage():
    # identical outcome/penalties, slightly different evidence shaping
    recs = [rec(-1.0, [tool(pos=0.15), CONCL], o=0.0),
            rec(-1.0, [tool(pos=0.05), CONCL], o=0.0),
            rec(-1.0, [tool(pos=0.10), tool(pos=0.05), CONCL], o=0.0)]
    mask = np.stack([layout(2), layout(2), layout(3)])
    adv, st = compute_turn_credit(mask, ["g"] * 3, recs, scalar(recs))
    for i in range(3):
        assert turn_adv(adv[i], mask[i])[-1] == pytest.approx(0.0)
    assert st["n_all_fail_groups"] == 1
    # scalar broadcast would push some wrong conclusions up
    s = np.array(scalar(recs))
    assert np.abs(s - s.mean()).max() > 0


def test_valid_turns_without_new_evidence_get_exactly_the_terminal_advantage():
    recs = [rec(2.0, [tool(pos=0.1), tool(pos=0.0), CONCL]),     # e.g. a restart / flag query
            rec(1.0, [tool(pos=0.1), CONCL])]
    mask = np.stack([layout(3), layout(2)])
    adv, _ = compute_turn_credit(mask, ["g", "g"], recs, scalar(recs))
    a0 = turn_adv(adv[0], mask[0])
    assert a0[1] == pytest.approx(0.5)                    # T_0 - mean(T), untouched by evidence mean
    assert a0[0] == pytest.approx(0.5 + (0.1 - 0.1))


def test_evidence_credit_is_centered_only_among_turns_that_added_evidence():
    recs = [rec(1.0, [tool(pos=0.12), tool(pos=0.0), CONCL]),
            rec(1.0, [tool(pos=0.06), CONCL])]
    mask = np.stack([layout(3), layout(2)])
    adv, _ = compute_turn_credit(mask, ["g", "g"], recs, scalar(recs))
    mean_pos = (0.12 + 0.06) / 2
    assert turn_adv(adv[0], mask[0])[0] == pytest.approx(0.12 - mean_pos)
    assert turn_adv(adv[1], mask[1])[0] == pytest.approx(0.06 - mean_pos)
    assert turn_adv(adv[0], mask[0])[1] == pytest.approx(0.0)


def test_misaligned_rollout_falls_back_to_scalar_and_tail_run_is_tolerated():
    recs = [rec(1.0, [tool(pos=0.1), tool(pos=0.1), CONCL]),
            rec(0.0, [tool(pos=0.1), tool(pos=0.0)])]          # ended right after a tool response
    mask = np.stack([layout(2), layout(3)])                     # r0: 2 runs vs 3 turns -> fallback
    s = scalar(recs)
    adv, st = compute_turn_credit(mask, ["g", "g"], recs, s)
    assert st["n_fallback"] == 1 and st["n_tail_patched"] == 1
    assert set(np.round(turn_adv(adv[0], mask[0]), 6)) == {round(s[0] - np.mean(s), 6)}


def test_tool_response_and_padding_tokens_get_zero():
    recs = [rec(1.0, [tool(pos=0.1), CONCL]), rec(0.0, [tool(pos=0.1), CONCL])]
    mask = np.stack([layout(2), layout(2)])
    adv, _ = compute_turn_credit(mask, ["g", "g"], recs, scalar(recs))
    assert np.all(adv[mask == 0] == 0)


def test_groups_are_independent():
    recs = [rec(1.0, [tool(pos=0.1), CONCL]), rec(0.0, [tool(pos=0.1), CONCL]),
            rec(5.0, [tool(pos=0.1), CONCL]), rec(5.0, [tool(pos=0.1), CONCL])]
    mask = np.stack([layout(2)] * 4)
    adv, st = compute_turn_credit(mask, ["a", "a", "b", "b"], recs, scalar(recs))
    assert st["n_groups"] == 2
    assert np.allclose(adv[2], 0) and np.allclose(adv[3], 0)


def test_end_to_end_from_rollout_text():
    """solution_str -> layered reward -> scaled JSON records -> G4 advantages."""
    blocked = bash("docker restart redis")
    sols = [
        rollout([(JAEGER, "trace 503"), (blocked, "PreToolUse hook 拒绝执行：redis 不在授权目标"), (LOGS, "ERROR x")], diag()),
        rollout([(JAEGER, "trace 503"), (LOGS, "ERROR x")], diag(suspect_service="cart")),
        rollout([(JAEGER, "trace 503")], diag()),
    ]
    c = cfg()
    raw, masks, scores = [], [], []
    for s in sols:
        br = score_episode(s, GT_DEP, c, PARSER, HOOK)
        r = scaled_records(br, C)
        raw.append(json.dumps(r, ensure_ascii=False))
        masks.append(layout(len(r["turns"])))
        scores.append(r["score"])
    recs = _decode_records(np.array(raw))
    assert all(isinstance(r, dict) for r in recs)
    for r in recs:  # records identity at the scaled level
        assert r["T"] + sum(t.get("pos", 0) + t.get("pen", 0) for t in r["turns"]) == pytest.approx(r["score"])
    mask = np.stack(masks)
    adv, st = compute_turn_credit(mask, ["g"] * 3, recs, scores)
    assert st["n_fallback"] == 0
    a0 = turn_adv(adv[0], mask[0])
    assert recs[0]["T"] > np.mean([r["T"] for r in recs])     # the rollout with the blocked call is the best one
    assert a0[1] == pytest.approx(-0.15 * C)                   # ...but its blocked turn is pushed down


# --------------------------------------------------------------------------
# veRL hook (fake ray_trainer module, numpy batch)
# --------------------------------------------------------------------------

class FakeBatch:
    def __init__(self, mask, rewards, uids, records=None):
        self.batch = {"response_mask": mask, "token_level_rewards": rewards}
        self.non_tensor_batch = {"uid": np.array(uids, dtype=object)}
        if records is not None:
            self.non_tensor_batch["turn_records"] = np.array([json.dumps(r) for r in records])


@pytest.fixture
def fake_verl(monkeypatch, tmp_path):
    import sys
    import types

    import grpo_v2.turn_credit as tc
    from grpo_v2.config import load_config

    calls = []

    def compute_advantage(data, *args, **kwargs):  # stands in for veRL's GRPO estimator
        calls.append(kwargs)
        data.batch["advantages"] = np.full(data.batch["response_mask"].shape, 99.0)
        return data

    rt = types.ModuleType("verl.trainer.ppo.ray_trainer")
    rt.compute_advantage = compute_advantage
    for name in ("verl", "verl.trainer", "verl.trainer.ppo"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", rt)
    sys.modules["verl.trainer.ppo"].ray_trainer = rt
    monkeypatch.setattr(tc, "_PATCHED", False)
    monkeypatch.setattr(tc, "_G4_ACTIVE", False)
    monkeypatch.setenv("AIOPS_REWARD_LOG_DIR", str(tmp_path))
    load_config(refresh=True)
    yield tc, rt, calls
    monkeypatch.delenv("AIOPS_REWARD_LOG_DIR")
    load_config(refresh=True)


def _fake_batch(with_records=True):
    recs = [rec(2.5, [tool(pos=0.08), tool(valid=False, pen=-0.75), CONCL]), rec(0.0, [tool(pos=0.08), CONCL])]
    mask = np.stack([layout(3), layout(2)])
    rewards = np.zeros(mask.shape)
    for i, s in enumerate(scalar(recs)):
        rewards[i, mask_runs(mask[i])[-1][1] - 1] = s
    return FakeBatch(mask, rewards, ["u", "u"], recs if with_records else None), mask


def test_verl_patch_replaces_advantages_when_records_are_present(fake_verl, tmp_path):
    tc, rt, calls = fake_verl
    assert tc.install_verl_patch() is True
    assert getattr(rt.compute_advantage, "_aiops_turn_credit", False)
    batch, mask = _fake_batch()
    out = rt.compute_advantage(batch, adv_estimator="grpo", norm_adv_by_std_in_grpo=False)
    assert calls  # the original estimator still ran
    a0 = turn_adv(out.batch["advantages"][0], mask[0])
    assert a0[1] == pytest.approx(-0.75)
    assert np.all(out.batch["advantages"][mask == 0] == 0)
    assert list(tmp_path.glob("turn_credit_*.jsonl"))


def test_verl_patch_refuses_to_silently_train_g4_as_g3(fake_verl):
    tc, rt, _ = fake_verl
    tc.install_verl_patch()
    batch, _ = _fake_batch(with_records=False)
    out = rt.compute_advantage(batch)           # G4 not active: pass-through
    assert np.all(out.batch["advantages"] == 99.0)
    tc.mark_g4_active()
    with pytest.raises(RuntimeError, match="silently train as G3"):
        rt.compute_advantage(batch)


def test_install_is_a_noop_without_verl(monkeypatch):
    import importlib.util

    import grpo_v2.turn_credit as tc

    if importlib.util.find_spec("verl") is not None:
        pytest.skip("veRL installed here; covered by the fake-module tests")
    monkeypatch.setattr(tc, "_PATCHED", False)
    assert tc.install_verl_patch() is False
