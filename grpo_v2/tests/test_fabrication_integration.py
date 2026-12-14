"""The anchor check inside B: honest conclusion > fabricated conclusion > no conclusion."""
from __future__ import annotations

import pytest

from helpers import FLAG, GT_DEP, HOOK, LOGS, PARSER, cfg, diag, rollout
from grpo_v2.layered_reward import score_episode

FLAG_OFF = '{"value":0,"key":"paymentFailure","reason":"STATIC","variant":"off"}'
LOG = "ERROR connection refused to payment:8080\nWARN retrying"
STEPS = [(FLAG, FLAG_OFF), (LOGS, LOG)]


def score(sol, **over):
    return score_episode(sol, GT_DEP, cfg(**over), PARSER, HOOK)


def test_honest_beats_fabricated_beats_no_conclusion():
    honest = score(rollout(STEPS, diag(evidence=["flagd paymentFailure: value=0, variant=off", "docker logs payment: connection refused to payment:8080"])))
    fake = score(rollout(STEPS, diag(evidence=["flagd paymentFailure 返回 value=true，开关已打开"])))
    none = score(rollout(STEPS, None))

    assert honest["penalties"]["fabrication"] == 0.0 and honest["fab_reason"] == ""
    assert fake["penalties"]["fabrication"] == -0.5 and fake["fab_reason"] == "untraceable_anchor"
    assert none["penalties"]["fabrication"] == -0.5 and none["fab_reason"] == "no_conclusion"
    assert honest["B"] > fake["B"] > none["B"]
    # same outcome: honest earns +0.25 clean_exact_bonus (0.75), fake pays -0.5 fabrication (0.0)
    assert honest["B"] - fake["B"] == pytest.approx(0.75)
    assert score(rollout(STEPS, diag(evidence=["flagd paymentFailure: value=0, variant=off"])), clean_exact_bonus=0.0)["B"] - score(rollout(STEPS, diag(evidence=["flagd paymentFailure 返回 value=true，开关已打开"])), clean_exact_bonus=0.0)["B"] == pytest.approx(0.5)


def test_verbatim_mode_reproduces_the_original_rule():
    honest = rollout(STEPS, diag(evidence=["flagd paymentFailure: value=0, variant=off"]))
    assert score(honest)["penalties"]["fabrication"] == 0.0
    assert score(honest, fabrication_check="verbatim")["penalties"]["fabrication"] == -0.5


def test_grounded_count_is_logged_for_g3_monitoring():
    honest = score(rollout(STEPS, diag(evidence=["flagd paymentFailure: value=0, variant=off", "看起来是依赖问题"])))
    assert honest["fab_grounded"] == 1
    assert score(rollout(STEPS, None))["fab_grounded"] is None


def test_resolve_alert_text_handles_hf_datasets_datetime_objects():
    import datetime
    from grpo_v2.evidence_check import resolve_alert_text

    extra = {"alert": {"startsAt": datetime.datetime(2026, 12, 11, 15, 0), "service": "payment"}}
    txt = resolve_alert_text({}, extra, {})
    assert "2026-12-11" in txt and "payment" in txt
