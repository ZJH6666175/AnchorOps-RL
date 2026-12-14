"""Route inference that mirrors AIops-agent run.py, including its
degradation rules for code fixes the downstream code-fix agent cannot
verify.

Why this replaces ``verl_reward_adapter.infer_route_optimistic`` for G1/G3/G4
(G2 keeps the original): the optimistic table assumes every code fix is
verified, but the labels follow the real system. Of the 74 training labels
(data/clean/split/train joined with data/cold_start/ground_truth):

- 10 pure code_fix alerts on non-recommendation services are labelled
  ``feishu_fix_unverified``; the optimistic table can never produce that
  route, so their route reward is unreachable.
- 4 hybrid alerts (online_op + also_code_fix) on non-recommendation
  services are labelled ``auto_remediated``; the optimistic table returns
  ``auto_remediated_and_code_fix_pr`` when the model flags also_code_fix,
  so a model that honestly flags the code fix scores 0 while one that hides
  it scores 0.2.

The held_out split adds 2 more such labels (16/96 overall). The rule below
reproduces all 96 train + held_out labels for a correct diagnosis (unit test
``test_route_rule_reproduces_every_label_for_a_correct_diagnosis``). It does
not read the code-fix agent's actual result (design doc §7.2): it depends
only on the model's own output plus a static capability boundary
(``code_fix_supported_services`` in reward_config.json; verify it against
AIops-agent's code_fix agent on the training machine).
"""
from __future__ import annotations

from typing import Any, Iterable


def infer_route_v2(
    final_diagnosis: dict[str, Any],
    executed_remediation: bool,
    supported_services: Iterable[str],
    confidence_threshold: float = 0.6,
) -> str:
    try:
        confidence = float(final_diagnosis.get("confidence"))
    except (TypeError, ValueError):
        confidence = None
    if confidence is None or confidence < confidence_threshold:
        return "feishu_low_confidence"

    remediation_type = final_diagnosis.get("remediation_type")
    supported = final_diagnosis.get("suspect_service") in set(supported_services)

    if remediation_type == "online_op":
        if final_diagnosis.get("also_code_fix") and supported:
            return "auto_remediated_and_code_fix_pr" if executed_remediation else "online_op_and_code_fix_pr"
        # plain online_op, or a hybrid whose code fix cannot be verified:
        # run.py silently degrades to the online-op route.
        return "auto_remediated" if executed_remediation else "feishu_online_op"
    if remediation_type == "code_fix":
        return "code_fix_pr" if supported else "feishu_fix_unverified"
    return "info_only"
