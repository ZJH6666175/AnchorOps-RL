"""grpo_v2: layered reward (B + S) and turn-level credit assignment (G4)
for the AIOps diagnosis agent's GRPO training.

This package is additive: it imports the original ``reward/`` and
``grpo/verl_reward_adapter.py`` helpers but never modifies them. The G2
entry point returns exactly the original reward and only adds logging.

Modules
-------
- ``config``          constants (reward_config.json + AIOPS_* env overrides)
- ``rl_signals``      evidence-signal classification on tool name + input only,
                      execution-validity gate (denied / failed / repeat),
                      row-normalized weight tables, saturation threshold
- ``route_rules``     route inference that mirrors run.py's degradation rules
- ``reconstruct``     solution_str -> assistant turns -> annotated tool calls
- ``layered_reward``  base reward B, shaping S, per-turn records for G4
- ``compute``         veRL compute_score entry points (G1 / G2-logged / G3 / G4)
                      and per-process jsonl logging
- ``turn_credit``     G4 advantage estimator (numpy core) and the veRL hook
                      (wraps ray_trainer.compute_advantage; no veRL file edited)
- ``offline_rescore`` scale calibration, misspecification metrics, variance
                      shares, G4 preconditions, behaviour drift (from logs)
- ``tests/``          48 pytest unit tests (numpy + pytest only; no GPU/torch)

veRL loads the reward function by FILE PATH; point
``REWARD_FN_PATH`` at ``grpo_v2/verl_reward_adapter_v2.py``.
"""

__version__ = "1.0.0"
