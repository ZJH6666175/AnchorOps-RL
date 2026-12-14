"""File-path entry point for veRL's custom_reward_function.

veRL loads this file by PATH with no package context (see the original
grpo/verl_reward_adapter.py docstring, fact 2), so this module only puts the
repo root on sys.path and re-exports the real implementations from the
normally-imported ``grpo_v2.compute`` module.

Usage (from the repo root):
    REWARD_FN_PATH=grpo_v2/verl_reward_adapter_v2.py REWARD_FN_NAME=compute_score_g3 bash grpo/train_grpo.sh ...

Names: compute_score_g1 | compute_score_g2_logged | compute_score_g3 | compute_score_g4
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from grpo_v2.compute import (  # noqa: E402
    compute_score_g1,
    compute_score_g2_logged,
    compute_score_g3,
    compute_score_g3_std,
    compute_score_g3_v24,
    compute_score_g4,
)

#: Default when REWARD_FN_NAME is left as "compute_score".
compute_score = compute_score_g3

__all__ = [
    "compute_score",
    "compute_score_g1",
    "compute_score_g2_logged",
    "compute_score_g3",
    "compute_score_g3_std",
    "compute_score_g3_v24",
    "compute_score_g4",
]
