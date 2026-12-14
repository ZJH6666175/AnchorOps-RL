import sys
from pathlib import Path

# repo root (parent of grpo_v2/) on sys.path so `reward`, `grpo`, `grpo_v2` import.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
