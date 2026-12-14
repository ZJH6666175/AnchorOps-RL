"""Thin launcher around ``verl.trainer.main_ppo`` that guarantees
``verl_adapter.convergence_loop.register_with_verl()`` executes in BOTH the
driver process and every Ray worker subprocess (via ``PYTHONPATH`` bootstrap)
without editing a single line of ``veRL`` source code."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_DIR = REPO_ROOT / "verl_adapter" / "_ray_bootstrap"


def ensure_ray_bootstrap() -> Path:
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)
    site_file = BOOTSTRAP_DIR / "sitecustomize.py"
    aiops_env = {k: v for k, v in os.environ.items() if k.startswith("AIOPS_")}
    content = (
        "import os, sys\n"
        f"_repo = {str(REPO_ROOT)!r}\n"
        f"_aiops_env = {aiops_env!r}\n"
        "for _k, _v in _aiops_env.items():\n"
        "    os.environ.setdefault(_k, _v)\n"
        "if _repo not in sys.path:\n"
        "    sys.path.insert(0, _repo)\n"
        "try:\n"
        "    from verl_adapter.convergence_loop import register_with_verl\n"
        "    register_with_verl()\n"
        "except Exception:\n"
        "    pass\n"
    )
    if not site_file.is_file() or site_file.read_text(encoding="utf-8") != content:
        site_file.write_text(content, encoding="utf-8")
    existing = os.environ.get("PYTHONPATH", "")
    parts = [str(BOOTSTRAP_DIR), str(REPO_ROOT)] + ([existing] if existing else [])
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    return site_file


def main() -> None:
    ensure_ray_bootstrap()
    from verl_adapter.convergence_loop import register_with_verl

    register_with_verl()
    from verl.trainer.main_ppo import main as verl_main  # type: ignore

    verl_main()


if __name__ == "__main__":
    main()
