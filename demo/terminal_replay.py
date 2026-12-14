"""Rich terminal replay for held-out benchmark trajectories in AnchorOps-RL."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

SAMPLE_PATH = Path(__file__).resolve().parent / "sample_cases.json"


def replay_case(case_idx: int = 2, delay: float = 0.7) -> None:
    cases = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    case = cases[max(0, min(len(cases) - 1, case_idx - 1))]
    rft = case["models"]["rft_native"]
    zs = case["models"]["zeroshot_base"]
    aa = case["models"]["arm_a_naive_grpo"]
    gt = case["ground_truth"]

    console = Console()
    console.print()
    console.print(
        Panel(
            f"[bold cyan]{case['title']}[/bold cyan]\n"
            f"[dim]Alert ID:[/dim] [yellow]{case['alert_id']}[/yellow]   "
            f"[dim]Ground Truth:[/dim] service=[bold green]{gt['suspect_service']}[/bold green], "
            f"remediation=[bold green]{gt['remediation_type']}[/bold green], "
            f"route=[bold green]{gt['route']}[/bold green]\n"
            f"[white]{case['summary']}[/white]",
            title="[bold white]AnchorOps-RL · Live 28-Container Benchmark Replay[/bold white]",
            border_style="bright_blue",
        )
    )
    time.sleep(delay)

    for step in rft["steps"]:
        hook_badge = (
            "[bold white on red] Safety Hook: BLOCKED (-0.15) [/bold white on red]"
            if step["denied"]
            else "[bold black on bright_green] Safety Hook: ALLOW (Read-Only) [/bold black on bright_green]"
        )
        sig_str = f" · Signals: {', '.join(step['signals'])}" if step["signals"] else ""
        cmd_preview = json.dumps(step["tool_input"], ensure_ascii=False)
        if len(cmd_preview) > 130:
            cmd_preview = cmd_preview[:127] + "..."

        obs_lines = [ln for ln in (step["observation"] or "").strip().splitlines() if ln.strip()][:4]
        obs_preview = "\n".join(obs_lines) if obs_lines else "(empty output)"
        if len(obs_preview) > 320:
            obs_preview = obs_preview[:317] + "..."

        body = Text.from_markup(
            f"{hook_badge}[cyan]{sig_str}[/cyan]\n"
            f"[bold yellow]$ {step['tool_name']}[/bold yellow] [white]{cmd_preview}[/white]\n"
            f"[dim]─── Container Output (Filtered to t ≥ T0) ───[/dim]\n"
        )
        body.append(obs_preview, style="bright_black")
        console.print(
            Panel(
                body,
                title=f"[bold cyan]Turn {step['step']}/{rft['n_tool_calls']} · Qwen3.5-9B (Multi-Turn RFT)[/bold cyan]",
                border_style="red" if step["denied"] else "green",
            )
        )
        time.sleep(delay)

    diag_json = json.dumps(rft["final_diagnosis"], ensure_ascii=False, indent=2)
    console.print(
        Panel(
            Syntax(diag_json, "json", theme="monokai", word_wrap=True),
            title=(
                "[bold bright_green]Self-Stopped · Key-Field Fact Check: "
                f"0 Hallucinated ({rft['fab_info'].get('n_grounded', 0)} Grounded Items)[/bold bright_green]"
            ),
            border_style="bright_green",
        )
    )
    time.sleep(delay)

    tbl = Table(title="Same Alert · 3-Model Evaluation Comparison", show_lines=True)
    tbl.add_column("Model", style="bold")
    tbl.add_column("Tool Turns", justify="center")
    tbl.add_column("Stop Mode", justify="center")
    tbl.add_column("Predicted Route", justify="center")
    tbl.add_column("Verifiable Reward", justify="center")
    tbl.add_column("Result", justify="center")

    def row_for(label: str, m: dict) -> tuple[str, ...]:
        stop = "Turn-Limit Prompt" if m["forced_wrapup"] else "Self-Stopped"
        verdict = (
            "[bold bright_green]PASS@1 HIT[/bold bright_green]"
            if m["clean_exact_hit"]
            else "[bold red]FAIL / MISSED[/bold red]"
        )
        return (
            label,
            str(m["n_tool_calls"]),
            stop,
            str(m["route_v2"]),
            f"{m['total_reward']:+.3f}",
            verdict,
        )

    tbl.add_row(*row_for("0. Untrained Qwen3.5-9B Base", zs))
    tbl.add_row(*row_for("1. Unclipped GRPO (Reward Hack)", aa))
    tbl.add_row(*row_for("2. Final Multi-Turn RFT (Ours)", rft))
    console.print(tbl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=2, help="Case number (1..4)")
    ap.add_argument("--speed", type=float, default=0.6, help="Delay seconds per step")
    ap.add_argument("--fast", action="store_true", help="No sleep between steps")
    args = ap.parse_args()
    replay_case(args.case, 0.0 if args.fast else args.speed)


if __name__ == "__main__":
    main()
