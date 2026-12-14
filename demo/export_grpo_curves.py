"""Export 6-panel RL research training dynamics + offline 2c/Delta phase-transition ablation."""
from __future__ import annotations

import json
import re
import statistics
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = REPO_ROOT / "logs"
OUT_CURVES_JSON = REPO_ROOT / "artifacts" / "curves" / "grpo_v3_arm_a_vs_arm_b.json"
OUT_ABLATION_JSON = REPO_ROOT / "artifacts" / "curves" / "process_scale_ablation.json"
OUT_ABLATION_MD = REPO_ROOT / "reports" / "v3_final" / "v3_process_scale_ablation.md"
OUT_CURVES_SVG = REPO_ROOT / "assets" / "grpo_training_curves.svg"
OUT_ABLATION_SVG = REPO_ROOT / "assets" / "process_scale_ablation.svg"


def parse_verl_steps(log_path: Path) -> list[dict]:
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    by_step: dict[int, dict] = {}
    for ln in txt.splitlines():
        m = re.search(r"\bstep:(\d+)\s+-\s+(.*)", ln)
        if not m:
            continue
        step_num = int(m.group(1))
        kv: dict[str, float] = {"step": step_num}
        for part in m.group(2).split(" - "):
            if ":" in part:
                k, v = part.split(":", 1)
                try:
                    kv[k.strip()] = float(v.strip())
                except ValueError:
                    pass
        if "actor/entropy" in kv:
            by_step[step_num] = kv
    return [by_step[k] for k in sorted(by_step)]


def parse_rollout_outcomes(jsonl_path: Path, n_steps: int = 30, per_step: int = 48) -> tuple[list[dict], list[dict]]:
    train_recs = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if str(r.get("split", "")) == "train" and "error" not in r:
                train_recs.append(r)

    step_stats = []
    solved_alerts: set[str] = set()
    for s in range(n_steps):
        chunk = train_recs[s * per_step : (s + 1) * per_step]
        if not chunk:
            break
        for r in chunk:
            if r.get("outcome_full") and not (r.get("penalties") or {}).get("fabrication", 0.0) < 0:
                solved_alerts.add(r["alert_id"])
        step_stats.append({
            "step": s + 1,
            "mean_r_out": round(statistics.mean(float(r.get("r_out", 0.0)) for r in chunk), 4),
            "route_hit_rate": round(statistics.mean(1.0 if (r.get("ok") or {}).get("route") else 0.0 for r in chunk), 4),
            "mean_tool_calls": round(statistics.mean(float(r.get("n_tool_calls", 0.0)) for r in chunk), 2),
            "cum_clean_solved_alerts": len(solved_alerts),
        })
    return step_stats, train_recs


def poly_points(xs: list[float], ys: list[float], x0: float, y0: float, w: float, h: float, ymin: float, ymax: float) -> str:
    if not xs:
        return ""
    xmin, xmax = min(xs), max(xs)
    pts = []
    for x, y in zip(xs, ys):
        px = x0 + ((x - xmin) / max(1e-9, xmax - xmin)) * w
        yc = max(ymin, min(ymax, y))
        py = y0 + h - ((yc - ymin) / max(1e-9, ymax - ymin)) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def moving_avg(vals: list[float], win: int = 4) -> list[float]:
    out = []
    for i in range(len(vals)):
        lo = max(0, i - win + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def build_6panel_curves_svg(arm_a: list[dict], arm_b: list[dict]) -> str:
    xs = [float(d["step"]) for d in arm_b]

    panels = [
        {
            "title": "(a) True Outcome Score r_out (4-Step MA)",
            "ya": moving_avg([d["mean_r_out"] for d in arm_a], 4),
            "yb": moving_avg([d["mean_r_out"] for d in arm_b], 4),
            "ymin": 0.13,
            "ymax": 0.24,
            "fmt": "{:.2f}",
            "note": "Arm A total score rises (4.29→4.58) while true r_out falls",
        },
        {
            "title": "(b) Low-Variance KL Divergence (×10⁻³)",
            "ya": [d["kl_loss"] * 1000.0 for d in arm_a],
            "yb": [d["kl_loss"] * 1000.0 for d in arm_b],
            "ymin": 0.0,
            "ymax": 32.0,
            "fmt": "{:.0f}",
            "note": "β = 0.001 keeps KL &lt; 0.028 across all 30 steps (no explosion)",
        },
        {
            "title": "(c) Policy Token Entropy (actor/entropy)",
            "ya": [d["entropy"] for d in arm_a],
            "yb": [d["entropy"] for d in arm_b],
            "ymin": 0.65,
            "ymax": 1.25,
            "fmt": "{:.2f}",
            "note": "Entropy stays healthy in [0.76, 1.15] — zero entropy collapse",
        },
        {
            "title": "(d) Mean Response Length (×10³ Tokens)",
            "ya": [d["response_len_mean"] / 1000.0 for d in arm_a],
            "yb": [d["response_len_mean"] / 1000.0 for d in arm_b],
            "ymin": 3.0,
            "ymax": 4.5,
            "fmt": "{:.1f}k",
            "note": "Multi-turn length stabilizes (~3.6k–3.9k tokens, 16k budget)",
        },
        {
            "title": "(e) PPO Trust-Region Clip Ratio (%)",
            "ya": [d["pg_clipfrac"] * 100.0 for d in arm_a],
            "yb": [d["pg_clipfrac"] * 100.0 for d in arm_b],
            "ymin": 0.0,
            "ymax": max(0.5, max(max(d["pg_clipfrac"] for d in arm_a), max(d["pg_clipfrac"] for d in arm_b)) * 115.0),
            "fmt": "{:.2f}%",
            "note": "ppo_epochs=1 keeps clip fraction minimal and updates stable",
        },
        {
            "title": "(f) Cumulative Clean Solved Alerts (/ 41)",
            "ya": [float(d["cum_clean_solved_alerts"]) for d in arm_a],
            "yb": [float(d["cum_clean_solved_alerts"]) for d in arm_b],
            "ymin": 0.0,
            "ymax": 36.0,
            "fmt": "{:.0f}",
            "note": "Arm B solves 31/41 train alerts vs 27/41 (pool reaches 35/41)",
        },
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 585" width="1220" height="585" '
        'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, \'PingFang SC\', \'Microsoft YaHei\', sans-serif">',
        '  <rect width="1220" height="585" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>',
        '  <text x="32" y="34" fill="#0F172A" font-size="17" font-weight="700">30-Step Online GRPO Training Dynamics on 1×A800 (48 Live Container Rollouts / Step)</text>',
        '  <text x="32" y="54" fill="#475569" font-size="12.5">Full veRL telemetry comparing Unclipped Additive Reward (Arm A, std-norm) vs Clipped Process Reward (Arm B, 2c &lt; Δ, scale-calibrated)</text>',
        '  <line x1="855" y1="36" x2="882" y2="36" stroke="#DC2626" stroke-width="2.4" stroke-dasharray="5,3"/>',
        '  <text x="890" y="40" fill="#334155" font-size="12" font-weight="600">Arm A (Unclipped Additive)</text>',
        '  <line x1="1062" y1="36" x2="1089" y2="36" stroke="#059669" stroke-width="2.6"/>',
        '  <text x="1097" y="40" fill="#0F172A" font-size="12" font-weight="600">Arm B (Clipped 2c &lt; Δ)</text>',
    ]

    for idx, p in enumerate(panels):
        col = idx % 3
        row = idx // 3
        bx = 30 + col * 392
        by = 72 + row * 252
        px0, py0, pw, ph = bx + 44, by + 28, 302, 158
        ymin, ymax = p["ymin"], p["ymax"]
        ymid = 0.5 * (ymin + ymax)
        fmt = p["fmt"]

        pts_a = poly_points(xs, p["ya"], px0, py0, pw, ph, ymin, ymax)
        pts_b = poly_points(xs, p["yb"], px0, py0, pw, ph, ymin, ymax)

        parts.extend([
            f'  <rect x="{bx}" y="{by}" width="376" height="236" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>',
            f'  <text x="{bx + 14}" y="{by + 19}" fill="#0F172A" font-size="12.5" font-weight="700">{p["title"]}</text>',
            f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="#94A3B8" stroke-width="1"/>',
            f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="#94A3B8" stroke-width="1"/>',
            f'  <line x1="{px0}" y1="{py0 + ph / 2:.1f}" x2="{px0 + pw}" y2="{py0 + ph / 2:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>',
            f'  <text x="{px0 - 5}" y="{py0 + 6}" fill="#64748B" font-size="10" text-anchor="end">{fmt.format(ymax)}</text>',
            f'  <text x="{px0 - 5}" y="{py0 + ph / 2 + 4:.1f}" fill="#64748B" font-size="10" text-anchor="end">{fmt.format(ymid)}</text>',
            f'  <text x="{px0 - 5}" y="{py0 + ph + 3}" fill="#64748B" font-size="10" text-anchor="end">{fmt.format(ymin)}</text>',
            f'  <text x="{px0}" y="{py0 + ph + 16}" fill="#64748B" font-size="10">Step 1</text>',
            f'  <text x="{px0 + pw / 2 - 16:.1f}" y="{py0 + ph + 16}" fill="#64748B" font-size="10">Step 15</text>',
            f'  <text x="{px0 + pw - 36}" y="{py0 + ph + 16}" fill="#64748B" font-size="10">Step 30</text>',
            f'  <polyline fill="none" stroke="#DC2626" stroke-width="2.1" stroke-dasharray="5,3" points="{pts_a}"/>',
            f'  <polyline fill="none" stroke="#059669" stroke-width="2.5" points="{pts_b}"/>',
            f'  <text x="{bx + 14}" y="{by + 222}" fill="#475569" font-size="10.8">{p["note"]}</text>',
        ])

    parts.append("</svg>")
    return "\n".join(parts)


def run_ablation_sweep(arm_a_recs: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in arm_a_recs:
        if "orig_credit" in r:
            gk = f"{r['pid']}:{r['group_key']}"
            groups.setdefault(gk, []).append(r)
    glist = [g for g in groups.values() if len(g) >= 2]

    all_p = [
        float(r["orig_credit"]) + float(r["orig_step"]) + float(r["orig_dual_source"])
        + float(r["orig_turn_penalty"]) + float(r["orig_truncation"])
        for g in glist for r in g
    ]
    p_med = float(np.median(all_p))
    delta = 0.10  # min non-zero gap of orig_outcome in Arm A

    ratios = [0.0, 0.25, 0.50, 0.90, 1.00, 1.50, 2.0, 5.0, 10.0, 25.0, 1e9]
    rows = []
    for ratio in ratios:
        c = 0.5 * ratio * delta if ratio < 1e8 else 1e9
        inv = pairs = ties = ties_broken = dead = spray = 0
        cov_p = var_r = 0.0
        for g in glist:
            o_arr = np.array([float(r["orig_outcome"]) for r in g])
            p_raw = np.array([
                float(r["orig_credit"]) + float(r["orig_step"]) + float(r["orig_dual_source"])
                + float(r["orig_turn_penalty"]) + float(r["orig_truncation"])
                for r in g
            ])
            p_arr = np.clip(p_raw - p_med, -c, c) if c < 1e6 else (p_raw - p_med)
            r_arr = o_arr + p_arr

            if r_arr.std() < 1e-9:
                dead += 1
            rc = r_arr - r_arr.mean()
            pc = p_arr - p_arr.mean()
            if float(rc @ rc) > 1e-9:
                var_r += float(rc @ rc)
                cov_p += float(pc @ rc)

            top = int(np.argmax(r_arr))
            max_calls = max(int(r["n_tool_calls"]) for r in g)
            if int(g[top]["n_tool_calls"]) == max_calls and o_arr[top] < o_arr.max() - 1e-9:
                spray += 1

            for i, j in combinations(range(len(g)), 2):
                if abs(o_arr[i] - o_arr[j]) > 1e-9:
                    pairs += 1
                    br, wr = (r_arr[i], r_arr[j]) if o_arr[i] > o_arr[j] else (r_arr[j], r_arr[i])
                    if wr > br + 1e-9:
                        inv += 1
                else:
                    ties += 1
                    if abs(r_arr[i] - r_arr[j]) > 1e-9:
                        ties_broken += 1

        rows.append({
            "label": "Unclipped" if ratio > 1e8 else f"{ratio:.2f}",
            "ratio_2c_over_delta": None if ratio > 1e8 else ratio,
            "clip_c": None if ratio > 1e8 else round(c, 4),
            "inversion_pct": round(100.0 * inv / max(1, pairs), 2),
            "process_var_share_pct": round(100.0 * cov_p / max(1e-9, var_r), 2),
            "spray_top_pct": round(100.0 * spray / len(glist), 2),
            "zero_var_groups_pct": round(100.0 * dead / len(glist), 2),
            "tie_break_pct": round(100.0 * ties_broken / max(1, ties), 2),
            "n_groups": len(glist),
            "n_pairs": pairs,
        })
    return rows


def build_ablation_svg(rows: list[dict]) -> str:
    # Categorical evenly-spaced x positions so [0, 0.25, 0.5, 0.9, 1.0, 1.5, 2, 5, 10, 25, Unclipped] is super clear
    n = len(rows)
    xs = list(range(n))

    inv_y = [r["inversion_pct"] for r in rows]
    var_y = [r["process_var_share_pct"] for r in rows]
    spray_y = [r["spray_top_pct"] for r in rows]
    dead_y = [r["zero_var_groups_pct"] for r in rows]
    tie_y = [r["tie_break_pct"] for r in rows]

    # Left chart: Phase transition of Inversion %, Process Variance Share %, Spray-Top %
    lx0, ly0, lw, lh = 76, 98, 520, 185
    p_inv = poly_points(xs, inv_y, lx0, ly0, lw, lh, 0.0, 100.0)
    p_var = poly_points(xs, var_y, lx0, ly0, lw, lh, 0.0, 100.0)
    p_spr = poly_points(xs, spray_y, lx0, ly0, lw, lh, 0.0, 100.0)

    # Vertical critical threshold line at index 4 (2c/Delta = 1.00)
    crit_x = lx0 + (4.0 / (n - 1)) * lw

    # Right chart: Why c=0 is suboptimal (Zero-Var Dead Groups % vs Equal-Outcome Tie-Break %)
    rx0, ry0, rw, rh = 684, 98, 490, 185
    p_tie = poly_points(xs, tie_y, rx0, ry0, rw, rh, 0.0, 100.0)
    crit_rx = rx0 + (4.0 / (n - 1)) * rw

    xlabels_left = []
    xlabels_right = []
    for i, r in enumerate(rows):
        lx = lx0 + (i / (n - 1)) * lw
        rx = rx0 + (i / (n - 1)) * rw
        lbl = "∞" if r["label"] == "Unclipped" else r["label"]
        weight = "700" if lbl in ("0.90", "1.00") else "400"
        col = "#059669" if lbl == "0.90" else ("#DC2626" if lbl == "1.00" else "#64748B")
        xlabels_left.append(f'  <text x="{lx:.1f}" y="{ly0 + lh + 16}" fill="{col}" font-size="10" font-weight="{weight}" text-anchor="middle">{lbl}</text>')
        xlabels_right.append(f'  <text x="{rx:.1f}" y="{ry0 + rh + 16}" fill="{col}" font-size="10" font-weight="{weight}" text-anchor="middle">{lbl}</text>')

    # Dead group bar at i=0 on right chart (1.67% scaled ×20 for visibility annotation)
    dead0_x = rx0

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 350" width="1220" height="350" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif">
  <rect width="1220" height="350" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>

  <text x="32" y="34" fill="#0F172A" font-size="16.5" font-weight="700">Offline Counterfactual Ablation: Sweeping Process-Reward Clip Ratio 2c / Δ Across 180 Real GRPO Groups</text>
  <text x="32" y="54" fill="#475569" font-size="12.5">Evaluated on 1,440 live container trajectories (3,550 outcome-differing pairs): R(c) = R_outcome + clip(R_process - P_med, -c, +c)</text>

  <!-- Left Panel: Phase Transition -->
  <rect x="30" y="68" width="586" height="260" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="46" y="87" fill="#0F172A" font-size="12.5" font-weight="700">(a) Reward-Hacking Phase Transition Across Critical Threshold 2c / Δ = 1</text>

  <!-- Safe Green Zone shading (0 <= 2c/Delta <= 1.0) -->
  <rect x="{lx0}" y="{ly0}" width="{crit_x - lx0:.1f}" height="{lh}" fill="#ECFDF5" opacity="0.85"/>
  <line x1="{crit_x:.1f}" y1="{ly0}" x2="{crit_x:.1f}" y2="{ly0 + lh}" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="4,3"/>
  <text x="{crit_x - 6:.1f}" y="{ly0 + 14}" fill="#047857" font-size="10.5" font-weight="700" text-anchor="end">Order-Preserving (2c ≤ Δ): 0% Inversion</text>
  <text x="{crit_x + 6:.1f}" y="{ly0 + 14}" fill="#B91C1C" font-size="10.5" font-weight="700">Hijack Regime (2c &gt; Δ)</text>

  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0 + lh}" stroke="#94A3B8" stroke-width="1"/>
  <line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" stroke="#94A3B8" stroke-width="1"/>
  <line x1="{lx0}" y1="{ly0 + lh/2:.1f}" x2="{lx0 + lw}" y2="{ly0 + lh/2:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>
  <text x="{lx0 - 6}" y="{ly0 + 5}" fill="#64748B" font-size="10" text-anchor="end">100%</text>
  <text x="{lx0 - 6}" y="{ly0 + lh/2 + 4:.1f}" fill="#64748B" font-size="10" text-anchor="end">50%</text>
  <text x="{lx0 - 6}" y="{ly0 + lh + 3}" fill="#64748B" font-size="10" text-anchor="end">0%</text>

  <polyline fill="none" stroke="#7C3AED" stroke-width="2.4" points="{p_var}"/>
  <polyline fill="none" stroke="#DC2626" stroke-width="2.5" points="{p_inv}"/>
  <polyline fill="none" stroke="#D97706" stroke-width="2.1" stroke-dasharray="5,3" points="{p_spr}"/>
{chr(10).join(xlabels_left)}
  <text x="68" y="317" fill="#7C3AED" font-size="11" font-weight="600">■ Process Variance Share (0% → 98.4%)</text>
  <text x="292" y="317" fill="#DC2626" font-size="11" font-weight="600">■ Pair Inversion Rate (0% → 40.0%)</text>
  <text x="492" y="317" fill="#D97706" font-size="11" font-weight="600">-- Spray-Top (0% → 26.7%)</text>

  <!-- Right Panel: Tie-Breaking vs Zero-Var -->
  <rect x="634" y="68" width="556" height="260" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="650" y="87" fill="#0F172A" font-size="12.5" font-weight="700">(b) Why Not Delete Process Reward (c = 0)? Dead Groups &amp; Tie-Breaking</text>

  <rect x="{rx0}" y="{ry0}" width="{crit_rx - rx0:.1f}" height="{rh}" fill="#ECFDF5" opacity="0.85"/>
  <line x1="{crit_rx:.1f}" y1="{ry0}" x2="{crit_rx:.1f}" y2="{ry0 + rh}" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="4,3"/>

  <line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" stroke="#94A3B8" stroke-width="1"/>
  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="#94A3B8" stroke-width="1"/>
  <line x1="{rx0}" y1="{ry0 + rh/2:.1f}" x2="{rx0 + rw}" y2="{ry0 + rh/2:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>
  <text x="{rx0 - 6}" y="{ry0 + 5}" fill="#64748B" font-size="10" text-anchor="end">100%</text>
  <text x="{rx0 - 6}" y="{ry0 + rh/2 + 4:.1f}" fill="#64748B" font-size="10" text-anchor="end">50%</text>
  <text x="{rx0 - 6}" y="{ry0 + rh + 3}" fill="#64748B" font-size="10" text-anchor="end">0%</text>

  <polyline fill="none" stroke="#059669" stroke-width="2.6" points="{p_tie}"/>
  <circle cx="{dead0_x}" cy="{ry0 + rh - 30}" r="5.5" fill="#DC2626"/>
  <text x="{dead0_x + 10}" y="{ry0 + rh - 26}" fill="#B91C1C" font-size="10.8" font-weight="700">c = 0: 1.67% Zero-Var Dead Groups (0% Tie-Break)</text>
  <circle cx="{rx0 + (3.0 / (n - 1)) * rw:.1f}" cy="{ry0 + rh - 0.4874 * rh:.1f}" r="5.5" fill="#059669"/>
  <text x="{rx0 + (3.0 / (n - 1)) * rw + 8:.1f}" y="{ry0 + rh - 0.4874 * rh - 8:.1f}" fill="#047857" font-size="10.8" font-weight="700">2c/Δ = 0.90 (Deployed): 0% Dead, 48.7% Tie-Break</text>
{chr(10).join(xlabels_right)}
  <text x="650" y="317" fill="#334155" font-size="11">X-axis: Clipping Ratio 2c / Δ  ·  Green sweet spot (0 &lt; 2c/Δ &lt; 1) eliminates dead groups with 0% outcome inversion</text>
</svg>"""


def write_ablation_markdown(rows: list[dict]) -> None:
    lines = [
        "# Offline Counterfactual Ablation: Process-Reward Clipping Ratio Sweep (`2c / Δ`)",
        "",
        "Evaluated on **`180` real GRPO training groups (`1,440` live 28-container trajectories, `3,550` outcome-differing pairs)** logged during `Arm A`:",
        "",
        "$$R(c) = R_{\\text{outcome}} + \\mathrm{clip}(R_{\\text{process}} - P_{\\text{med}},\\ -c,\\ +c), \\qquad \\Delta = \\min_{O_i \\neq O_j} |O_i - O_j| = 0.10$$",
        "",
        "| Ratio `2c / Δ` | Clip Bound `c` | Outcome Pair Inversion Rate | Process Variance Share | Tool-Spray Top-1 Hijack | `Zero-Var` Dead Groups | Equal-Outcome Tie-Break | Regime |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        c_str = "∞" if r["clip_c"] is None else f"{r['clip_c']:.4f}"
        regime = (
            "Pure Outcome (Sparse / Dead Groups)"
            if r["label"] == "0.00"
            else (
                "**Deployed Sweet Spot (`2c < Δ`)**"
                if r["label"] == "0.90"
                else (
                    "Order-Preserving (`2c ≤ Δ`)"
                    if (r["ratio_2c_over_delta"] is not None and r["ratio_2c_over_delta"] <= 1.0)
                    else "Reward-Hacking Regime (`2c > Δ`)"
                )
            )
        )
        lines.append(
            f"| `{r['label']}` | `{c_str}` | **`{r['inversion_pct']:.2f}%`** | `{r['process_var_share_pct']:.2f}%` | "
            f"`{r['spray_top_pct']:.2f}%` | `{r['zero_var_groups_pct']:.2f}%` | `{r['tie_break_pct']:.2f}%` | {regime} |"
        )
    OUT_ABLATION_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    steps_a = parse_verl_steps(LOGS_DIR / "gate2_arm_a_vanilla_dense.log")
    steps_b = parse_verl_steps(LOGS_DIR / "gate2_arm_b_layered_v23.log")
    out_a, recs_a = parse_rollout_outcomes(LOGS_DIR / "rollout_rewards" / "rollout_rewards_arm_a_vanilla_dense_g2_pid226813.jsonl", len(steps_a))
    out_b, _ = parse_rollout_outcomes(LOGS_DIR / "rollout_rewards" / "rollout_rewards_arm_b_layered_v23_g3_pid119190.jsonl", len(steps_b))

    def merge(verl_s: list[dict], roll_s: list[dict]) -> list[dict]:
        merged = []
        for vs, rs in zip(verl_s, roll_s):
            merged.append({
                "step": vs["step"],
                "train_score_mean": round(vs.get("critic/score/mean", 0.0), 4),
                "mean_r_out": rs["mean_r_out"],
                "route_hit_rate": rs["route_hit_rate"],
                "mean_tool_calls": rs["mean_tool_calls"],
                "cum_clean_solved_alerts": rs["cum_clean_solved_alerts"],
                "kl_loss": round(vs.get("actor/kl_loss", 0.0), 6),
                "ppo_kl": round(vs.get("actor/ppo_kl", 0.0), 6),
                "pg_loss": round(vs.get("actor/pg_loss", 0.0), 6),
                "pg_clipfrac": round(vs.get("actor/pg_clipfrac", 0.0), 6),
                "entropy": round(vs.get("actor/entropy", 0.0), 4),
                "response_len_mean": round(vs.get("response_length/mean", 0.0), 1),
                "response_clip_ratio": round(vs.get("response_length/clip_ratio", 0.0), 4),
                "grad_norm": round(vs.get("actor/grad_norm", 0.0), 4),
                "step_time_s": round(vs.get("timing_s/step", 0.0), 1),
                "gen_time_s": round(vs.get("timing_s/gen", 0.0), 1),
                "max_mem_allocated_gb": round(vs.get("actor/perf/max_memory_allocated_gb", 0.0), 2),
                "max_mem_reserved_gb": round(vs.get("actor/perf/max_memory_reserved_gb", 0.0), 2),
            })
        return merged

    ma = merge(steps_a, out_a)
    mb = merge(steps_b, out_b)

    OUT_CURVES_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_CURVES_JSON.write_text(json.dumps({
        "hardware": "1x NVIDIA A800-80GB (veRL + vLLM colocate, gpu_memory_utilization=0.30)",
        "batch_config": "train_batch_size=6 alerts x rollout.n=8 = 48 live container trajectories/step, 30 steps = 1,440 train rollouts/arm",
        "arm_a_unclipped_additive": ma,
        "arm_b_outcome_dominated_clipped": mb,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    svg_curves = build_6panel_curves_svg(ma, mb)
    ET.fromstring(svg_curves)
    OUT_CURVES_SVG.write_text(svg_curves, encoding="utf-8")

    ablation_rows = run_ablation_sweep(recs_a)
    OUT_ABLATION_JSON.write_text(json.dumps({"sweep": ablation_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    write_ablation_markdown(ablation_rows)

    svg_ablation = build_ablation_svg(ablation_rows)
    ET.fromstring(svg_ablation)
    OUT_ABLATION_SVG.write_text(svg_ablation, encoding="utf-8")

    print(f"6-panel Curves SVG: {OUT_CURVES_SVG} ({OUT_CURVES_SVG.stat().st_size}B)")
    print(f"Ablation SVG:       {OUT_ABLATION_SVG} ({OUT_ABLATION_SVG.stat().st_size}B)")
    print("Arm B entropy min/max:", min(d["entropy"] for d in mb), "/", max(d["entropy"] for d in mb))
    print("Arm B resp_len min/max:", min(d["response_len_mean"] for d in mb), "/", max(d["response_len_mean"] for d in mb))
    print("Arm B pg_clipfrac min/max:", min(d["pg_clipfrac"] for d in mb), "/", max(d["pg_clipfrac"] for d in mb))
    print("Arm A pg_clipfrac min/max:", min(d["pg_clipfrac"] for d in ma), "/", max(d["pg_clipfrac"] for d in ma))


if __name__ == "__main__":
    main()
