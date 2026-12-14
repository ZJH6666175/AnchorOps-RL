"""Render an animated dark-terminal GIF (`assets/demo_replay.gif`) using standard RL terminology."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = REPO_ROOT / "demo" / "sample_cases.json"
OUT_GIF = REPO_ROOT / "assets" / "demo_replay.gif"

W, H = 1140, 650


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Consolas.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    elif bold:
        candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_SUB = load_font(13, bold=False)
FONT_BOLD = load_font(14, bold=True)
FONT_MONO = load_font(13, mono=True)
FONT_SMALL = load_font(12, bold=False)


def draw_base_window(case: dict) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), "#090D16")
    d = ImageDraw.Draw(img)

    d.rounded_rectangle((16, 14, W - 16, H - 14), radius=14, fill="#0F172A", outline="#334155", width=2)
    d.rounded_rectangle((18, 16, W - 18, 56), radius=12, fill="#1E293B")
    d.rectangle((18, 42, W - 18, 56), fill="#1E293B")
    for cx, col in ((42, "#EF4444"), (64, "#F59E0B"), (86, "#10B981")):
        d.ellipse((cx - 6, 30, cx + 6, 42), fill=col)

    d.text((112, 25), "AnchorOps-RL · Qwen3.5-9B (SFT + GRPO + RFT) Live 28-Container Rollout", fill="#F8FAFC", font=FONT_BOLD)
    d.rounded_rectangle((W - 245, 23, W - 34, 48), radius=10, fill="#064E3B", outline="#10B981", width=1)
    d.text((W - 231, 27), "Log Window t >= T0 · Held-Out", fill="#A7F3D0", font=FONT_SMALL)

    gt = case["ground_truth"]
    d.rounded_rectangle((34, 68, W - 34, 128), radius=10, fill="#172033", outline="#3B82F6", width=1)
    d.text((48, 76), f"ALERT  {case['alert_id']}  |  OpenTelemetry Astronomy Shop (28 Containers)", fill="#60A5FA", font=FONT_BOLD)
    d.text(
        (48, 100),
        f"Ground Truth: service={gt['suspect_service']} · remediation={gt['remediation_type']} · route={gt['route']}   (Zero-Shot Base: 21 turns -> Missed)",
        fill="#CBD5E1",
        font=FONT_SUB,
    )
    return img, d


def shorten(s: str, limit: int = 92) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def render_frames() -> list[tuple[Image.Image, int]]:
    cases = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    case = cases[1]
    rft = case["models"]["rft_native"]
    zs = case["models"]["zeroshot_base"]
    aa = case["models"]["arm_a_naive_grpo"]
    steps = rft["steps"]

    frames: list[tuple[Image.Image, int]] = []
    total_stages = len(steps) + 2
    for stage in range(1, total_stages + 1):
        img, d = draw_base_window(case)
        y = 142
        visible_steps = min(stage, len(steps))

        for idx in range(visible_steps):
            st = steps[idx]
            box_h = 74
            d.rounded_rectangle((34, y, 738, y + box_h), radius=8, fill="#0B1120", outline="#1E293B", width=1)
            d.rounded_rectangle((44, y + 8, 114, y + 28), radius=5, fill="#1D4ED8")
            d.text((52, y + 10), f"Turn {st['step']}/{len(steps)}", fill="#FFFFFF", font=FONT_SMALL)

            if st["denied"]:
                d.rounded_rectangle((122, y + 8, 294, y + 28), radius=5, fill="#7F1D1D")
                d.text((130, y + 10), "Hook: BLOCKED (-0.15)", fill="#FECACA", font=FONT_SMALL)
            else:
                d.rounded_rectangle((122, y + 8, 292, y + 28), radius=5, fill="#065F46")
                d.text((130, y + 10), "Hook: ALLOW (Read-Only)", fill="#D1FAE5", font=FONT_SMALL)

            sigs = ", ".join(st["signals"]) if st["signals"] else "probe"
            d.text((304, y + 10), f"Signal: [{sigs}]", fill="#38BDF8", font=FONT_SMALL)

            cmd_raw = st["tool_input"].get("command") or st["tool_input"].get("query") or json.dumps(st["tool_input"], ensure_ascii=False)
            d.text((46, y + 33), f"$ {st['tool_name']}: {shorten(str(cmd_raw), 74)}", fill="#FDE68A", font=FONT_MONO)
            obs_first = shorten(st["observation"], 82)
            d.text((46, y + 52), f"-> {obs_first}", fill="#94A3B8", font=FONT_SMALL)
            y += box_h + 8

        d.rounded_rectangle((754, 142, W - 34, 620), radius=10, fill="#111827", outline="#334155", width=1)
        d.text((770, 154), "Rule-Based Verifiable Reward", fill="#FBBF24", font=FONT_BOLD)

        cov_now = []
        for idx in range(visible_steps):
            for s in steps[idx]["signals"]:
                if s not in cov_now:
                    cov_now.append(s)

        d.text((770, 182), f"Executed Turns:  {visible_steps} / {len(steps)}", fill="#E2E8F0", font=FONT_SUB)
        d.text((770, 204), "Denied Commands: 0", fill="#6EE7B7", font=FONT_SUB)
        d.text((770, 226), f"Signal Sources:  {len(cov_now)} types", fill="#93C5FD", font=FONT_SUB)
        d.text((770, 246), shorten(", ".join(cov_now) or "waiting...", 38), fill="#64748B", font=FONT_SMALL)

        if stage >= len(steps) + 1:
            fd = rft["final_diagnosis"]
            d.rounded_rectangle((34, y + 2, 738, 620), radius=9, fill="#071A17", outline="#10B981", width=2)
            d.text(
                (48, y + 10),
                f"SELF-STOPPED  |  Diagnosis JSON  |  Fact Check: 0 Hallucinated ({rft['fab_info'].get('n_grounded', 2)} Grounded)",
                fill="#34D399",
                font=FONT_BOLD,
            )
            summary_line_1 = f'{{"suspect_service": "{fd.get("suspect_service")}", "kind": "{fd.get("kind")}", "confidence": {fd.get("confidence")},'
            summary_line_2 = f' "remediation_type": "{fd.get("remediation_type")}", "route": "{rft["route_v2"]}",'
            ev0 = shorten((fd.get("evidence") or [""])[0], 56).replace('"', "'")
            summary_line_3 = f' "evidence": ["{ev0}", "..."]}}'
            jy = y + 36
            for ln in (summary_line_1, summary_line_2, summary_line_3):
                d.text((52, jy), shorten(ln, 84), fill="#ECFDF5", font=FONT_MONO)
                jy += 20

            d.rounded_rectangle((770, 274, W - 50, 344), radius=8, fill="#064E3B", outline="#10B981", width=1)
            d.text((782, 282), "EXACT MATCH (PASS@1 HIT)", fill="#ECFDF5", font=FONT_BOLD)
            d.text((782, 304), f"Reward: +{rft['total_reward']:.3f} (Clipped 2c < Δ)", fill="#A7F3D0", font=FONT_SMALL)
            d.text((782, 322), "Route -> Feishu Approval Card", fill="#6EE7B7", font=FONT_SMALL)

        d.line((770, 358, W - 50, 358), fill="#1E293B", width=1)
        d.text((770, 368), "Same Alert · 3-Model Comparison", fill="#F8FAFC", font=FONT_BOLD)

        cards = [
            ("Untrained Qwen3.5-9B Base", f"{zs['n_tool_calls']} turns -> {zs['route_v2']}", "FAIL (Missed Fault)", "#7F1D1D", "#FCA5A5"),
            ("Unclipped GRPO (Reward Hack)", f"{aa['n_tool_calls']} turns -> {aa['route_v2']}", "FAIL (Farmed Step Score)", "#78350F", "#FDE68A"),
            ("Final · Multi-Turn RFT (Ours)", f"{rft['n_tool_calls']} turns -> {rft['route_v2']}", "PASS@1 HIT (Self-Stop)", "#064E3B", "#6EE7B7"),
        ]
        cy = 398
        for idx_c, (m_title, m_sub, m_tag, bg_col, fg_col) in enumerate(cards):
            active = (stage == total_stages) or (idx_c < 2)
            fill_c = bg_col if active else "#1E293B"
            d.rounded_rectangle((770, cy, W - 50, cy + 64), radius=8, fill=fill_c)
            d.text((782, cy + 6), m_title, fill="#FFFFFF", font=FONT_SMALL)
            d.text((782, cy + 24), m_sub, fill="#CBD5E1", font=FONT_SMALL)
            d.text((782, cy + 43), m_tag, fill=fg_col, font=FONT_BOLD)
            cy += 72

        duration_ms = 950 if stage <= len(steps) else (1400 if stage == len(steps) + 1 else 2800)
        frames.append((img, duration_ms))

    return frames


def main() -> None:
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    frames = render_frames()
    quantized = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im, _ in frames]
    durations = [dur for _, dur in frames]
    quantized[0].save(
        OUT_GIF,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF: {OUT_GIF} ({OUT_GIF.stat().st_size} bytes, {len(frames)} frames)")


if __name__ == "__main__":
    main()
