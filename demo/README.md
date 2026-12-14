---
title: AnchorOps-RL Trajectory & Verifiable Reward Explorer
emoji: 🛠️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Qwen3.5-9B Agentic RL (SFT->GRPO->RFT) Rollout & Reward Lab
---

# AnchorOps-RL: Multi-Turn Trajectory & Verifiable Reward Sandbox

Interactive zero-GPU sandbox for **AnchorOps-RL** — post-training a `Qwen3.5-9B` multi-turn cloud-native fault diagnosis agent (`SFT → GRPO → RFT`) on a live **28-container OpenTelemetry Astronomy Shop** cluster using a single `A800-80GB` GPU.

### What You Can Explore Here
1. **3-Model Live Rollout Comparison**: Inspect real multi-turn tool-use trajectories (`t ≥ T0` log-window isolated) comparing **Untrained `Qwen3.5-9B` Base** vs **Unclipped Dense GRPO (99.2% process-variance reward hacking)** vs **Final Multi-Turn RFT (`4-Field Pass@1: 23.0% → 55.3%`, `Pass@8: 47.4% → 78.9%`, `Service Acc: 84.9%`, `0.0%` gated silent missed faults)**.
2. **Interactive Anti-Hallucination & Verifiable Reward Lab**: Edit the agent's output `Diagnosis JSON` (inject fake metrics, timestamps, or paraphrased summaries) to test **Tool-Grounded Key-Field Verification** and **Outcome-Dominated Clipped Process Reward (`R = R_out + clip(R_proc, -c, c), 2c < Δ`)** in real time.
3. **31-Alert Held-Out Benchmark**: Full 6-model evaluation table with 2,000× alert-level paired Bootstrap 95% confidence intervals.
