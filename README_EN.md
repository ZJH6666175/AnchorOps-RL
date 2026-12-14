<div align="center">

# AnchorOps-RL

**Post-Training a Multi-Turn Tool-Use Incident Diagnosis Agent (`SFT → GRPO → RFT`) on a Live 28-Container OpenTelemetry Cluster**

[English](README_EN.md) | [简体中文](README.md) · `Qwen3.5-9B (12-Layer LoRA)` · `veRL + vLLM Colocate (1×A800-80GB)` · `28-Container OpenTelemetry` · [Apache-2.0](LICENSE)

<br/>
<img src="assets/demo_replay.gif" alt="AnchorOps-RL Live 28-Container Rollout Replay" width="95%"/>

</div>

---

## 1. System Positioning: Usable, Trustworthy, Safe-Fallback Tier-1 Triage at `1/190` Cost

In cloud-native microservice incident response (AIOps), each alert typically requires `8–13` read-only tool calls across container logs, Prometheus metrics, Jaeger traces, and historical tickets before reaching a root-cause verdict. Invoking a frontier model (e.g., Claude Opus at **`~$0.773 / alert`**) on every alert incurs high API cost and latency, whereas an off-the-shelf `Qwen3.5-9B` base model achieves only **`23.0%`** 4-field exact diagnosis `Pass@1` (`19.1%` grounded 4-field `Pass@1`) and defers on `50.7%` of real faults.

**AnchorOps-RL does not claim that an unguarded 9B model replaces frontier LLMs.** Instead, it trains and wraps `Qwen3.5-9B` as a **Usable, Trustworthy, and Safe-Fallback Tier-1 Automated Evidence Collector & Triage Model** at **`1/190` unit inference cost (`~$0.004` vs `~$0.773`)** (full analysis in [`reports/v3_final/v3_selective_triage_and_cascade.md`](reports/v3_final/v3_selective_triage_and_cascade.md)):
- **Usable (Root-Cause Localization & 4-Channel Triage)**: On 19 held-out live fault scenarios, achieves **`92.8%` fault category accuracy** (`+18.4pp`), **`84.9%` suspect service localization** (`+12.5pp`), **`80.2%` 4-channel operational triage accuracy** (`56.5% → 80.2%`, **`+23.8pp`** across automated mitigation / Feishu review / code-fix PR / healthy close), and **`55.3%` 4-field exact diagnosis `Pass@1`** (`23.0% → 55.3%`, **`+32.2pp`**, `Pass@8`: **`78.9%`**).
- **Trustworthy (Zero-Label Online Verification)**: Enforcing online tool-grounded key-field verification (`evidence_check.py`) + `≥ 2` distinct signal sources + `0` `PreToolUse` safety denials yields **`90.9%` accepted 4-channel triage precision** in balanced mode and **`88.7%` fine-grained 7-route precision** (`92.5%` channel precision, `100.0%` fact-grounded) in high-precision mode (`conf ≥ 0.80`).
- **Safe-Fallback (Asymmetric Closing Gate Eliminates Silent Missed Faults)**: Requiring higher confidence (`conf ≥ 0.85` + clean fact check) to close an alert as `info_only` resolves **`48.8%` (`121/248`) of alerts directly at Tier-1** while reducing **silent missed real faults from `13.8%` (`21/152`) down to `0.0%` (`0/152`)**—and pre-collects `≥ 2` cross-source observations (`80.9%`) and accurate suspect services (`85.3%`) on escalated alerts, cutting frontier API calls by **`48.8%`** (`48.3%` total cascade cost reduction even under full Opus fallback).

### Measured Cost, Latency, and Single-GPU Resource Profile (`1×A800-80GB`)

| Metric | Frontier API Baseline (Claude Opus) | Tier-1 `Qwen3.5-9B` (`vLLM` on `1×A800`) | Source |
|---|---|---|---|
| **Inference Cost / Alert** | **`~$0.773 / alert`** (`$58.77` across 76 live runs) | **`~$0.004 / alert`** (`248` live episodes in `39.9 min` at `~$1.40/hr` GPU rental) | Cold-start billing vs 248-episode frozen benchmark |
| **Latency / Throughput** | **`157.1s` P50** end-to-end latency | **`9.7s / episode`** batched wall-clock throughput (`avg 8.91` live tool turns) | `opus_20260819` vs `rft_native_clean_val` logs |
| **Online GRPO Step Time** | — | **`764.9s / step`** (`48` live container rollouts/step; `427.7s` in generation + SSH tools) | `gate2_arm_b_layered_v23.log` (30-step mean) |
| **Peak GPU Memory** | — | **`33.7 GB` allocated / `46.8 GB` reserved** (FSDP2 bf16 offload) + `vLLM (util=0.30)` | `actor/perf/max_memory_*` telemetry |

---

## 2. Methodology & Empirical Findings

### 2.1 Diagnosing GRPO Process-Reward Hacking (99.2% Group Variance)
- **Failure Mode (`Arm A`)**: Using zero-label rule-based verifiable rewards (reusing online `PreToolUse` safety hooks and schema checks), adding cumulative signal-coverage credit directly to outcome rewards caused training score to rise (`4.29 → 4.58`) while held-out routing accuracy **dropped from `44.8%` to `37.1%` (`-7.7pp`)**.
- **Variance Decomposition**: Across `1,440` training trajectories, cumulative process rewards accounted for **`99.2%` of within-group variance** ($\mathrm{Var}(R)=\mathrm{Var}(O)+\mathrm{Var}(P)+2\mathrm{Cov}(O,P)$), inverting **`47.4%`** of `(correct, wrong)` trajectory pairs.
- **Fix & Honest Scope (`Arm B`)**: Clipping process shaping strictly inside the minimum outcome reward step ($R = R_{\text{outcome}} + \mathrm{clip}(R_{\text{process}}, -c, c), \; 2c < \Delta = 0.05$) plus **tool-grounded key-field fact verification** (`grpo_v2/evidence_check.py`) recovered **`+7.3pp`** routing accuracy (95% CI `[+1.6, +13.7]`) and restored 4-field `Pass@1` (`26.3% → 31.6%`). Crucially, **`Arm B` (`44.4%` route, `31.6%` 4-field `Pass@1`) restored online RL to parity with initial `SFT v9` (`44.8%` / `32.2%`) rather than directly outperforming SFT on `Pass@1`**, because `SFT v9` was capped by a step-flattened format mismatch.

<div align="center">
<img src="assets/grpo_training_curves.svg" alt="30-Step Logged GRPO Training Dynamics (Arm A vs Arm B)" width="98%"/>
</div>

- **Full 30-Step RL Dynamics ([`artifacts/curves/grpo_v3_arm_a_vs_arm_b.json`](artifacts/curves/grpo_v3_arm_a_vs_arm_b.json))**:
  - **Score vs True Outcome Divergence**: `Arm A` training score rises (`4.29 → 4.58`) while true `r_out` drops (`0.229 → 0.206`); `Arm B` raises `r_out` (`0.192 → 0.229`) and solves `31/41` train alerts (`27/41` in `Arm A`).
  - **Entropy, Length & Trust Region**: Policy entropy remains healthy in `[0.79, 1.10]` (zero collapse); multi-turn response length stays compact at `3.4k–4.2k tokens` (no verbosity hacking); with `ppo_epochs=1` and `low_var_kl` (`β = 0.001`), `pg_clipfrac` stays within `1.57%–5.82%` and `kl_loss < 0.028`.

### 2.1.1 Algorithmic Ablation: Sweeping Clipping Ratio $2c/\Delta$ Across 180 Real GRPO Groups

In critic-free group-relative algorithms (GRPO / RLOO), any additive dense shaping $R = O + P$ hijacks the policy gradient whenever $\mathrm{Cov}_g(P, R) / \mathrm{Var}_g(R) \to 1$. Sweeping the clipping ratio $2c/\Delta$ ($R(c) = O + \mathrm{clip}(P - P_{\text{med}}, -c, +c), \; \Delta = 0.10$) offline across **`180` real training groups (`1,440` live container trajectories, `3,550` outcome-differing pairs)** reveals a sharp phase transition at $2c/\Delta = 1$:

<div align="center">
<img src="assets/process_scale_ablation.svg" alt="Offline 2c/Delta Clipping Ratio Phase Transition Ablation" width="98%"/>
</div>

| Ratio `2c / Δ` | Clip `c` | Outcome Pair Inversion | Process Var Share | Spray-Top Hijack | `Zero-Var` Dead Groups | Equal-Outcome Tie-Break | Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0.00` (Pure Outcome) | `0.000` | `0.00%` | `0.00%` | `0.00%` | **`1.67%`** | `0.00%` | Sparse / Dead Tie Groups |
| **`0.90` (Deployed)** | **`0.045`** | **`0.00%`** | **`13.38%`** | **`0.00%`** | **`0.00%`** | **`48.74%`** | **Order-Preserving Sweet Spot** |
| `1.00` (Boundary) | `0.050` | `0.00%` | `15.76%` | `0.00%` | `0.00%` | `48.74%` | Critical Threshold ($2c = \Delta$) |
| `1.50` | `0.075` | **`9.87%`** | `28.36%` | `1.67%` | `0.00%` | `49.58%` | Immediate Inversion Onset |
| `5.00` | `0.250` | **`22.48%`** | **`78.23%`** | `11.67%` | `0.00%` | `63.00%` | Process Variance Takeover |
| `Unclipped` (`Arm A`) | `∞` | **`39.97%`** | **`98.40%`** | **`26.67%`** | `0.00%` | `96.23%` | Severe Reward-Hacking Regime |

`Arm B` additionally disables per-group std division (`norm_adv_by_std_in_grpo=False`, avoiding noise amplification in low-variance groups) using an offline-calibrated global scale $1/\mathbb{E}[\mathrm{std}_g(B)] = 2.63$.

### 2.2 Fixing SFT Format Mismatch (`+14.9pp`) & Distilling RL Exploration via RFT
- **Native Multi-Turn SFT**: Step-split `SFT v9` caused `81.9%` of rollouts to rely on turn-limit wrap-up prompts. Rebuilding the **exact same 63 teacher traces** into `16k` native multi-turn conversations raised voluntary self-stopping from `8.5% → 62.1%`, routing accuracy by **`+14.9pp`** (`44.8% → 59.7%`, 95% CI `[+3.2, +27.4]`), and 4-field exact `Pass@1` by **`+16.4pp`** (`32.2% → 48.7%`, 95% CI `[+5.3, +27.6]`).
- **Role of GRPO (`Pass@k`) + RFT (`Pass@1`)**: Online GRPO's value lies in **exploring unseen zero-demonstration alerts** (`Arm B` solved `31/41` train alerts; `35/41` across `3,696` total RL rollouts, including `8` alerts with `0` hits in the first 15 steps). Filtering `64` zero-hallucination, zero-overreach RL trajectories (`25` unseen alerts) for **Rejection Sampling Fine-Tuning (RFT)** pushed suspect service localization from `76.3% → 84.9%`, **4-field exact `Pass@1` from `48.7% → 55.3%`** (`+32.2pp` over untrained base, `Pass@8`: **`78.9%`**), and **grounded 4-field `Pass@1` from `35.5% → 44.1%`** (`Pass@8`: `57.9% → 78.9%`, **`+21.0pp`**), while lowering hallucination by `4.5pp` (`25.0% → 20.5%`).

---

## 3. Architecture & Pipeline

<div align="center">
<img src="assets/system_architecture.svg" alt="System Architecture" width="98%"/>
<br/><br/>
<img src="assets/reward_and_pipeline.svg" alt="Reward Variance Decomposition & Post-Training Pipeline" width="98%"/>
</div>

---

## 4. 31-Alert Zero-Leakage Held-Out Evaluation (`248` Live Rollouts / Model)

| Stage / Model | Fault `Kind Acc` | Fault `Service Acc` | **4-Field Exact `Pass@1` (`Pass@8`)**\* | **Grounded 4-Field `Pass@1` (`Pass@8`)**\* | Route Acc (n=31) | Valid JSON (Self-Stop / Limit) | Grounded Rate | Avg Turns | Overlap Audit (3)\*\* |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **0. Untrained `Qwen3.5-9B` Base** | 74.3% | 72.4% | **23.0%** (47.4%) | **19.1%** (42.1%) | 33.1% | 89.5% (8.5% / 81.0%) | 75.4% | 13.10 | 4.2% |
| **1. Step-Split Cold-Start SFT** | 77.6% | 75.7% | **32.2%** (63.2%) | **21.7%** (57.9%) | 44.8% | 90.3% (8.5% / 81.9%) | 71.0% | 10.40 | 4.2% |
| **2. Unclipped GRPO (`Arm A`)** | 78.9% | 75.7% | **26.3%** (57.9%) | **22.4%** (57.9%) | 37.1% (**-7.7pp**) | 90.7% (5.2% / 85.5%) | 75.8% | 10.08 | 4.2% |
| **3. Clipped Process GRPO (`Arm B`)** | 82.2% | 76.3% | **31.6%** (57.9%) | **23.0%** (52.6%) | 44.4% (**+7.3pp vs 2**) | 91.5% (9.7% / 81.9%) | 73.8% | 10.08 | 4.2% |
| **4. Native Multi-Turn SFT** | 88.8% | 76.3% | **48.7%** (68.4%) | **35.5%** (57.9%) | **59.7%** (**+14.9pp vs 1**) | 95.2% (**62.1%** / 33.1%) | 71.4% | 9.16 | 16.7% |
| **5. Final Multi-Turn RFT** | **92.8%** | **84.9%** | **55.3% (78.9%)** | **44.1% (78.9%)** | 56.5% (**+23.4pp vs 0**) | **96.4%** (46.4% / 50.0%) | **76.6%** | **8.91** | 20.8% |

> - \* **`4-Field Exact Pass@1` (`outcome_full`)** requires `suspect_service + kind + remediation_type + route` all exact (`+32.2pp`, 95% CI `[+19.1, +46.7]`); **`Grounded 4-Field Pass@1`** additionally requires zero untraceable key-field claims (`+25.0pp`, 95% CI `[+10.5, +40.1]`). Under the auxiliary RL training-bonus criterion that also penalizes any intermediate exploratory Bash retry (`n_invalid_turns == 0`), progression is `2.6% → 11.8% → 18.4% → 26.3%` ([`v3_six_way_final_eval.md`](reports/v3_final/v3_six_way_final_eval.md)).
> - **Asymmetric Online Verifiable Triage Gate ([`v3_selective_triage_and_cascade.md`](reports/v3_final/v3_selective_triage_and_cascade.md))**: Requiring `0` hallucinated anchors + `≥ 2` signal sources + `0` Hook blocks + asymmetric closing confidence (`act ≥ 0.60, info_only ≥ 0.85`) resolves **`48.8%` (`121/248`) of alerts at `$0.004`/alert** with **`0.0%` (`0/152`) silent missed real faults** (`88.7%` route precision at `act ≥ 0.80`).
> - \*\* **`Overlap Audit (3)`**: 3 quarantined historical SFT-overlapping alerts excluded from all 31-alert metrics.

---

## 5. Limitations

1. **Benchmark Scale & Confidence Intervals**: Because live container evaluation requires fault injection, stabilization, and cluster reset (~40 min per 248 rollouts), the dataset contains `41` training and `31` held-out alerts (`19` active faults). Single-step RFT over Native Multi-Turn SFT (`+6.6pp` on 4-field `Pass@1`, `+8.6pp` on service localization, `+21.0pp` on grounded `Pass@8`) has a wide single-step 95% CI on 19 fault alerts. Results primarily validate the reward anti-hacking and format-alignment methodology rather than large-scale SOTA claims.
2. **Tier-1 Selective Scope**: Rather than replacing frontier LLMs autonomously on every incident, the 9B model is deployed behind the Asymmetric Online Verifiable Gate (`48.8%` direct Tier-1 closure, `0.0%` silent missed faults) while forwarding pre-collected multi-source evidence bundles (`80.9%` multi-source, `85.3%` service-accurate) on escalated cases.

---

## 6. Interactive Sandbox (Zero-GPU)

```bash
pip install gradio
python demo/app.py
```

## License

Apache-2.0 License ([LICENSE](LICENSE)).
