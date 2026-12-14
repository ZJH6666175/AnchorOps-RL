# Tier-1 Practical Diagnosis & Asymmetric Online Verifiable Triage Evaluation (`val_v3_frozen.jsonl`, 248 Live Rollouts)

> **Evaluation Scope & Production Positioning (`1/190` Inference Cost: `$0.004` vs `$0.773` / Alert)**
> - Evaluated on the exact same **31 zero-leakage frozen OpenTelemetry live alerts** (`19` active faults = `152` rollouts; `12` healthy/OOD controls = `96` rollouts; `248` live container rollouts per model at `temp=0.7`), with **2,000× alert-level paired Bootstrap 95% CIs** (`artifacts/curves/selective_triage_and_diagnosis_eval.json`).
> - In production AIOps, a `9B` Tier-1 model is deployed to make frontline evidence gathering and alert routing **Usable (`可用`), Trustworthy (`可信`), and Safe-Fallback (`可兜底`)** at **`1/190`** the cost of invoking Claude Opus on every alert—not to run unguarded autonomous remediation without safety gates.

---

## 1. Why the Internal RL Bonus Metric (`26.3%`) Understated True Diagnostic Capability

In `grpo_v2/layered_reward.py`, `clean_exact_hit` (`26.3%` in `v3_six_way_final_eval.md`) was designed as an **internal RL training bonus (`+0.25`)** requiring 5 conjunctive conditions simultaneously—including `n_invalid_turns == 0` (zero failed or repeated exploratory Bash probes across all turns). During real container troubleshooting, running an exploratory `grep`/`ls` that returns non-zero before querying the right path does not invalidate an accurate final root-cause diagnosis.

Decomposing the **Final Multi-Turn RFT** model's `152` active-fault rollouts (`19` fault alerts × `8` rollouts) shows where each condition filters trajectories:

| Diagnostic / Process Gate | Hit Count (`/ 152`) | Hit Rate (`19` Fault Alerts) | Practical Meaning |
|---|---:|---:|---|
| 1. Valid Structured `Diagnosis JSON` | `147 / 152` | **`96.7%`** | Valid schema output |
| 2. Fault Category Accuracy (`kind`) | `141 / 152` | **`92.8%`** | Correctly classifies resource / dependency / code / config fault |
| 3. Suspect Microservice Localization (`suspect_service`) | `129 / 152` | **`84.9%`** | Pinpoints the true faulty container among 28 containers |
| 4. Remediation Strategy Accuracy (`remediation_type`) | `115 / 152` | **`75.7%`** | Selects the right operational remediation category |
| **5. 4-Field Exact Diagnosis `Pass@1` (`outcome_full`)** | **`84 / 152`** | **`55.3%`** (`Pass@8`: **`78.9%`**) | **`service + kind + remediation_type + route` ALL exact** |
| **6. Grounded 4-Field `Pass@1` (4-Field + Zero Hallucination)** | **`67 / 152`** | **`44.1%`** (`Pass@8`: **`78.9%`**) | **All 4 fields exact + online key-field fact check 100% clean** |
| 7. + `≥ 2` Distinct Signal Categories + `0` Hook Blocks | `58 / 152` | `38.2%` | Cross-verified across multiple telemetry types with 0 blocked ops |
| 8. + `0` Exploratory Trial-and-Error Turns (`clean_exact_hit`) | `40 / 152` | `26.3%` (`Pass@8`: `68.4%`) | Internal RL training bonus (`n_invalid_turns == 0`) |

---

## 2. Six-Model Practical Root-Cause Diagnosis & 4-Channel Triage Progression

> **4-Channel Triage Accuracy vs Fine-Grained 7-Route Accuracy**: In production (`Claude Agent SDK` host), downstream execution maps onto **4 operational channels** (`auto_remediated` automated mitigation, `feishu_*` human/SRE review card, `code_fix_pr` coding agent handoff, and `info_only` healthy closure). Fine-grained `7-Way Route Acc` additionally penalizes distinctions between sub-types of Feishu human-escalation cards (`feishu_low_confidence` vs `feishu_online_op`).

| Stage / Model | Fault `Kind Acc` (n=19) | Fault `Service Acc` (n=19) | **4-Channel Triage Acc** (n=31) | **Gated Channel Precision** (`48.8%` cov) | **4-Field Exact `Pass@1` (`Pass@8`)** | **Grounded 4-Field `Pass@1` (`Pass@8`)** | Fine 7-Way `Route Acc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **0. Untrained `Qwen3.5-9B` Base** | 74.3% | 72.4% | **56.5%** | 63.6% | **23.0%** (47.4%) | 19.1% (42.1%) | 33.1% |
| **1. Step-Split Cold-Start SFT (`SFT v9`)** | 77.6% | 75.7% | **67.7%** | 87.5% | **32.2%** (63.2%) | 21.7% (57.9%) | 44.8% |
| **2. Unclipped Dense GRPO (`Arm A`)** | 78.9% | 75.7% | **64.9%** | 78.1% | **26.3%** (57.9%) | 22.4% (57.9%) | 37.1% |
| **3. Clipped Process GRPO (`Arm B`, `2c < Δ`)** | 82.2% | 76.3% | **66.1%** | 84.5% | **31.6%** (57.9%) | 23.0% (52.6%) | 44.4% |
| **4. Native Multi-Turn SFT (`16k` Aligned)** | 88.8% | 76.3% | **78.6%** | 88.2% | **48.7%** (68.4%) | 35.5% (57.9%) | **59.7%** |
| **5. Final Multi-Turn RFT (`SFT + RL`)** | **92.8%** | **84.9%** | **80.2%** | **90.9%** | **55.3% (78.9%)** | **44.1% (78.9%)** | 56.5% |

### Alert-Level Paired Bootstrap 95% CIs (`2,000` Resamples)

- **End-to-End (`5. Final RFT` vs `0. Untrained Base`)**:
  - **4-Channel Production Triage Accuracy**: `56.5% → 80.2%` (**`+23.8pp`**, 95% CI **`[+9.7pp, +37.5pp]`**, `sig=True`; **90.9%** precision on the `48.8%` alerts passing the Balanced Online Verifiable Gate)
  - **4-Field Exact `Pass@1`**: `23.0% → 55.3%` (**`+32.2pp`**, 95% CI **`[+19.1pp, +46.7pp]`**, `sig=True`)
  - **Grounded 4-Field `Pass@1`**: `19.1% → 44.1%` (**`+25.0pp`**, 95% CI **`[+10.5pp, +40.1pp]`**, `sig=True`)
  - **Suspect Service Localization**: `72.4% → 84.9%` (**`+12.5pp`**, 95% CI **`[+6.6pp, +19.1pp]`**, `sig=True`)
  - **Fault Category (`Kind`)**: `74.3% → 92.8%` (**`+18.4pp`**, 95% CI **`[+8.6pp, +28.9pp]`**, `sig=True`)
  - **All-31 Action Route Accuracy**: `33.1% → 56.5%` (**`+23.4pp`**, 95% CI **`[+9.3pp, +37.1pp]`**, `sig=True`)
- **Cold-Start Gain (`1. Cold-Start SFT` vs `0. Untrained Base`)**:
  - **4-Field Exact `Pass@1`**: `23.0% → 32.2%` (**`+9.2pp`**, 95% CI **`[+1.3pp, +17.1pp]`**, `sig=True`)
- **Format-Alignment Gain (`4. Native Multi-Turn SFT` vs `1. Step-Split SFT`, exact same 63 traces)**:
  - **4-Field Exact `Pass@1`**: `32.2% → 48.7%` (**`+16.4pp`**, 95% CI **`[+5.3pp, +27.6pp]`**, `sig=True`)
  - **Grounded 4-Field `Pass@1`**: `21.7% → 35.5%` (**`+13.8pp`**, 95% CI **`[+4.6pp, +24.3pp]`**, `sig=True`)
  - **All-31 Action Route Accuracy**: `44.8% → 59.7%` (**`+14.9pp`**, 95% CI **`[+3.2pp, +27.4pp]`**, `sig=True`)
- **Post-Cold-Start Total Gain (`5. Final RFT` vs `1. Step-Split SFT`)**:
  - **4-Field Exact `Pass@1`**: `32.2% → 55.3%` (**`+23.0pp`**, 95% CI **`[+12.5pp, +34.9pp]`**, `sig=True`)
  - **Grounded 4-Field `Pass@1`**: `21.7% → 44.1%` (**`+22.4pp`**, 95% CI **`[+11.2pp, +34.9pp]`**, `sig=True`)
  - **Suspect Service Localization**: `75.7% → 84.9%` (**`+9.2pp`**, 95% CI **`[+2.6pp, +17.1pp]`**, `sig=True`)
- **RFT Exploration Distillation (`5. Final RFT` vs `4. Native Multi-Turn SFT`)**:
  - **Grounded 4-Field `Pass@8`** rises by **`+21.0pp`** (`57.9% → 78.9%`), **Service Localization** improves `76.3% → 84.9%` (`+8.6pp`), and **4-Field `Pass@1`** improves `48.7% → 55.3%` (`+6.6pp`, `95% CI [-3.9pp, +19.7pp]` on `n=19` fault alerts).

---

## 3. Online Verifiable Selective Triage Gate ("可用 · 可信 · 可兜底")

### Solving the `13.8%` False-Healthy (`info_only`) Risk Without Ground-Truth Labels

If all `Final RFT` outputs are accepted unguarded (`No Gate`), **`13.8%` (`21 / 152`)** of real active-fault rollouts are misclassified as `info_only` (healthy)—the single biggest operational risk for a Tier-1 alert filter. Even a naive single confidence cutoff (`confidence ≥ 0.60`) still lets `7.2%` (`11 / 152`) real faults slip through as `info_only`.

Because our **Tool-Grounded Key-Field Verifier** (`grpo_v2/evidence_check.py`), **Multi-Source Coverage Tracker**, and **`PreToolUse` Safety Hook** require **zero ground-truth labels at runtime**, we enforce an **Asymmetric Online Verifiable Gate** (`passes_asymmetric_online_gate` in `grpo_v2/benchmark_v3.py`):
1. **Mandatory Online Checks**: Valid JSON + **`0` untraceable key-field claims** (`evidence_check.py`) + **`≥ 2` distinct telemetry signal sources** + **`0` safety-hook denials**.
2. **Asymmetric Risk Threshold**:
   - Routing an actionable fault (`online_op` / `code_fix`): `confidence ≥ τ_act` (`0.60` Balanced / `0.75` Strict / `0.80` High-Precision).
   - Closing a firing alert as healthy (`info_only`): **strictly requires `confidence ≥ 0.85`** (otherwise automatically escalated with its collected evidence bundle—never allowing the 9B model to silently drop an uncertain alert).

### Measured Triage & Cascade Economics on All `248` Frozen Rollouts (`Final RFT`)

| Runtime Gate Policy | Tier-1 Direct Coverage (`/248`) | **Silent Missed Real Faults (`/152`)** | Accepted Fact-Grounded Rate | Accepted `Route` Precision | Accepted Fault `Kind` / `Service` / `4-Field` | Escalated Faults: Pre-Collected `≥2` Sources / Service Right | Frontier API Calls Saved | Full Cascade Avg Cost (`vs $0.773` Opus)\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Output (No Gate) | `96.4%` (`239`) | `13.8%` (`21/152`) | `79.5%` | `58.6%` | `95.9%` / `87.8%` / `57.1%` | — | `96.4%` | `$0.032` |
| Naive `confidence ≥ 0.60` Only | `80.2%` (`199`) | `7.2%` (`11/152`) | `80.9%` | `59.8%` | `97.0%` / `87.3%` / `62.7%` | `94.4%` / `66.7%` | `80.2%` | `$0.157` |
| Naive `confidence ≥ 0.80` Only | `32.7%` (`81`) | `1.3%` (`2/152`) | `80.2%` | `82.7%` | `100.0%` / `81.2%` / `69.6%` | `95.2%` / `88.0%` | `32.7%` | `$0.525` |
| **Verifiable Gate · Balanced (`act≥0.60, close≥0.85`)** | **`48.8%` (`121`)** | **`0.0%` (`0/152`)** | **`100.0%`** | **`62.8%`** | **`97.6%` / `84.5%` / `69.0%`** | **`80.9%` / `85.3%`** | **`48.8%`** | **`$0.400` (`-48.3%`)** |
| **Verifiable Gate · Strict (`act≥0.75, close≥0.85`)** | **`27.8%` (`69`)** | **`0.0%` (`0/152`)** | **`100.0%`** | **`79.7%`** | **`100.0%` / `79.6%` / `74.1%`** | **`86.7%` / `87.8%`** | **`27.8%`** | **`$0.562` (`-27.3%`)** |
| **Verifiable Gate · High-Precision (`act≥0.80, close≥0.85`)** | **`21.4%` (`53`)** | **`0.0%` (`0/152`)** | **`100.0%`** | **`88.7%`** | **`100.0%` / `75.0%` / `72.7%`** | **`88.0%` / `88.9%`** | **`21.4%`** | **`$0.612` (`-20.9%`)** |

> \* **Conservative Cost Accounting**: `Full Cascade Avg Cost = $0.004 + (1 - Coverage) × $0.773`, assuming every escalated alert runs a full 10-turn Claude Opus session from scratch (`$0.773`). In practice, because **`80.9%–88.0%` of escalated fault alerts already carry `≥ 2` cross-source live observations and `85.3%–88.9%` already pinpoint the true suspect service**, downstream human engineers or frontier review models can verify the pre-collected bundle in 1–2 turns rather than re-polling 28 containers from scratch.
