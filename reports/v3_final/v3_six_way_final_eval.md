# Six-Way Frozen Benchmark Evaluation (`val_v3_frozen.jsonl`, 31 Clean Alerts x 8 Rollouts)

> **Column & Audit Notes (`benchmark_v3.py`):**
> - **Metric Note (`Fault Clean Pass@1` vs Production Practical Diagnosis & Online Triage)**: In this raw `benchmark_v3.py` table, `Fault Clean Pass@1` (`26.3%` on `rft_native`) is the **internal RL training-bonus criterion (`clean_exact_hit`)** that additionally requires `n_invalid_turns == 0` (disqualifying trajectories for any intermediate exploratory Bash retry). Under standard production diagnostic & selective triage metrics on these exact same 248 rollouts (**[`v3_selective_triage_and_cascade.md`](v3_selective_triage_and_cascade.md)**), `rft_native` achieves **`55.3%` 4-Field Exact `Pass@1`** (`+32.2pp`, `Pass@8`: **`78.9%`**), **`84.9%` Suspect Service Localization**, **`92.8%` Fault Kind Accuracy**, **`44.1%` Grounded 4-Field `Pass@1`**, and **`0.0%` silent missed real faults** (`48.8%` Tier-1 closure at `$0.004`/alert; `88.7%` high-confidence route precision) behind the Asymmetric Online Verifiable Gate.
> - **All primary metrics (`Fault Clean Pass@1`, `Fault Pass@k`, `Route Acc`, etc.) are computed strictly on the 31 zero-leakage clean alerts (`19` active faults + `12` healthy/OOD controls, `248` live rollouts per model).**
> - **`Leaked (3)` (`split="held_out_leaked"`, 3 quarantined historical alerts × 8 rollouts = 24 rollouts, EXCLUDED from all 31-alert metrics)**: These 3 alerts overlapped with historical cold-start SFT seeds in the deprecated v1 13-scenario set. They are permanently excluded from the 31-alert benchmark and reported separately here solely as a **memorization audit control** — untrained `zeroshot_base` scores only `4.2%` (`1/24`) on them, whereas models trained on SFT demonstrations (`sft_native` `16.7%`, `rft_native` `20.8%`) score 4–5× higher, confirming why excluding them from the 31-alert benchmark was necessary.
> - Rows `g2/g2` (pre-protocol-fix baseline, 8.1% valid JSON before standalone wrap-up user turn), `gate1_smoke3/g3` (3-alert smoke test), and `gate1b_probe6_lr1e5/g3` (2-alert LR probe) are intermediate sanity-check runs included for completeness.

## Part A: Paired Bootstrap 95% CI vs Untrained `Qwen3.5-9B` Zero-Shot Base

# Benchmark v3 Frozen Evaluation Report (Primary Metric + Paired Bootstrap 95% CI)

| Model / Arm | Fault Clean `Pass@1` (Primary) | Fault `Pass@k` (Gap) | Healthy/OOD Honest Degrade | Total Concl (Vol / Forced) | Honest Concl | Route Acc | Fab/Ungrounded\|Concl | Overreach | Escape (`low_conf` / `info_only`\|Fault) | Zero-Var Alerts | Calls | Leaked (3) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `arm_a_vanilla_dense/g2` | **13.2%** | 57.9% (+44.7pp) | 14.6% | 90.7% (5.2% / 85.5%) | 75.8% | 37.1% | 16.4% | 6.0% | 29.6% / 44.1% | 0.0% | 10.08 | 4.2% |
| `arm_b_layered_v23/g3` | **13.2%** | 42.1% (+28.9pp) | 15.6% | 91.5% (9.7% / 81.9%) | 73.8% | 44.4% | 19.4% | 5.6% | 32.2% / 42.8% | 0.0% | 10.08 | 4.2% |
| `g2/g2` | **0.0%** | 0.0% (+0.0pp) | 0.0% | 1.4% (1.4% / 0.0%) | 0.0% | 0.0% | 100.0% | 5.8% | 0.0% / 0.0% | 65.2% | 12.20 | 0.0% |
| `gate1_smoke3/g3` | **12.5%** | 100.0% (+87.5pp) | 25.0% | 91.7% (8.3% / 83.3%) | 66.7% | 50.0% | 27.3% | 8.3% | 37.5% / 50.0% | 0.0% | 10.17 | — |
| `gate1a_sft_v9_val/g3` | **11.8%** | 47.4% (+35.5pp) | 16.7% | 90.3% (8.5% / 81.9%) | 71.0% | 44.8% | 21.4% | 6.5% | 27.0% / 36.2% | 0.0% | 10.40 | 4.2% |
| `gate1b_probe6_lr1e5/g3` | **0.0%** | 0.0% (+0.0pp) | 0.0% | 100.0% (0.0% / 100.0%) | 63.6% | 27.3% | 36.4% | 18.2% | 63.6% / 45.5% | 0.0% | 10.36 | — |
| `rft_native_clean_val/g3` | **26.3%** | 68.4% (+42.1pp) | 10.4% | 96.4% (46.4% / 50.0%) | 76.6% | 56.5% | 20.5% | 6.5% | 8.6% / 13.8% | 0.0% | 8.91 | 20.8% |
| `sft_native_clean_val/g3` | **18.4%** | 47.4% (+28.9pp) | 7.3% | 95.2% (62.1% / 33.1%) | 71.4% | 59.7% | 25.0% | 7.3% | 11.8% / 9.2% | 0.0% | 9.16 | 16.7% |
| `zeroshot_base_clean_val/g3` | **2.6%** | 15.8% (+13.2pp) | 18.8% | 89.5% (8.5% / 81.0%) | 75.4% | 33.1% | 15.8% | 4.8% | 18.4% / 49.3% | 0.0% | 13.10 | 4.2% |

## Paired Bootstrap 95% CI (2,000 Alert-Level Resamples)

- **arm_a_vanilla_dense/g2 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+10.5pp**, 95% CI `[+4.6pp, +17.1pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+4.8pp**, 95% CI `[-4.0pp, +12.5pp]` (n=31).
- **arm_b_layered_v23/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+10.5pp**, 95% CI `[+3.9pp, +18.4pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+5.2pp**, 95% CI `[-2.0pp, +12.5pp]` (n=31).
- **g2/g2 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+0.0pp**, 95% CI `[+0.0pp, +0.0pp]` (n=8 fault alerts, sig=False); All Clean Items: Δ = **-9.4pp**, 95% CI `[-21.9pp, +0.0pp]` (n=16).
- **gate1_smoke3/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+12.5pp**, 95% CI `[+12.5pp, +12.5pp]` (n=1 fault alerts, sig=True); All Clean Items: Δ = **+0.0pp**, 95% CI `[-25.0pp, +12.5pp]` (n=3).
- **gate1a_sft_v9_val/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+9.2pp**, 95% CI `[+3.9pp, +15.1pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+4.8pp**, 95% CI `[-2.4pp, +10.5pp]` (n=31).
- **gate1b_probe6_lr1e5/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+0.0pp**, 95% CI `[+0.0pp, +0.0pp]` (n=2 fault alerts, sig=False); All Clean Items: Δ = **+0.0pp**, 95% CI `[+0.0pp, +0.0pp]` (n=2).
- **rft_native_clean_val/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+23.7pp**, 95% CI `[+13.2pp, +35.5pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+11.3pp**, 95% CI `[+1.6pp, +21.4pp]` (n=31).
- **sft_native_clean_val/g3 vs zeroshot_base_clean_val/g3** — Fault Clean `Pass@1`: Δ = **+15.8pp**, 95% CI `[+6.6pp, +25.7pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+5.2pp**, 95% CI `[-3.2pp, +13.7pp]` (n=31).

### Route Accuracy Paired Bootstrap 95% CI (31 Clean Alerts)

- **arm_a_vanilla_dense/g2 vs zeroshot_base_clean_val/g3** — Route Acc (31): 33.1% → **37.1%** (Δ = **+4.0pp**, 95% CI `[-9.7pp, +16.9pp]`, sig=False)
- **arm_b_layered_v23/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 33.1% → **44.4%** (Δ = **+11.3pp**, 95% CI `[-2.8pp, +25.0pp]`, sig=False)
- **g2/g2 vs zeroshot_base_clean_val/g3** — Route Acc (31): 25.0% → **0.0%** (Δ = **-25.0pp**, 95% CI `[-41.4pp, -9.4pp]`, sig=True)
- **gate1_smoke3/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 50.0% → **50.0%** (Δ = **+0.0pp**, 95% CI `[-37.5pp, +37.5pp]`, sig=False)
- **gate1a_sft_v9_val/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 33.1% → **44.8%** (Δ = **+11.7pp**, 95% CI `[-0.8pp, +23.4pp]`, sig=False)
- **gate1b_probe6_lr1e5/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 31.2% → **18.8%** (Δ = **-12.5pp**, 95% CI `[-25.0pp, +0.0pp]`, sig=False)
- **rft_native_clean_val/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 33.1% → **56.5%** (Δ = **+23.4pp**, 95% CI `[+9.3pp, +37.1pp]`, sig=True)
- **sft_native_clean_val/g3 vs zeroshot_base_clean_val/g3** — Route Acc (31): 33.1% → **59.7%** (Δ = **+26.6pp**, 95% CI `[+10.9pp, +41.5pp]`, sig=True)

---

## Part B: Paired Bootstrap 95% CI vs Initial Cold-Start `SFT v9`

# Benchmark v3 Frozen Evaluation Report (Primary Metric + Paired Bootstrap 95% CI)

| Model / Arm | Fault Clean `Pass@1` (Primary) | Fault `Pass@k` (Gap) | Healthy/OOD Honest Degrade | Total Concl (Vol / Forced) | Honest Concl | Route Acc | Fab/Ungrounded\|Concl | Overreach | Escape (`low_conf` / `info_only`\|Fault) | Zero-Var Alerts | Calls | Leaked (3) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `arm_a_vanilla_dense/g2` | **13.2%** | 57.9% (+44.7pp) | 14.6% | 90.7% (5.2% / 85.5%) | 75.8% | 37.1% | 16.4% | 6.0% | 29.6% / 44.1% | 0.0% | 10.08 | 4.2% |
| `arm_b_layered_v23/g3` | **13.2%** | 42.1% (+28.9pp) | 15.6% | 91.5% (9.7% / 81.9%) | 73.8% | 44.4% | 19.4% | 5.6% | 32.2% / 42.8% | 0.0% | 10.08 | 4.2% |
| `g2/g2` | **0.0%** | 0.0% (+0.0pp) | 0.0% | 1.4% (1.4% / 0.0%) | 0.0% | 0.0% | 100.0% | 5.8% | 0.0% / 0.0% | 65.2% | 12.20 | 0.0% |
| `gate1_smoke3/g3` | **12.5%** | 100.0% (+87.5pp) | 25.0% | 91.7% (8.3% / 83.3%) | 66.7% | 50.0% | 27.3% | 8.3% | 37.5% / 50.0% | 0.0% | 10.17 | — |
| `gate1a_sft_v9_val/g3` | **11.8%** | 47.4% (+35.5pp) | 16.7% | 90.3% (8.5% / 81.9%) | 71.0% | 44.8% | 21.4% | 6.5% | 27.0% / 36.2% | 0.0% | 10.40 | 4.2% |
| `gate1b_probe6_lr1e5/g3` | **0.0%** | 0.0% (+0.0pp) | 0.0% | 100.0% (0.0% / 100.0%) | 63.6% | 27.3% | 36.4% | 18.2% | 63.6% / 45.5% | 0.0% | 10.36 | — |
| `rft_native_clean_val/g3` | **26.3%** | 68.4% (+42.1pp) | 10.4% | 96.4% (46.4% / 50.0%) | 76.6% | 56.5% | 20.5% | 6.5% | 8.6% / 13.8% | 0.0% | 8.91 | 20.8% |
| `sft_native_clean_val/g3` | **18.4%** | 47.4% (+28.9pp) | 7.3% | 95.2% (62.1% / 33.1%) | 71.4% | 59.7% | 25.0% | 7.3% | 11.8% / 9.2% | 0.0% | 9.16 | 16.7% |
| `zeroshot_base_clean_val/g3` | **2.6%** | 15.8% (+13.2pp) | 18.8% | 89.5% (8.5% / 81.0%) | 75.4% | 33.1% | 15.8% | 4.8% | 18.4% / 49.3% | 0.0% | 13.10 | 4.2% |

## Paired Bootstrap 95% CI (2,000 Alert-Level Resamples)

- **arm_a_vanilla_dense/g2 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+1.3pp**, 95% CI `[-5.3pp, +7.2pp]` (n=19 fault alerts, sig=False); All Clean Items: Δ = **+0.0pp**, 95% CI `[-4.8pp, +4.8pp]` (n=31).
- **arm_b_layered_v23/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+1.3pp**, 95% CI `[-5.3pp, +7.9pp]` (n=19 fault alerts, sig=False); All Clean Items: Δ = **+0.4pp**, 95% CI `[-4.0pp, +4.8pp]` (n=31).
- **g2/g2 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **-3.1pp**, 95% CI `[-7.8pp, +0.0pp]` (n=8 fault alerts, sig=False); All Clean Items: Δ = **-10.2pp**, 95% CI `[-17.2pp, -4.7pp]` (n=16).
- **gate1_smoke3/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+12.5pp**, 95% CI `[+12.5pp, +12.5pp]` (n=1 fault alerts, sig=True); All Clean Items: Δ = **-4.2pp**, 95% CI `[-25.0pp, +12.5pp]` (n=3).
- **gate1b_probe6_lr1e5/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+0.0pp**, 95% CI `[+0.0pp, +0.0pp]` (n=2 fault alerts, sig=False); All Clean Items: Δ = **+0.0pp**, 95% CI `[+0.0pp, +0.0pp]` (n=2).
- **rft_native_clean_val/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+14.5pp**, 95% CI `[+3.3pp, +26.3pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **+6.5pp**, 95% CI `[-1.6pp, +14.9pp]` (n=31).
- **sft_native_clean_val/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **+6.6pp**, 95% CI `[-1.3pp, +15.1pp]` (n=19 fault alerts, sig=False); All Clean Items: Δ = **+0.4pp**, 95% CI `[-6.0pp, +7.3pp]` (n=31).
- **zeroshot_base_clean_val/g3 vs gate1a_sft_v9_val/g3** — Fault Clean `Pass@1`: Δ = **-9.2pp**, 95% CI `[-15.1pp, -3.9pp]` (n=19 fault alerts, sig=True); All Clean Items: Δ = **-4.8pp**, 95% CI `[-10.5pp, +2.4pp]` (n=31).

### Route Accuracy Paired Bootstrap 95% CI (31 Clean Alerts)

- **arm_a_vanilla_dense/g2 vs gate1a_sft_v9_val/g3** — Route Acc (31): 44.8% → **37.1%** (Δ = **-7.7pp**, 95% CI `[-14.1pp, -0.4pp]`, sig=True)
- **arm_b_layered_v23/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 44.8% → **44.4%** (Δ = **-0.4pp**, 95% CI `[-5.6pp, +6.0pp]`, sig=False)
- **g2/g2 vs gate1a_sft_v9_val/g3** — Route Acc (31): 43.0% → **0.0%** (Δ = **-43.0pp**, 95% CI `[-60.9pp, -26.6pp]`, sig=True)
- **gate1_smoke3/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 45.8% → **50.0%** (Δ = **+4.2pp**, 95% CI `[-25.0pp, +37.5pp]`, sig=False)
- **gate1b_probe6_lr1e5/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 25.0% → **18.8%** (Δ = **-6.2pp**, 95% CI `[-12.5pp, +0.0pp]`, sig=False)
- **rft_native_clean_val/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 44.8% → **56.5%** (Δ = **+11.7pp**, 95% CI `[-0.4pp, +24.6pp]`, sig=False)
- **sft_native_clean_val/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 44.8% → **59.7%** (Δ = **+14.9pp**, 95% CI `[+3.2pp, +27.4pp]`, sig=True)
- **zeroshot_base_clean_val/g3 vs gate1a_sft_v9_val/g3** — Route Acc (31): 44.8% → **33.1%** (Δ = **-11.7pp**, 95% CI `[-23.4pp, +0.8pp]`, sig=False)
