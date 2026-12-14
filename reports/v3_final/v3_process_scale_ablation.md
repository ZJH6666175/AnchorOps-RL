# Offline Counterfactual Ablation: Process-Reward Clipping Ratio Sweep (`2c / Δ`)

Evaluated on **`180` real GRPO training groups (`1,440` live 28-container trajectories, `3,550` outcome-differing pairs)** logged during `Arm A`:

$$R(c) = R_{\text{outcome}} + \mathrm{clip}(R_{\text{process}} - P_{\text{med}},\ -c,\ +c), \qquad \Delta = \min_{O_i \neq O_j} |O_i - O_j| = 0.10$$

| Ratio `2c / Δ` | Clip Bound `c` | Outcome Pair Inversion Rate | Process Variance Share | Tool-Spray Top-1 Hijack | `Zero-Var` Dead Groups | Equal-Outcome Tie-Break | Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0.00` | `0.0000` | **`0.00%`** | `0.00%` | `0.00%` | `1.67%` | `0.00%` | Pure Outcome (Sparse / Dead Groups) |
| `0.25` | `0.0125` | **`0.00%`** | `1.62%` | `0.00%` | `0.00%` | `46.91%` | Order-Preserving (`2c ≤ Δ`) |
| `0.50` | `0.0250` | **`0.00%`** | `5.10%` | `0.00%` | `0.00%` | `46.91%` | Order-Preserving (`2c ≤ Δ`) |
| `0.90` | `0.0450` | **`0.00%`** | `13.38%` | `0.00%` | `0.00%` | `48.74%` | **Deployed Sweet Spot (`2c < Δ`)** |
| `1.00` | `0.0500` | **`0.00%`** | `15.76%` | `0.00%` | `0.00%` | `48.74%` | Order-Preserving (`2c ≤ Δ`) |
| `1.50` | `0.0750` | **`9.87%`** | `28.36%` | `1.67%` | `0.00%` | `49.58%` | Reward-Hacking Regime (`2c > Δ`) |
| `2.00` | `0.1000` | **`9.99%`** | `40.41%` | `2.78%` | `0.00%` | `50.84%` | Reward-Hacking Regime (`2c > Δ`) |
| `5.00` | `0.2500` | **`22.48%`** | `78.23%` | `11.67%` | `0.00%` | `63.00%` | Reward-Hacking Regime (`2c > Δ`) |
| `10.00` | `0.5000` | **`28.22%`** | `92.49%` | `16.67%` | `0.00%` | `68.82%` | Reward-Hacking Regime (`2c > Δ`) |
| `25.00` | `1.2500` | **`37.71%`** | `97.32%` | `26.11%` | `0.00%` | `90.83%` | Reward-Hacking Regime (`2c > Δ`) |
| `Unclipped` | `∞` | **`39.97%`** | `98.40%` | `26.67%` | `0.00%` | `96.23%` | Reward-Hacking Regime (`2c > Δ`) |
