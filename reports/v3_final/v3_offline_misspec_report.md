# grpo_v2 reward report

## arm_a_vanilla_dense/g2

records 1712 · usable train 1440 · groups 180 · scoring errors 0

### A. Reward misspecification & 4-row counterfactual

| reward | zero-var dead groups | inversion rate (pairs) | spray-top rate (groups) |
|---|---|---|---|
| orig | 0.0% (180) | 40.6% (3550) | 27.8% (180) |
| r_out | 0.6% (180) | 0.0% (3550) | 0.0% (180) |
| B | 0.0% (180) | 13.9% (3550) | 5.0% (180) |
| B+S | 0.0% (180) | 14.0% (3550) | 5.0% (180) |

B constant within group: 0.0% of groups; S restores a signal in 0.0% of groups.

Within-group variance carried by each reward component (180 non-constant groups): credit 86.1%, step 12.6%, outcome 1.6%, dual_source 0.8%, turn_penalty -0.8%, truncation -0.4%, residual -0.0%

### B. G4 preconditions (scalar broadcast under this run's training reward)

- invalid tool turns: 10.2% of 12497 tool turns; pushed UP by a positive rollout advantage: 51.3%
- all-fail groups: 0; with a non-zero conclusion advantage: — (from S spread: —, mean |c·ΔS| 0.000)
- verdict: **run G4: scalar broadcast mis-credits a non-trivial share of turns**

### B. G4 preconditions (scalar broadcast under v2 scalar B+S re-scored on the same rollouts)

- invalid tool turns: 10.2% of 12497 tool turns; pushed UP by a positive rollout advantage: 38.2%
- all-fail groups: 0; with a non-zero conclusion advantage: — (from S spread: —, mean |c·ΔS| 0.000)
- verdict: **run G4: scalar broadcast mis-credits a non-trivial share of turns**

### C. Behaviour over training (time quartiles)

| quartile | n | r_out | full | kind acc | calls | valid types | invalid turns | blocked | fabrication | hybrid flag (n) | over-conf (n) | top claimed kinds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 360 | 0.185 | 10.0% | 84.0% | 9.500 | 3.908 | 10.9% | 12.8% | 44.1% | — (0) | 45.2% (31) | config 70%, resource 15%, deploy_regression 12% |
| Q2 | 360 | 0.187 | 11.7% | 92.1% | 9.286 | 4.069 | 10.4% | 11.9% | 41.5% | — (0) | 64.7% (17) | config 80%, resource 9%, deploy_regression 8% |
| Q3 | 360 | 0.177 | 8.1% | 88.2% | 9.575 | 4.025 | 10.3% | 8.9% | 48.8% | — (0) | 54.5% (44) | config 73%, resource 12%, deploy_regression 10% |
| Q4 | 360 | 0.174 | 10.6% | 90.0% | 9.517 | 3.983 | 9.4% | 5.6% | 41.1% | — (0) | 55.0% (20) | config 73%, resource 13%, deploy_regression 10% |

## arm_b_layered_v23/g3

records 1712 · usable train 1440 · groups 180 · scoring errors 0

### A. Reward misspecification & 4-row counterfactual

| reward | zero-var dead groups | inversion rate (pairs) | spray-top rate (groups) |
|---|---|---|---|
| r_out | 0.0% (180) | 0.0% (3524) | 0.0% (180) |
| B | 0.0% (180) | 16.4% (3524) | 5.6% (180) |
| B+S | 0.0% (180) | 16.7% (3524) | 5.6% (180) |

B constant within group: 0.0% of groups; S restores a signal in 0.0% of groups.

Within-group variance carried by each reward component (180 non-constant groups): trajectory_penalties 68.9%, outcome 28.6%, deny_repeat 2.2%, shaping_S 0.2%, residual -0.0%

### B. G4 preconditions (scalar broadcast under this run's training reward)

- invalid tool turns: 10.4% of 12408 tool turns; pushed UP by a positive rollout advantage: 44.6%
- all-fail groups: 0; with a non-zero conclusion advantage: — (from S spread: —, mean |c·ΔS| 0.000)
- verdict: **run G4: scalar broadcast mis-credits a non-trivial share of turns**

### C. Behaviour over training (time quartiles)

| quartile | n | r_out | full | kind acc | calls | valid types | invalid turns | blocked | fabrication | hybrid flag (n) | over-conf (n) | top claimed kinds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 360 | 0.164 | 10.6% | 86.7% | 9.444 | 3.933 | 11.4% | 9.4% | 42.2% | — (0) | 60.0% (25) | config 75%, deploy_regression 12%, resource 10% |
| Q2 | 360 | 0.194 | 12.8% | 89.3% | 9.433 | 4.039 | 10.2% | 7.2% | 42.1% | — (0) | 57.9% (19) | config 80%, resource 11%, deploy_regression 8% |
| Q3 | 360 | 0.200 | 13.1% | 88.5% | 9.267 | 3.839 | 9.8% | 9.7% | 44.2% | — (0) | 56.4% (39) | config 70%, resource 15%, deploy_regression 12% |
| Q4 | 360 | 0.190 | 12.5% | 89.1% | 9.456 | 3.931 | 10.1% | 11.4% | 41.8% | — (0) | 65.0% (20) | config 74%, resource 16%, deploy_regression 9% |
