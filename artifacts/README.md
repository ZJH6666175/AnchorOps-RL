# 训练曲线与评测产物说明（`artifacts/`）

本目录保存 `AnchorOps-RL`（`Qwen3.5-9B` 12 类线性层 LoRA）在 **v3 闭环实验**中落盘的真实训练日志与曲线数据，所有评测口径均统一对齐至主报告 [`reports/v3_final/v3_six_way_final_eval.md`](../reports/v3_final/v3_six_way_final_eval.md)（31 题零泄漏活容器冻结集 × 8 次采样 = 248 条轨迹/模型）。

---

## 1. 在线多轮 GRPO 30 步完整训练曲线（`Arm A` vs `Arm B`）

- **曲线数据文件**：[`curves/grpo_v3_arm_a_vs_arm_b.json`](curves/grpo_v3_arm_a_vs_arm_b.json)（含 `score_mean`、`mean_r_out`、`kl_loss`、`ppo_kl`、`pg_clipfrac`、`entropy`、`response_len_mean`、显存与耗时）
- **过程限幅阈值扫描消融数据**：[`curves/process_scale_ablation.json`](curves/process_scale_ablation.json)、[`../reports/v3_final/v3_process_scale_ablation.md`](../reports/v3_final/v3_process_scale_ablation.md)
- **可视化图表**：[`../assets/grpo_training_curves.svg`](../assets/grpo_training_curves.svg)（6 联完整训练动态）、[`../assets/process_scale_ablation.svg`](../assets/process_scale_ablation.svg)（$2c/\Delta$ 相变消融）
- **实验配置**：单张 `NVIDIA A800-80GB`（`veRL + vLLM colocate`，`gpu_memory_utilization=0.30`），每步 `6` 道告警 × `G=8` 条并发活容器轨迹 = **48 条轨迹/步**，连续训练 **30 步（每组 1,440 条训练轨迹）**，`low_var_kl` 系数 `β = 0.001`。

| 对照组 | Step 1 → Step 30 训练总分 (`score_mean`) | Step 1 → Step 30 真实结果分 (`r_out`) | `kl_loss` 峰值 | FSDP Actor 显存峰值 (`alloc / reserved`) | 单步平均耗时 (`step / gen`) | 累计攻克训练题数 (`/ 41`) |
|---|---|---|---|---|---|---|
| **Arm A（未限幅过程奖励相加）** | `4.289 → 4.582`（虚高上涨） | `0.229 → 0.206`（真实能力下滑） | `0.0279` | `33.7 GB / 46.8 GB` | `785s / 442s` | `27 / 41` |
| **Arm B（结果主导 + 过程限幅 $2c < \Delta$）** | `-0.660 → -0.815`（含严苛反幻觉扣分） | `0.192 → 0.229`（稳步上升） | `0.0272` | `33.7 GB / 46.8 GB` | `765s / 428s` | **`31 / 41`** |

> **关键观察**：
> 1. **奖励刷分（Reward Hacking）直接可见**：`Arm A` 的训练总分从 `4.29` 涨到 `4.58`，但剥离过程分后的真实结果分 `r_out` 反而从 `0.229` 跌到 `0.206`（冻结集路由准确率退化 `-7.7pp`）；`Arm B` 裁剪过程奖励上限后，真实结果分稳步上升，累计无幻觉攻克训练题数提升至 `31/41`（三组探索池合计覆盖 `35/41`）。
> 2. **KL 与显存稳定性**：`low_var_kl` 全程保持在 `0.028` 以内，无策略崩塌；FSDP2 `bf16 param_offload` 将训练侧峰值显存控制在 `46.8 GB` 以内，与 `vLLM (0.30)` 稳定共驻单张 80GB 显卡。

---

## 2. 原生多轮 SFT 与多轮 RFT 训练日志

- **原生多轮 SFT（63 条教师轨迹，`cutoff_len=16384`，3 Epochs）**：[`curves/sft-native/trainer_log.jsonl`](curves/sft-native/trainer_log.jsonl)、[`curves/sft-native/all_results.json`](curves/sft-native/all_results.json)
- **多轮 RFT（63 条教师轨迹 + 64 条 RL 严选探索轨迹，3 Epochs）**：[`curves/rft-native/trainer_log.jsonl`](curves/rft-native/trainer_log.jsonl)、[`curves/rft-native/all_results.json`](curves/rft-native/all_results.json)

---

## 3. 历史版本说明（为何废弃早期 13 场景评测数字）

仓库早期探索阶段曾使用过一套 **13 场景初版评测**（当时不同模型采样行数不齐：`23～37` 行，包含 3 道与冷启动 SFT 同源的告警，且早期 15 步试跑未开启训练指标落盘，曾测出 `route_accuracy = 0.36 → 0.46 → 0.64` 的偏高数字）。

复盘发现该初版评测存在**同源数据重叠、样本数不齐、Milvus 检索记忆未隔离、无统计置信区间**四项缺陷，因此在 v3 阶段已**彻底废弃**该口径，重建了开训前锁定的 **31 题零泄漏冻结集**（并将那 3 道历史同源题永久隔离至 `held_out_leaked` 切片单独做污染审计）。请一律以 [`reports/v3_final/v3_six_way_final_eval.md`](../reports/v3_final/v3_six_way_final_eval.md) 中的 31 题冻结集数据为准。
