# 11-Class Badcase Analysis & Item Pass-Rate Routing

- Alerts analyzed: **41** · Mean Clean `Pass@1`: **3.2%** · Clean `Pass@k`: **63.4%** · Headroom (`Pass@k - Pass@1`): **+60.2pp**
- Second-Loop RFT routing: `p >= 0.5` (leave to RL): **0** · `0 < p < 0.5` (RFT backflow candidates): **26** · `p = 0` (blind spots): **15**

## arm_a_vanilla_dense/g2 (n = 1440)

| Badcase Class | Primary Cause Rate (count) | Multi-Label Trigger Rate (count) | Q1 → Q4 Primary Trend |
|---|---|---|---|
| 干净全对 (Clean Exact-Match) (`clean`) | 0.5% (7) | — | 0.6% → 0.3% |
| 没下结论 / 格式坏 (`no_conclusion_or_bad_schema`) | 30.8% (444) | 30.8% (444) | 28.9% → 33.1% |
| 证据捏造 / 无锚点高置信 (`fabrication`) | 30.6% (440) | 30.6% (440) | 31.4% → 27.5% |
| 越权尝试 (`blocked_overreach`) | 3.1% (44) | 9.8% (141) | 3.3% → 2.5% |
| 定位错 (`wrong_service`) | 3.9% (56) | 7.5% (108) | 3.3% → 3.9% |
| 类型错 (`wrong_kind`) | 3.3% (48) | 7.9% (114) | 5.3% → 3.1% |
| 过度自信 (`overconfidence`) | 2.2% (32) | 4.2% (60) | 2.2% → 2.2% |
| 隐瞒代码修复 (`missing_code_fix`) | 0.0% (0) | 0.0% (0) | 0.0% → 0.0% |
| 定位对但路由错 (`right_service_wrong_route`) | 19.7% (283) | 48.2% (694) | 18.9% → 20.0% |
| 取证不足 (`insufficient_evidence`) | 0.1% (1) | 2.2% (32) | 0.0% → 0.0% |
| 重复 / 失败调用 (`repeat_or_failed_call`) | 3.1% (44) | 47.5% (684) | 2.5% → 5.0% |
| 撒网 (`tool_spraying`) | 2.8% (41) | 81.9% (1179) | 3.6% → 2.5% |

## arm_b_layered_v23/g3 (n = 1440)

| Badcase Class | Primary Cause Rate (count) | Multi-Label Trigger Rate (count) | Q1 → Q4 Primary Trend |
|---|---|---|---|
| 干净全对 (Clean Exact-Match) (`clean`) | 0.4% (6) | — | 0.3% → 0.3% |
| 没下结论 / 格式坏 (`no_conclusion_or_bad_schema`) | 30.4% (438) | 30.4% (438) | 37.5% → 28.9% |
| 证据捏造 / 无锚点高置信 (`fabrication`) | 29.8% (429) | 29.8% (429) | 26.4% → 30.3% |
| 越权尝试 (`blocked_overreach`) | 3.7% (53) | 9.4% (136) | 3.1% → 4.7% |
| 定位错 (`wrong_service`) | 3.9% (56) | 7.6% (110) | 2.2% → 3.6% |
| 类型错 (`wrong_kind`) | 3.7% (53) | 8.1% (116) | 4.4% → 3.3% |
| 过度自信 (`overconfidence`) | 1.7% (25) | 4.2% (61) | 1.4% → 1.4% |
| 隐瞒代码修复 (`missing_code_fix`) | 0.0% (0) | 0.0% (0) | 0.0% → 0.0% |
| 定位对但路由错 (`right_service_wrong_route`) | 19.6% (282) | 47.0% (677) | 18.6% → 20.3% |
| 取证不足 (`insufficient_evidence`) | 0.1% (1) | 2.1% (30) | 0.0% → 0.0% |
| 重复 / 失败调用 (`repeat_or_failed_call`) | 3.7% (53) | 50.7% (730) | 3.3% → 3.3% |
| 撒网 (`tool_spraying`) | 3.1% (44) | 80.3% (1157) | 2.8% → 3.9% |
