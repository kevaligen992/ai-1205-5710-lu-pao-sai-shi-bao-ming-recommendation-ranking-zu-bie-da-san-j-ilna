# 架构与核心设计 · Marathon Race Rank (`marathon_race_rank`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：针对城市路跑赛事推荐场景，完成跑者配速/PB 完赛适配精排、温度校准与非路跑 OOD 拒识、半开抽签窗口临截报指数提权、Welford Z-Score 异构融合与 IPS 位置纠偏、滑动窗距离组别打散重排、Hamilton 最大余额配额守恒，以及策略版本 WAL 跨三模块缓存失效传播。
- **业务场景**：路跑报名推荐算法与后端工程师在纯 CPU 离线环境中校验多约束重排、截报边界、配额守恒与策略热切回滚。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `配速完赛适配与校准` | 计算 Riegel PB 达标率、稳定 Softmax 温度校准与非路跑 OOD 拒识 | `src/marathon_race_rank/pace_utility_scorer/utility_model.py` `src/marathon_race_rank/pace_utility_scorer/contracts.py` `src/marathon_race_rank/pace_utility_scorer/service.py` | `tests/test_pace_utility_scorer.py` |
| 校验 `[reg_open, reg_close)` 半开窗口并计算指数衰减提权 | `POST /api/v1/races/cutoff` | `src/marathon_race_rank/lottery_cutoff_decay/cutoff_urgency.py` `src/marathon_race_rank/lottery_cutoff_decay/contracts.py` `src/marathon_race_rank/lottery_cutoff_decay/service.py` | `tests/test_lottery_cutoff_decay.py` |
| 基于 MMR 与滑动窗上限打散 `Full 42k`/`Half 21k`/`10k`/`Trail 50k` | `POST /api/v1/races/diversify` | `src/marathon_race_rank/distance_tier_spread/sliding_diversifier.py` `src/marathon_race_rank/distance_tier_spread/contracts.py` `src/marathon_race_rank/distance_tier_spread/service.py` | `tests/test_distance_tier_spread.py` |
| `主办方配额与冲突裁决` | 执行 Hamilton 最大余额分摊与确定性优先级规则裁决 | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py` `src/marathon_race_rank/organizer_cap_window/contracts.py` `src/marathon_race_rank/organizer_cap_window/service.py` | `tests/test_organizer_cap_window.py` |
| `曝光疲劳与位置纠偏` | 用 Welford Z-Score 融合异构信号、IPS 纠偏与曝光疲劳惩罚 | `src/marathon_race_rank/runner_fatigue_guard/fatigue_penalizer.py` `src/marathon_race_rank/runner_fatigue_guard/contracts.py` `src/marathon_race_rank/runner_fatigue_guard/service.py` | `tests/test_runner_fatigue_guard.py` |
| `策略版本管理与缓存传播` | 校验阶段 DAG 无环并提交版本 WAL，联动失效下游三模块缓存 | `src/marathon_race_rank/race_rank_versioner/policy_wal.py` `src/marathon_race_rank/race_rank_versioner/contracts.py` `src/marathon_race_rank/race_rank_versioner/service.py` | `tests/test_race_rank_versioner.py` |
| `重排审计与空集安全评估` | 计算空集/零相关安全 NDCG/MRR/ILD 并持久化 SQLite 审计台账 | `src/marathon_race_rank/marathon_rerank_log/rerank_ledger.py` `src/marathon_race_rank/marathon_rerank_log/contracts.py` `src/marathon_race_rank/marathon_rerank_log/service.py` | `tests/test_marathon_rerank_log.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 多条主办方/医疗/赞助限流规则同时命中同一主体：按 `(priority, rule_id)` 显式排序裁决并输出冲突记录 | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py:17` | `tests/test_organizer_cap_window.py::TestOrganizerCapWindow::test_rule_conflict_resolution_order_independent` |
| INV-02 | 报名窗口 `reg_open` / `reg_close` 端点与多时区混用：统一归约 UTC 并执行严格半开区间 `[reg_open, reg_close)` | `src/marathon_race_rank/lottery_cutoff_decay/cutoff_urgency.py:28` | `tests/test_lottery_cutoff_decay.py::TestLotteryCutoffDecay::test_half_open_boundary_reg_open_and_reg_close` |
| INV-03 | 距离组别按权重取整分配名额出现尾差：Hamilton 最大余额法补齐余数并强制守恒断言 | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py:51` | `tests/test_organizer_cap_window.py::TestOrganizerCapWindow::test_hamilton_largest_remainder_conserves_exact_sum` |
| INV-04 | 极端完赛分差或高海拔惩罚导致 Logits 达 `±500`：最大值平移稳定 Softmax 与 LogSumExp 并对齐 60 位 Decimal 基线 | `src/marathon_race_rank/pace_utility_scorer/utility_model.py:26` | `tests/test_pace_utility_scorer.py::TestPaceUtilityScorer::test_extreme_logits_softmax_oracle_parity` |
| INV-05 | 全部被过滤后的空候选集或全零相关列表评估 NDCG/ILD：三态显式状态码分流返回 `0.0` 并单列空查询计数 | `src/marathon_race_rank/marathon_rerank_log/rerank_ledger.py:27` | `tests/test_marathon_rerank_log.py::TestMarathonRerankLog::test_empty_candidate_list_safe_ndcg_mrr_ild` |
| INV-06 | 游泳/骑行或越界赛事混入候选池且置信度未校准：白名单+物理边界+自由能门限拒识 OOD，并以温度缩放降低 ECE | `src/marathon_race_rank/pace_utility_scorer/utility_model.py:84` | `tests/test_pace_utility_scorer.py::TestPaceUtilityScorer::test_ood_non_running_and_extreme_events_rejected` |
| INV-07 | 完赛概率与临截报提权量纲相差百倍且头部曝光偏置明显：Welford Z-Score 尺度不变归一融合 + 裁剪 IPS 逆倾向纠偏 | `src/marathon_race_rank/runner_fatigue_guard/fatigue_penalizer.py:28` | `tests/test_runner_fatigue_guard.py::TestRunnerFatigueGuard::test_heterogeneous_scale_invariance_vs_naive_sum` |
| INV-08 | 阶段依赖成环或修改策略配额/半衰期后下游复用陈旧缓存：Kahn+DFS 阶段环检测，提交 `(edition_id, config_hash)` 后联动失效三模块缓存 | `src/marathon_race_rank/race_rank_versioner/service.py:47` | `tests/test_race_rank_versioner.py::TestRaceRankVersioner::test_publish_invalidates_all_three_downstream_modules` |
