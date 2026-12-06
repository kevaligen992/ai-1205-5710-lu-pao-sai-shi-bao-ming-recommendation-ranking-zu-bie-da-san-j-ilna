# 系统设计文档 · 路跑赛事报名推荐精排与组别打散截报重排（`marathon_race_rank`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：针对城市路跑赛事推荐场景，完成跑者配速/PB 完赛适配精排、温度校准与非路跑 OOD 拒识、半开抽签窗口临截报指数提权、Welford Z-Score 异构融合与 IPS 位置纠偏、滑动窗距离组别打散重排、Hamilton 最大余额配额守恒，以及策略版本 WAL 跨三模块缓存失效传播。
- 使用者与场景：路跑报名推荐算法与后端工程师在纯 CPU 离线环境中校验多约束重排、截报边界、配额守恒与策略热切回滚。
- **业务对象与输出**：对象：跑者城市路跑候选赛事与距离组别滑动窗及抽签截止倒计时；结果：兼顾完赛匹配、组别打散与临截报提权的终排赛事序列
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 配速完赛适配与校准 | 计算 Riegel PB 达标率、稳定 Softmax 温度校准与非路跑 OOD 拒识 | `POST /api/v1/races/score` | `src/marathon_race_rank/pace_utility_scorer/utility_model.py` `src/marathon_race_rank/pace_utility_scorer/contracts.py` `src/marathon_race_rank/pace_utility_scorer/service.py` | `tests/test_pace_utility_scorer.py` |
| 抽签临截报指数提权 | 校验 `[reg_open, reg_close)` 半开窗口并计算指数衰减提权 | `POST /api/v1/races/cutoff` | `src/marathon_race_rank/lottery_cutoff_decay/cutoff_urgency.py` `src/marathon_race_rank/lottery_cutoff_decay/contracts.py` `src/marathon_race_rank/lottery_cutoff_decay/service.py` | `tests/test_lottery_cutoff_decay.py` |
| 距离组别滑动窗打散 | 基于 MMR 与滑动窗上限打散 `Full 42k`/`Half 21k`/`10k`/`Trail 50k` | `POST /api/v1/races/diversify` | `src/marathon_race_rank/distance_tier_spread/sliding_diversifier.py` `src/marathon_race_rank/distance_tier_spread/contracts.py` `src/marathon_race_rank/distance_tier_spread/service.py` | `tests/test_distance_tier_spread.py` |
| 主办方配额与冲突裁决 | 执行 Hamilton 最大余额分摊与确定性优先级规则裁决 | `POST /api/v1/races/quotas` | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py` `src/marathon_race_rank/organizer_cap_window/contracts.py` `src/marathon_race_rank/organizer_cap_window/service.py` | `tests/test_organizer_cap_window.py` |
| 曝光疲劳与位置纠偏 | 用 Welford Z-Score 融合异构信号、IPS 纠偏与曝光疲劳惩罚 | `POST /api/v1/races/fatigue` | `src/marathon_race_rank/runner_fatigue_guard/fatigue_penalizer.py` `src/marathon_race_rank/runner_fatigue_guard/contracts.py` `src/marathon_race_rank/runner_fatigue_guard/service.py` | `tests/test_runner_fatigue_guard.py` |
| 策略版本管理与缓存传播 | 校验阶段 DAG 无环并提交版本 WAL，OCC 并发发布与自动 rebase，联动失效下游缓存 | `POST /api/v1/races/policy/publish` | `src/marathon_race_rank/race_rank_versioner/policy_wal.py` `src/marathon_race_rank/race_rank_versioner/contracts.py` `src/marathon_race_rank/race_rank_versioner/service.py` | `tests/test_race_rank_versioner.py` |
| 重排审计与空集安全评估 | 计算空集/零相关安全 NDCG/MRR/ILD 并持久化 SQLite 审计台账 | `GET /api/v1/races/logs` | `src/marathon_race_rank/marathon_rerank_log/rerank_ledger.py` `src/marathon_race_rank/marathon_rerank_log/contracts.py` `src/marathon_race_rank/marathon_rerank_log/service.py` | `tests/test_marathon_rerank_log.py` |
| 策略钉版赛事榜单 | 从报名推荐样本构建钉版赛事榜单，逐行可查策略版次，并裁定回滚后在途/已发榜交付 | `POST /api/v1/races/boards/build` `GET /api/v1/races/boards` `GET /api/v1/races/boards/{board_id}` `POST /api/v1/races/boards/request` | `src/marathon_race_rank/race_leaderboard/contracts.py` `src/marathon_race_rank/race_leaderboard/service.py` | `tests/test_race_leaderboard.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 多条主办方/医疗/赞助限流规则同时命中同一主体；直觉处理易导致：按列表顺序覆盖，调整输入顺序就换赢家 | 按 `(priority, rule_id)` 显式排序裁决并输出冲突记录 | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py:17` | `tests/test_organizer_cap_window.py::TestOrganizerCapWindow::test_rule_conflict_resolution_order_independent` |
| 半开时间与数值区间边界 (报名窗口 `reg_open` / `reg_close` 端点与多时区混用) | 闭区间判定导致邻接期重复计入或已截报仍放行 | 统一归约 UTC 并执行严格半开区间 `[reg_open, reg_close)` | `src/marathon_race_rank/lottery_cutoff_decay/cutoff_urgency.py:28` | `tests/test_lottery_cutoff_decay.py::TestLotteryCutoffDecay::test_half_open_boundary_reg_open_and_reg_close` |
| 离散配额舍入守恒分配 | 距离组别按权重取整分配名额出现尾差；直觉处理易导致：各自 `round()` 导致分配总和偏离目标槽位数 | Hamilton 最大余额法补齐余数并强制守恒断言 | `src/marathon_race_rank/organizer_cap_window/quota_allocator.py:51` | `tests/test_organizer_cap_window.py::TestOrganizerCapWindow::test_hamilton_largest_remainder_conserves_exact_sum` |
| 极端得分数值溢出稳定性 | 极端完赛分差或高海拔惩罚导致 Logits 达 `±500`；直觉处理易导致：直接 `exp(x)` 抛出 `OverflowError` 或全负下溢成 `NaN` | 最大值平移稳定 Softmax 与 LogSumExp 并对齐 60 位 Decimal 基线 | `src/marathon_race_rank/pace_utility_scorer/utility_model.py:26` | `tests/test_pace_utility_scorer.py::TestPaceUtilityScorer::test_extreme_logits_softmax_oracle_parity` |
| 空集与零正样本安全评测 | 全部被过滤后的空候选集或全零相关列表评估 NDCG/ILD；直觉处理易导致：直接除以 `IDCG=0` 或样本数 0 触发 `ZeroDivisionError` | 三态显式状态码分流返回 `0.0` 并单列空查询计数 | `src/marathon_race_rank/marathon_rerank_log/rerank_ledger.py:27` | `tests/test_marathon_rerank_log.py::TestMarathonRerankLog::test_empty_candidate_list_safe_ndcg_mrr_ild` |
| 置信度校准与分布外拒识 | 游泳/骑行或越界赛事混入候选池且置信度未校准；直觉处理易导致：直接放行并以接近 1.0 的高置信度错误推荐非路跑项目 | 白名单+物理边界+自由能门限拒识 OOD，并以温度缩放降低 ECE | `src/marathon_race_rank/pace_utility_scorer/utility_model.py:84` | `tests/test_pace_utility_scorer.py::TestPaceUtilityScorer::test_ood_non_running_and_extreme_events_rejected` |
| 多路异构分数融合与位置纠偏 | 完赛概率与临截报提权量纲相差百倍且头部曝光偏置明显；直觉处理易导致：异构分数直接相加被单路常数放大垄断，尾部好赛事被淹没 | Welford Z-Score 尺度不变归一融合 + 裁剪 IPS 逆倾向纠偏 | `src/marathon_race_rank/runner_fatigue_guard/fatigue_penalizer.py:28` | `tests/test_runner_fatigue_guard.py::TestRunnerFatigueGuard::test_heterogeneous_scale_invariance_vs_naive_sum` |
| 版本与参数变更缓存自动失效 | 阶段依赖成环或修改策略配额/半衰期后下游复用陈旧缓存；直觉处理易导致：静默读旧曲线与旧配额或环依赖死锁 | Kahn+DFS 阶段环检测，提交 `(edition_id, config_hash)` 后联动失效三模块缓存 | `src/marathon_race_rank/race_rank_versioner/service.py:47` | `tests/test_race_rank_versioner.py::TestRaceRankVersioner::test_publish_invalidates_all_three_downstream_modules` |
| 并发策略发布互相覆盖 | 两次发布并发且都报成功，后提交者整盘覆盖先提交者已接受的改动；直觉处理易导致：无锁读后写丢失更新 | SQLite `BEGIN IMMEDIATE` 条件提交做 OCC，负方捕获 `PolicyConflictError` 后 rebase 到新基线合并自身改动再重试 | `src/marathon_race_rank/race_rank_versioner/service.py` `src/marathon_race_rank/core/race_sqlite.py` | `tests/test_race_leaderboard.py::TestConcurrentPolicyPublish::test_concurrent_publishes_both_succeed_and_keep_both_changes` |
| 换版与算榜并发导致跨版混合分 | 算榜过程中策略热切，配速用新版、疲劳用旧版，榜单得分与排序无法对应同一策略；直觉处理易导致：各阶段独立读当前活跃策略 | 开算前捕获不可变 `PolicySnapshot`，全阶段钉快照取参并打同戳，混合版次直接报错 | `src/marathon_race_rank/pipeline.py` `src/marathon_race_rank/race_leaderboard/service.py` | `tests/test_race_leaderboard.py::TestPinnedSnapshotConsistency` |
| 紧急回滚后错版榜单照发 | 回滚使错版失效，但已开算/已发布的错版榜单仍可能被查询到；而全量重算所有在途榜会阻塞临近截报查询 | 错版榜单 `QUARANTINED` 永不自动下发；查询优先同 scope 最近有效榜兜底，无兜底才按需单榜重算，不做全量重算 | `src/marathon_race_rank/race_leaderboard/service.py` | `tests/test_race_leaderboard.py::TestRollbackAdjudication` |

## 4. 核心不变式与一致性约束

- 数值基线对账：`stabilized_softmax` 在 `±500` 极端 Logits 下相对 60 位 `Decimal` Oracle 最大绝对误差 `< 1e-6`。
- 尺度不变性与配额守恒：异构通道乘以任意正常数后 Z-Score 融合排序完全不变；Hamilton 分摊后 `sum(allocated) == min(total_slots, sum(effective_caps))`。
- 规则与版本不变量：打乱规则列表顺序裁决结果完全一致；发布或回滚策略版本后 `lottery_cutoff_decay`、`distance_tier_spread`、`organizer_cap_window` 缓存版本号同步切换且写入审计事件。
- 并发发布不变量：两路并发发布都返回成功回执后，最终生效版本的 payload 同时包含两路各自提交的键值更新，两版 `(edition_id, config_hash)` 均保留在 WAL；其中一路回执 `conflict_rebased=true`。
- 钉版一致性不变量：任一榜单内所有得分行的 `(policy_edition, config_hash)` 集合大小恰为 1，且等于开算时捕获的 `PolicySnapshot`；算榜途中发布/回滚不改变该榜任何阶段的策略戳。
- 回滚交付不变量：回滚后钉在失效版次上的榜单 `edition_valid=false` 且不会出现在 `latest_deliverable_board` 中；同 scope 存在有效榜时请求裁定恒为 `FALLBACK_LAST_GOOD`，不存在时才可能 `RECOMPUTED`/`PENDING_RECOMPUTE`。
- 同样本对账不变量：回滚前后用相同 `(runner, candidates, now_utc, top_k)` 构建的榜单 `sample_fingerprint` 相同；恢复版次下重算结果与回滚前好榜逐行分数与排序完全相等。

## 5. 运行边界与非目标范围

- 纯后端 Python 3.11 标准库实现（仅提供 CLI 与 HTTP JSON API，不含 HTML 前端页面），不包含真实线上支付下单、抽签中签结果异步回调与多机分布式部署。
