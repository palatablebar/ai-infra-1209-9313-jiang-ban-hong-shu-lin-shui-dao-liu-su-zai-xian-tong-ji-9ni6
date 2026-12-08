# 桨板红树林水道精排与流速打散及涨潮窗重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排、多样性打散与时效约束）
- 工程定位：基于 Python 3.11 纯标准库构建的立式桨板（SUP）红树林潮沟水道精排后端引擎，结合 SQLite WAL 策略版本库与防篡改日志，提供流速分档均衡打散与急流涨潮窗口安全剔除能力。
- 目标场景：红树林潮沟桨板领队在出海前提交自身技能等级、桨板长度（ft）、团队人数与预计出发时刻（UTC），系统对上游召回的水道候选集完成特征稳健归一化、单样本批不变性精排与分布外拒识、流速与树冠多样性重排、涨潮急流半开窗口过滤，并输出可追溯的终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `paddler_ctx_prep` | 领队技能分级、桨板尺寸校验、潮沟候选入参过滤与隔离 | `POST /api/creeks/intake` | `src/mangrove_sup_rank/paddler_ctx_prep/service.py` | `tests/test_paddler_ctx_prep.py` |
| `current_welford_norm` | Welford 单趟在线水文特征归一化与流速分档标注 | `POST /api/features/normalize` | `src/mangrove_sup_rank/current_welford_norm/service.py` | `tests/test_current_welford_norm.py` |
| `channel_safety_ranker` | 批不变单样本精排、平移 Softmax 概率、温度校准与自由能拒识 | `POST /api/rank/score` | `src/mangrove_sup_rank/channel_safety_ranker/service.py` | `tests/test_channel_safety_ranker.py` |
| `flowband_div_mixer` | 流速分档最大余额配额守恒分配与滑动窗树冠植被打散 | `POST /api/rank/diversify` | `src/mangrove_sup_rank/flowband_div_mixer/service.py` | `tests/test_flowband_div_mixer.py` |
| `floodtide_rerank` | UTC 半开急流倒灌窗口剔除与遥测新鲜度指数衰减重排 | `POST /api/rerank/floodtide` | `src/mangrove_sup_rank/floodtide_rerank/service.py` | `tests/test_floodtide_rerank.py` |
| `mangrove_policy_vault` | SQLite WAL 乐观锁策略发布、回滚与配置哈希失效广播 | `POST /api/policy/publish` | `src/mangrove_sup_rank/mangrove_policy_vault/service.py` | `tests/test_mangrove_policy_vault.py` |
| `sup_rank_journal` | SHA-256 哈希链排行审计日志、篡改核验与原子 JSON 导出 | `POST /api/journal/export` | `src/mangrove_sup_rank/sup_rank_journal/service.py` | `tests/test_sup_rank_journal.py` |
| `mangrove_rank_eval` | 离线 `NDCG@k`、`ILD` 多样性与半开窗口合规率分桶评估 | `POST /api/eval/run` | `src/mangrove_sup_rank/mangrove_rank_eval/service.py` | `tests/test_mangrove_rank_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 高盐度偏移或恒流零方差切片 | 传统二阶矩相减导致负数开方或除零异常 | Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内，对比 50 位 Decimal 基线 | `src/mangrove_sup_rank/current_welford_norm/service.py` | `tests/test_current_welford_norm.py::TestCurrentWelfordNorm::test_welford_cancellation_and_zero_variance_floor` |
| 极端水文对数值（`±500`） | 直接指数运算溢出为 `inf` 或全负下溢为 `0/0` | 按最大对数平移的 `LogSumExp` 与 `Softmax`，温度缩放后与高精度 Decimal 基线比对 | `src/mangrove_sup_rank/channel_safety_ranker/service.py` | `tests/test_channel_safety_ranker.py::TestChannelSafetyRanker::test_shifted_softmax_extreme_logits_parity` |
| 未校准置信度与外海异常候选 | 高原始对数值导致 0.99 误放行高风险河口 | 温度缩放降低 ECE，结合 Helmholtz 自由能与标准化范数阈值触发显式拒识 | `src/mangrove_sup_rank/channel_safety_ranker/service.py` | `tests/test_channel_safety_ranker.py::TestChannelSafetyRanker::test_temperature_calibration_and_ood_rejection` |
| 混长短动态补齐批次推理 | 批内均值/填充槽污染有效水道评分 | 冻结先验统计量、隔离 `is_pad` 槽位并在单样本维度打分，确保 `batch=1` 与 `batch=N` 一致 | `src/mangrove_sup_rank/channel_safety_ranker/service.py` | `tests/test_channel_safety_ranker.py::TestChannelSafetyRanker::test_batch_invariance_with_padding_slots` |
| 流速分档配额整数舍入尾差 | 各自四舍五入后总名额与目标榜单长度不一致 | 采用最大余额（Hamilton）整数分配并在完成后强制校验名额守恒 | `src/mangrove_sup_rank/flowband_div_mixer/service.py` | `tests/test_flowband_div_mixer.py::TestFlowbandDivMixer::test_largest_remainder_quota_conservation` |
| 涨潮急流窗口端点重叠判定 | 闭区间端点重复命中导致安全时段被误删或漏删 | 全链路统一采用 UTC 半开区间 `[start, end)` 进行归属与交集检测 | `src/mangrove_sup_rank/floodtide_rerank/service.py` | `tests/test_floodtide_rerank.py::TestFloodtideRerank::test_half_open_window_boundary_exclusion` |
| 策略并发修改与陈旧配置缓存 | 过期版本号覆盖新策略，或下游沿用旧缓存 | `BEGIN IMMEDIATE` 版本号乐观锁拒旧；配置变更生成新 `config_hash` 并驱逐下游缓存 | `src/mangrove_sup_rank/mangrove_policy_vault/service.py` | `tests/test_mangrove_policy_vault.py::TestMangrovePolicyVault::test_stale_version_optimistic_lock_rejected` |
| 不可写数据库目录降级 | 只读或异常父路径导致服务启动崩溃 | 初始化与写入异常时自动降级为内存状态与临时原子 JSON 快照，并记录回退状态 | `src/mangrove_sup_rank/mangrove_db.py` | `tests/test_end_to_end.py::TestEndToEnd::test_unwritable_db_path_graceful_fallback` |
| 同一读数以节/m·s⁻¹/km·h⁻¹ 分批送达 | 单位换算或阈值边界浮点差导致流带、评分、排序在单位切换后变化 | intake 阶段以精确海里因子规范化为节并保留原始单位溯源；分档边界用相对容差吸附，保证单位与分批不变性 | `src/mangrove_sup_rank/paddler_ctx_prep/units.py`、`src/mangrove_sup_rank/current_welford_norm/service.py` | `tests/test_velocity_units.py`、`tests/test_invariance_end_to_end.py` |
| 十万级读数校准耗时与内存 | 逐特征多趟遍历 + 保留读数列表导致耗时高、内存随批量增长 | 单趟融合 Welford（四特征标量展开热循环）+ 仅留存定长累加器，Chan 并行合并支持分片校准 | `src/mangrove_sup_rank/current_welford_norm/local_trust.py` | `tests/test_streaming_calibration_trust.py::TestStreamingCalibration` |
| 全区基准掩盖新急流 / 过早采信本溪误封窄溪 | 固定全区先验对环境漂移失敏，小样本本溪统计又不稳定 | 有效样本量三档信任门控（gated/shrink/full）+ 经验贝叶斯收缩，窄溪门控保留基准、急流信号挂起待证，成熟区域完全采信 | `src/mangrove_sup_rank/current_welford_norm/local_trust.py` | `tests/test_streaming_calibration_trust.py::TestLocalTrustGate` |
| 采信决策缺乏可追溯依据 | 排航结论无法解释为何采用/拒绝本溪读数 | 信任档位、双方样本量、权重、统计量与原因码进入归一化报告并写入哈希链 `local_trust_evidence` | `src/mangrove_sup_rank/sup_rank_journal/service.py`、`src/mangrove_sup_rank/pipeline.py` | `tests/test_invariance_end_to_end.py::TestRankingInvariance::test_trust_rationale_is_in_normalization_and_journal` |

## 4. 核心一致性与工程不变式
- **有向无环图（DAG）与版本单调传播**：编排层启动时以三色深度优先搜索校验阶段依赖拓扑无环；策略发布与回滚均生成严格单调递增版本号与确定性 `config_hash`，并在 `channel_safety_ranker`、`floodtide_rerank` 与 `sup_rank_journal` 三处缓存同步失效校验。
- **配额守恒与批不变性**：流速分档整数配额在任意榜单长度与比例下严格守恒；冻结先验模式下同一水道的单样本安全分与自由能在单条与带填充批处理间完全一致。
- **单位与分批不变性**：同一物理流速读数无论以节、m·s⁻¹ 还是 km·h⁻¹ 上报，或拆分为多个批次送达，规范化节值、流速分档、安全评分与最终推荐顺序保持一致；分片 Welford 经 Chan 结合律合并后与整批校准等价（相对容差内）。
- **无偏方差与窄溪稳定性**：总体方差 `M2/n` 与无偏样本方差 `M2/(n-1)` 对常数平移严格不变，盐度基值整体抬高不改变方差；门控态窄溪沿用固定全区基准，其标准化结果与批次同伴无关、不被小样本本溪统计误封。
- **自主采信与审计闭环**：本溪读数的采信档位完全由系统依据有效样本量决定（gated/shrink/full），决策证据随归一化报告输出并被 SHA-256 哈希链绑定，任何对采信依据的篡改都会使链核验失败。
- **审计链完整性与原子导出**：日志条目以 SHA-256 逐条链接 `prev_hash`，导出采用同目录临时文件、`fsync` 与 `os.replace` 原子替换。

## 5. 当前范围与运行边界
- 本系统完全基于 Python 3.11 标准库在离线 CPU 环境自足运行，不依赖外部数据库、消息队列或远端模型权重。
- 已知非目标范围：不包含卫星遥感图像像素解析、现场水文浮标串口硬件驱动或前端交互式地图页面渲染。
