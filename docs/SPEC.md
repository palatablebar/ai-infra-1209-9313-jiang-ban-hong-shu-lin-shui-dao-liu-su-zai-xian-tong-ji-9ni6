# 桨板红树林水道精排引擎 技术契约与数学规格

## 1. 数据结构与输入约束

### 1.1 领队上下文 (`PaddlerContext`)
- `leader_id`: 非空字符串。
- `skill_level`: 枚举 `"beginner" | "intermediate" | "advanced"`，对应技能序数 `1 | 2 | 3`。
- `board_length_ft`: 有限浮点数，允许区间 `[7.5, 16.0]`（单位：英尺）。
- `group_size`: 整数，区间 `[1, 40]`；当水道宽度 `< 4.5 m` 且 `group_size > 8` 时触发 `CHANNEL_TOO_NARROW_FOR_GROUP` 隔离。
- `departure_utc`: ISO-8601 UTC 或带显式时区偏移的时间戳，统一归约为 UTC 秒级纪元时间戳。
- `trip_duration_minutes`: 整数，区间 `[15, 480]`，行程结束时刻 `trip_end_epoch_s = departure_epoch_s + 60 * trip_duration_minutes`。

### 1.2 水道候选 (`CreekCandidate`)
- `flow_velocity_kts >= 0.0`，`salinity_psu >= 0.0`，`depth_m > 0.0`，`wind_shear_kts >= 0.0`，`channel_width_m > 0.0`，全部须为有限浮点数。
- 流速支持多单位上报：除遗留字段 `flow_velocity_kts`（节）外，可使用 `flow_velocity`（或 `flow_velocity_value`）配合 `flow_velocity_unit`（`kts|m/s|km/h` 及常见别名）。入参阶段统一按精确海里定义（`1 kn = 1852 m / 3600 s`）规范化为节，并在候选上保留 `flow_velocity_raw` 与 `flow_velocity_unit` 作为溯源依据。同一物理读数无论以何种单位送达，规范化后的节值、流速分档、评分与推荐顺序必须完全一致（边界处采用相对容差 `1e-9` 吸附到阈值）。
- `region_id`：可选的本溪/区域标识；存在时启用区域先验收缩融合与信任门控。
- `canopy_type`: `"rhizophora_arch" | "avicennia_open" | "kandelia_tunnel" | "bruguiera_lagoon"`。
- `min_board_ft <= board_length_ft <= max_board_ft`，否则以 `BOARD_LENGTH_MISMATCH` 隔离。
- `skill_rank >= SKILL_TIERS[skill_floor]`，否则以 `SKILL_FLOOR_EXCEEDED` 隔离。
- `is_pad == True`: 标记为动态批填充占位槽位，在归一化与精排计算中被严格掩码隔离。

## 2. 核心数学定义与数值容限

### 2.1 Welford 单趟水文特征归一化
对特征序列 $x_1, \dots, x_n$ 执行单趟在线更新：
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
$$\sigma = \sqrt{\max\left(0, \frac{M_{2,n}}{n}\right) + \varepsilon}, \quad z = \frac{x - \mu_n}{\sigma}$$
- 默认 $\varepsilon = 10^{-8}$ 置于根号内部，防止零方差除零及大常数偏移下的浮点相消负数开方。
- 数值容限：相对 50 位 `Decimal` 参考实现的均值、方差与标准差绝对误差 `< 1e-6`。

### 2.2 平移稳定 LogSumExp / Softmax 与 Helmholtz 自由能
给定候选向量 $x = (x_1, \dots, x_m)$ 与温度 $T > 0$：
$$\text{LogSumExp}(x) = M + \ln \sum_{i=1}^{m} \exp(x_i - M), \quad M = \max_i x_i$$
$$\text{Softmax}_T(x)_i = \exp\left(\frac{x_i}{T} - \text{LogSumExp}\left(\frac{x}{T}\right)\right)$$
- 在 $x_i \in [-500, +500]$ 极端对数输入下无 `NaN/Inf`，相对 50 位 `Decimal` 基线最大绝对误差 `< 1e-6`。
- Helmholtz 自由能定义为 $E(x) = -T \cdot \text{LogSumExp}(r(x) / T)$，其中 $r(x)$ 为水文安全域状态对数向量；当 $E(x) > \theta_{\text{ood}}$ 或 $\|z\|_2 > z_{\max}$ 时判定分布外拒识（`OOD_HYDRO_ENVELOPE`）。

### 2.3 流速分档与最大余额配额守恒
流速分档按默认阈值划分为：`slack` ($\le 0.8$ kt)、`moderate` ($(0.8, 1.8]$ kt)、`brisk` ($(1.8, 3.0]$ kt)、`swift` ($> 3.0$ kt)。
给定榜单长度 $K$ 与各档目标占比 $p_b$（归一化后 $\sum_b \tilde{p}_b = 1$）：
$$q_b^{(0)} = \lfloor K \tilde{p}_b \rfloor, \quad r_b = K \tilde{p}_b - q_b^{(0)}$$
剩余名额 $K - \sum_b q_b^{(0)}$ 按 $(-r_b, \text{band\_order}_b, b)$ 降序逐一分配，确保 $\sum_b q_b = K$ 精确守恒。

### 2.4 UTC 半开涨潮窗与新鲜度衰减
- 危险窗口表示为半开区间 $[w_{\text{start}}, w_{\text{end}})$（要求 $w_{\text{end}} > w_{\text{start}}$）。
- 时刻归属判定：$w_{\text{start}} \le t < w_{\text{end}}$；行程区间重叠判定：$t_{\text{dep}} < w_{\text{end}} \land w_{\text{start}} < t_{\text{end}}$。相邻区间 $[t_0, t_1)$ 与 $[t_1, t_2)$ 在端点 $t_1$ 不产生碰撞。
- 遥测新鲜度衰减：$d(\Delta t) = 0.5^{\max(0, \Delta t) / H}$，当 $\Delta t > \Delta t_{\max}$ 时标记 `STALE_BUOY_TELEMETRY` 剔除。

### 2.5 离线评估与空正样本语义
- $\text{DCG}@k = \sum_{i=1}^{\min(k, n)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$；当 $\text{IDCG}@k \le 0$ 时返回 `ndcg_at_k = null` 与状态码 `EMPTY_POSITIVES_SKIPPED`，不计入宏平均分子分母，避免 `0/0` 异常。
- $\text{ILD}@k = \frac{2}{m(m-1)} \sum_{1 \le i < j \le m} \left(0.5 \cdot \mathbb{I}[\text{band}_i \ne \text{band}_j] + 0.5 \cdot \mathbb{I}[\text{canopy}_i \ne \text{canopy}_j]\right)$。

### 2.6 融合流式校准、并行合并与无偏样本方差
- 多特征 Welford 在**单趟融合循环**内更新，仅保留每特征定长的 `count/mean/M2` 数值状态，额外内存与读数条数无关（$O(\text{num\_features})$）；默认四特征路径采用标量展开热循环，10 万条读数校准耗时较逐特征多趟实现下降不少于 30%，且统计量与逐特征实现保持一致。
- 并行（Chan）合并规则（结合律）：对两个累加器 $(n_a,\mu_a,M_{2,a})$、$(n_b,\mu_b,M_{2,b})$，令 $\delta=\mu_b-\mu_a$，
$$n=n_a+n_b,\quad \mu=\mu_a+\delta\frac{n_b}{n},\quad M_2=M_{2,a}+M_{2,b}+\delta^2\frac{n_a n_b}{n}$$
分批送达的读数经分片累加器合并后，与整批单趟校准的 `count/mean/M2` 在相对容差内一致，保证分批不变性。
- 无偏样本方差采用 Bessel 校正 $s^2=M_2/(n-1)$（$n<2$ 时为 0），总体方差仍为 $M_2/n$；两者对常数平移严格不变，故盐度基值整体抬高不改变方差，窄溪评分不随之漂移。

### 2.7 本溪读数信任门控（系统自主采信）
- 系统依据本溪有效样本量 $n_\ell$ 自主决定采信程度，门控阈值 `min_samples_shrink`（默认 8）、`min_samples_full`（默认 30），窄溪判定宽度 `narrow_width_m`（默认 4.5 m）：
  - $n_\ell < \text{min\_samples\_shrink}$：`gated`，本溪权重 $w_\ell=0$，沿用全区冻结基准，避免样本稀少的窄溪被错误封航；
  - $\text{min\_samples\_shrink} \le n_\ell < \text{min\_samples\_full}$：`shrink`，经验贝叶斯线性收缩 $w_\ell=(n_\ell-\text{min\_samples\_shrink})/(\text{min\_samples\_full}-\text{min\_samples\_shrink})\in(0,1)$；
  - $n_\ell \ge \text{min\_samples\_full}$：`full`，$w_\ell=1$，完全采信本溪统计，使新出现的急流不被全区基准掩盖。
- 融合均值 $\tilde\mu=(1-w_\ell)\mu_g+w_\ell\mu_\ell$；融合方差以全区总体方差与本溪无偏样本方差按同权重加权。窄溪（宽度 `< narrow_width_m`）在 `gated` 下额外记录 `NARROW_CREEK_BASELINE_RETAINED`；流速超过 `swift_kts`（默认 3.0 kt）记录 `LOCAL_SWIFT_SIGNAL_DETECTED`，若仍处门控期则记录 `SWIFT_SIGNAL_HELD_PENDING_SAMPLE_SUFFICIENCY`。
- 每次决策的区域、特征、门控档位、双方样本量与权重、融合/本地/全区统计量及原因码随归一化报告输出，并写入哈希链审计日志的 `local_trust_evidence`，排航结果可直接查到采信依据。

## 3. 错误码与 HTTP / CLI 契约

### 3.1 常见诊断与异常码
| 状态/原因码 | 触发模块 | 含义 |
|---|---|---|
| `BOARD_LENGTH_MISMATCH` | `paddler_ctx_prep` | 桨板长度超出水道允许区间 |
| `UNSUPPORTED_VELOCITY_UNIT` | `paddler_ctx_prep` | 流速读数携带不被支持的单位标识 |
| `SKILL_FLOOR_EXCEEDED` | `paddler_ctx_prep` | 领队技能低于水道最低准入等级 |
| `OOD_HYDRO_ENVELOPE` | `channel_safety_ranker` | 自由能或标准化范数超过分布包络阈值 |
| `FLOOD_SURGE_ACTIVE` | `floodtide_rerank` | 出发或行程与半开涨潮急流窗相交 |
| `STALE_BUOY_TELEMETRY` | `floodtide_rerank` | 水文浮标遥测超过最大允许陈旧时长 |
| `STALE_POLICY_VERSION` | `mangrove_policy_vault` | 乐观锁期望版本号落后于当前生效版本（HTTP 409） |
| `PIPELINE_CYCLE_DETECTED` | `pipeline` | 计算阶段依赖图存在有向环 |
| `EMPTY_POSITIVES_SKIPPED` | `mangrove_rank_eval` | 切片无任何正相关样本，安全跳过 NDCG 聚合 |

### 3.2 HTTP 接口规范
- `GET /healthz`: 返回 `200` 及当前生效 `policy_version`、`config_hash` 与存储模式。
- `GET /routes`: 返回 `200` 及全部注册路由清单。
- `GET /api/policy`、`POST /api/policy/publish`、`POST /api/policy/rollback`: 策略查询、乐观锁发布与版本回滚。
- `POST /api/creeks/intake`、`POST /api/features/normalize`、`POST /api/rank/score`、`POST /api/rank/diversify`、`POST /api/rerank/floodtide`: 分阶段与全流程重排接口。
- `POST /api/journal/export`、`POST /api/eval/run`: 日志原子导出与离线评估接口。
- 畸形 JSON、非对象 JSON 或缺失关键参数统一返回 HTTP `400` 结构化错误体。
