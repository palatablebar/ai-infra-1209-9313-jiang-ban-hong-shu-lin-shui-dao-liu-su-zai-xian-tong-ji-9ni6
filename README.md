> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 桨板红树林水道精排与流速打散及涨潮窗重排引擎 (`mangrove_sup_rank`)

面向立式桨板（SUP）领队的红树林潮沟水道精排、流速分级打散与急流涨潮时效窗重排后端引擎。全栈仅依赖 Python 3.11 标准库运行，内置 SQLite WAL 策略版本库、批不变性单样本精排打分器、最大余额流速配额守恒混合器、半开区间涨潮窗口拦截器、防篡改哈希链排行日志以及离线排序与多样性评估套件。

## 核心能力与子系统

| 子系统包 | 职责 | 对外入口 |
|---|---|---|
| `paddler_ctx_prep` | 领队技能分级、桨板长度（ft）解析、潮沟水道候选入参校验与约束裁剪 | `POST /api/creeks/intake` |
| `current_welford_norm` | 基于 Welford 单趟在线归约的流速（节/m·s⁻¹/km·h⁻¹ 自动规范化）与盐度（PSU）特征稳健归一化；融合流式校准（定长内存、分片可合并）与本溪读数样本量信任门控 | `POST /api/features/normalize` |
| `channel_safety_ranker` | 批不变单样本精排打分、平移 LogSumExp/Softmax 稳定概率、温度缩放校准与 Helmholtz 自由能 OOD 拒识 | `POST /api/rank/score` |
| `flowband_div_mixer` | 流速分档（缓流/中流/快流/急流）最大余额配额守恒分配与滑动窗树冠植被打散 | `POST /api/rank/diversify` |
| `floodtide_rerank` | UTC 半开区间 `[start, end)` 急流倒灌危险窗口剔除与潮汐新鲜度指数衰减重排 | `POST /api/rerank/floodtide` |
| `mangrove_policy_vault` | SQLite WAL 事务乐观锁策略发布、回滚与 `config_hash` 级联缓存失效广播 | `POST /api/policy/publish` |
| `sup_rank_journal` | SHA-256 哈希链排行审计日志、链式篡改核验与原子临时文件 JSON 导出 | `POST /api/journal/export` |
| `mangrove_rank_eval` | 离线 `NDCG@k`、`ILD` 多样性与半开窗合规率评估（含全负样本空分片安全语义） | `POST /api/eval/run` |

## 快速启动

### 本地 CLI 运行

```bash
# 运行标准红树林潮沟水道精排全流程示例
PYTHONPATH=src python3 -m mangrove_sup_rank.cli demo

# 运行退化与边界压力场景（极端对数、恒定流速零方差、OOD河口、半开涨潮窗边界、陈旧策略拒绝）
PYTHONPATH=src python3 -m mangrove_sup_rank.cli degraded

# 启动标准库 HTTP API 服务（默认端口 8000）
PYTHONPATH=src python3 -m mangrove_sup_rank.server --host 0.0.0.0 --port 8000
```

### 容器一键部署

```bash
docker compose up --build -d
curl -s http://127.0.0.1:23313/healthz
curl -s http://127.0.0.1:23313/routes
```

### 运行测试套件

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 目录布局

- `configs/`: 流速配额、涨潮窗口与校准先验配置（`mangrove_policy.json`、`mangrove_seed.json`，含 `local_trust` 信任门控阈值）
- `sample_data/`: 常规水道候选集、退化压力测试集与离线评测基准数据集
- `src/mangrove_sup_rank/`: 8 个独立领域子包、SQLite WAL 状态存储、DAG 编排管线、CLI 与 HTTP 服务
- `docs/`: 工程设计文档（`DESIGN.md`）与数学/接口契约规格（`SPEC.md`）
- `tests/`: 每子包独立单元测试与端到端回归测试

## 关键工程不变式

- **单位/分批不变性**：同一物理流速以节、m·s⁻¹ 或 km·h⁻¹ 上报，或拆成多批送达，规范化节值、流速分档、评分与推荐顺序完全一致（见 `tests/test_velocity_units.py`、`tests/test_invariance_end_to_end.py`）。
- **无偏方差与窄溪稳定**：Welford 总体方差 `M2/n` 与 Bessel 无偏样本方差 `M2/(n-1)` 对常数平移严格不变，盐度基值抬高不改变方差；门控态窄溪沿用全区基准、不被小样本误封。
- **流式校准性能**：单趟融合 Welford 仅保留定长累加器，额外内存不随读数条数增长；10 万条四特征校准较逐特征多趟实现提速约 49%（门槛 ≥30%），分片经 Chan 结合律合并与整批等价。
- **自主采信可审计**：本溪读数按有效样本量在 `gated → shrink → full` 三档间由系统自主采信，决策依据写入归一化报告与哈希链日志 `local_trust_evidence`，排航结果可直接回溯。
