# 金融研报多 Agent 分析系统

[English](README.en.md) | 中文

> 一个面向银行间市场研究问答的证据优先 Agent 系统。它将计划编译、研报检索、结构化市场数据、分析生成和可审计运行时串为一条可验证链路，而不是让模型直接“凭印象回答”。

> 开源版仅包含代码、脱敏或合成测试语料和内存市场数据，供学习、评测与二次开发使用。**不构成投资建议**，也不随 Apache-2.0 许可证授予第三方研报、行情、模型或商标的使用权。

## 为什么做它

通用模型能回答概念问题，但金融研究场景还需要处理四件事：

1. 将需要取证的问题路由到确定性检索和数据工具，而非只依赖模型记忆。
2. 让报告中的关键结论能回到本次证据与数据时间。
3. 在工具超时、证据不足和不可信输入出现时，保留边界并安全降级。
4. 用离线指标、执行轨迹与发布闸门验证改动，而非只展示几个看起来不错的回答。

本项目把这些要求实现为一个可运行的 LangGraph 系统，并保留 ES、Milvus、MCP、A2A、FastAPI SSE 等可选集成点。

## 核心能力

| 范围 | 已实现能力 |
| --- | --- |
| 编排 | Function Calling 产出 `PlannerProposal`，经 Pydantic 校验、一次携错重试和 `compile_plan` 生成 `ExecutionPlan`；检索与数据任务可并行合流。 |
| 检索 | 统一 `Retriever` Protocol，支持 BM25、Dense、Hybrid、Rerank、Elasticsearch 与 Milvus 后端。 |
| 证据 | Evidence Pack、来源结构校验、引用覆盖与语义支持评测；证据不足时走有预算的补召回，而非无限循环。 |
| 工具运行时 | Direct 与 MCP 工具进入同一 Tool Runtime，执行计划授权、上下文防火墙、超时、输出限制、结构化错误与追加式 Event Ledger。 |
| 服务化 | FastAPI、SSE 逐节点流、异步任务、匿名会话 Cookie、SQLite/Postgres Checkpointer、健康与就绪探针。 |
| 治理 | API Key 鉴权、限流、审计日志、成本预算、LLM 熔断与 fallback、Prometheus 指标、EvalOps 发布闸门。 |
| 互操作 | MCP stdio 工具服务与 A2A Agent Card / JSON-RPC 委派接口。 |

## 系统路径

```text
CLI / FastAPI SSE / MCP / A2A
              |
       PlannerProposal
              |
  Pydantic 校验 + compile_plan
              |
        ExecutionPlan
              |
  +-----------+------------+
  |                        |
retrieval -> 质量门控 -> 有界补召回
  |                        |
  +-------- data ----------+
              |
          analysis
              |
    带来源与边界的报告

横切能力：Context Firewall · Tool Runtime · Event Ledger · Eval Harness · 观测与审计
```

简单概念和非金融范围的问题会走轻量 `quick_answer` 分支；需要研报、政策或市场数据支撑的问题才进入完整链路。这样把延迟与成本用在真正需要取证的请求上。

## 快速开始

### 1. 安装并运行离线验证

前置条件：Python 3.11 与 [uv](https://docs.astral.sh/uv/)。以下命令不需要 LLM API Key、Elasticsearch、Redis 或 Postgres。

```bash
git clone https://github.com/wxggzz/fin-agent-system-open.git
cd fin-agent-system-open
uv venv
uv pip install -e ".[dev]"

# 单元测试和静态检查
uv run pytest
uv run ruff check .

# 离线检索评测与消融
uv run python -m src.eval.run_eval
uv run python -m src.eval.run_eval --ablation
uv run python -m src.eval.quality_gate
```

### 2. 配置模型并启动服务

```bash
cp .env.example .env
# 在 .env 中填写 LLM_API_KEY，并按模型服务商填写 LLM_BASE_URL、LLM_MODEL

uv run python main.py "DR007 是什么"
uv run python run_api.py

# 另一个终端
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
```

打开 `http://127.0.0.1:8000/` 可体验 SSE 逐节点执行过程。公开版默认 `RETRIEVER_BACKEND=bm25`、`MARKET_DATA_BACKEND=memory`，可直接使用合成语料和内存数据演示。

### 3. 可选服务接口

```bash
# A2A 能力发现
curl -s http://127.0.0.1:8000/.well-known/agent-card.json

# A2A JSON-RPC 委派
curl -s http://127.0.0.1:8000/a2a \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":"1","method":"message/send","params":{"message":{"role":"user","parts":[{"kind":"text","text":"DR007是什么"}]}}}'
```

需要 Elasticsearch、Milvus、BGE-M3 或 PDF ingest 时，安装可选依赖：

```bash
uv pip install -e ".[rag]"
```

部署与配置请见 [docs/deploy.md](docs/deploy.md)。

## 评测与证据

项目的默认离线回归集含 14 个查询和 24 篇样例语料，用于 CI 级快速回归。当前离线消融结果如下，不能外推为大规模生产结论：

| 后端 | Recall@5 | MRR | 在当前样例集上的观察 |
| --- | ---: | ---: | --- |
| BM25 | 0.69 | 0.68 | 词法基线 |
| Dense | 0.90 | 0.86 | 语义召回最佳 |
| Hybrid (RRF) | 0.90 | 0.77 | 与 Dense 持平 |
| Rerank | 0.81 | 0.80 | 在小语料上未稳定获益 |

这也是项目的一个刻意取舍：不假定“Reranker 一定更好”，而是将 Recall、MRR、引用结构、证据支持、拒答质量、Agent 轨迹和预算断言纳入评测。测试环境另有 50 篇脱敏或合成语料与 50 个查询的版本化基线，真实 ES 评测仅在显式环境开关下运行和归档。

更多内容：

- [评测 Harness 与结果解释](docs/eval.md)
- [RAG、Evidence Pack 与补召回](docs/rag.md)
- [EvalOps 发布闸门](docs/evalops.md)
- [测试环境基线与故障演练](docs/test-environment-report.md)

## 工程取舍

- **模型负责提出候选计划，系统负责决定执行。** Planner 不直接自由调用工具；`compile_plan` 负责能力校验、跨字段约束、任务合并与执行拓扑编译。
- **Direct 是默认业务路径，MCP 是标准化扩展能力。** 两者统一纳入 Tool Runtime，避免安全和审计逻辑在不同传输层分叉。
- **补召回必须有准入和预算。** 仅在候选不足或关键证据类型缺失时触发，受查询数、超时、最小新增候选与收益观测约束。
- **外部数据接入默认关闭。** 部署方必须显式启用、确认数据许可和合规要求；公开仓库不含任何 Provider 原始响应快照。

## 仓库结构

```text
src/
  graph/          LangGraph 节点、状态图和 Plan Compiler
  services/       检索、RAG、市场数据、缓存与后端适配
  runtime/        Tool Runtime、Event Ledger、Execution Console
  eval/           检索、生成、轨迹与发布评测
  api/            FastAPI、SSE、会话、任务与就绪检查
  security/       Context Firewall、策略、审计与脱敏
tests/            离线单元与集成测试，Provider 夹具均为合成数据
data/             样例、脱敏或合成的评测数据
docs/             架构、部署、评测、API 与安全文档
```

## 项目状态与边界

| 已验证 | 尚未宣称 |
| --- | --- |
| 离线检索、引用、生成、轨迹、安全和运行时约束测试 | 已在大规模真实研报库中取得通用效果 |
| 本地与测试环境的 ES、Redis、Postgres、Worker 接入与故障演练方案 | 已完成线上 SLO、容量、备份恢复和多区域高可用验收 |
| 可替换检索后端、结构化数据工具与可追溯执行链路 | 覆盖所有金融市场数据或具备交易执行能力 |

这是一套面向测试环境和工程学习的类生产实现，不应被描述为已商业化上线的金融产品。

## 文档导航

| 文档 | 说明 |
| --- | --- |
| [docs/phase2.md](docs/phase2.md) | 多 Agent、MCP 与检索契约 |
| [docs/api.md](docs/api.md) | HTTP/SSE、会话、异步任务与健康检查 |
| [docs/runtime-harness.md](docs/runtime-harness.md) | Tool Runtime 与 Event Ledger |
| [docs/security.md](docs/security.md) | 上下文防火墙与安全评测 |
| [docs/observability.md](docs/observability.md) | 日志、Trace、指标与成本观测 |
| [docs/deploy.md](docs/deploy.md) | Docker、ES、Milvus、BGE-M3 与部署配置 |
| [docs/adr.md](docs/adr.md) | 关键架构决策 |
| [docs/roadmap.md](docs/roadmap.md) | 技术债与后续路线 |

## 贡献、许可与安全

- 贡献方式：[CONTRIBUTING.md](CONTRIBUTING.md)
- 安全问题：[SECURITY.md](SECURITY.md)
- 使用与数据边界：[NOTICE](NOTICE) 和 [data/README.md](data/README.md)
- 代码许可证：[Apache License 2.0](LICENSE)
