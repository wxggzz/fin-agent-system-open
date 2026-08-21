# 金融研报多 Agent 分析系统

> 开源演示版本：仅包含代码、脱敏/合成测试语料和内存市场数据。它用于学习、评测和二次开发，**不构成投资建议**，
> 也不随项目许可证授予任何第三方研报、行情、模型或商标的使用权。

> 面向银行间市场的 **Multi-Agent + 全栈 RAG** 金融分析系统：用户用自然语言提问，
> 系统经 **Planner → 检索 / 数据 → 分析 → 报告** 多 Agent 协作产出**可追溯、可审计**的结构化分析。
> 同时落地 **MCP（工具协议）+ A2A（智能体协议）双栈**，工具/检索后端全部可热插拔。

技术栈：Python 3.11 · LangGraph 0.4 · MCP · A2A · FastAPI(SSE) · Pydantic v2 · Elasticsearch / Milvus / BGE-M3 · LangSmith。
LLM：DeepSeek / 通义千问(Qwen，OpenAI 兼容层)。离线测试与 Ruff 持续通过，全程中文规范。

---

## ✨ 招牌能力

| 维度 | 能力 |
| --- | --- |
| **协议双栈** | **MCP**（智能体↔工具）+ **A2A**（智能体↔智能体，Agent Card 可发现 / `message/send` 可委派） |
| **多 Agent 编排** | 条件路由 + 并行合流 + **有界 agentic 召回回环** + **HITL 人工审批**（`interrupt`/`resume`） |
| **检索全家桶** | `bm25 / dense / hybrid / rerank / es(BM25·kNN·hybrid) / milvus`，统一 `Retriever` Protocol 热插拔 |
| **自托管 RAG** | ES + Milvus（Lite 无需 Docker）+ **BGE-M3 本地 embedding** = 不依赖云的全自托管栈 |
| **评估三层** | 检索指标(recall/MRR) + 引用忠实度审计 + **RAGAS 式生成质量**(LLM-as-judge) |
| **服务化** | FastAPI + **SSE 逐节点流式** + Web 演示页 + 多轮记忆（SQLite 开发 / **Postgres 连接池生产**） |
| **可观测** | 结构化日志 + 每节点 trace + **LangSmith** 链路上报 |
| **生产工程** | Docker / compose · API Key 鉴权 + 限流 · ContextVar 并发安全 · 策略驱动上下文防火墙 |
| **可信** | 事实强制带 `[Doc-N]`/`数据:` 来源 + 代码级 `citation_audit`；密钥不入模型/追踪/输出，失败降级不编造 |

> **一句话定位**：可接私有研报库与结构化市场数据、工具后端可替换、过程可追溯、失败可降级、结果可审计，
> 并以 MCP/A2A 标准协议对外互操作的金融分析 Agent。

## 架构

```
入口:  CLI  ·  FastAPI(/analyze, SSE /analyze/stream)  ·  MCP(stdio)  ·  A2A(/.well-known/agent-card.json + /a2a)
                                   │
                      LangGraph 多 Agent 状态图
                                   │
   START → planner → human_review ──┬─→ retrieval → 质量门控 → [refine_retrieval | 直达] ─┐
                     (HITL 可选审批) ├─→ data ──────────────────────────────────────────────┼─→ analysis → END
                                    └─→ (reject) → cancelled → END  （仅候选不足/关键证据缺失准入；最多 1 轮、2 条 Query）
                                   │
        服务层(Protocol 可替换):  Retriever × {bm25/dense/hybrid/rerank/es/milvus}
                                  Embedder  × {dashscope / bge-m3(自托管) / hashing}
                                  MarketDataStore
                                   │
        横切:  上下文防火墙(密钥/不可信指令/工具策略/最小化追踪) · 离线评测 harness + RAGAS · 鉴权/限流
```

## 快速开始

```bash
# 1) 装 uv 后建环境（按 .python-version 自动拉 Python 3.11）
uv venv && uv pip install -e ".[dev]"
cp .env.example .env          # 填入 LLM_API_KEY（DeepSeek 或 Qwen）

# 公开 Demo 使用合成语料与内存数据，无需 ES、Redis、Postgres。
# .env.example 默认已设置 RETRIEVER_BACKEND=bm25、MARKET_DATA_BACKEND=memory。

# 2) 跑测试（不需要 Key，离线）
uv run pytest                 # 离线测试，无需 LLM API Key

# 3) 端到端
uv run python main.py "近期DR007、R001走势如何？结合央行公开市场操作判断资金面"
uv run python main.py --approve "..."          # 开人工审批(HITL)
uv run python run_api.py                        # 起 HTTP 服务 → 浏览器开 http://127.0.0.1:8000/
```

**A2A 演示**（被其它 Agent 发现 + 委派）：

```bash
curl -s localhost:8000/.well-known/agent-card.json          # 发现：Agent Card
curl -s localhost:8000/a2a -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":"1","method":"message/send","params":{"message":{"role":"user","parts":[{"kind":"text","text":"DR007是什么"}]}}}'
```

可选生产检索栈（ES/Milvus/BGE-M3，需 `uv pip install -e ".[rag]"`，见 [`docs/deploy.md`](docs/deploy.md)）。

## 关键工程判断

- **依赖倒置 / 可替换架构**：检索器只依赖 `Retriever` Protocol，从内存 BM25 切到真 ES 或 Milvus，
  LangGraph 节点 / MCP 工具 / 评测主流程**零改动**。embedding 同理（一个开关换 BGE-M3 自托管）。
- **用度量证伪自己**：接真实 `gte-rerank-v2` 实测后发现它在本小语料上**没赢过 dense**
  （recall@5 从 0.90 降到 0.81），据此修正了早先离线占位的错误结论——
  reranker 的收益要在更大/更嘈杂的候选池才体现。
- **可控的 agentic**：Planner 用 function calling 出结构化计划，真实工具仍由节点确定性调用；
  召回回环默认 `shadow` 留痕，只有候选不足或关键证据类型缺失才有执行资格；它受轮次、请求数、超时和最小新增候选预算约束。HITL 审批拒绝即零副作用终止——可控、可审计而非放飞自流。
- **可信不靠 prompt**：来源标注由 `_validate_sources` + `citation_audit` 代码强制，不靠模型自评。

## 评测与实测数字

三后端消融（14 case × 5 查询类别，详见 [`docs/eval.md`](docs/eval.md)）：

| 后端 | recall@5 | MRR | 结论 |
|---|---|---|---|
| BM25 | 0.69 | 0.68 | 基线 |
| Dense | **0.90** | **0.86** | 语义检索显著占优 |
| Hybrid(RRF) | **0.90** | 0.77 | 持平 dense |
| + rerank | 0.81 ↓ | 0.80 | **小语料上反而降**（诚实结论） |

端到端实测（qwen-max，单次完整分析）：总延迟 ≈50s，其中两次 LLM 调用占 99.9%
（Planner 26s + Analysis 24s），检索/数据节点均 <10ms；token ≈4.9K/请求。
→ 优化主路径是**按节点分级模型**（Planner 换轻量模型可近乎砍半延迟），而非检索加速。

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [`docs/roadmap.md`](docs/roadmap.md) | 总进度 + 待办 + 技术债（项目总入口） |
| [`docs/phase2.md`](docs/phase2.md) | 多 Agent / MCP / 检索契约实现说明 |
| [`docs/eval.md`](docs/eval.md) | 评测 harness、消融、RAGAS、真实 rerank 结论 |
| [`docs/a2a.md`](docs/a2a.md) | A2A 协议接入（与 MCP 双栈） |
| [`docs/deploy.md`](docs/deploy.md) | Docker 部署 + ES/Milvus/BGE-M3 生产检索栈 |
| [`docs/observability.md`](docs/observability.md) | 结构化日志 / trace / LangSmith |
| [`docs/security.md`](docs/security.md) | 上下文防火墙、工具策略与安全评测 harness |
| [`docs/api.md`](docs/api.md) | HTTP/SSE 接口、多轮记忆、HITL、鉴权限流 |
| [`docs/adr.md`](docs/adr.md) | 架构取舍记录 |

## 当前边界（诚实）

- 默认样例语料 24 篇；**PDF ingest pipeline 已支持真实研报导入**（`REPORTS_PATH` 一键切换，见 deploy.md）。离线评测向量来自固化缓存，可无 Key 复现。
- 14 条 / 24 篇离线集只作为 CI 快速回归；50 条 / 50 篇测试环境集的真实 ES 评测需显式开启并按版本、哈希、延迟与 Git commit 归档，详见 [`docs/test-environment-report.md`](docs/test-environment-report.md)。
- 本地 compose 默认采用 SQLite checkpoint；多副本测试环境已接 Postgres connection pool + Redis。
- 在线检索结果、embedding/rerank 使用 L1 内存 + Redis L2 缓存与 single-flight 抑制并发热点；
  `data/cache/*.json` 仅服务离线评测复现，二者不混用。
  真生产仍需补 checkpoint 留存/删除、备份恢复和容量演练，见 roadmap。
- 真实 ES/Milvus/BGE-M3 需自行起服务/下模型（Milvus Lite 已本机端到端验证）。
- 外部市场数据 Provider 只作为可选集成扩展；启用和再分发数据前，请由部署方确认数据许可、访问条款、
  更新频率和投资合规要求。公开仓库不包含 Provider 原始响应快照。

## 跨平台开发约定

- 不提交 `.venv/`、`.env`、`*.db`（已 gitignore）；代码靠 git 同步，环境各机本地化。
- 切机器：`git pull` 后若依赖有更新则重跑 `uv pip install -e ".[dev]"`；换行符由 `.gitattributes` 统一为 LF。
- 文档、注释与提交信息使用中文，便于本项目的协作与复盘。
