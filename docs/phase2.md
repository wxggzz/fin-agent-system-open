# Phase 2 实现说明：MCP + 轻量 RAG 契约闭环

## 目标定位

Phase 2 的目标不是一次性完成完整混合检索，而是先打通一条可测试、可替换、可演示的 Agent 工具接入骨架：

`Planner -> [Retrieval | Data] -> Analysis`

Phase 2 首版是 **BM25 基线 + MCP 契约闭环**；之后又**追加**了 Dense（向量）检索、RRF 融合的 Hybrid 后端，以及 BM25/dense/hybrid 三后端消融评测。后续 M5/M6 又补上 FastAPI + SSE 服务层和离线 Reranker 精排占位。生产级 ES/Milvus、真实 `gte-rerank-v2` 联网评测、RAGAS 评估仍放在后续阶段。完整消融结果见 `docs/eval.md`。

M8 进一步把线性流水线升级为有界 Agentic 回环：首轮检索完成后，系统会对 Evidence Pack 做证据质量诊断；
只有候选不足或关键证据类型缺失才通过准入，生成最多两条缺口驱动的定向 Query，通过 `search_reports`
做二次召回，补齐证据后再进入一次分析。相关性、来源多样性与时效问题会留痕，但不会单独放大检索请求。

```text
planner -> retrieval -> route_after_retrieval -> refine_retrieval --+
                     |                                               |
                     +-> data (并行) --------------------------------+-> analysis -> END
```

回环放在 `retrieval` 之后、`analysis` 之前。`analysis` 使用 `defer=True` 等待 data 分支和可能更长的 refine 分支汇合，因此一次请求只生成一次报告，避免先执行最贵的 LLM 分析、再因证据不足重跑。

这版实现面向面试时要讲清楚一个核心判断：项目不是要证明“比通用大模型更会解释 DR007”，而是展示一个可以接入私有研报库、结构化市场数据、标准化工具协议和可追溯输出的 Agent 工作流。

## 当前能力

- `Retriever` / `MarketDataStore` Protocol 固定服务层接口，内存版实现可替换为 ES、Milvus 或数据库实现。
- `DirectToolRouter` 用于开发和测试快路径；`MCPToolRouter` 用 stdio MCP 拉起工具服务，证明同一套工具契约可跨进程调用。
- `Planner` 先输出 `PlannerProposal`，再由 `compile_plan` 生成 `ExecutionPlan`；图根据
  `execution_mode` 与 `capabilities` 条件路由，`retrieval` 和 `data` 可并行执行；`analysis` 在所有上游分支合流后只执行一次。
- `retrieval` 后有确定性证据质量门控：综合相关性、来源多样性、时效性、证据类型、Coverage 和 Gaps；
  仅候选不足或关键证据类型缺失且预算未尽时，进入一次 `refine_retrieval` 定向补检索，其余信号仅观测。
- `AnalysisOutput` 强制结构化输出，关键数据和驱动因素必须带 `[Doc-N]` 或 `数据:` 来源标注。
- 工具失败会写入 `ToolErrorRecord`，图继续执行，分析报告必须说明数据限制。

## Demo 命令

默认走本地服务层，适合快速验证：

```bash
uv run python main.py "近期DR007、R001走势如何？结合央行公开市场操作判断资金面"
```

显式走 MCP stdio，适合面试展示工具协议边界：

```bash
uv run python main.py --transport mcp "近期DR007、R001走势如何？结合央行公开市场操作判断资金面"
```

可选真实 LLM 冒烟测试：

```bash
RUN_LIVE_TESTS=1 uv run pytest -m live
```

## 推荐面试演示问题

1. `近期DR007、R001走势如何？结合央行公开市场操作判断资金面`
   展示 retrieval + data 并行、文档与数据融合。

2. `结合5月PMI走弱和10年国债收益率变化，分析债市配置机会`
   展示宏观数据、债券收益率和研报检索的跨源融合。

3. `DR007 和 R001 有什么区别？`
   展示简单概念题不必强行调用工具，Planner 可以直接走 analysis。

4. `帮我查 SOFR 和 DR007 近一个月走势`
   展示部分工具失败时的结构化错误和数据限制声明。

5. `5月有哪些影响资金面的政策？请标注信息来源`
   展示可追溯来源标注。

## 面试叙事

一句话定位：

> 一个面向金融研究场景的 Multi-Agent 工作流：可接入私有研报库与结构化市场数据，工具后端可替换，过程可追溯，失败可降级，结果可审计。

四个讲解重点：

- **可接私有数据**：`Retriever` 和 `MarketDataStore` 是接口，内存版只是开发基线，生产可换 ES/Milvus/数据库。
- **工具标准化**：MCP 层是薄包装，同一工具服务可以被当前 LangGraph 系统或其他 MCP 客户端复用。
- **过程可控**：Planner 使用 function calling 生成 `PlannerProposal`；Pydantic 校验和重试后，由 `compile_plan` 做参数类型化、策略校验与路由编译，产出 `ExecutionPlan`。真实检索/数据工具仍由 LangGraph 节点确定性调用。
- **Agentic 回环**：证据质量门控会把“候选不足、缺政策、缺市场观点”等强缺口编译成定向 Query，再调用 `search_reports` 补召回；时效不足等弱信号只记录。它有界（最多 1 轮、最多 2 条 Query，另有超时和最小新增候选预算）、确定性、可降级，并且不重跑 Analysis。
- **结果可信**：分析输出结构化，事实必须带来源，工具失败必须进入数据限制，而不是静默编造。

## 当前边界

已完成：

- BM25 基线检索
- Dense（向量）检索 + RRF 融合 Hybrid + BM25/dense/hybrid 三后端消融评测
- Reranker 精排后端 + 消融评测（已接真实 `gte-rerank-v2`；实测在小语料未赢 dense，见 `eval.md`）
- 离线评测 harness（recall@k / precision@k / MRR + 引用忠实度校验）
- 样例市场数据查询
- MCP stdio 工具契约
- FastAPI + SSE HTTP 服务层
- 条件路由与并行合流
- 渐进式召回 Agentic 回环：证据质量门控 + 缺口驱动的定向二次检索
- 结构化分析输出和来源校验
- 工具失败降级
- 单元测试和集成测试

未完成 / 后续（完整进度见 [`roadmap.md`](roadmap.md)）：

- 真实研报 ingest pipeline（当前为 24 篇样例语料）
- 多副本：Postgres checkpointer + Redis 共享限流
- 告警 / 监控

> 早先列在此处的 **gte-rerank-v2、ES、Milvus、BGE-M3、RAGAS、LangSmith、HITL** 均已完成
> （见 `roadmap.md` / `eval.md` / `deploy.md` / `observability.md`）；Web 演示页已替代 Streamlit。
> 此外还落地了 **A2A 协议、Docker 部署、API 鉴权+限流**等（roadmap.md 第二节）。
