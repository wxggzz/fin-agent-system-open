# 项目路线与待办清单

> 金融研报多Agent分析系统的进度存档:已完成里程碑 + 未完成待办。
> 最后更新:2026-08-17。相关详情见 [`phase2.md`](phase2.md)、[`eval.md`](eval.md)、
> [`observability.md`](observability.md)、[`api.md`](api.md)、[`security.md`](security.md)。

## 维护约定

- 后续所有生产级优化、架构调整、技术债、面试亮点增强和待办，都必须同步更新本文。
- 已完成能力写入“已完成”或“最近完成”；未实施事项写入“生产化 backlog”或“已知小缺口 / 技术债”。
- 不把重要项目判断只留在聊天记录里，确保复盘、面试准备和后续编码都有同一个事实源。

## 一、已完成

### Phase 1 — 最小可用图
- LangGraph 最小图 `Planner → Analysis`,Planner 用 **function calling** 结构化输出
  (`PlannerProposal`,带 Pydantic 校验 + 喂错重试 + `compile_plan`)。
- Qwen / DeepSeek(OpenAI 兼容层)接通。

### Phase 2 — 多 Agent + 检索 + 评测
- 多 Agent 条件路由 + 并行合流(`Planner → [Retrieval | Data] → Analysis`)。
- stdio **MCP 契约**(`--transport mcp`),工具后端可跨进程复用。
- 混合检索:BM25 + Dense(向量)+ **RRF 融合**,服务层走 `Retriever` Protocol(可替换 ES/Milvus)。
- 离线评测 harness:recall@k / precision@k / MRR + 引用忠实度审计 + 三后端消融。
- 结构化 `AnalysisOutput` + 来源校验(`[Doc-N]`/`数据:`)+ 工具失败降级。

### Phase 3 — 服务化 / 精排 / 可观测 / Agentic 回环
| 里程碑 | 内容 | commit |
|---|---|---|
| M5 FastAPI+SSE | `/health` + 一次性 `/analyze` + SSE 逐节点 `/analyze/stream` | `d028a7d` |
| M6 Reranker | `DashScopeReranker`(gte-rerank-v2)+ 离线兜底 + 缓存,纳入消融 | `d6501ae` |
| M8 Agentic 回环 | 初版：实体定向二次检索；当前已由 M17 的证据质量门控强化 | `40bd73f` |
| M7 可观测性 | 结构化日志 + 每节点 trace + 修 `/analyze` 异常 + 联网补真实 rerank 数字 | `be068d7` |
| M11 生产化护栏 | `/metrics` 指标 + LLM/RAG 安全护栏 + CI 质量门禁 | `94239fa` |
| M12 多副本状态层 | Postgres checkpointer + Redis 共享限流/短 TTL 缓存 | `94239fa` |
| M13 模型可靠性基础 | LLM timeout/retry/fallback + token/耗时指标 | `94239fa` |
| M14 可观测栈模板 | Prometheus 抓取/告警规则 + Grafana dashboard 初稿 | `94239fa` |
| M16 ChinaMoney 数据产品化 | 中间价 / Shibor / 回购定盘利率确定性数据工具 + provenance | `1f36917` |
| M17 RAG 证据包深化 | Query Rewrite + 多路召回 + Evidence Pack + `[E1]` 引用审计；证据质量门控区分诊断/准入，补召回受轮次/请求数/超时/最小新增文档预算约束，支持 off/shadow/execute；按原因归档增益/无收益/延迟 | 待提交 |
| M18 生产就绪守卫 | 强制鉴权开关 + 启动自检 + 多副本配置告警 | 待提交 |
| M19 异步任务队列 + 并发背压/熔断 | arq /jobs 提交-轮询-SSE + Idempotency + LLM 信号量/熔断 | 待提交 |
| M20 ES 默认检索后端 | `.env.example` / compose 默认走 `ElasticsearchRetriever`，bm25 仅作离线兜底 | 待提交 |
| M21 测试环境验收闭环 | `/health/live`/`ready`、worker 心跳、真实依赖集成测试、ES 对比、压测与故障演练手册 | 待提交 |
| M24 Plan Compiler 控制面 | `PlannerProposal → compile_plan → ExecutionPlan`；类型化参数、重复任务合并、策略拒绝、路由编译与修复留痕 | 已实现，待提交 |
| M25 策略驱动上下文防火墙 | 数据/指令可信度封套、密钥扫描、HMAC 最小化追踪、证据/工具策略、安全错误出口与安全 harness | 已实现，待提交 |
| M26 运行时语义缓存 | 缓存抽象、L1 内存 + Redis L2、检索结果/embedding/rerank 缓存、进程内 single-flight 与 Prometheus 指标；离线 JSON 快照继续独立保留 | 已实现，待提交 |
| M27 匿名访客会话控制面 | 签名 HttpOnly Cookie → 会话表 → 私有 thread_id；跨访客拒绝、SQLite/Postgres 持久化与 Checkpointer 接线 | 已实现，待提交 |
| M28 轻量 Agent Runtime Harness | Tool Runtime 统一执行约束、追加式 Execution Event Ledger、Runtime Invariants；data/retrieval 接入 | 已实现，待提交 |
| M29 Agent EvalOps 发布闸门 + Execution Console | Baseline/Candidate 配对回归制品、关键回归 fail-closed、受限人工复核；脱敏执行快照 + 追加式工具账本按 execution_id 回放 | 已实现，待提交 |

> **Phase 3 关键发现**:接真实 `gte-rerank-v2` 后实测它在当前小语料上**没赢 dense、反而把
> recall 拉低**(overall recall −0.095、hard −0.25),推翻了早先离线占位的"反超"假象。
> 详见 [`eval.md`](eval.md) 的 Reranker 小节。

### 附加(Phase 3 之后)
| 功能 | 内容 | commit |
|---|---|---|
| 功能2 Web 演示页 | 零依赖 `web/index.html`,FastAPI `GET /` 同源伺服,前端 fetch 流式消费 SSE | `58183c9` |
| 功能3 多轮对话记忆 | 会话表将服务端公开 `session_id` 映射到私有 LangGraph `thread_id`，再由 checkpointer 恢复历史 | `58183c9` + M27 待提交 |

## 二、最近完成(2026-06-08 · 可部署有状态服务)

- **功能4 Docker + 部署 ✅**:`Dockerfile`(python:3.11-slim + uv)、`docker-compose.yml`
  (端口映射 + `.env` 注入 + 数据卷)、`run_api.py` 用 `API_HOST/API_PORT`。见 [`deploy.md`](deploy.md)。
- **持久化对话记忆 ✅**:`AsyncSqliteSaver` + FastAPI **lifespan** 管理连接(`CHECKPOINT_DB`),
  服务重启不丢历史;未配置则回落进程内 `MemorySaver`。
- **Web 演示页接多轮 ✅**:浏览器接收服务端签发 `session_id`，追问带上下文，带“新会话”按钮；不再自行生成
  可作为图 thread_id 的客户端标识。
- **LangSmith 实接 ✅**:`configure_langsmith()` 按 `LANGSMITH_*` 配置启用并翻译成 `LANGCHAIN_*`,
  每次执行带 `run_name`/`tags`/`metadata`(见 [`observability.md`](observability.md));未配置则 no-op。
- **RAGAS 式端到端评估 ✅**:自实现 LLM-as-judge(faithfulness / answer_relevancy / context_relevance,
  不引 ragas 库——ragas 0.4 与本栈不兼容),`--ragas` 触发(见 [`eval.md`](eval.md));裁判逻辑离线可测。
- **HITL 人工审核 ✅**:planner 后加 `human_review` 节点用 LangGraph `interrupt()` 做计划审批
  (`require_approval` 开关,默认关=行为不变);API `/analyze`+`/resume`、CLI `--approve`;approve 继续 / reject 取消(见 [`api.md`](api.md))。
- **API 鉴权 + 限流 ✅**:`API_KEYS`→`X-API-Key` 鉴权(401)、`RATE_LIMIT_PER_MINUTE`→进程内滑窗限流(429),
  均 opt-in,挂在 /analyze·/analyze/stream·/resume(见 [`api.md`](api.md) 与 `src/api/security.py`)。
- **工具路由并发安全 ✅**:`set_tool_router` 由进程全局改为 `ContextVar` 每请求隔离 + 进程级共享只读
  `DirectToolRouter`(并发请求互不串扰,且不每请求重建检索索引;`src/graph/nodes.py`)。
- **Elasticsearch 检索后端(BM25 / kNN / hybrid)✅**:`ElasticsearchRetriever` 同形 Protocol,
  `ES_MODE` 切词法/向量/混合(knn 用 `dense_vector`,向量化复用 `Embedder`、可配 BGE-M3,过滤同时作用于两路);
  `build_retriever(backend="es")` 一接、图/评测零改动;compose es profile + 索引 CLI(见 [`deploy.md`](deploy.md))。离线 mock 测试。
- **Milvus 向量检索后端 ✅**:`MilvusRetriever` 同形 Protocol(同 `DenseRetriever` 接口),Milvus Lite
  嵌入式无需 Docker;`build_retriever(backend="milvus")` + 索引 CLI(见 [`deploy.md`](deploy.md))。
  **本机 Milvus Lite 真端到端测试通过(非 mock)**。
- **BGE-M3 自托管 embedding ✅**:`BGEM3Embedder`(FlagEmbedding)同形 `Embedder` Protocol + `build_embedder`
  工厂(dashscope/bge-m3/hashing);`EMBEDDING_PROVIDER=bge-m3` 即让 dense/hybrid/milvus 全走本地模型。
  **ES BM25 + Milvus 向量 + BGE-M3 = 全自托管 RAG**(见 [`deploy.md`](deploy.md))。mock 模型离线测;真实模型(torch+2GB)交接用户。
- **A2A 智能体互联协议 ✅(面试亮点)**:把 Agent 暴露成 Google A2A 标准服务——`/.well-known/agent-card.json`
  Agent Card(发现)+ `POST /a2a` JSON-RPC `message/send`(委派,返回 completed Task,contextId 作 thread 复用记忆)。
  与已有 MCP 配对成 **"智能体协议 + 工具协议"双栈**,JD 点名的 2026 高薪加分项。零依赖直实现 + 离线测(见 [`a2a.md`](a2a.md))。
- **真实研报 PDF ingest pipeline ✅**:`src/ingest/pdf_ingest.py` 把 PDF 抽文本→滑窗分块→`reports.json` 语料
  (自动抽日期/领域实体);`REPORTS_PATH` 一个 env 让全系统(in-memory/dense/hybrid + ES/Milvus 建索引)切到导入语料。
  **本机用真实 PDF 端到端验证(非 mock)**:PDF→分块→检索命中(见 [`deploy.md`](deploy.md))。
- **性能/成本优化(评测驱动)✅**:实测定位瓶颈在两次 LLM 调用(检索亚毫秒)后做的一组优化——
  ① 模型按节点分级(planner=turbo/analysis=plus,端到端 52s→18s);② analysis 逐 token 流式
  (`stream_mode=["updates","custom"]`,感知延迟≈0);③ 渐进补召回门控前置 + analysis `defer=True`
  省一次 analysis 调用;④ LLM client 复用 + 静态 system prompt 稳定前缀命中 DashScope 隐式上下文缓存。
- **M10 Quick Answer 低延迟分流 ✅**:planner 判为 `out_of_scope`(非金融通用问题)或 `simple` 且
  无 retrieval/data 需求(简单金融概念)的问题,走轻量 `quick_answer` 节点直接作答——不查工具、不走
  研报分析模板、不要求 citation;复杂金融研究问题仍走完整 RAG + 数据 + analysis 链路、保留可追溯能力。
  解决"非金融/简单问题白白走完整金融分析报告链路"导致的高延迟与成本(如「关系型数据库是什么」原约 45s)。
- **M11 生产化三件套 ✅**:`/metrics` 暴露 HTTP / 节点耗时 / 错误状态指标,便于接
  Prometheus / OpenTelemetry Collector / Grafana;新增 LLM/RAG 安全护栏,在 planner 前拦截提示词注入,
  并清洗 retrieved docs 中的可疑指令;新增 `src.eval.quality_gate` 与 GitHub Actions,
  把检索指标、Hybrid hard subset 增益、citation audit 变成 CI 可失败门槛。
- **M12 多副本状态层 ✅**:`CHECKPOINT_POSTGRES_URL` 接带连接池的 `AsyncPostgresSaver`,让对话记忆与
  HITL interrupt/resume 状态可被多 API 副本共享;`REDIS_URL` 接 `RedisFixedWindowRateLimiter`
  与 `/market` 短 TTL 行情缓存,让限流计数和热点数据跨副本复用;未配置时保持本地 SQLite/进程内默认行为。
- **M13 模型可靠性基础 ✅**:`get_llm()` 统一配置 `LLM_TIMEOUT_SECONDS`、`LLM_MAX_RETRIES` 与
  `LLM_FALLBACK_MODELS`;主模型失败时按备用模型顺序尝试;`/metrics` 暴露 LLM 调用次数、耗时、
  prompt/completion token 累计,为后续成本预算和模型稳定性告警提供数据底座。
- **M14 可观测栈模板 ✅**:新增 `deploy/prometheus.yml` 抓取 `/metrics`, `deploy/alert-rules.yml`
  覆盖 API 5xx、analysis P95、planner error、LLM error/fallback, `deploy/grafana-dashboard.json`
  提供 QPS、错误率、节点耗时、LLM 调用、token 用量面板;compose `obs` profile 可一键启动。
- **M15 成本/安全/ingest 生产化 ✅**:新增请求级 `llm_usage` 与 token budget/cost 估算,
  超预算在模型调用前阻断;提示词注入拦截写入独立安全审计日志(`query_hash`/`api_key_hash`,不落明文);
  PDF ingest 增加 `manifest.json`、`ingest_audit.jsonl`、`source_sha256`/`chunk_index` 追踪与
  `--skip-unchanged` 幂等导入。
- **M16 ChinaMoney 金融数据 Agent 产品化 ✅**:新增中国货币网 V1 数据服务层与确定性 data 工具,
  覆盖人民币中间价、Shibor、回购定盘利率;输出带 `source_id/source_url/data_time/fetched_at/
  snapshot_hash/from_cache/is_stale`;Planner 前置识别中间价/Shibor/定盘利率问题,避免让 LLM 猜实时数据。
- **M17 RAG 证据包深化 ✅**:新增确定性 Query Rewrite、多路 `search_reports` 召回、RRF 融合去重与
  Evidence Pack;retrieval 节点保持图结构不变,继续写 `retrieved_docs`,同时新增 `evidence_pack`;
  analysis 上下文优先展示 `[E1]` 证据,引用审计同时校验 `[Doc-N]` 与 `[E1]`。见 [`rag.md`](rag.md)。
- **M18 生产就绪守卫 ✅**:把 M12 的多副本状态层从"配好管道即可"升级为"生产强制 + 启动自检"。
  新增 `REQUIRE_AUTH`;`create_api()` 启动时跑 `_check_production_readiness()`:开了强鉴权却缺
  `API_KEYS` 直接 fail-fast 拒绝启动;对多副本下会静默出错的组合(配了 `RATE_LIMIT_PER_MINUTE` 却
  没配 `REDIS_URL`→限流不跨副本;开强鉴权却用 `MemorySaver`→记忆不持久)启动即告警;`verify_api_key`
  增加防御分支(要求鉴权却无可用 key 时 503 而非放行);`run_api.py` 监听非回环地址却未开强鉴权时
  醒目告警。补齐"管道配好了但忘启用也不报错"的运维缺口(`src/api/app.py`,测试 `tests/test_security.py`)。
- **M19 异步任务队列 + LLM 并发背压/熔断 ✅**:解决"同步 `/analyze` 跑数十秒占住连接"这一最大生产短板。
  新增 arq 任务队列(`src/api/jobs.py` + compose `worker` 服务):`POST /jobs` 提交即返回 `job_id`,
  worker 进程跑图、结果写回 Redis,`GET /jobs/{id}` 轮询;带 `Idempotency-Key` 时用 arq `_job_id`
  去重,客户端重试不重复入队、不重复烧 token。**逐 token 流式**:worker 把图的 token/node/timing
  事件发布到 Redis 列表,`/jobs/{id}/stream` 经 BLPOP 转发为 SSE(缓冲过期则回退查终态)——与同步
  `/analyze/stream` 复用同一事件生成器(`execution.stream_graph_events`),前端两条路径事件语义一致。
  LLM 侧(`src/config/llm.py`)加进程级 `asyncio.Semaphore` 背压(`LLM_MAX_CONCURRENCY`)+ 连续失败
  熔断(`LLM_CIRCUIT_FAIL_THRESHOLD`/`RESET_SECONDS`,快速失败触发既有降级)。图执行运行时抽到
  `src/api/execution.py` 供 API 与 worker 共用。测试 `tests/test_jobs.py` / `test_llm_reliability.py`。
- **M20 ES 默认检索后端 ✅**:项目运行态默认从内存 BM25 切到 `ElasticsearchRetriever`。
  `.env.example` 直接给出 `RETRIEVER_BACKEND=es`;`docker-compose.yml` 默认启动 ES 并向 API/worker 注入
  `RETRIEVER_BACKEND=es`、`ES_URL=http://elasticsearch:9200`;Python 无配置兜底仍保留 BM25,
  只用于 CI/离线测试/临时脚本没有 ES 服务时不崩。
- **M21 测试环境验收闭环 ✅（待真实环境留档）**:新增 `/health/live` 与依赖感知的
  `/health/ready`，检查已启用的 LLM 配置、ES、Redis、Postgres 和可选 worker TTL 心跳；新增真实
  ES/Redis/Postgres/API 集成测试（`RUN_INTEGRATION_TESTS=1` 才执行）、50 篇脱敏样例 + 50 条检索
  场景 + 12 条生成评测问题、真实 ES BM25/kNN/hybrid/可选 rerank 对比命令，以及分离
  quick_answer/full_rag 的 SSE 压测脚本（端到端/首 Token/节点 P50/P95/P99、错误率、吞吐、
  Token/成本、fallback/熔断、路由匹配）与四类故障演练观测器。验收步骤、故障演练和证据格式统一在
  [`test-environment-report.md`](test-environment-report.md)，不再把 mock 通过写成生产验证。
- **M22 Agent 全链路评测基础 ✅**:新增 80+ 条版本化 `agent_eval.json` 与 `AgentTrace`，真实图执行后
  对 Planner 决策、允许节点轨迹集合、工具选择、工具参数、retry/fallback、Token/成本/时延预算和工具失败降级做确定性断言；多轮用例以共享 `MemorySaver` 线程执行。`--agent` 输出分层通过率和逐条失败原因。Token/成本与数据时效断言要求真实 usage/完整 provenance，缺失时明确不可评测而非假通过；报告保存数据集、提示词、模型指纹，并支持显式 baseline 逐例回归比较。工具轨迹仅保留参数与状态，不落原始工具返回值，适合评测与观测复用。
- **M23 评测发布闭环 ✅（待真实人审留档）**:生成质量评测支持同一案例双人独立复核，Judge 相对人工输出 Precision/Recall/F1，人工侧输出一致率与 Cohen's Kappa；20 条单人复核仅为 `single_review_ready`，20 条双标才是 `calibrated`。新增 Agent baseline/Candidate 的逐案例配对 bootstrap 发布决策，安全注入和边界失败回归硬阻断；新增 Bad Case 候选池，失败制品须经脱敏、人工审核和显式 `--apply` 晋升才可进入正式 `agent_eval.json`。
- **M25 策略驱动上下文防火墙 ✅（待提交）**:以 `ProtectedEnvelope` 传递数据分类、指令可信度、风险标记和最小血缘；用户输入先做密钥脱敏，Planner 前置规则拦截注入，研报等外部内容进入模型前清洗，工具 I/O 按白名单与 Schema 校验，trace 使用 HMAC 最小化，API/SSE/A2A 输出和错误走安全出口。安全 harness 覆盖密钥外泄、trace 最小化、外部指令逃逸、正常问题误伤和工具越权；当前为离线确定性回归，尚未接入默认 CI，也不等同企业 DLP/WAF。
- **M26 运行时语义缓存 ✅（待提交）**:`EmbeddingCache` / `RerankCache` 保留为离线评测快照，新增
  `CachedRetriever`、`RuntimeEmbeddingCache` / `RuntimeRerankCache` 作为在线路径。API 和 arq worker 在生命周期
  中注入同一 Redis 客户端，运行时先读有容量上限的 L1 内存、再读 Redis L2；key 对索引/语料版本、模型和输入做
  HMAC，不保存 query/文档明文。相同 key 并发 miss 由进程内 single-flight 合并为一次批量上游调用，Redis 读写失败
  则 fail-open 回退 L1/ES/模型调用。`/metrics` 增加命中、miss、错误、写入、leader/waiter 与加载耗时指标；单测
  覆盖跨实例 Redis 命中、检索/向量/重排热点并发合并和缓存故障降级。

## 三、待办(生产化 backlog,按价值/依赖排序)

> 真生产检索栈 + 真实数据 ingest 已收尾：ES(BM25/kNN/hybrid) + Milvus + BGE-M3 自托管 embedding + PDF ingest 全部完成。

1. **成本治理二期**:在请求级 token budget/cost 基础上,增加按天/月聚合报表、用户/Key 维度预算、
   超预算自动降级到 quick_answer 或小模型,并用 quick_answer 占比证明成本优化效果。
2. **安全护栏三期**:M25 已覆盖密钥扫描、数据/指令可信度、证据与工具策略、最小化追踪及安全 harness；
   后续接安全分类模型、PDF ingest 全文扫描、高风险请求人工复核、安全事件告警/SIEM 和租户级策略。
3. **ChinaMoney 数据产品二期**:接入债券收益率曲线、LPR、债券指数等更复杂业务数据,补交易日历、
   指标告警和短答节点,让简单实时数据问题不必进入完整 analysis 报告链路。
4. **缓存与数据资产二期**:M26 已完成检索结果/查询向量/重排分数的 Redis 两级缓存与进程内 single-flight；下一步依据
   命中率、上游节省量与内存占用决定是否引入 Redis 分布式 single-flight。文档向量快照、PDF ingest 产物和
   大规模离线 embedding 应迁到对象存储；PDF ingest 还需队列化重试、文档版本对比和批量索引状态表，避免每个
   副本重复预热或重复导入。
5. **RAG 深化二期**:收紧门控后的 50 条内存回放仍是 Recall/MRR 增量 `0`、无收益触发率 `100%`；
   默认测试环境应先用 `REFINE_MODE=shadow`，在真实 ES 索引按缺政策/缺市场观点/时效等原因归档
   触发率、Recall/MRR/NDCG 增益、P95、额外请求和成本，再经人工审阅决定是否 execute。之后才考虑
   function calling 改写（保留规则回退）和 PDF chunk 级来源直接映射到 `[E1]`。
6. **可观测到 SLO 闭环**:M21 已补 `/health/ready`、压测脚本与故障演练手册；下一步必须在真实测试
   环境跑出 10/30/50 并发基线，归档 P95 延迟 / LLM 错误率 / 每请求成本，再据此设而不是猜 SLO 阈值。
7. **评测资产规模化**:M21 的 50 篇脱敏样例 / 50 条问题只证明验收链路；后续接入授权或脱敏的真实研报，
   扩展至跨机构、跨时间、chunk 级标注。M23 已提供坏例候选到晋升的机制，下一步要以真实审核坏例填充它。
8. **Agent 评测二期**:补工具超时、数据过期和真实 fallback 的测试替身，将真实 LLM 全量评测设为
   nightly、按类别分片并控制预算；发布决策还应接入生成质量、检索与性能制品，而不只比较 Agent 轨迹。
9. **LLM Judge 校准落地**:M23 已完成双标格式、Judge F1 和 Kappa 计算；下一步必须完成至少 20 条真实
   双人标注、人工确认标准答案和分歧裁决，才可把 `calibrated` 写进测试环境质量结论。
10. **Checkpoint 生命周期治理**:为 Postgres checkpoint 制定按会话的保留期限、用户删除/导出、备份恢复
    演练和容量阈值；不能直接按单条快照删除，以免破坏同一 thread 的历史、writes 与 blobs 关联。
11. **EvalOps/执行回放二期**:M29 的闸门当前比较 Agent 轨迹制品，快照/账本当前使用文件系统或 SQLite；后续将
    生成质量、真实 ES 检索、压测与故障演练制品统一纳入 policy，接 CI/CD 灰度/回滚，并迁移到带租户 RBAC、
    保留策略、加密、备份和审计检索授权的 Postgres/对象存储。

## 四、已知小缺口 / 技术债

- ~~`set_tool_router` 进程全局并发不安全~~ **已修**:改为 `ContextVar` 每请求隔离 + 进程级共享默认 `DirectToolRouter`。
- ~~`SEMANTIC_CONCEPTS` 同义词表住在生产代码~~ **已修**:生产 `HashingEmbedder` 改为纯哈希
  (`_tokens` 可覆盖);反推的同义词表挪进测试夹具 `tests/semantic_hashing.py`(`SemanticHashingEmbedder`),
  仅依赖别名的离线测试(ablation/rerank reorder)注入它。
- **Reranker 真实结论**:`gte-rerank-v2` 在小语料没赢 dense;真正的精排增益需要更大/更嘈杂的
  候选池或领域微调模型,当前仅验证了工程管线 + 得到了诚实的"未必更好"结论。
- **演示页是静态占位**:已支持多轮会话(`session_id` + 新会话按钮),但仍无前端工程化、无错误重试 UX。
- **进程内限流器内存泄漏**:`FixedWindowRateLimiter._hits` 的 `client_id` 桶只增不删(窗口内 hit
  全部过期也保留空 list),按来源 IP 限流时高基数会持续占内存;修法是惰性清理空桶,多副本本就应走
  `RedisFixedWindowRateLimiter`(`src/api/security.py`)。
- **反向代理下限流按错 IP**:`enforce_rate_limit` 用 `request.client.host`,经反代/LB 时拿到的是代理
  IP,所有客户端共用一个计数(误伤或形同虚设);修法是在受信边界内解析 `X-Forwarded-For` 取真实客户端 IP。
- **固定窗口限流边界突发**:`RedisFixedWindowRateLimiter` 是固定窗口,窗口交界处可达约 2× 突发,
  严格限流场景需换滑动窗口 / 令牌桶。
