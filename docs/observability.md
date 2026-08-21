# 可观测性：结构化日志、执行 Trace 与指标（Phase 3 / M7 + M11）

## 目标

回答面试常被问的「线上怎么排查 / 怎么监控 / 怎么定质量门槛」：在不引入重型基础设施的前提下，
让每次图执行可被追踪、可被度量、可被告警。每个节点的耗时、输入输出摘要、贯穿全程的
`trace_id` 都会落到日志；HTTP 和节点层指标通过 `/metrics` 暴露为 Prometheus 文本；
可选一行环境变量即可接入 LangSmith 做可视化链路。

## 能力

- **结构化日志**：`src/observability/tracing.py` 提供 `configure_logging()`，把项目日志器
  `fin_agent` 配置成 `text`（本地可读 `key=value`）或 `json`（便于采集）两种格式，幂等可重复调用。
- **每节点 Trace**：`build_graph()` 用 `traced(name, fn)` 包装每个 LangGraph 节点，自动记录：
  - `node`：节点名（planner / retrieval / data / analysis / refine_retrieval）
  - `duration_ms`：节点耗时
  - `trace_id`：本次执行标识（由 planner 节点播种到 `AgentState.trace_id`，并行节点共享同一个）
  - `summary`：输出摘要（意图、文档数、数据类别、工具错误数、refine_count、报告字符数等紧凑信息，不写整段报告）
- **失败可见**：节点抛异常时先记一条 `error` 级日志（含 node / trace_id / 异常类型）再向上抛。
- **Prometheus 指标**：`src/observability/metrics.py` 记录 HTTP 请求与 LangGraph 节点的
  次数、耗时直方图、错误状态，并通过 FastAPI `/metrics` 暴露。

## 配置

`.env`（见 `.env.example`）：

```bash
LOG_LEVEL=INFO     # DEBUG/INFO/WARNING/ERROR
LOG_FORMAT=text    # text 或 json
```

### 追踪数据最小化

所有 `run_config()` metadata 都会经过上下文防火墙：`query`、`session_id`、`thread_id`、
`context_id`、客户端和 API Key 标识只会保存 HMAC-SHA256 截断值与必要长度，完整问题、会话、报告
和 Evidence Pack 不进入 metadata。生产环境必须设置独立的 `SECURITY_HMAC_KEY`。

`LANGSMITH_CONTENT_MODE` 支持三档：`off` 关闭远端追踪，`metadata` 是生产默认，仅保留最小化本地
trace/log、不启用会上传完整消息的 LangChain 自动 tracer；`full` 才允许本地显式自动追踪，生产配置
`full` 会在启动时拒绝。后续若要把 `metadata` 上报到 LangSmith，应接自定义 callback，只发送本文定义的
安全摘要，不能重新打开自动内容追踪。

CLI 和 API 启动时会自动调用 `configure_logging()`（`main.py` 的 `main()`、`src/api/app.py`
的 `create_api()`）。

## Prometheus 指标

匿名会话控制面额外提供 `fin_agent_anonymous_sessions_total{outcome}`：`created` 表示服务端为
签名访客建立新映射，`reused` 表示复用最近有效会话，`rejected` 表示无效、过期或跨访客的公开
`session_id` 被统一拒绝。指标不包含 Cookie、session ID、IP 或 thread ID 等高基数/敏感标识。

启动服务后访问：

```bash
curl http://127.0.0.1:8000/metrics
```

核心指标：

| 指标 | 类型 | 标签 | 说明 |
| --- | --- | --- | --- |
| `fin_agent_http_requests_total` | counter | `method/path/status` | API 请求次数，路径会规整为 `/analyze`、`/analyze/stream`、`/resume`、`/a2a` 等低基数标签 |
| `fin_agent_http_request_duration_seconds` | histogram | `method/path/status` | API 端到端耗时分布 |
| `fin_agent_node_runs_total` | counter | `node/status` | LangGraph 节点执行次数，`status=ok/error` |
| `fin_agent_node_duration_seconds` | histogram | `node/status` | 节点耗时分布，用来定位 planner / retrieval / data / analysis 哪一步慢 |
| `fin_agent_llm_calls_total` | counter | `model/status` | LLM 调用次数，能观察主模型失败与 fallback 命中 |
| `fin_agent_llm_duration_seconds` | histogram | `model/status` | LLM 调用耗时分布 |
| `fin_agent_llm_prompt_tokens_total` | counter | `model/status` | prompt token 累计，用于成本估算 |
| `fin_agent_llm_completion_tokens_total` | counter | `model/status` | completion token 累计，用于成本估算 |
| `fin_agent_llm_fallbacks_total` | counter | `from_model/to_model` | 主模型失败后切到备用模型的次数 |
| `fin_agent_llm_circuit_opens_total` | counter | 无 | 熔断器从关闭转为打开的次数 |
| `fin_agent_llm_circuit_rejections_total` | counter | 无 | 熔断已打开时快速拒绝上游调用的次数 |
| `fin_agent_runtime_cache_requests_total` | counter | `cache/layer/outcome` | `retrieval`/`embedding`/`rerank` 在 L1、Redis L2、single-flight 的 hit/miss/write/error/leader/waiter 事件；不带 query 或文档标签 |
| `fin_agent_runtime_cache_load_duration_seconds` | histogram | `cache/status` | 缓存 miss 后调用 embedding/rerank 并回填缓存的耗时 |

示例输出：

```text
fin_agent_http_requests_total{method="GET",path="/health",status="200"} 1
fin_agent_node_runs_total{node="analysis",status="ok"} 1
fin_agent_node_duration_seconds_count{node="analysis",status="ok"} 1
fin_agent_llm_calls_total{model="qwen-plus",status="ok"} 1
```

当前实现是零依赖内存指标，适合单机演示和 CI 验证；生产多副本应由 Prometheus 拉取各实例，
或接 OpenTelemetry Collector 做统一采集与聚合。

## Dashboard 与告警建议

面试时可以按这张表讲“我会监控什么、为什么监控它”：

| 面板 | 推荐指标 | 价值 |
| --- | --- | --- |
| 请求健康度 | QPS、HTTP 5xx/429、P95/P99 latency | 判断服务是否可用、是否触发限流、是否出现异常峰值 |
| Agent 节点耗时 | planner / quick_answer / retrieval / data / analysis P95 | 定位慢在模型、工具、检索还是报告生成 |
| 工具链可靠性 | `tool_errors` 数量、retrieval/data 节点 error 次数 | 发现外部数据源或 MCP 工具不稳定 |
| 模型可靠性 | LLM error 次数、fallback 模型调用次数、LLM P95 | 判断主模型是否不稳定、备用模型是否被频繁触发 |
| 成本代理指标 | analysis 调用次数、quick_answer 占比、LLM token 用量 | 证明低延迟分流能降低模型成本 |
| 语义缓存健康度 | retrieval/embedding/rerank L1/L2 命中率、single-flight waiter 比例、回填耗时、L2 error | 判断热点是否真正节省 ES/模型调用，以及 Redis 故障是否已触发 fail-open |

测试环境压测通过 SSE 同时采集客户端端到端、首 Token、逐节点 timing 与请求级 `llm_usage`；
fallback/熔断使用 `/metrics` 前后快照增量。`quick_answer` 和 `full_rag` 必须分开归档，不能将它们
混合成一个 P95 或平均成本。具体复跑命令与故障演练见 [`test-environment-report.md`](test-environment-report.md)。

告警口径建议：

- `/analyze` 或 `/analyze/stream` 5xx 比例 5 分钟内超过 5%。
- `analysis` 节点 P95 超过 45 秒。
- `planner` 节点 error 计数连续增长。
- `fin_agent_llm_calls_total{status="error"}` 连续增长或 fallback 模型调用占比异常升高。
- `quick_answer` 占比异常升高或降低，提示 planner 分类边界可能漂移。

项目已提供可直接复用的本地可观测配置：

- `deploy/prometheus.yml`：抓取 API `/metrics`。
- `deploy/alert-rules.yml`：包含 API 5xx、analysis P95、planner error、LLM error/fallback 告警。
- `deploy/grafana-dashboard.json`：Grafana dashboard 初稿，可导入后选择 Prometheus 数据源。

启动示例：

```bash
docker compose --profile obs up --build
```

访问 `http://127.0.0.1:9090` 查看 Prometheus，访问 `http://127.0.0.1:3000`
登录 Grafana（默认 `admin/admin`），导入 `deploy/grafana-dashboard.json`。

## 日志样例

`LOG_FORMAT=text`：

```
15:21:03 INFO  节点完成 | node=planner trace_id=4f9c1a2b7d3e duration_ms=812.4 summary={"intent": "分析DR007走势", "sub_tasks": 2}
15:21:04 INFO  节点完成 | node=retrieval trace_id=4f9c1a2b7d3e duration_ms=33.1 summary={"retrieved_docs": 5}
15:21:07 INFO  节点完成 | node=analysis trace_id=4f9c1a2b7d3e duration_ms=2901.7 summary={"report_chars": 1843}
```

`LOG_FORMAT=json`（每行一条，便于 ELK / Loki 采集）：

```json
{"ts": "2026-06-08T15:21:03", "level": "INFO", "logger": "fin_agent", "message": "节点完成", "node": "planner", "trace_id": "4f9c1a2b7d3e", "duration_ms": 812.4, "summary": {"intent": "分析DR007走势", "sub_tasks": 2}}
```

## 接入 LangSmith 链路追踪

### 怎么开

在 `.env` 填以下几项即可（参考 `.env.example`）：

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2-...
LANGSMITH_PROJECT=fin-agent-system
# LANGSMITH_ENDPOINT=https://api.smith.langchain.com   # 自托管/区域端点时改
LANGSMITH_CONTENT_MODE=full                             # 仅本地样例/调试；生产环境禁止
```

CLI(`main.py`)和 API(`create_api()`)启动时会调用 `configure_langsmith()`。只有本地显式 `full` 时，
它才把 `LANGSMITH_*` 翻译成 LangChain 的 `LANGCHAIN_*` 环境变量，让 LangChain/LangGraph 自动上报
LLM 调用、图和节点 span。`metadata` 不触发自动上报，因为自动 tracer 无法保证不带完整模型消息；未开启时
是 no-op，测试/CI 不会误触网。

### 你会在 dashboard 看到什么

每次分析是一条**命名 + 带标签 + 带元数据**的 run（见 `run_config()`）：

- `run_name`：API 走 `fin-agent-analyze`，CLI 走 `fin-agent-cli`；
- `tags`：如 `["api", "direct"]` / `["cli", "mcp"]`，可按入口和传输方式筛选；
- `metadata`：`query_hash`、`session_hash`、意图、节点、文档数等摘要，可关联同会话而不暴露明文；
- 展开 run 可查看 planner → retrieval/data → analysis（含回环）的耗时与 token。生产环境不把完整
  输入输出作为追踪内容；本地排障若需 `full`，必须显式配置且不得使用真实敏感数据。

### 怎么验证

开启后随便跑一条查询（`uv run python main.py "DR007是什么"` 或在 Web 页提问），
然后到 LangSmith 对应 project 里看是否出现名为 `fin-agent-*` 的 run。

### 和本地日志的关系

本地结构化日志(零依赖、随处可用、含 `trace_id`)与 LangSmith(可视化 span / token / 回放)
互补：开发期看日志够快，需要深挖某次执行或给人演示时上 LangSmith。

## 面试叙事钩子

- **零基础设施可观测**：用标准库 logging + 一个节点装饰器就拿到 per-node 耗时与 trace_id，
  不强依赖外部平台；需要时一行 env 切到 JSON 或接 LangSmith。
- **trace_id 贯穿并行分支**：planner 播种、retrieval/data 并行节点共享，回环重跑 analysis
  也是同一个 id，方便把一次请求的所有日志串起来。
- **摘要而非裸打印**：日志只记结构化摘要（文档数、耗时、refine_count），不泄漏整段报告，
  既可排查又不刷屏。
