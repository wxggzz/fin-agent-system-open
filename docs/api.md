# FastAPI + SSE 服务接口说明

本服务把现有 LangGraph 图包装成 HTTP 接口。它复用 `src.graph.builder.create_app()`
编译出的图，不改变 Planner、检索、数据和分析节点的结构。

## 启动服务

```bash
uv run python run_api.py
```

默认监听 `127.0.0.1:8000`。真实分析需要 `.env` 中配置可用的 `LLM_API_KEY`。

## 健康检查

```bash
curl http://127.0.0.1:8000/health
```

响应：

```json
{"status":"ok"}
```

`/health` 为兼容接口，语义等同 `GET /health/live`：只确认 API 进程存活。测试环境流量切入应改查
`GET /health/ready`，它会检查当前启用的 LLM 配置、ES、Redis、Postgres 和 worker TTL 心跳；任何必需依赖
失败时返回 `503`，响应会给出 `failed_checks`，不会泄漏密钥或连接串。

```bash
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
```

`/health/ready` 不会为探测额外调用付费模型，只确认凭据是否已配置。`REQUIRE_WORKER_HEARTBEAT=true`
时还必须有存活的 arq worker；完整测试环境验证、压测和故障演练见
[`test-environment-report.md`](test-environment-report.md)。

## 指标端点

```bash
curl http://127.0.0.1:8000/metrics
```

返回 Prometheus 文本格式指标，用于接入 Prometheus / OpenTelemetry Collector / Grafana：

```text
fin_agent_http_requests_total{method="GET",path="/health",status="200"} 1
fin_agent_node_runs_total{node="analysis",status="ok"} 1
fin_agent_node_duration_seconds_count{node="analysis",status="ok"} 1
```

`/metrics` 当前保持公开，便于本地演示；生产环境建议在网关或服务网格层加访问控制。
指标说明与告警建议见 [`observability.md`](observability.md)。

## 一次性分析

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"query":"近期DR007走势并结合政策如何？","transport":"direct"}'
```

请求字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `query` | string | 是 | 用户金融分析问题，不能为空 |
| `transport` | `"direct"` 或 `"mcp"` | 否 | 工具调用传输方式，默认 `direct` |

响应字段：

| 字段 | 说明 |
| --- | --- |
| `query` | 原始问题 |
| `intent` | Planner 识别出的用户意图 |
| `complexity` | Planner 判断的问题复杂度 |
| `sub_tasks` | 子任务摘要，仅保留 `agent` 和 `task_description` |
| `retrieved_doc_count` | 检索节点返回的文档数量 |
| `data_categories` | 数据节点返回的数据类别 |
| `tool_errors` | 工具失败记录 |
| `llm_usage` | 请求级 LLM 调用次数、token 用量、token budget、估算成本与命中模型 |
| `report` | 最终 Markdown 分析报告 |

## SSE 流式分析

```bash
curl -N -X POST http://127.0.0.1:8000/analyze/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"近期DR007走势并结合政策如何？","transport":"direct"}'
```

流式接口会在每个 LangGraph 节点完成后推送 `node` 事件；其中 analysis 节点额外
逐 token 推送 `token` 事件（边生成边下发），前端可立即开始"打字"，把生成阶段
十几秒的感知延迟摊薄到首 token。

### `node` 事件

`node` 事件的 `data` 是 `summarize_node_output` 生成的 JSON 字符串。其中 `retrieval` /
`refine_retrieval` 节点会带出 `docs`（检索来源的紧凑列表：doc_id/title/source/publish_date/key_excerpt/relevance_score），
供 Web 证据面板按 `[Doc-N]` 顺序展示。

Planner 节点示例：

```text
event: node
data: {"node":"planner","intent":"分析DR007走势并结合政策","complexity":"complex","sub_tasks":[...]}
```

检索节点示例：

```text
event: node
data: {"node":"retrieval","retrieved_doc_count":3}
```

数据节点示例：

```text
event: node
data: {"node":"data","data_categories":["interest_rates"]}
```

分析节点示例：

```text
event: node
data: {"node":"analysis","report":"# DR007资金面分析\n..."}
```

快速回答节点示例（低延迟分流，见下）：

```text
event: node
data: {"node":"quick_answer","report":"DR007 是银行间..."}
```

### `token` 事件

analysis 节点生成报告时，逐 token 推送增量（`data` 为 `{"delta": "..."}`）。
增量是结构化 JSON 文本片段，按顺序拼接即完整分析输出；前端做轻量去结构化后
作流式预览，最终仍以节点完成时的 `report` 渲染正式报告卡。

```text
event: token
data: {"delta":"\"executive_summary\":\"近期资金面"}
```

### `timing` 事件

每个节点完成后，由 `traced` 包装器推送该节点耗时（`data` 为 `{"node":"...","ms":12.3}`）。
前端按节点名展示每步耗时，并以端到端墙钟时间显示总耗时。

```text
event: timing
data: {"node":"analysis","ms":13280.5}
```

### `done` 事件

所有节点完成后返回最终报告摘要与本次 LLM 用量。

```text
event: done
data: {"report":"# DR007资金面分析\n...","llm_usage":{"total_tokens":1234,"estimated_cost":0.0021}}
```

### `error` 事件

流式执行发生异常时不会裸抛 500，而是返回结构化错误事件。

```text
event: error
data: {"message":"错误信息"}
```

## 意图分流（Quick Answer 低延迟路径）

planner 拆解后按问题类型分流，避免「非金融/简单问题也走完整金融分析报告链路」的高延迟与成本：

| 问题类型 | planner 判定 | 路由 | 说明 |
| --- | --- | --- | --- |
| 复杂金融研究 / 政策 / 趋势 / 实时数据 | 含 retrieval/data 子任务 | retrieval/data → analysis | 完整 Agent + RAG + 数据工具，保留结构化报告与 `[Doc-N]` 可追溯 |
| 经授权的外部市场数据（如「今天美元兑人民币中间价是多少」） | `simple` 且含 data 子任务 | data → analysis | 确定性调用市场数据工具，报告携带数据时间与来源；公开版默认未启用外部 Provider |
| 简单金融概念（如「DR007 是什么」） | `simple` 且无工具需求 | **quick_answer** | 轻量模型直接解释，不查工具、不要求 citation，末尾提示可追问走势/政策/数据 |
| 非金融通用问题（如「关系型数据库是什么」） | `out_of_scope` | **quick_answer** | 直接作答，并说明该问题不属于金融研报分析范围、未调用检索/市场数据工具 |
| moderate/complex 但无工具需求 | 兜底 | analysis | 保留原 analysis 链路，避免过度改动 |

`quick_answer` 节点不调用 retrieval/data，因此该路径的响应中 `retrieved_doc_count=0`、`data_categories=[]`、
`tool_errors=[]`，`report` 为轻量 Markdown 短回答，`analysis` 为空。`/analyze` 与 `/analyze/stream` 均正常返回；
SSE 流中节点事件的 `node` 可能为 `quick_answer`。

## 传输方式说明

- `direct`：默认方式，HTTP 请求内直接调用本地服务层，适合日常调试和演示。
- `mcp`：通过 stdio MCP 调用工具，请求内拉起、结束即关。

工具路由器用 **`ContextVar` 做每请求隔离**（`src/graph/nodes.py`）：`direct` 回落到进程级
共享的只读 `DirectToolRouter`（不每请求重建检索索引）；`mcp` 在单个请求内设置 `MCPToolRouter`，
基于 ContextVar 按 asyncio 任务隔离，**并发请求互不串扰**。

## Web 工作台

启动服务后浏览器打开 `http://127.0.0.1:8000/` 或 `/chat`（同一页，零依赖单文件
`web/chat.html`，由 FastAPI 同源伺服）即可看到金融投研风格的 **Agent 工作台**（三栏布局）：

- **左栏**：会话导航——新建会话、最近 10 条会话（localStorage）、清空本地历史。
- **中栏**：问答区——示例问题、`fetch` + `ReadableStream` 流式消费 `POST /analyze/stream`，
  报告以 Markdown-lite 渲染，**高亮 `[Doc-N]` 与 `数据:` 引用**（结构化 `analysis` 优先渲染成报告卡）。
- **右栏**：两个 Tab——
  - **执行过程**：LangGraph 节点时间线（planner → human_review → retrieval/data 带 **∥并行** 标记 →
    满足候选不足/关键证据类型缺失的补召回准入时，retrieval 后插入 refine_retrieval 带 **↻补召回** 标记 → analysis 带 **⤵合流** 标记），
    每节点展示状态与详情（意图/复杂度/子任务/文档数/数据类别/工具错误）。analysis 生成中逐 token 流式预览。
    通用问题 / 简单金融概念则分流为 planner → human_review → **quick_answer**（不出现检索/数据/分析节点）。
  - **证据来源**：按 `[Doc-N]` 顺序列出研报来源（标题/来源/日期/相关度/摘录），与报告引用 hover 联动高亮。

顶栏含**后端健康状态**、当前 `transport`、`session_id`，以及**设置抽屉**（可选 API Key 存 localStorage、
direct/mcp 切换、人工审批 HITL 开关）。开启 HITL 时走一次性 `/analyze` + `/resume` 审批路径并展示计划审批面板；
关闭时走流式。错误（后端未启动 / 401 / 429 / 缺 LLM_API_KEY / SSE 中断）均有友好提示。移动端自适应为上下布局。

## 多轮对话记忆

浏览器会话采用受控的三层映射：**签名匿名访客 Cookie → 公开 `session_id` → 私有
LangGraph `thread_id`**。Cookie 仅保存随机访客 ID、签发时间和 HMAC 签名，设置为
`HttpOnly`、`SameSite=Lax`；会话表只保存访客 HMAC，而不保存 Cookie 原文。`thread_id`
只在服务端传给 LangGraph/checkpointer，绝不返回给浏览器。

`POST /analyze`、`POST /analyze/stream` 和 `POST /jobs` 支持：

- 首次请求不传 `session_id`：服务端为该匿名访客创建会话并返回公开 `session_id`，同时下发 Cookie。
- 后续请求带服务端返回的 `session_id`：只有同一 Cookie 对应的访客可以恢复该会话；格式合法但无效、
  过期或跨访客会话统一返回 `404`，不泄露目标会话是否存在；格式不符合 32 位十六进制契约时由 API
  参数校验返回 `422`。
- `new_session=true`：为当前访客显式创建新会话；不传 `session_id` 且未指定该标记时复用当前访客最近
  有效会话，便于刷新页面后继续追问。
- `AnalyzeResponse` 以及 SSE 的 `done` 事件都会携带服务端签发的 `session_id`。HITL 的 `/resume`
  同样要求该 Cookie 与公开 ID 同时匹配。

```bash
# 第一轮：保存响应 Cookie 和服务端签发的 session_id
curl -sc /tmp/fin-agent.cookie http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"query":"近期DR007走势如何？"}'
# 从响应读取 session_id，例如 6f...；实际使用时由前端自动保存

# 同一浏览器会话追问（带上 Cookie 与上一轮公开 session_id）
curl -sb /tmp/fin-agent.cookie http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"query":"那 R001 呢？","session_id":"请替换为上一轮响应的session_id"}'
```

CLI 交互模式（`uv run python main.py`，不带参数）默认开启多轮记忆，整段会话共用一个 thread。
API 服务按配置选择 checkpointer：`CHECKPOINT_POSTGRES_URL` → Postgres（多副本推荐），
`CHECKPOINT_DB` → SQLite（单机持久化），都不填 → 进程内 `MemorySaver`。
生产模式下，checkpointer 与匿名会话表都使用 Postgres：checkpointer 使用 LangGraph 连接池，会话表使用
独立的小连接池并以 advisory lock 串行初始化 `agent_sessions`，方便独立控制会话留存。单机可用同一
`CHECKPOINT_DB` 中的 SQLite 表；两者都未配置时回退进程内内存，**不跨进程或重启**。A2A 是机器到机器
的已鉴权协议，仍由调用方的 `contextId` 作为 thread ID，不走浏览器 Cookie。

## 人工审核（HITL）

`require_approval=true` 时，图在生成执行计划后、调用任何工具前**暂停等待人工审批**
（基于 LangGraph `interrupt()`，需 checkpointer，服务已默认开启）。

1. `POST /analyze` body 加 `"require_approval": true`：若进入审批，返回
   `{"status":"awaiting_approval","session_id":...,"interrupt":{...计划摘要...}}`（HTTP 200），此时尚未调用任何工具。
2. 人工决定后 `POST /resume`：
   - `approve`（或非拒绝词）→ 继续执行检索/数据/分析，返回最终 `AnalyzeResponse`；
   - `reject`/`否` → 终止，返回取消报告（`report` 含“执行已取消”），全程不调工具。

```bash
# 1) 请求审批（计划在此暂停）
curl -s http://127.0.0.1:8000/analyze \
  -c /tmp/fin-agent.cookie \
  -H 'Content-Type: application/json' \
  -d '{"query":"近期DR007走势？","require_approval":true}'
# → {"status":"awaiting_approval","session_id":"服务端签发的32位ID","interrupt":{"type":"plan_approval",...}}

# 2) 批准并继续
curl -s http://127.0.0.1:8000/resume \
  -b /tmp/fin-agent.cookie \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"请替换为上一步响应ID","decision":"approve"}'
```

CLI 也支持：`uv run python main.py --approve "近期DR007走势？"`，会在终端打印计划摘要并等你输入 approve/reject。

## 鉴权与限流

分析端点（`/analyze`、`/analyze/stream`、`/resume`）支持 **API Key 鉴权**与**进程内限流**，
均为 opt-in（默认关闭=开放，`/health` 与 Web 页始终开放）。

- **鉴权**：配置 `API_KEYS=key-1,key-2` 后，请求需带 `X-API-Key` 头，否则返回 `401`。
- **限流**：配置 `RATE_LIMIT_PER_MINUTE=60` 后，按 API Key（优先）或来源 IP 在 60s 窗口内计数，
  超限返回 `429`。`0` 表示不限流。

```bash
# 开启鉴权后
curl -s http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' -H 'X-API-Key: key-1' \
  -d '{"query":"DR007是什么"}'
```

实现见 `src/api/security.py`：

- `verify_api_key`：`APIKeyHeader` 依赖，配置 `API_KEYS` 后启用。
- `FixedWindowRateLimiter`：默认进程内实现，适合本地/单实例。
- `RedisFixedWindowRateLimiter`：配置 `REDIS_URL` 后由 lifespan 自动启用，多个 API 副本共享限流计数。
- `RATE_LIMIT_FAIL_OPEN=true` 时，Redis 短暂异常会放行请求，避免限流系统拖垮主链路。

所有保护通过路由 `dependencies=` 挂载。多副本生产部署建议同时配置
`CHECKPOINT_POSTGRES_URL` 和 `REDIS_URL`（见 [`deploy.md`](deploy.md)）。

## EvalOps 与执行回放控制台

`GET /ops` 提供内部执行回放和发布闸门页面。页面静态资源可公开访问，但所有制品和执行记录 API 都挂在
现有 API Key 依赖上；测试环境和生产必须开启 `REQUIRE_AUTH=true` 并配置 `API_KEYS`。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/ops/executions/{execution_id}` | 返回脱敏执行快照与追加式工具账本事件 |
| `POST` | `/ops/eval/releases/compare` | 从制品根目录内的基线/Candidate 评测报告创建不可覆盖发布记录 |
| `GET` | `/ops/eval/releases/{release_id}` | 查询发布记录和追加式人工复核事件 |
| `POST` | `/ops/eval/releases/{release_id}/review` | 仅对 `review_required` 追加一次批准或拒绝 |

`/analyze` 响应和 `/analyze/stream` 的 `done` 事件新增 `execution_id`。它是回放索引，不包含用户
原问题；控制台只展示计划路由、节点、工具状态、证据来源元数据、错误和成本摘要。发布比较请求中的
`baseline_report`、`candidate_report` 必须是 `EVALOPS_ARTIFACT_ROOT` 下的相对 JSON 路径，路径穿越会被拒绝。

详细制品、curl 和发布状态语义见 [`evalops.md`](evalops.md)。

## A2A 智能体互联协议

除上述 HTTP/SSE 接口外，本服务还把 Agent 暴露成 **A2A（Agent2Agent）** 标准服务：
`GET /.well-known/agent-card.json`（Agent Card 发现）+ `POST /a2a`（JSON-RPC `message/send` 委派）。
与 MCP 配对成"智能体协议 + 工具协议"双栈，详见 [`a2a.md`](a2a.md)。
