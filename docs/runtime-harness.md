# Agent Runtime Harness

## 目标与边界

本模块是金融 Agent 的轻量运行时控制面，不重写已有 LangGraph、Plan Compiler、Context
Firewall 或 Direct/MCP Tool Router。它只将原来散落在节点和 Router 中的工具执行约束收敛为一条
确定性管线：

```text
ExecutionPlan.capabilities
  -> Tool Runtime（注册表 / 输入 Schema / Firewall / 能力校验 / 超时 / 输出上限）
  -> DirectToolRouter 或 MCPToolRouter（仅传输与具体服务调用）
  -> ToolExecutionResult + append-only Event Ledger
```

`data_node` 与检索 `search_reports` 已接入该管线。Planner 仍只产生 Proposal，Plan Compiler
仍独立产出 ExecutionPlan；因此模型不能借由工具名或参数绕过已编译的 `capabilities`。

## Tool Runtime

`src/runtime/tool_runtime.py` 中的 `ToolDefinition` 为每个金融工具声明：

- `name` 与 `capability`：工具属于 `retrieval` 还是 `data`，必须被当前 ExecutionPlan 授权；
- `read_only`、`idempotent`：当前金融工具均为只读、幂等；写操作接入时必须显式标为非幂等；
- `timeout_seconds`、输入 Pydantic Schema、输出 JSON Schema；
- `ToolExecutionResult`：每一次调用统一返回 `execution_id`、`call_id`、状态、数据、错误码、错误信息
  和耗时，节点不再解析运输层异常。

执行顺序固定为：输入 Schema 校验 -> Context Firewall -> capability 校验 -> `tool_started` ->
超时受控的 Router 调用 -> 输出 Schema/大小校验 -> 单一终态。Router 被降为薄适配器：Direct 只调服务层，
MCP 只调 stdio Server；它们不再各自实现防火墙、超时或日志。

## Execution Event Ledger

`src/runtime/event_ledger.py` 是仅追加的工具执行账本。事件字段包括 `event_id`、`execution_id`、
严格递增的 `sequence`、事件类型、工具名、UTC 时间及不含原始敏感内容的 metadata。

- `InMemoryEventStore`：测试与未配置持久化时的单进程演示。
- `SQLiteEventStore`：设置 `TOOL_RUNTIME_EVENT_DB=data/runtime-events.db` 后自动按 execution_id
  写入并支持重启后的顺序查询。
- `src.graph.nodes.get_execution_timeline(execution_id)`：运行时内部按 execution_id 取完整时间线。

账本事件为：`execution_created`、`tool_started`、`tool_succeeded`、`tool_failed`、`tool_rejected`、
`invariant_violated`。它记录的是“代码实际做了什么”，不是模型自然语言推理内容。

## Runtime Invariants

| 约束 | fail-closed 行为 |
| --- | --- |
| 未注册工具 | `TOOL_NOT_REGISTERED`，追加 `invariant_violated` 和 `tool_rejected` |
| 计划未授权 capability | `CAPABILITY_DENIED`，不触达 Router |
| Firewall 拒绝 | `FIREWALL_REJECTED`，不触达 Router |
| 未 started 就写终态 | Runtime 内部不提供该路径；终态写入前强制 started |
| 同一 call_id 多个终态 | `DUPLICATE_TERMINAL`，只保留第一次终态 |
| 超时后成功 | Runtime 先写 `tool_failed(TOOL_TIMEOUT)`，取消后台调用且不再允许成功写账 |
| 非幂等自动重试 | `NON_IDEMPOTENT_RETRY_DENIED`，必须由业务层显式设计补偿/人工确认 |

这不是对数据库审计的替代。Event Ledger 用于 Agent 工具状态机和故障定位；OpenTelemetry/LangSmith
用于跨服务耗时、span 和调用链观测；`src/security/audit.py` 记录安全策略命中与脱敏安全事件。三者可通过
`trace_id`/`execution_id` 关联，但不应互相复制原始问题、证据或工具输出。

## 三个演示场景

```bash
# 1. 正常金融数据查询：计划授权 data -> Runtime -> Direct 数据工具 -> 完整事件时间线
uv run pytest tests/test_tool_runtime.py::test_data_node_uses_runtime_and_records_financial_execution_timeline -q

# 2. 计划未授权的 data 工具：fail closed，Router 调用次数为零
uv run pytest tests/test_tool_runtime.py::test_runtime_rejects_plan_capability_escalation -q

# 3. 工具超时：created -> started -> failed(TOOL_TIMEOUT)，没有 succeeded
uv run pytest tests/test_tool_runtime.py::test_runtime_timeout_has_only_failure_terminal_event -q

# SQLite 本地账本持久化与顺序查询
uv run pytest tests/test_tool_runtime.py::test_sqlite_event_store_persists_ordered_append_only_timeline -q
```

## 与 DeepSeek Harness 的关系

DeepSeek Harness 公开定位为插件化 Agent Harness，并处于快速迭代的 developer preview
阶段。[项目 README](https://github.com/deepseek-ai/deepseek-harness) 中体现的“运行时拥有工具执行边界、
执行过程可追溯”的思路，是本模块的参考之一。

本项目**只借鉴**三点：工具元数据而非自由工具名、受控执行管线、追加式事件留痕。结合金融场景做了刻意简化：

- 不实现 Cordis 插件系统、Code Mode、Shell 工具、子 Agent 或上下文压缩；
- 工具集固定为只读的研报检索和金融数据查询；
- 权限来源直接复用 `ExecutionPlan.capabilities`，而不是另造动态 RBAC；
- Ledger 采用内存/SQLite，面向测试环境复跑，不宣称分布式事件溯源平台。

## 面试表达

### 简历描述

> 参考 DeepSeek Harness 的受控工具执行与事件溯源思路，为金融 Agent 增加轻量 Tool Runtime；将
> ExecutionPlan capability 授权、Context Firewall、Schema 校验、超时、输出上限和追加式 SQLite
> Event Ledger 串联，覆盖越权、超时、重复终态与非幂等重试等 fail-closed 约束。

> 我参考 Agent Harness 的受控执行和事件溯源思路，在已有 LangGraph 上补了一层轻量 Tool Runtime。Planner
> 只能提出计划，Plan Compiler 授权 capability；Runtime 再统一执行防火墙、超时、输出约束和追加式账本。
> 因此每个金融数据或检索工具调用都可以回答：为什么允许、实际是否开始、最终成功/失败以及失败发生在哪一层。

### 30 秒版本

> 这个项目原本已经有 Plan Compiler 和 Context Firewall，但工具约束散在节点与 Direct/MCP Router 中。
> 我把它们收敛为 Tool Runtime：只有 ExecutionPlan 授权的 capability 才能调用已注册工具，调用前后统一处理
> Schema、防火墙、超时、输出上限和结构化错误。每次执行会追加事件到账本，超时、越权和防火墙拒绝都会留下
> 可查询的时间线。它不是完整工作流引擎，而是金融 Agent 中面向工具治理、审计和故障定位的轻量控制层。

## 已知边界

- SQLite 账本适合本地和测试环境；生产需要 Postgres/Kafka 等持久化、保留周期、归档与访问控制。
- Ledger 未保存可重放的完整输入/输出，避免扩大敏感数据面；需要重放时应使用脱敏快照和受权取证流程。
- 当前只有只读工具；写工具需增加租户身份、审批、幂等键、补偿和更细粒度权限。
- `execution_id` 由图的 `trace_id` 关联，已作为 API 响应和 SSE `done` 事件中的回放标识返回；浏览器可跳转
  到受保护的 `/ops` 控制台查询脱敏执行快照和账本。静态控制台页不承载权限，数据 API 仍走 API Key；生产
  环境还需要补租户/RBAC、记录所有者校验和制品保留策略。详见 [`evalops.md`](evalops.md)。
