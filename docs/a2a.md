# A2A：智能体互联协议接入

把本系统暴露成一个符合 **A2A（Agent2Agent）** 标准的 Agent——可被其它 Agent **发现**与**委派**。

## A2A 与 MCP 的关系（两层协议栈）

2026 行业共识的互操作栈是两层互补协议：

| 协议 | 标准化什么 | 本项目 |
| --- | --- | --- |
| **MCP**（Anthropic） | 智能体 ↔ **工具/数据** 的接入 | ✅ `src/mcp_servers/`（`--transport mcp`） |
| **A2A**（Google） | 智能体 ↔ **智能体** 的发现/委派/协作 | ✅ 本文 |

也就是说：本系统既能以 MCP 客户端**调用工具**，又能作为 A2A 服务**被别的 Agent 调用**——
在一个工程里同时落地了"工具协议"和"智能体协议"。

## 两个端点

### 1）Agent Card（发现）

```bash
curl -s http://127.0.0.1:8000/.well-known/agent-card.json
```

返回声明本 Agent 身份、能力与技能的 JSON（`name`/`url`/`skills`/`capabilities`/`protocolVersion`…）。
其它 Agent 据此知道"这个 Agent 能做什么、怎么调"。

### 2）JSON-RPC `message/send`（委派）

```bash
curl -s http://127.0.0.1:8000/a2a \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "messageId": "m1",
        "parts": [{"kind": "text", "text": "近期DR007、R001走势如何？"}]
      }
    }
  }'
```

返回一个 **Task**（`status.state = "completed"`），分析报告放在 `artifacts[].parts[].text`。
`params.contextId` 会作为对话 thread——同一 `contextId` 的多次调用共享记忆（复用 checkpointer）。

## 实现说明

- 直接实现协议核心（Agent Card + JSON-RPC `message/send`），**零额外依赖**，便于离线测试。
- `src/api/a2a.py` 提供 `build_agent_card` 与 `handle_a2a_rpc`；执行逻辑由 `app.py` 以
  `run_analysis(query, context_id)` 闭包注入（避免循环依赖），内部复用同一张分析图。
- 未知方法返回 JSON-RPC 错误 `-32601`，缺文本返回 `-32602`，内部异常兜底 `-32603`。
- 当前实现 `message/send`（非流式）；`message/stream` / `tasks/get` / push 通知可作后续扩展。

## 面试叙事

> "我把同一个金融分析 Agent 同时接入了 MCP 和 A2A：MCP 让它标准化地调用检索/数据工具，
> A2A 让它作为可被发现、可被其它 Agent 委派的标准服务对外提供能力。这正是 2026
> 'A2A 管协作 + MCP 管工具' 的互操作栈。"
