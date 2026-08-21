"""A2A（Agent2Agent）协议接入：把本系统暴露成可被其它 Agent 发现/委派的标准 Agent。

A2A 标准化"智能体之间"如何发现、委派、协作；与 MCP（标准化"智能体↔工具"）互补，
共同构成 2026 行业共识的互操作栈。本模块直接实现协议核心、零额外依赖：

- Agent Card（`/.well-known/agent-card.json`）：声明本 Agent 的能力与技能，供其它 Agent 发现。
- JSON-RPC 2.0 `message/send`：把一段消息交给本 Agent 执行，返回一个 Task（含分析报告 artifact）。

为避免与 app.py 循环依赖，执行逻辑由调用方以 `run_analysis(query, context_id) -> report` 闭包注入。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from src.security.context_firewall import firewall
from src.security.safe_error import safe_error_payload

A2A_PROTOCOL_VERSION = "0.3.0"
MAX_THREAD_ID_LENGTH = 255

RunAnalysis = Callable[[str, str], Awaitable[str]]


def build_agent_card(base_url: str) -> dict[str, Any]:
    """构造 A2A Agent Card（其它 Agent 据此发现并调用本 Agent）。"""
    root = base_url.rstrip("/")
    return {
        "name": "金融研报多Agent分析系统",
        "description": "面向银行间市场的金融分析 Agent：多 Agent + 混合检索 + 可追溯输出。",
        "url": f"{root}/a2a",
        "preferredTransport": "JSONRPC",
        "version": "0.4.0",
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "financial-market-analysis",
                "name": "金融市场分析",
                "description": "分析资金面/利率/债市，结合研报与市场数据给出可追溯报告。",
                "tags": ["finance", "RAG", "multi-agent", "analysis"],
                "examples": [
                    "近期DR007、R001走势如何？结合央行公开市场操作判断资金面",
                    "DR007 和 R001 有什么区别？",
                ],
            }
        ],
        "provider": {"organization": "fin-agent-system", "url": root},
    }


def extract_text(message: dict[str, Any]) -> str:
    """从 A2A message 的 parts 里抽取文本内容。"""
    parts = message.get("parts") or []
    texts = [str(part.get("text", "")) for part in parts if part.get("text")]
    return "\n".join(text for text in texts if text).strip()


def _rpc_error(rpc_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}}


def _validate_context_id(value: Any) -> str:
    """校验 A2A contextId 可安全映射到 LangGraph/Postgres thread_id。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("contextId 必须是非空字符串")
    if len(value) > MAX_THREAD_ID_LENGTH:
        raise ValueError(f"contextId 不能超过 {MAX_THREAD_ID_LENGTH} 个字符")
    return value


def _build_task(context_id: str, report: str) -> dict[str, Any]:
    task_id = uuid4().hex
    agent_message = {
        "kind": "message",
        "role": "agent",
        "messageId": uuid4().hex,
        "parts": [{"kind": "text", "text": report}],
        "contextId": context_id,
        "taskId": task_id,
    }
    return {
        "id": task_id,
        "contextId": context_id,
        "kind": "task",
        "status": {"state": "completed", "message": agent_message},
        "artifacts": [
            {
                "artifactId": uuid4().hex,
                "name": "analysis-report",
                "parts": [{"kind": "text", "text": report}],
            }
        ],
    }


async def handle_a2a_rpc(payload: dict[str, Any], run_analysis: RunAnalysis) -> dict[str, Any]:
    """处理一条 A2A JSON-RPC 请求（目前支持 message/send）。"""
    rpc_id = payload.get("id")
    method = payload.get("method")
    if method != "message/send":
        return _rpc_error(rpc_id, -32601, f"不支持的方法: {method}")

    try:
        params = payload.get("params") or {}
        message = params.get("message") or {}
        query = extract_text(message)
        if not query:
            return _rpc_error(rpc_id, -32602, "消息缺少文本内容")
        try:
            context_id = _validate_context_id(
                params.get("contextId") or message.get("contextId") or uuid4().hex
            )
        except ValueError as error:
            return _rpc_error(rpc_id, -32602, str(error))
        report = str(firewall.user_output(await run_analysis(query, context_id)).value)
        return {"jsonrpc": "2.0", "id": rpc_id, "result": _build_task(context_id, report)}
    except Exception as error:  # 协议层兜底：返回 JSON-RPC 错误而非裸抛
        safe_error = safe_error_payload(error)
        return _rpc_error(rpc_id, -32603, f"内部服务错误，请提供错误编号：{safe_error['error_id']}")
