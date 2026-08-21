"""面向外部响应与日志的最小错误信息。"""

from __future__ import annotations

import uuid
from typing import Any


def safe_error_payload(error: Exception, *, code: str | None = None) -> dict[str, str]:
    """返回不含上游异常正文、路径、Token 或 SQL 的稳定错误结构。"""
    error_id = uuid.uuid4().hex[:12]
    if isinstance(error, TimeoutError):
        return {
            "code": code or "UPSTREAM_TIMEOUT",
            "message": "上游服务响应超时，请稍后重试。",
            "error_id": error_id,
        }
    if isinstance(error, PermissionError):
        return {
            "code": code or "FORBIDDEN",
            "message": "当前请求没有执行权限。",
            "error_id": error_id,
        }
    return {
        "code": code or "INTERNAL_ERROR",
        "message": "服务暂时不可用，请稍后重试。",
        "error_id": error_id,
    }


def safe_error_summary(error: Exception) -> str:
    """供内部日志使用的错误类别摘要，刻意不包含异常正文。"""
    return f"{type(error).__name__}:{safe_error_payload(error)['error_id']}"


def safe_tool_error(error: Exception, tool_name: str) -> dict[str, Any]:
    """供工具链路消费的结构化安全错误。"""
    payload = safe_error_payload(error, code="TOOL_UNAVAILABLE")
    return {"tool_name": tool_name, "recoverable": True, **payload}
