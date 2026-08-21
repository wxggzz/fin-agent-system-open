"""MCP 工具错误处理辅助函数"""

from __future__ import annotations

import json

from src.models.schemas import ToolErrorRecord
from src.security.safe_error import safe_error_payload


class ToolExecutionError(Exception):
    """工具执行阶段的可恢复错误"""


def tool_error_json(
    tool_name: str,
    error: Exception,
    *,
    recoverable: bool = True,
) -> str:
    """将工具异常转为稳定 JSON，避免调用方直接崩溃。"""
    safe_error = safe_error_payload(error, code="TOOL_UNAVAILABLE")
    record = ToolErrorRecord(
        tool_name=tool_name,
        error_type=type(error).__name__,
        message=safe_error["message"],
        recoverable=recoverable,
    )
    return json.dumps(
        {"error": {**record.model_dump(), "error_id": safe_error["error_id"]}},
        ensure_ascii=False,
    )
