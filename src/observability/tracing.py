"""结构化日志与每节点执行 trace。

提供三件事：
1. configure_logging：把项目日志器配置成文本或 JSON 结构化输出，幂等可重复调用。
2. traced：包装 LangGraph 节点，记录每个节点的耗时、trace_id 与输出摘要。
3. new_trace_id：为一次图执行生成可贯穿全程的 trace 标识（由 planner 节点播种到 state）。

LangSmith：若设置环境变量 LANGCHAIN_TRACING_V2=true 且 LANGCHAIN_API_KEY，
LangChain/LangGraph 会自动把链路上报 LangSmith，无需改代码（详见 docs/observability.md）。
"""

from __future__ import annotations

import functools
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.config import get_stream_writer

from src.config.settings import settings
from src.observability.metrics import record_node_timing
from src.security.metadata_filter import sanitize_log_fields, sanitize_trace_metadata
from src.security.safe_error import safe_error_summary
from src.security.secret_scanner import redact_secrets

LOGGER_NAME = "fin_agent"

# LogRecord 的标准属性集合，用于在格式化时识别业务注入的"额外字段"。
_STANDARD_RECORD_ATTRS = set(logging.makeLogRecord({}).__dict__.keys()) | {
    "message",
    "asctime",
}


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    """提取通过 logging extra 注入的业务字段。"""
    raw_fields = {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
    }
    return sanitize_log_fields(raw_fields)


class JsonLogFormatter(logging.Formatter):
    """把日志记录序列化为单行 JSON，方便采集与检索。"""

    def format(self, record: logging.LogRecord) -> str:
        message, _ = redact_secrets(record.getMessage())
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        payload.update(_extra_fields(record))
        return json.dumps(payload, ensure_ascii=False)


class KeyValueLogFormatter(logging.Formatter):
    """人类可读的 key=value 文本格式，适合本地终端。"""

    def format(self, record: logging.LogRecord) -> str:
        message, _ = redact_secrets(record.getMessage())
        base = (
            f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<5} "
            f"{message}"
        )
        extras = _extra_fields(record)
        if not extras:
            return base
        suffix = " ".join(f"{key}={_compact(value)}" for key, value in extras.items())
        return f"{base} | {suffix}"


def _compact(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


_configured = False


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """配置 fin_agent 日志器，幂等：重复调用只更新级别，不重复添加 handler。"""
    global _configured
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel((level or settings.log_level).upper())

    if _configured:
        return

    handler = logging.StreamHandler()
    resolved_fmt = (fmt or settings.log_format).lower()
    handler.setFormatter(
        JsonLogFormatter() if resolved_fmt == "json" else KeyValueLogFormatter()
    )
    logger.addHandler(handler)
    logger.propagate = False
    _configured = True


def get_logger() -> logging.Logger:
    """获取项目统一日志器。"""
    return logging.getLogger(LOGGER_NAME)


def configure_langsmith() -> bool:
    """按 settings 启用 LangSmith 链路追踪。

    LangChain 自动 tracer 会上传完整模型消息，无法仅靠 metadata 选项裁剪。因此只有
    `LANGSMITH_CONTENT_MODE=full` 才翻译为 LANGCHAIN_* 并启用自动 tracer，且生产设置
    已在 Settings 层拒绝 full。metadata 模式保留本地最小化 trace/log，不开启自动上传。
    返回是否实际启用了远端自动 tracer。
    """
    if not settings.langsmith_tracing:
        return False
    if settings.langsmith_content_mode != "full":
        os.environ.pop("LANGCHAIN_TRACING_V2", None)
        get_logger().info(
            "LangSmith 自动内容追踪未启用，仅保留最小化本地 trace/log",
            extra={"content_mode": settings.langsmith_content_mode},
        )
        return False
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    if settings.langsmith_api_key:
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
    get_logger().info(
        "已启用 LangSmith 链路追踪",
        extra={
            "project": settings.langsmith_project,
            "content_mode": settings.langsmith_content_mode,
        },
    )
    return True


def run_config(
    thread_id: str | None = None,
    *,
    run_name: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 LangGraph 执行 config:run 命名/标签/元数据(给 LangSmith)+ 可选 thread_id。

    run_name/tags/metadata 让 LangSmith 里的运行可命名、可搜索、带业务上下文;
    无 tracer 时这些字段被安全忽略,不影响普通执行。
    """
    config: dict[str, Any] = {}
    if run_name:
        config["run_name"] = run_name
    if tags:
        config["tags"] = tags
    if metadata:
        config["metadata"] = sanitize_trace_metadata(metadata)
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}
    return config


def new_trace_id() -> str:
    """生成一次图执行的短 trace id。"""
    return uuid.uuid4().hex[:12]


def summarize_state_update(node_name: str, output: dict[str, Any] | None) -> dict[str, Any]:
    """把节点输出压缩成紧凑摘要，避免把整段报告写进日志。"""
    summary: dict[str, Any] = {}
    if not output:
        return summary

    plan = output.get("plan")
    if plan is not None:
        summary["intent"] = getattr(plan, "intent", None)
        summary["sub_tasks"] = len(getattr(plan, "sub_tasks", []) or [])
    if "retrieved_docs" in output:
        summary["retrieved_docs"] = len(output.get("retrieved_docs") or [])
    if "data_results" in output:
        summary["data_categories"] = list((output.get("data_results") or {}).keys())
    if output.get("tool_errors"):
        summary["tool_errors"] = len(output["tool_errors"])
    if "refine_count" in output:
        summary["refine_count"] = output.get("refine_count")
    if output.get("report"):
        summary["report_chars"] = len(output["report"])
    return summary


def _emit_node_timing(node_name: str, duration_ms: float) -> None:
    """通过 LangGraph stream writer 推送单节点耗时；非流式（ainvoke/默认 astream）安全 no-op。"""
    try:
        writer = get_stream_writer()
    except Exception:
        return
    if writer is not None:
        writer({"type": "node_timing", "node": node_name, "ms": duration_ms})


NodeFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def traced(node_name: str, fn: NodeFn) -> NodeFn:
    """包装 LangGraph 节点，记录耗时、trace_id 和输出摘要。

    trace_id 优先取节点输出（planner 会播种），否则取入参 state，
    保证并行节点（retrieval/data）共享同一次执行的 trace_id。
    """

    @functools.wraps(fn)
    async def wrapper(state: dict[str, Any]) -> dict[str, Any]:
        logger = get_logger()
        start = time.perf_counter()
        incoming_trace = state.get("trace_id") if isinstance(state, dict) else None
        try:
            result = await fn(state)
        except Exception as error:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            record_node_timing(node_name, duration_ms, status="error")
            logger.error(
                "节点执行失败",
                extra={
                    "node": node_name,
                    "trace_id": incoming_trace or "-",
                    "duration_ms": duration_ms,
                    "error": safe_error_summary(error),
                },
            )
            raise

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        trace_id = (result or {}).get("trace_id") or incoming_trace or "-"
        logger.info(
            "节点完成",
            extra={
                "node": node_name,
                "trace_id": trace_id,
                "duration_ms": duration_ms,
                "summary": summarize_state_update(node_name, result),
            },
        )
        record_node_timing(node_name, duration_ms, status="ok")
        # 把每节点耗时经 stream writer 推给前端（非流式上下文为 no-op）
        _emit_node_timing(node_name, duration_ms)
        return result

    return wrapper
