"""测试可观测性：结构化日志与节点 trace。"""

from __future__ import annotations

import json
import logging
import os

import pytest

from src.config.settings import settings
from src.observability.metrics import (
    record_http_request,
    render_prometheus,
    reset_metrics,
)
from src.observability.tracing import (
    JsonLogFormatter,
    configure_langsmith,
    configure_logging,
    get_logger,
    new_trace_id,
    run_config,
    summarize_state_update,
    traced,
)


class _ListHandler(logging.Handler):
    """把日志记录收集到内存列表，便于断言。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_summarize_state_update_compacts_output() -> None:
    """摘要应只保留紧凑计数，不写整段报告。"""
    summary = summarize_state_update(
        "retrieval",
        {"retrieved_docs": [{"doc_id": "d1"}, {"doc_id": "d2"}]},
    )
    assert summary["retrieved_docs"] == 2

    analysis_summary = summarize_state_update("analysis", {"report": "x" * 120})
    assert analysis_summary["report_chars"] == 120

    assert summarize_state_update("planner", None) == {}


def test_new_trace_id_is_short_and_unique() -> None:
    """trace id 应是短十六进制且不重复。"""
    first = new_trace_id()
    second = new_trace_id()
    assert len(first) == 12
    assert first != second


def test_json_formatter_includes_extra_fields() -> None:
    """JSON 格式应包含通过 extra 注入的业务字段。"""
    formatter = JsonLogFormatter()
    record = logging.LogRecord("fin_agent", logging.INFO, __file__, 1, "节点完成", None, None)
    record.node = "planner"
    record.trace_id = "t1"
    record.duration_ms = 12.3

    data = json.loads(formatter.format(record))
    assert data["message"] == "节点完成"
    assert data["node"] == "planner"
    assert data["trace_id"] == "t1"
    assert data["duration_ms"] == 12.3


def test_configure_logging_is_idempotent() -> None:
    """重复配置不应重复添加 handler。"""
    configure_logging()
    logger = get_logger()
    before = len(logger.handlers)
    configure_logging()
    assert len(logger.handlers) == before


@pytest.mark.asyncio
async def test_traced_logs_node_event_with_trace_id_and_summary() -> None:
    """traced 包装器应记录节点名、trace_id、耗时与摘要。"""
    reset_metrics()
    logger = get_logger()
    logger.setLevel(logging.INFO)
    handler = _ListHandler()
    logger.addHandler(handler)
    try:

        async def fake_node(state: dict) -> dict:
            return {"trace_id": "abc123def456", "retrieved_docs": [1, 2, 3]}

        wrapped = traced("retrieval", fake_node)
        result = await wrapped({"trace_id": "abc123def456"})

        assert result["retrieved_docs"] == [1, 2, 3]
        events = [rec for rec in handler.records if getattr(rec, "node", None) == "retrieval"]
        assert len(events) == 1
        record = events[0]
        assert record.trace_id == "abc123def456"
        assert isinstance(record.duration_ms, float)
        assert record.summary["retrieved_docs"] == 3
        metrics_text = render_prometheus()
        assert 'fin_agent_node_runs_total{node="retrieval",status="ok"} 1' in metrics_text
        assert "fin_agent_node_duration_seconds_count" in metrics_text
    finally:
        logger.removeHandler(handler)


@pytest.mark.asyncio
async def test_traced_logs_error_and_reraises() -> None:
    """节点抛异常时应先记一条 error 日志再向上抛。"""
    reset_metrics()
    logger = get_logger()
    logger.setLevel(logging.INFO)
    handler = _ListHandler()
    logger.addHandler(handler)
    try:

        async def boom(state: dict) -> dict:
            raise RuntimeError("节点炸了")

        wrapped = traced("analysis", boom)
        with pytest.raises(RuntimeError):
            await wrapped({"trace_id": "t-err"})

        errors = [rec for rec in handler.records if rec.levelno == logging.ERROR]
        assert any(getattr(rec, "node", None) == "analysis" for rec in errors)
        metrics_text = render_prometheus()
        assert 'fin_agent_node_runs_total{node="analysis",status="error"} 1' in metrics_text
    finally:
        logger.removeHandler(handler)


def test_prometheus_metrics_export_http_request() -> None:
    """Prometheus 文本导出应包含 HTTP counter 与耗时 histogram。"""
    reset_metrics()
    record_http_request("post", "/analyze/stream", 200, 0.123)

    text = render_prometheus()

    assert (
        'fin_agent_http_requests_total{method="POST",path="/analyze/stream",status="200"} 1'
        in text
    )
    assert "fin_agent_http_request_duration_seconds_bucket" in text
    assert 'path="/analyze/stream"' in text


def test_run_config_builds_expected_fields() -> None:
    """run_config 应组装运行字段，并把追踪内容最小化为哈希/枚举元数据。"""
    cfg = run_config("t-1", run_name="r", tags=["a", "b"], metadata={"query": "x"})
    assert cfg["run_name"] == "r"
    assert cfg["tags"] == ["a", "b"]
    assert cfg["metadata"]["query_chars"] == 1
    assert cfg["metadata"]["query_hash"]
    assert "query" not in cfg["metadata"]
    assert cfg["configurable"] == {"thread_id": "t-1"}


def test_run_config_omits_empty_fields() -> None:
    """未提供的字段不应出现在 config 中。"""
    assert run_config() == {}
    assert "configurable" not in run_config(run_name="r")


def test_configure_langsmith_disabled_is_noop(monkeypatch) -> None:
    """未开启时不应改动任何 LANGCHAIN_* 环境变量。"""
    monkeypatch.setattr(settings, "langsmith_tracing", False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    assert configure_langsmith() is False
    assert "LANGCHAIN_TRACING_V2" not in os.environ


def test_configure_langsmith_enabled_sets_env(monkeypatch) -> None:
    """本地显式 full 模式才把 LANGSMITH_* 配置翻译成自动 tracer 环境变量。"""
    monkeypatch.setattr(settings, "langsmith_tracing", True)
    monkeypatch.setattr(settings, "langsmith_content_mode", "full")
    monkeypatch.setattr(settings, "langsmith_api_key", "lsv2-test")
    monkeypatch.setattr(settings, "langsmith_project", "proj-x")
    monkeypatch.setattr(settings, "langsmith_endpoint", "https://example.test")
    keys = ["LANGCHAIN_TRACING_V2", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT", "LANGCHAIN_ENDPOINT"]
    for key in keys:
        os.environ.pop(key, None)
    try:
        assert configure_langsmith() is True
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
        assert os.environ["LANGCHAIN_API_KEY"] == "lsv2-test"
        assert os.environ["LANGCHAIN_PROJECT"] == "proj-x"
        assert os.environ["LANGCHAIN_ENDPOINT"] == "https://example.test"
    finally:
        for key in keys:
            os.environ.pop(key, None)


def test_configure_langsmith_metadata_mode_does_not_enable_auto_content_trace(monkeypatch) -> None:
    """生产默认 metadata 不得开启会上传完整模型消息的 LangChain 自动 tracer。"""
    monkeypatch.setattr(settings, "langsmith_tracing", True)
    monkeypatch.setattr(settings, "langsmith_content_mode", "metadata")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    assert configure_langsmith() is False
    assert "LANGCHAIN_TRACING_V2" not in os.environ
