"""测试故障演练制品只保存可审计摘要，并按依赖类型解释观测结果。"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script_module(name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fault_drill_llm_failure_uses_business_signal() -> None:
    """LLM 不做付费健康探测时，ready 仍可正常，业务错误才是有效故障信号。"""
    module = _load_script_module("fault_drill")

    assert module._observed_failure("llm_failure", 200, [], 500, {"error": {}})
    assert not module._observed_failure("llm_failure", 200, [], 200, {})


def test_fault_drill_dependency_uses_ready_failed_checks() -> None:
    """ES/Redis/worker 演练必须由 ready 明确报出目标依赖失败。"""
    module = _load_script_module("fault_drill")

    assert module._observed_failure("es_unavailable", 503, ["elasticsearch"], 200, {})
    assert not module._observed_failure("redis_unavailable", 503, ["elasticsearch"], 503, {})


def test_fault_drill_business_summary_does_not_keep_report_text() -> None:
    """故障制品不应保留整段研报或问题，只保留错误、工具和成本摘要。"""
    module = _load_script_module("fault_drill")

    summary = module._business_summary(
        {
            "report": "不应写入制品的长报告",
            "tool_errors": [{"message": "检索失败"}],
            "llm_usage": {"calls": 2, "total_tokens": 30, "fallback_count": 1},
        }
    )

    assert "report" not in summary
    assert summary["tool_error_count"] == 1
    assert summary["llm_usage"]["fallback_count"] == 1
