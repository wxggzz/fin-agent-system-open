"""测试 Execution Console 的脱敏快照与 SQLite 不可覆盖行为。"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.api.execution as execution
from src.runtime.execution_console import (
    InMemoryExecutionSnapshotStore,
    SQLiteExecutionSnapshotStore,
    build_execution_snapshot,
)


def _state() -> dict:
    return {
        "trace_id": "trace-console-001",
        "query": "不应进入执行快照的问题原文",
        "plan": {
            "intent": "分析 DR007",
            "execution_mode": "analysis",
            "capabilities": ["retrieval", "data"],
            "sub_tasks": [],
        },
        "tool_calls": [
            {
                "node": "data",
                "tool_name": "query_interest_rate",
                "status": "ok",
                "execution_id": "trace-console-001",
                "call_id": "call-1",
                "duration_ms": 12.3,
                "arguments": {"rate_type": "DR007"},
                "raw_result": {"secret": "禁止保存"},
            }
        ],
        "evidence_pack": {
            "coverage": "sufficient",
            "gaps": [],
            "items": [
                {
                    "evidence_id": "E1",
                    "doc_id": "d1",
                    "title": "资金面报告",
                    "source": "样例来源",
                    "publish_date": "2026-08-01",
                    "support_type": "policy",
                    "excerpt": "不应进入快照的大段摘录",
                }
            ],
        },
        "data_results": {"interest_rates": {}},
        "tool_errors": [],
        "recovery_events": [],
        "llm_usage": {"total_tokens": 100, "unexpected": "不保存"},
        "report": "不应保存完整报告，只保留有限摘要。" * 50,
    }


def test_build_snapshot_excludes_raw_query_tool_result_and_excerpt() -> None:
    snapshot = build_execution_snapshot(_state(), node_names=["planner", "data", "analysis"])

    assert snapshot is not None
    serialized = snapshot.model_dump_json()
    assert "不应进入执行快照的问题原文" not in serialized
    assert "禁止保存" not in serialized
    assert "不应进入快照的大段摘录" not in serialized
    assert snapshot.tool_calls[0]["tool_name"] == "query_interest_rate"
    assert snapshot.evidence["items"][0]["evidence_id"] == "E1"
    assert snapshot.llm_usage == {"total_tokens": 100}
    assert len(snapshot.report_summary) == 300


@pytest.mark.asyncio
async def test_memory_snapshot_store_refuses_overwrite() -> None:
    store = InMemoryExecutionSnapshotStore()
    snapshot = build_execution_snapshot(_state(), node_names=["planner"])
    assert snapshot is not None

    await store.create(snapshot)
    assert await store.get(snapshot.execution_id) == snapshot
    with pytest.raises(ValueError, match="禁止覆盖"):
        await store.create(snapshot)


@pytest.mark.asyncio
async def test_sqlite_snapshot_store_persists_and_refuses_overwrite(tmp_path: Path) -> None:
    snapshot = build_execution_snapshot(_state(), node_names=["planner", "data"])
    assert snapshot is not None
    store = SQLiteExecutionSnapshotStore(str(tmp_path / "runtime.db"))

    await store.create(snapshot)
    loaded = await store.get(snapshot.execution_id)

    assert loaded is not None
    assert loaded.execution_id == snapshot.execution_id
    assert loaded.node_names == ["planner", "data"]
    with pytest.raises(ValueError, match="禁止覆盖"):
        await store.create(snapshot)


def test_snapshot_requires_trace_id() -> None:
    state = _state()
    state["trace_id"] = ""
    assert build_execution_snapshot(state, node_names=[]) is None


@pytest.mark.asyncio
async def test_stream_failure_persists_sanitized_failed_snapshot(monkeypatch) -> None:
    """图异常时仍应留下失败终态快照，且不得把异常原文或问题原文写入控制台。"""
    class FailingGraph:
        async def astream(self, *_args, **_kwargs):
            yield "updates", {"planner": {"plan": {"intent": "测试失败路径"}}}
            raise RuntimeError("Authorization: Bearer secret-token-should-not-persist")

    execution.reset_execution_snapshot_store()
    monkeypatch.setattr(
        execution,
        "initial_state",
        lambda *_args, **_kwargs: {"trace_id": "trace-failed-001", "tool_errors": []},
    )
    with pytest.raises(RuntimeError):
        async for _event in execution.stream_graph_events(
            FailingGraph(),
            "不能进入失败快照的用户问题",
            session_id="test-session",
        ):
            pass

    snapshot = await execution.get_execution_snapshot("trace-failed-001")

    assert snapshot is not None
    assert snapshot.status == "failed"
    serialized = snapshot.model_dump_json()
    assert "secret-token" not in serialized
    assert "不能进入失败快照的用户问题" not in serialized
