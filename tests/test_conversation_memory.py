"""测试多轮对话记忆（checkpointer + thread_id）。"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.graph.builder import create_app
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory, set_tool_router
from tests.test_graph_phase2 import FakeLLM


@pytest.fixture(autouse=True)
def reset_dependencies():
    """每个测试前后恢复默认依赖。"""
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


@pytest.mark.asyncio
async def test_same_thread_accumulates_history_and_feeds_context():
    """同一 thread 多轮：历史累积，且第二轮分析上下文带入第一轮问题。"""
    fake_llm = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(None)

    app = create_app(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "conv-1"}}

    await app.ainvoke(_initial_state("DR007 近期走势如何？"), config=config)
    final = await app.ainvoke(_initial_state("那 R001 呢？"), config=config)

    assert len(final["history"]) == 2
    assert final["history"][0]["query"] == "DR007 近期走势如何？"
    assert final["history"][1]["query"] == "那 R001 呢？"

    assert fake_llm.analysis_calls == 2
    assert "对话历史" not in fake_llm.analysis_contexts[0]
    assert "对话历史" in fake_llm.analysis_contexts[1]
    assert "DR007 近期走势如何" in fake_llm.analysis_contexts[1]


@pytest.mark.asyncio
async def test_different_threads_are_isolated():
    """不同 thread 相互隔离，互不串历史。"""
    fake_llm = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(None)

    app = create_app(checkpointer=MemorySaver())

    await app.ainvoke(_initial_state("线程A的问题"), config={"configurable": {"thread_id": "A"}})
    final_b = await app.ainvoke(
        _initial_state("线程B的问题"),
        config={"configurable": {"thread_id": "B"}},
    )

    assert len(final_b["history"]) == 1
    assert final_b["history"][0]["query"] == "线程B的问题"
    assert "对话历史" not in fake_llm.analysis_contexts[-1]


@pytest.mark.asyncio
async def test_no_checkpointer_means_stateless():
    """不传 checkpointer 时为无状态：两次独立执行不累积历史。"""
    fake_llm = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(None)

    app = create_app()
    final1 = await app.ainvoke(_initial_state("第一问"))
    final2 = await app.ainvoke(_initial_state("第二问"))

    assert len(final1["history"]) == 1
    assert len(final2["history"]) == 1
    assert final2["history"][0]["query"] == "第二问"


@pytest.mark.asyncio
async def test_sqlite_checkpointer_persists_across_restart(tmp_path):
    """SQLite checkpointer：模拟服务重启后仍能读到此前的对话历史。"""
    db_path = str(tmp_path / "checkpoints.db")
    config = {"configurable": {"thread_id": "persist-1"}}

    fake_llm = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(None)

    # 第一次“启动”：写入第一轮
    async with AsyncSqliteSaver.from_conn_string(db_path) as saver1:
        await saver1.setup()
        app1 = create_app(checkpointer=saver1)
        await app1.ainvoke(_initial_state("重启前的问题"), config=config)

    # 第二次“启动”：新连接读同一个 db 文件，应看到此前历史
    async with AsyncSqliteSaver.from_conn_string(db_path) as saver2:
        await saver2.setup()
        app2 = create_app(checkpointer=saver2)
        final = await app2.ainvoke(_initial_state("重启后的追问"), config=config)

    assert len(final["history"]) == 2
    assert final["history"][0]["query"] == "重启前的问题"
    assert final["history"][1]["query"] == "重启后的追问"


def _planner_payload() -> dict:
    """直接分析、不触发检索/数据/回环，让多轮测试聚焦记忆本身。"""
    return {
        "intent": "分析利率走势",
        "complexity": "moderate",
        "sub_tasks": [
            {"agent": "analysis", "task_description": "直接分析", "params": {}}
        ],
        "time_context": "2026-05",
        "key_entities": [],
    }


def _initial_state(query: str) -> dict[str, Any]:
    return {
        "query": query,
        "trace_id": "",
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }
