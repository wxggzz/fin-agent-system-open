"""测试 HITL 人工审核（interrupt + Command(resume) 闭环）。"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph.builder import create_app
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory, set_tool_router
from tests.test_graph_phase2 import FakeLLM


class CountingRouter:
    """记录 search_reports 调用次数的假路由器。"""

    def __init__(self) -> None:
        self.search_reports_calls = 0

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name == "search_reports":
            self.search_reports_calls += 1
            return json.dumps(
                {
                    "query": arguments.get("query", ""),
                    "total_results": 2,
                    "results": [_doc("d1"), _doc("d2")],
                    "confidence": "high",
                    "gaps": [],
                },
                ensure_ascii=False,
            )
        raise AssertionError(f"测试未预期的工具调用: {tool_name}")


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


@pytest.mark.asyncio
async def test_approval_required_interrupts_then_approve_runs():
    """require_approval 时先 interrupt，approve 后才跑工具与分析。"""
    fake = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake)
    router = CountingRouter()
    set_tool_router(router)

    app = create_app(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "approve-1"}}

    paused = await app.ainvoke(_initial_state("近期DR007走势？", require_approval=True), config=cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"
    assert router.search_reports_calls == 0  # 审批前工具未执行

    final = await app.ainvoke(Command(resume="approve"), config=cfg)
    assert final["approval"] == "approved"
    assert router.search_reports_calls >= 1
    assert fake.analysis_calls == 1


@pytest.mark.asyncio
async def test_approval_reject_cancels_without_tools():
    """reject 时进入 cancelled，不调工具、不做分析。"""
    fake = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake)
    router = CountingRouter()
    set_tool_router(router)

    app = create_app(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "reject-1"}}

    await app.ainvoke(_initial_state("近期DR007走势？", require_approval=True), config=cfg)
    final = await app.ainvoke(Command(resume="reject"), config=cfg)

    assert final["approval"] == "rejected"
    assert "执行已取消" in final["report"]
    assert router.search_reports_calls == 0
    assert fake.analysis_calls == 0


@pytest.mark.asyncio
async def test_no_approval_runs_normally():
    """未要求审批时不中断，正常执行（无需 checkpointer）。"""
    fake = FakeLLM(_planner_payload())
    set_llm_factory(lambda **_: fake)
    router = CountingRouter()
    set_tool_router(router)

    app = create_app()
    final = await app.ainvoke(_initial_state("近期DR007走势？", require_approval=False))

    assert "__interrupt__" not in final
    assert final["approval"] == "approved"
    assert router.search_reports_calls >= 1


def _planner_payload() -> dict:
    return {
        "intent": "分析DR007走势",
        "complexity": "moderate",
        "sub_tasks": [
            {
                "agent": "retrieval",
                "task_description": "检索DR007相关研报",
                                "params": {"top_k": 3},
            }
        ],
        "time_context": "2026-05",
        "key_entities": [],
    }


def _initial_state(query: str, require_approval: bool = False) -> dict[str, Any]:
    return {
        "query": query,
        "trace_id": "",
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "evidence_pack": {},
        "refine_count": 0,
        "require_approval": require_approval,
        "approval": "",
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }


def _doc(doc_id: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": f"{doc_id} 标题",
        "source": "测试研报库",
        "publish_date": "2026-05-20",
        "doc_type": "research_report",
        "relevance_score": 0.9,
        "key_excerpt": f"{doc_id} 的关键摘录。",
        "metadata": {},
    }
