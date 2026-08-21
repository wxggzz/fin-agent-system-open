"""测试 Phase 3 渐进式召回回环。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from src.config.settings import settings
from src.graph.builder import create_app
from src.graph.nodes import (
    REFINE_MAX_ROUNDS,
    reset_runtime_dependencies,
    set_llm_factory,
    set_tool_router,
)
from src.services.rag.refinement import MIN_DOCUMENT_COUNT
from tests.test_graph_phase2 import FakeLLM


class FakeProgressiveRouter:
    """可控返回检索结果的假工具路由器。"""

    def __init__(
        self,
        *,
        first_round_docs: list[dict[str, Any]],
        refined_docs_by_query_contains: dict[str, list[dict[str, Any]]] | None = None,
        delay_seconds: float = 0.0,
    ):
        self.first_round_docs = first_round_docs
        self.refined_docs_by_query_contains = refined_docs_by_query_contains or {}
        self.search_reports_calls = 0
        self.search_reports_queries: list[str] = []
        self.delay_seconds = delay_seconds

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name == "search_reports":
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)
            self.search_reports_calls += 1
            query = arguments.get("query", "")
            self.search_reports_queries.append(query)
            for marker, docs in self.refined_docs_by_query_contains.items():
                if marker in query:
                    return _retrieval_output(query, docs)
            return _retrieval_output(query, self.first_round_docs)

        raise AssertionError(f"测试未预期的工具调用: {tool_name}")


@pytest.fixture(autouse=True)
def reset_dependencies():
    """每个测试前后恢复默认依赖。"""
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


@pytest.mark.asyncio
async def test_refine_loop_runs_when_evidence_is_insufficient(monkeypatch):
    """缺少走势证据时，应使用带市场焦点的定向查询补召回。"""
    monkeypatch.setattr(settings, "refine_mode", "execute")
    fake_llm = FakeLLM(_planner_payload(key_entities=["DR007", "央行"]))
    router = FakeProgressiveRouter(
        first_round_docs=[_doc("doc-1", "首轮DR007文档")],
        refined_docs_by_query_contains={
            "市场走势": [
                _doc("doc-2", "DR007市场走势", source="机构A"),
                _doc("doc-3", "央行政策解读", source="机构B"),
            ],
        },
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    app = create_app()
    final_state = await app.ainvoke(_initial_state("近期DR007走势如何？"))

    assert router.search_reports_calls >= 1
    assert any("市场走势" in query for query in router.search_reports_queries)
    assert len(final_state["retrieved_docs"]) == 3
    assert final_state["refine_count"] == REFINE_MAX_ROUNDS
    # 渐进召回前置到 analysis 之前：analysis 只跑一次，且上下文已含全部补充证据
    assert fake_llm.analysis_calls == 1
    assert len(fake_llm.analysis_contexts) == 1
    assert "首轮DR007文档" in fake_llm.analysis_contexts[0]
    assert "央行政策解读" in fake_llm.analysis_contexts[0]


@pytest.mark.asyncio
async def test_refine_loop_does_not_run_when_evidence_is_enough():
    """首轮文档充足时，不进入渐进式召回。"""
    fake_llm = FakeLLM(_planner_payload(key_entities=["DR007"]))
    router = FakeProgressiveRouter(
        first_round_docs=[
            _doc("doc-1", "DR007市场走势", source="机构A"),
            _doc("doc-2", "DR007资金面观点", source="机构B"),
        ],
        refined_docs_by_query_contains={"市场走势": [_doc("doc-3", "不应检索文档")]},
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    app = create_app()
    final_state = await app.ainvoke(_initial_state("近期DR007走势如何？"))

    assert len(final_state["retrieved_docs"]) == MIN_DOCUMENT_COUNT
    assert final_state["refine_count"] == 0
    assert not any("市场走势" in query for query in router.search_reports_queries)
    assert fake_llm.analysis_calls == 1


@pytest.mark.asyncio
async def test_refine_loop_does_not_run_without_key_entities():
    """没有定向实体时，即使证据不足也不进入回环。"""
    fake_llm = FakeLLM(_planner_payload(key_entities=[]))
    router = FakeProgressiveRouter(first_round_docs=[_doc("doc-1", "首轮DR007文档")])
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    app = create_app()
    final_state = await app.ainvoke(_initial_state("近期DR007走势如何？"))

    assert len(final_state["retrieved_docs"]) == 1
    assert final_state["refine_count"] == 0
    assert not any("市场走势" in query for query in router.search_reports_queries)
    assert fake_llm.analysis_calls == 1


@pytest.mark.asyncio
async def test_refine_loop_does_not_run_when_plan_skips_retrieval():
    """概念题或无需检索任务不进入渐进式召回。"""
    fake_llm = FakeLLM(
        _planner_payload(
            sub_tasks=[
                {
                    "agent": "analysis",
                    "task_description": "解释DR007概念",
                                        "params": {},
                }
            ],
            key_entities=["DR007"],
        )
    )
    router = FakeProgressiveRouter(first_round_docs=[_doc("doc-1", "不应使用文档")])
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    app = create_app()
    final_state = await app.ainvoke(_initial_state("DR007是什么？"))

    assert final_state["retrieved_docs"] == []
    assert final_state["refine_count"] == 0
    assert router.search_reports_calls == 0
    assert fake_llm.analysis_calls == 1


@pytest.mark.asyncio
async def test_refine_loop_stops_after_hard_limit(monkeypatch):
    """即便补充后仍证据不足，也只能回环一次。"""
    monkeypatch.setattr(settings, "refine_mode", "execute")
    fake_llm = FakeLLM(_planner_payload(key_entities=["DR007"]))
    router = FakeProgressiveRouter(
        first_round_docs=[_doc("doc-1", "首轮DR007文档")],
        refined_docs_by_query_contains={"市场走势": [_doc("doc-1", "重复DR007文档")]},
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    app = create_app()
    final_state = await app.ainvoke(_initial_state("近期DR007走势如何？"))

    assert len(final_state["retrieved_docs"]) == 1
    assert final_state["refine_count"] == REFINE_MAX_ROUNDS
    assert any("市场走势" in query for query in router.search_reports_queries)
    # refine 前置后 analysis 不再重跑，整轮只一次 analysis
    assert fake_llm.analysis_calls == 1


@pytest.mark.asyncio
async def test_shadow_mode_records_decision_without_external_retrieval(monkeypatch):
    """生产灰度阶段应可观察门控，而不额外放大检索请求。"""
    monkeypatch.setattr(settings, "refine_mode", "shadow")
    fake_llm = FakeLLM(_planner_payload(key_entities=["DR007"]))
    router = FakeProgressiveRouter(first_round_docs=[_doc("doc-1", "首轮DR007文档")])
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    final_state = await create_app().ainvoke(_initial_state("近期DR007走势如何？"))

    assert final_state["refine_count"] == 0
    assert router.search_reports_calls >= 1  # 首轮 EvidenceRetriever 仍正常执行
    assert all("市场走势" not in query for query in router.search_reports_queries[1:])
    assert final_state["refinement_events"][0]["status"] == "shadow"


@pytest.mark.asyncio
async def test_refine_timeout_is_recorded_and_analysis_degrades(monkeypatch):
    """单次补召回耗尽时间预算时，图必须带结构化错误继续进入 analysis。"""
    monkeypatch.setattr(settings, "refine_mode", "execute")
    monkeypatch.setattr(settings, "refine_timeout_seconds", 0.001)
    fake_llm = FakeLLM(_planner_payload(key_entities=["DR007"]))
    router = FakeProgressiveRouter(
        first_round_docs=[_doc("doc-1", "首轮DR007文档")],
        delay_seconds=0.01,
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(router)

    final_state = await create_app().ainvoke(_initial_state("近期DR007走势如何？"))

    assert final_state["refinement_events"][0]["stop_reason"] == "timeout"
    assert any(error["error_type"] == "TimeoutError" for error in final_state["tool_errors"])
    assert fake_llm.analysis_calls == 1


def _initial_state(query: str) -> dict[str, Any]:
    return {
        "query": query,
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "evidence_pack": {},
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }


def _planner_payload(
    *,
    sub_tasks: list[dict[str, Any]] | None = None,
    key_entities: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "intent": "分析DR007走势",
        "complexity": "moderate",
        "sub_tasks": sub_tasks
        or [
            {
                "agent": "retrieval",
                "task_description": "检索近期DR007相关研报",
                "params": {"top_k": 5},
            }
        ],
        "time_context": "2026-05",
        "key_entities": key_entities or [],
    }


def _retrieval_output(query: str, docs: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "query": query,
            "total_results": len(docs),
            "results": docs,
            "confidence": "medium",
            "gaps": [],
        },
        ensure_ascii=False,
    )


def _doc(doc_id: str, title: str, source: str = "测试研报库") -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": title,
        "source": source,
        "publish_date": "2026-05-20",
        "doc_type": "research_report",
        "relevance_score": 0.9,
        "key_excerpt": f"{title} 的关键摘录。",
        "metadata": {},
    }
