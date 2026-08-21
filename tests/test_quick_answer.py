"""测试 quick_answer 低延迟分流路径。

覆盖：
- out_of_scope（非金融通用问题）→ quick_answer，不走 retrieval/data/analysis
- simple 金融概念 → quick_answer，返回简短解释
- complex 金融问题 → 仍走完整 retrieval/data/analysis，不走 quick_answer
- SSE /analyze/stream 能收到 quick_answer 节点事件 + done 报告
- /analyze 一次性接口 quick answer 正常返回（retrieved_doc_count=0、data_categories=[]）

所有测试用注入的假 LLM，不调用真实 API。
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from starlette.testclient import TestClient

from src.agents.tool_router import DirectToolRouter
from src.api.app import create_api
from src.graph import nodes as graph_nodes
from src.graph.builder import create_app
from src.graph.nodes import (
    reset_runtime_dependencies,
    set_llm_factory,
    set_tool_router,
)
from tests.test_graph_phase2 import FakeLLM, _initial_state


class QuickFakeLLM(FakeLLM):
    """在 FakeLLM 基础上识别 quick_answer 提示词并返回短回答。"""

    def __init__(self, planner_payload: dict, quick_text: str = "这是一段简短的概念解释。"):
        super().__init__(planner_payload)
        self.quick_text = quick_text
        self.quick_calls = 0
        self.quick_contexts: list[str] = []
        self.planner_contexts: list[str] = []

    async def ainvoke(self, messages):
        system_text = messages[0].content
        if "简洁准确的中文问答助手" in system_text:
            self.quick_calls += 1
            self.quick_contexts.append(messages[-1].content)
            return AIMessage(content=self.quick_text)
        if "金融研究任务调度专家" in system_text:
            self.planner_contexts.append(messages[-1].content)
        return await super().ainvoke(messages)


@pytest.fixture(autouse=True)
def reset_dependencies():
    """每个测试前后恢复默认依赖。"""
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


def _planner_payload(*, complexity: str, sub_tasks: list[dict] | None = None) -> dict[str, Any]:
    return {
        "intent": "测试意图",
        "complexity": complexity,
        "sub_tasks": sub_tasks
        or [
            {
                "agent": "analysis",
                "task_description": "直接回答用户问题",
                                "params": {},
            }
        ],
        "time_context": "",
        "key_entities": [],
    }


def _planner_complex() -> dict[str, Any]:
    return {
        "intent": "分析DR007走势并结合政策",
        "complexity": "complex",
        "sub_tasks": [
            {
                "agent": "retrieval",
                "task_description": "检索政策研报",
                                "params": {"top_k": 3},
            },
            {
                "agent": "data",
                "task_description": "查询DR007/R001",
                                "params": {"rate_types": ["DR007", "R001"]},
            },
        ],
        "time_context": "",
        "key_entities": [],  # 留空 → 不触发渐进补召回，保持测试确定性
    }


async def _collect_nodes(app, query: str) -> tuple[list[str], dict[str, dict]]:
    """跑一遍图，返回到达过的节点名列表与各节点输出。"""
    nodes: list[str] = []
    outputs: dict[str, dict] = {}
    async for event in app.astream(_initial_state(query)):
        for name, output in event.items():
            nodes.append(name)
            outputs[name] = output
    return nodes, outputs


@pytest.mark.asyncio
async def test_out_of_scope_routes_to_quick_answer():
    """非金融通用问题判为 out_of_scope，应走 quick_answer，不走工具/分析链路。"""
    fake = QuickFakeLLM(
        _planner_payload(complexity="out_of_scope"),
        quick_text="关系型数据库是基于关系模型组织数据的数据库。\n\n该问题不属于本系统的金融研报分析范围，因此未调用检索或市场数据工具。",
    )
    set_llm_factory(lambda **_: fake)

    nodes, outputs = await _collect_nodes(create_app(), "关系型数据库是什么")

    assert "planner" in nodes
    assert "human_review" in nodes
    assert "quick_answer" in nodes
    assert "retrieval" not in nodes
    assert "data" not in nodes
    assert "analysis" not in nodes
    assert fake.quick_calls == 1
    assert fake.analysis_calls == 0
    assert outputs["quick_answer"]["report"]


@pytest.mark.asyncio
async def test_simple_concept_routes_to_quick_answer():
    """简单金融概念判为 simple 且无工具需求，应走 quick_answer 并返回简短解释。"""
    fake = QuickFakeLLM(
        _planner_payload(complexity="simple"),
        quick_text="DR007 是银行间存款类机构以利率债为质押的7天回购利率，反映银行体系流动性松紧。",
    )
    set_llm_factory(lambda **_: fake)

    nodes, outputs = await _collect_nodes(create_app(), "DR007是什么")

    assert "quick_answer" in nodes
    assert "analysis" not in nodes
    assert "retrieval" not in nodes
    assert "data" not in nodes
    assert "DR007" in outputs["quick_answer"]["report"]
    assert "当前日期：" in fake.planner_contexts[0]
    assert "当前日期：" in fake.quick_contexts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["今年是几年", "不是2026年吗"])
async def test_current_year_question_uses_runtime_date_without_llm(monkeypatch, query: str):
    """当前年份类问题应由后端日期确定性回答，不交给模型猜。"""
    monkeypatch.setattr(graph_nodes, "_today", lambda: date(2026, 6, 16))
    fake = QuickFakeLLM(
        _planner_payload(complexity="out_of_scope"),
        quick_text="今年是2024年。",
    )
    set_llm_factory(lambda **_: fake)

    nodes, outputs = await _collect_nodes(create_app(), query)

    assert "quick_answer" in nodes
    assert fake.planner_contexts == []
    assert fake.quick_calls == 0
    report = outputs["quick_answer"]["report"]
    assert "2026" in report
    assert "2024" not in report
    assert "未调用检索或市场数据工具" in report


@pytest.mark.asyncio
async def test_complex_financial_keeps_full_pipeline():
    """复杂金融问题仍走 retrieval/data/analysis 完整链路，不走 quick_answer。"""
    fake = QuickFakeLLM(_planner_complex())
    set_llm_factory(lambda **_: fake)
    set_tool_router(DirectToolRouter())

    nodes, _ = await _collect_nodes(create_app(), "近期DR007走势并结合政策如何")

    assert "retrieval" in nodes
    assert "data" in nodes
    assert "analysis" in nodes
    assert "quick_answer" not in nodes
    assert fake.quick_calls == 0


def test_quick_answer_via_sse_stream():
    """SSE /analyze/stream 应推送 quick_answer 节点事件，done 带 report。"""
    fake = QuickFakeLLM(
        _planner_payload(complexity="out_of_scope"),
        quick_text="关系型数据库是基于关系模型的数据库。",
    )
    set_llm_factory(lambda **_: fake)

    client = TestClient(create_api())
    with client.stream("POST", "/analyze/stream", json={"query": "关系型数据库是什么"}) as response:
        raw = "".join(response.iter_text())

    assert '"node": "quick_answer"' in raw or '"node":"quick_answer"' in raw

    done_report = ""
    current = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            current = line[7:]
        elif line.startswith("data: ") and current == "done":
            done_report = json.loads(line[6:]).get("report", "")
    assert done_report


def test_quick_answer_via_analyze_endpoint():
    """/analyze 一次性接口对 quick answer 正常返回，无工具字段。"""
    fake = QuickFakeLLM(
        _planner_payload(complexity="out_of_scope"),
        quick_text="关系型数据库是基于关系模型的数据库。",
    )
    set_llm_factory(lambda **_: fake)

    client = TestClient(create_api())
    response = client.post("/analyze", json={"query": "关系型数据库是什么"})

    assert response.status_code == 200
    data = response.json()
    assert data["report"]
    assert data["retrieved_doc_count"] == 0
    assert data["data_categories"] == []
    assert data["tool_errors"] == []
