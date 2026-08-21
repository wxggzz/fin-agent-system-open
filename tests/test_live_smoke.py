"""可选真实 LLM 冒烟测试"""

import os

import pytest

from src.graph.builder import create_app


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_graph_smoke():
    """有 API Key 且显式开启时，验证真实 Planner/Analysis 可以端到端运行。"""
    if os.getenv("RUN_LIVE_TESTS") != "1" or not os.getenv("LLM_API_KEY"):
        pytest.skip("未开启 RUN_LIVE_TESTS=1 或未配置 LLM_API_KEY")

    app = create_app()
    final_state = await app.ainvoke(
        {
            "query": "近期DR007走势并结合政策如何？",
            "messages": [],
            "plan": None,
            "retrieved_docs": [],
            "refine_count": 0,
            "data_results": {},
            "tool_errors": [],
            "analysis": "",
            "report": "",
        }
    )

    assert final_state["report"]
