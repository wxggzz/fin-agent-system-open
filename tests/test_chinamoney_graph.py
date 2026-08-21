"""测试中国货币网数据问题的图路由。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from src.agents.tool_router import DirectToolRouter
from src.graph.builder import create_app
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory, set_tool_router
from src.services.chinamoney.client import ChinaMoneyClient
from src.services.chinamoney.store import ChinaMoneyLiveDataStore
from tests.test_graph_phase2 import _initial_state

FIXTURE_DIR = Path("tests/fixtures/chinamoney")


class AnalysisOnlyLLM:
    """只用于 analysis 的假 LLM；Planner 应被确定性市场数据计划短路。"""

    def __init__(self) -> None:
        self.calls = 0
        self.contexts: list[str] = []

    def with_structured_output(self, schema, *, method: str, **kwargs):
        raise AssertionError("实时数据问题不应调用 Planner LLM")

    async def ainvoke(self, messages):
        self.calls += 1
        self.contexts.append(messages[-1].content)
        payload = {
            "title": "中间价查询",
            "executive_summary": "已查询外部市场数据中间价。",
            "current_state": {"description": "数据来自外部市场数据 Provider。"},
            "key_data_points": [
                {"metric": "USD/CNY中间价", "value": "7.1234", "source": "数据:USD/CNY"}
            ],
            "driving_factors": [],
            "outlook": {
                "short_term": "短期以后续更新为准。",
                "medium_term": "不作趋势判断。",
                "key_indicators_to_watch": ["USD/CNY"],
            },
            "risks": [],
            "confidence": "high",
            "data_limitations": [],
            "disclaimer": "本分析基于公开数据和AI模型推理，仅供参考，不构成投资建议。",
        }
        return AIMessage(content=json.dumps(payload, ensure_ascii=False))


@pytest.fixture(autouse=True)
def reset_dependencies():
    """每个测试后恢复运行时依赖。"""
    yield
    reset_runtime_dependencies()


def _chinamoney_store(tmp_path) -> ChinaMoneyLiveDataStore:
    payload = json.loads((FIXTURE_DIR / "fx_ccpr.json").read_text(encoding="utf-8"))

    async def fetcher(url: str) -> dict:
        return payload

    return ChinaMoneyLiveDataStore(
        ChinaMoneyClient(fetcher=fetcher, snapshot_dir=tmp_path)
    )


@pytest.mark.asyncio
async def test_fx_question_routes_to_data_without_retrieval(tmp_path):
    """中间价问题应确定性走 data，不触发 retrieval。"""
    fake_llm = AnalysisOnlyLLM()
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(DirectToolRouter(chinamoney_data=_chinamoney_store(tmp_path)))

    app = create_app()
    final_state = await app.ainvoke(_initial_state("今天美元兑人民币中间价是多少？"))

    assert final_state["retrieved_docs"] == []
    assert "fx_central_parity" in final_state["data_results"]
    assert "USD/CNY" in final_state["data_results"]["fx_central_parity"]
    assert "interest_rates" not in final_state["data_results"]
    assert fake_llm.calls == 1
    assert "市场数据" in fake_llm.contexts[0]
