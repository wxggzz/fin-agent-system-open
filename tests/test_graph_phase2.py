"""测试 Phase 2 图集成行为"""

import json

import pytest
from langchain_core.messages import AIMessage

from src.agents.tool_router import DirectToolRouter
from src.graph.builder import create_app
from src.graph.nodes import (
    planner_node,
    reset_runtime_dependencies,
    set_llm_factory,
    set_tool_router,
)
from src.graph.plan_compiler import compile_plan
from src.models.schemas import PlannerProposal, PlannerSubTask


class FakeLLM:
    """返回固定结构化计划和分析 JSON 的测试 LLM。"""

    def __init__(self, planner_payload: dict):
        self.planner_payload = planner_payload
        self.analysis_calls = 0
        self.analysis_contexts: list[str] = []
        self.structured_method = ""

    def with_structured_output(self, schema, *, method: str, **kwargs):
        self.structured_method = method
        return FakeStructuredPlannerLLM(self, schema)

    async def ainvoke(self, messages):
        system_text = messages[0].content
        if "金融研究任务调度专家" in system_text:
            return AIMessage(content=json.dumps(self.planner_payload, ensure_ascii=False))

        self.analysis_calls += 1
        self.analysis_contexts.append(messages[-1].content)
        return AIMessage(content=json.dumps(_analysis_payload(), ensure_ascii=False))


class SequencePlannerLLM:
    """按顺序返回 Planner 响应，用于测试结构化输出修复重试。"""

    def __init__(self, responses: list[str]):
        self.responses = responses
        self.calls = 0
        self.structured_method = ""

    def with_structured_output(self, schema, *, method: str, **kwargs):
        self.structured_method = method
        return FakeStructuredPlannerLLM(self, schema)

    async def ainvoke(self, messages):
        content = self.responses[self.calls]
        self.calls += 1
        return AIMessage(content=content)


class FakeStructuredPlannerLLM:
    """模拟 LangChain function calling 结构化输出包装器。"""

    def __init__(self, raw_llm, schema):
        self.raw_llm = raw_llm
        self.schema = schema

    async def ainvoke(self, messages):
        response = await self.raw_llm.ainvoke(messages)
        content = response.content
        if isinstance(content, str):
            return self.schema.model_validate_json(content)
        return self.schema.model_validate(content)


@pytest.fixture(autouse=True)
def reset_dependencies():
    """每个测试后恢复默认依赖。"""
    yield
    reset_runtime_dependencies()


def _initial_state(query: str) -> dict:
    return {
        "query": query,
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }


def _analysis_payload() -> dict:
    return {
        "title": "DR007资金面分析",
        "executive_summary": "样例数据显示资金利率整体下行，政策文档显示央行维持流动性合理充裕。",
        "current_state": {"description": "DR007处于样例区间低位。"},
        "key_data_points": [
            {"metric": "DR007最新值", "value": "1.80%", "source": "数据:DR007"},
            {"metric": "政策表述", "value": "保持流动性合理充裕", "source": "[Doc-1]"},
        ],
        "driving_factors": [
            {
                "factor": "央行流动性投放",
                "category": "policy",
                "direction": "positive",
                "description": "公开市场操作有助于稳定短端资金利率。",
                "evidence": "[Doc-1] 提到公开市场操作维持流动性合理充裕。",
            }
        ],
        "outlook": {
            "short_term": "短期资金面可能维持平稳。",
            "medium_term": "中期仍需关注政府债供给。",
            "key_indicators_to_watch": ["DR007", "R001"],
        },
        "risks": [
            {"risk": "跨月扰动可能推升短端利率", "probability": "medium", "impact": "medium"}
        ],
        "confidence": "medium",
        "data_limitations": [],
        "disclaimer": "本分析基于公开数据和AI模型推理，仅供参考，不构成投资建议。",
    }


@pytest.mark.asyncio
async def test_graph_runs_retrieval_and_data_before_analysis():
    """两路工具同时需要时，应合流后只执行一次 analysis。"""
    fake_llm = FakeLLM(
        {
            "intent": "分析DR007走势并结合政策",
            "complexity": "complex",
            "sub_tasks": [
                {
                    "agent": "retrieval",
                    "task_description": "检索近期政策和资金面研报",
                                        "params": {"top_k": 3},
                },
                {
                    "agent": "data",
                    "task_description": "查询DR007和R001利率数据",
                                        "params": {
                        "rate_types": ["DR007", "R001"],
                        "start_date": "2026-05-01",
                        "end_date": "2026-05-29",
                    },
                },
            ],
            "time_context": "2026-05-01 至 2026-05-29",
            "key_entities": ["DR007", "R001", "央行"],
        }
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(DirectToolRouter())

    app = create_app()
    final_state = await app.ainvoke(_initial_state("近期DR007走势并结合政策如何？"))

    assert final_state["retrieved_docs"]
    assert final_state["evidence_pack"]["items"]
    assert "interest_rates" in final_state["data_results"]
    assert "DR007" in final_state["data_results"]["interest_rates"]
    assert fake_llm.analysis_calls == 1
    assert "证据包" in fake_llm.analysis_contexts[0]
    assert "检索文档" in fake_llm.analysis_contexts[0]
    assert "市场数据" in fake_llm.analysis_contexts[0]
    assert "来源：[Doc-1]" in final_state["report"]
    assert "来源：数据:DR007" in final_state["report"]
    tool_names = {item["tool_name"] for item in final_state["tool_calls"]}
    assert {"search_reports", "query_interest_rate"} <= tool_names


class FailingRouter:
    """始终返回结构化错误的工具路由器。"""

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        return json.dumps(
            {
                "error": {
                    "tool_name": tool_name,
                    "error_type": "TimeoutError",
                    "message": "测试超时",
                    "recoverable": True,
                }
            },
            ensure_ascii=False,
        )


@pytest.mark.asyncio
async def test_graph_records_tool_errors_and_still_analyzes():
    """工具失败时图不应崩溃，analysis 应收到工具错误上下文。"""
    fake_llm = FakeLLM(
        {
            "intent": "分析资金面",
            "complexity": "moderate",
            "sub_tasks": [
                {
                    "agent": "data",
                    "task_description": "查询DR007数据",
                                        "params": {"rate_types": ["DR007"]},
                }
            ],
            "time_context": "",
            "key_entities": ["DR007"],
        }
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(FailingRouter())

    app = create_app()
    final_state = await app.ainvoke(_initial_state("资金面如何？"))

    assert final_state["tool_errors"]
    assert final_state["report"]
    assert fake_llm.analysis_calls == 1
    assert "工具错误" in fake_llm.analysis_contexts[0]


def test_compile_plan_repairs_empty_tasks_and_boolean_mismatch():
    """编译器应补空计划，并把能力和执行模式编译为唯一运行时真值。"""
    empty_plan = PlannerProposal(
        intent="解释DR007",
        complexity="simple",
        sub_tasks=[],
    )
    execution_empty = compile_plan(empty_plan, "DR007是什么")
    assert execution_empty.sub_tasks[0].agent == "analysis"
    assert execution_empty.capabilities == []
    assert execution_empty.execution_mode == "quick_answer"
    assert execution_empty.compile_actions[0].code == "default_analysis"

    mismatch_plan = PlannerProposal(
        intent="分析DR007走势",
        complexity="moderate",
        sub_tasks=[
            PlannerSubTask(agent="retrieval", task_description="检索政策文件"),
            PlannerSubTask(agent="data", task_description="查询DR007数据"),
        ],
    )
    execution_plan = compile_plan(mismatch_plan, "近期DR007走势")
    assert execution_plan.capabilities == ["retrieval", "data"]
    assert execution_plan.execution_mode == "analysis"


class StreamingFakeLLM(FakeLLM):
    """让 analysis 走 astream 逐 chunk 产出，用于验证 token 流式。"""

    async def astream(self, messages):
        from langchain_core.messages import AIMessageChunk

        self.analysis_calls += 1
        self.analysis_contexts.append(messages[-1].content)
        content = json.dumps(_analysis_payload(), ensure_ascii=False)
        for i in range(0, len(content), 16):
            yield AIMessageChunk(content=content[i : i + 16])


@pytest.mark.asyncio
async def test_analysis_streams_tokens_via_custom_mode():
    """analysis 应通过 stream writer 逐 token 推送增量，拼接后等于完整 JSON 输出。"""
    fake_llm = StreamingFakeLLM(
        {
            # moderate + 无工具 → analysis（simple 会被分流到 quick_answer，这里要测 analysis 流式）
            "intent": "分析DR007近况",
            "complexity": "moderate",
            "sub_tasks": [
                {
                    "agent": "analysis",
                    "task_description": "分析DR007近况",
                                        "params": {},
                }
            ],
            "time_context": "",
            "key_entities": [],
        }
    )
    set_llm_factory(lambda **_: fake_llm)
    set_tool_router(DirectToolRouter())

    app = create_app()
    deltas: list[str] = []
    saw_analysis_update = False
    async for mode, chunk in app.astream(
        _initial_state("DR007是什么？"), stream_mode=["updates", "custom"]
    ):
        if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "analysis_token":
            deltas.append(chunk["delta"])
        elif mode == "updates" and "analysis" in chunk:
            saw_analysis_update = True

    assert deltas, "analysis 应至少推送一个 token 增量"
    assert json.loads("".join(deltas))  # 拼接后是合法 JSON
    assert fake_llm.analysis_calls == 1
    assert saw_analysis_update


@pytest.mark.asyncio
async def test_planner_retries_when_structured_output_is_invalid():
    """Planner 首次 function calling 结构化校验失败时应重试一次。"""
    valid_payload = {
        "intent": "分析DR007走势",
        "complexity": "moderate",
        "sub_tasks": [
            {
                "agent": "data",
                "task_description": "查询DR007数据",
                                "params": {"rate_types": ["DR007"]},
            }
        ],
        "time_context": "2026-05",
        "key_entities": ["DR007"],
    }
    fake_llm = SequencePlannerLLM(
        [
            "这不是 JSON",
            json.dumps(valid_payload, ensure_ascii=False),
        ]
    )
    set_llm_factory(lambda **_: fake_llm)

    output = await planner_node(_initial_state("近期DR007走势如何？"))

    assert fake_llm.structured_method == "function_calling"
    assert fake_llm.calls == 2
    assert output["plan"].capabilities == ["data"]
    assert output["plan"].sub_tasks[0].agent == "data"
    assert output["recovery_events"] == [
        {
            "node": "planner",
            "strategy": "retry",
            "reason": "structured_output_validation",
        }
    ]
