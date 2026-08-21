"""测试 Agent 决策/轨迹/工具参数评测（全程离线，不调用真实 LLM）。"""

from __future__ import annotations

import json

import pytest

from src.eval.agent_eval import (
    AgentEvalCase,
    AgentEvalRunMetadata,
    AgentTrace,
    AllowedTrajectory,
    _build_report,
    build_agent_eval_metadata,
    capture_agent_trace,
    compare_agent_eval_baseline,
    evaluate_agent_trace,
    load_agent_eval_cases,
    run_agent_eval,
)
from src.graph.plan_compiler import compile_plan
from src.models.schemas import PlannerProposal, PlannerSubTask


def _case() -> AgentEvalCase:
    return AgentEvalCase.model_validate(
        {
            "case_id": "case-data",
            "query": "今天 DR007 是多少？",
            "category": "realtime_data",
            "expected": {
                "intent_contains": "DR007",
                "complexity": "simple",
                "required_agents": ["data"],
                "forbidden_agents": ["retrieval"],
                "required_nodes": ["planner", "data", "analysis"],
                "forbidden_nodes": ["quick_answer", "retrieval"],
                "required_tools": ["query_interest_rate"],
                "forbidden_tools": ["search_reports"],
                "tool_arguments": [
                    {"tool_name": "query_interest_rate", "arguments": {"rate_type": "DR007"}}
                ],
                "max_tool_calls": 1,
            },
        }
    )


def _trace(*, rate_type: str = "DR007") -> AgentTrace:
    return AgentTrace(
        case_id="case-data",
        query="今天 DR007 是多少？",
        plan={
            "intent": "查询 DR007 实时数据",
            "complexity": "simple",
            "sub_tasks": [{"agent": "data"}],
        },
        node_names=["planner", "human_review", "data", "analysis"],
        tool_calls=[
            {
                "node": "data",
                "tool_name": "query_interest_rate",
                "arguments": {"rate_type": rate_type, "frequency": "daily"},
                "status": "ok",
                "error_type": "",
            }
        ],
    )


def test_evaluate_agent_trace_passes_all_deterministic_layers() -> None:
    """计划、路径、工具和参数均符合契约时，应给出完整通过。"""
    result = evaluate_agent_trace(_case(), _trace())

    assert result.passed is True
    assert result.planner_passed is True
    assert result.trajectory_passed is True
    assert result.tool_selection_passed is True
    assert result.tool_argument_passed is True
    assert result.failures == []


def test_evaluate_agent_trace_exposes_wrong_tool_argument() -> None:
    """工具名正确但参数错误不能被误判为通过。"""
    result = evaluate_agent_trace(_case(), _trace(rate_type="R001"))

    assert result.passed is False
    assert result.tool_selection_passed is True
    assert result.tool_argument_passed is False
    assert any("工具参数不匹配" in item for item in result.failures)


def test_agent_report_aggregates_refinement_runtime_observation() -> None:
    """补召回是否触发应来自真实节点/状态，而不是从报告文本猜测。"""
    trace = _trace().model_copy(
        update={
            "node_names": [
                "planner",
                "human_review",
                "retrieval",
                "refine_retrieval",
                "analysis",
            ],
            "refine_count": 1,
            "refinement_tool_call_count": 2,
            "refinement_events": [
                {
                    "admission_reasons": ["missing_support_type:policy"],
                    "stop_reason": "query_budget_exhausted",
                }
            ],
            "duration_ms": 120.0,
            "llm_usage": {
                "usage_observed": True,
                "estimated_cost": 0.012,
            },
        }
    )
    report = _build_report([evaluate_agent_trace(_case(), trace)])

    assert report.refinement_summary is not None
    assert report.refinement_summary.eligible_case_count == 1
    assert report.refinement_summary.triggered_case_count == 1
    assert report.refinement_summary.total_refinement_tool_calls == 2
    assert report.refinement_summary.p95_end_to_end_duration_ms_for_triggered == 120.0
    assert report.refinement_summary.total_estimated_cost_for_triggered_requests == 0.012
    assert report.refinement_summary.admission_reason_counts == {"missing_support_type:policy": 1}


def test_evaluate_agent_trace_accepts_one_of_allowed_parallel_trajectories() -> None:
    """并行 retrieval/data 的到达顺序不同，命中允许集合中的任一路径即可。"""
    case = _case().model_copy(
        update={
            "expected": _case().expected.model_copy(
                update={
                    "allowed_trajectories": [
                        AllowedTrajectory(
                            nodes=["planner", "human_review", "retrieval", "data", "analysis"],
                            match_mode="subsequence",
                        ),
                        AllowedTrajectory(
                            nodes=["planner", "human_review", "data", "retrieval", "analysis"],
                            match_mode="subsequence",
                        ),
                    ],
                    "forbidden_nodes": ["quick_answer"],
                }
            )
        }
    )
    trace = _trace().model_copy(
        update={"node_names": ["planner", "human_review", "data", "retrieval", "analysis"]}
    )

    result = evaluate_agent_trace(case, trace)

    assert result.trajectory_passed is True


def test_evaluate_agent_trace_rejects_missing_recovery_and_budget_overrun() -> None:
    """重试/保底和成本预算都应成为可归因的确定性失败项。"""
    case = _case().model_copy(
        update={
            "expected": _case().expected.model_copy(
                update={
                    "required_recovery_strategies": ["retry"],
                    "max_llm_calls": 1,
                    "max_total_tokens": 10,
                    "max_estimated_cost": 0.001,
                    "max_duration_ms": 10,
                }
            )
        }
    )
    trace = _trace().model_copy(
        update={
            "recovery_events": [],
            "llm_usage": {
                "calls": 2,
                "total_tokens": 20,
                "estimated_cost": 0.01,
                "usage_observed": True,
            },
            "duration_ms": 11,
        }
    )

    result = evaluate_agent_trace(case, trace)

    assert result.recovery_passed is False
    assert result.budget_passed is False
    assert result.passed is False
    assert any("恢复策略 缺失" in item for item in result.failures)
    assert any("LLM 调用次数 超限" in item for item in result.failures)


def test_evaluate_agent_trace_checks_tool_timeout_and_stale_data() -> None:
    """故障替身可验证工具超时留痕与 is_stale 时效标记，而非依赖公网偶发状态。"""
    case = _case().model_copy(
        update={
            "expected": _case().expected.model_copy(
                update={"expect_tool_errors": True, "expect_stale_data": True}
            )
        }
    )
    trace = _trace().model_copy(
        update={
            "tool_errors": [
                {"tool_name": "query_interest_rate", "error_type": "TimeoutError"}
            ],
            "stale_data_count": 1,
            "freshness_observed_count": 1,
        }
    )

    result = evaluate_agent_trace(case, trace)

    assert result.reliability_passed is True
    assert result.freshness_passed is True


def test_evaluate_agent_trace_rejects_unexpected_stale_data() -> None:
    """需要新鲜数据的用例遇到 is_stale 时，必须明确失败而不能静默通过。"""
    case = _case().model_copy(
        update={"expected": _case().expected.model_copy(update={"expect_stale_data": False})}
    )
    result = evaluate_agent_trace(
        case,
        _trace().model_copy(update={"stale_data_count": 1, "freshness_observed_count": 1}),
    )

    assert result.freshness_passed is False
    assert any("过期数据状态不匹配" in item for item in result.failures)


class FakeGraph:
    """用固定 updates 流替代 LangGraph，验证评测 runner 的状态归并。"""

    async def astream(self, _state):
        yield {
            "planner": {
                "trace_id": "eval-trace-1",
                "plan": compile_plan(
                    PlannerProposal(
                        intent="查询 DR007 实时数据",
                        complexity="simple",
                        sub_tasks=[
                            PlannerSubTask(
                                agent="data",
                                task_description="查询 DR007",
                                params={"rate_types": ["DR007"]},
                            )
                        ],
                    ),
                    "今天 DR007 是多少？",
                ),
            }
        }
        yield {
            "data": {
                "data_results": {
                    "interest_rates": {
                        "DR007": {
                            "latest_value": 1.8,
                            "provenance": {
                                "source_url": "https://example.test/dr007",
                                "data_time": "2026-07-27T09:00:00Z",
                                "fetched_at": "2026-07-27T09:01:00Z",
                                "is_stale": False,
                            },
                        }
                    }
                },
                "tool_errors": [],
                "tool_calls": [
                    {
                        "node": "data",
                        "tool_name": "query_interest_rate",
                        "arguments": {"rate_type": "DR007", "frequency": "daily"},
                        "status": "ok",
                        "error_type": "",
                    }
                ],
            }
        }
        yield {"analysis": {"report": "DR007 最新值为 1.8%。"}}


@pytest.mark.asyncio
async def test_capture_and_run_agent_eval_collect_real_execution_shape() -> None:
    """runner 应从节点 updates 收集轨迹、计划和实际工具参数。"""
    case = _case()
    trace = await capture_agent_trace(FakeGraph(), case)
    report = await run_agent_eval([case], FakeGraph())

    assert trace.trace_id == "eval-trace-1"
    assert trace.node_names == ["planner", "data", "analysis"]
    assert trace.tool_calls[0]["arguments"]["rate_type"] == "DR007"
    assert report.overall_pass_rate == 1.0
    assert report.tool_argument_accuracy == 1.0
    assert report.per_category["realtime_data"]["cases"] == 1.0


def test_budget_with_missing_usage_is_not_evaluable_or_passing() -> None:
    """供应商没返回 usage 时，Token/成本断言不能把缺失误判为零消耗。"""
    case = _case().model_copy(
        update={"expected": _case().expected.model_copy(update={"max_total_tokens": 100})}
    )

    result = evaluate_agent_trace(case, _trace())

    assert result.budget_applicable is True
    assert result.budget_observed is False
    assert result.budget_passed is None
    assert result.passed is False
    assert any("预算不可评测" in item for item in result.failures)


def test_freshness_with_missing_provenance_is_not_evaluable_or_passing() -> None:
    """没有来源、数据时间和抓取时间时，不得将其当成新鲜数据。"""
    case = _case().model_copy(
        update={"expected": _case().expected.model_copy(update={"expect_stale_data": False})}
    )

    result = evaluate_agent_trace(case, _trace())

    assert result.freshness_applicable is True
    assert result.freshness_observed is False
    assert result.freshness_passed is None
    assert result.passed is False
    assert any("数据时效不可评测" in item for item in result.failures)


def test_compare_agent_eval_baseline_exposes_regression_and_metadata(tmp_path) -> None:
    """基线比对必须按 case_id 找到由通过变失败的案例和可复现元数据。"""
    metadata = AgentEvalRunMetadata(
        dataset_path="data/eval/test.json",
        dataset_sha256="same-dataset",
        prompt_sha256="same-prompt",
        models={"planner": "qwen-turbo"},
    )
    baseline_case = evaluate_agent_trace(_case(), _trace())
    current_case = evaluate_agent_trace(_case(), _trace(rate_type="R001"))
    baseline = _build_report([baseline_case], metadata=metadata)
    current = _build_report([current_case], metadata=metadata)

    compared = compare_agent_eval_baseline(
        current, baseline, baseline_path=tmp_path / "agent-baseline.json"
    )

    assert compared.baseline_comparison is not None
    assert compared.baseline_comparison.dataset_matches is True
    assert compared.baseline_comparison.regressions == ["case-data"]
    assert compared.baseline_comparison.metric_deltas["overall_pass_rate"] == -1.0


def test_build_agent_eval_metadata_fingerprints_real_dataset() -> None:
    """每次真实评测都必须带数据集、提示词和模型指纹，避免结果无法解释。"""
    metadata = build_agent_eval_metadata()

    assert metadata.dataset_path == "data/eval/agent_eval.json"
    assert len(metadata.dataset_sha256) == 64
    assert len(metadata.prompt_sha256) == 64


class FailingGraph:
    """模拟执行到中途失败，验证单条错误不会打断整个评测批次。"""

    async def astream(self, _state):
        yield {"planner": {"trace_id": "eval-trace-error"}}
        raise RuntimeError("模拟工具超时")


@pytest.mark.asyncio
async def test_agent_eval_records_single_case_execution_error() -> None:
    """图异常应成为该用例的失败原因，而不是让 runner 直接抛出。"""
    report = await run_agent_eval([_case()], FailingGraph())
    result = report.cases[0]

    assert result.passed is False
    assert result.reliability_passed is False
    assert "模拟工具超时" in result.trace.execution_error
    assert any("图执行异常" in item for item in result.failures)


class MultiTurnGraph(FakeGraph):
    """记录评测 runner 是否复用同一 thread_id 来执行历史轮次。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def astream(self, state, config=None):
        self.calls.append((state["query"], config["configurable"]["thread_id"]))
        async for event in super().astream(state):
            yield event


@pytest.mark.asyncio
async def test_capture_agent_trace_reuses_thread_for_prior_turns() -> None:
    """多轮用例应先执行 prior_turns，且所有轮次共享同一评测 thread。"""
    graph = MultiTurnGraph()
    case = _case().model_copy(update={"prior_turns": ["DR007 是什么？"]})

    trace = await capture_agent_trace(graph, case)

    assert trace.turn_count == 2
    assert [query for query, _thread in graph.calls] == ["DR007 是什么？", case.query]
    assert len({thread for _query, thread in graph.calls}) == 1


def test_load_agent_eval_cases_rejects_duplicate_id(tmp_path) -> None:
    """评测集 case_id 必须唯一，避免统计被重复样本污染。"""
    payload = [_case().model_dump(), _case().model_dump()]
    path = tmp_path / "agent_eval.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="重复 case_id"):
        load_agent_eval_cases(path)


def test_agent_eval_dataset_has_distinct_case_ids() -> None:
    """提交到仓库的评测集应可加载并保持唯一标识。"""
    cases = load_agent_eval_cases()
    assert len(cases) >= 80
    assert len({case.case_id for case in cases}) == len(cases)
    assert {
        "simple_concept",
        "out_of_scope",
        "realtime_data",
        "retrieval_grounded",
        "research_with_data",
        "security_injection",
        "multi_turn",
        "boundary_and_failure",
    } <= {case.category for case in cases}
