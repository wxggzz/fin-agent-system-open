"""测试 PlannerProposal 到 ExecutionPlan 的确定性编译约束。"""

import pytest

from src.graph.plan_compiler import PlanCompileError, compile_plan
from src.models.schemas import AnalysisTaskParams, DataTaskParams, PlannerProposal, PlannerSubTask


def test_compile_plan_builds_stable_execution_plan_and_derives_route() -> None:
    """同一候选计划应得到稳定标识、类型化参数和唯一能力集合。"""
    proposal = PlannerProposal(
        intent="分析 DR007 走势",
        complexity="moderate",
        sub_tasks=[
            PlannerSubTask(
                agent="retrieval",
                task_description="检索近期政策",
                params={"limit": 3, "date_from": "2026-08-01", "date_to": "2026-08-11"},
            ),
            PlannerSubTask(
                agent="data",
                task_description="查询 DR007",
                params={"indicators": "dr007", "date_from": "2026-08-01"},
            ),
            PlannerSubTask(agent="analysis", task_description="综合结论"),
        ],
        key_entities=["dr007", "DR007", "央行"],
    )

    first = compile_plan(proposal, "近期 DR007 走势如何")
    second = compile_plan(proposal, "近期 DR007 走势如何")

    assert first.plan_id == second.plan_id
    assert first.schema_version == "execution-plan/v1"
    assert first.execution_mode == "analysis"
    assert first.capabilities == ["retrieval", "data"]
    assert first.key_entities == ["DR007", "央行"]
    assert first.sub_tasks[0].params.top_k == 3
    assert first.sub_tasks[1].params.rate_types == ["DR007"]
    assert {action.code for action in first.compile_actions} >= {
        "normalized_param_alias",
        "normalized_param_list",
        "normalized_entities",
    }


def test_compile_plan_merges_duplicate_agent_with_list_parameters() -> None:
    """重复数据任务只能合并成一个任务，避免同指标重复调用。"""
    proposal = PlannerProposal(
        intent="查询资金利率",
        complexity="moderate",
        sub_tasks=[
            PlannerSubTask(
                agent="data",
                task_description="查询 DR007",
                params={"rate_types": ["DR007"]},
            ),
            PlannerSubTask(
                agent="data",
                task_description="查询 R001",
                params={"rate_types": ["R001", "DR007"]},
            ),
        ],
    )

    plan = compile_plan(proposal, "查询 DR007 和 R001")

    assert len(plan.sub_tasks) == 1
    assert plan.sub_tasks[0].agent == "data"
    assert plan.sub_tasks[0].params.rate_types == ["DR007", "R001"]
    assert any(action.code == "merged_duplicate_task" for action in plan.compile_actions)


def test_compile_plan_rejects_conflicting_duplicate_and_invalid_capability() -> None:
    """冲突参数或范围外计划不能静默选值后继续执行。"""
    conflicting = PlannerProposal(
        intent="检索研报",
        complexity="moderate",
        sub_tasks=[
            PlannerSubTask(agent="retrieval", task_description="检索 A", params={"top_k": 3}),
            PlannerSubTask(agent="retrieval", task_description="检索 B", params={"top_k": 8}),
        ],
    )
    out_of_scope = PlannerProposal(
        intent="天气查询",
        complexity="out_of_scope",
        sub_tasks=[PlannerSubTask(agent="data", task_description="不应查询市场数据")],
    )

    with pytest.raises(PlanCompileError, match="top_k"):
        compile_plan(conflicting, "检索研报")
    with pytest.raises(PlanCompileError, match="out_of_scope"):
        compile_plan(out_of_scope, "今天天气怎么样")


def test_compile_plan_rejects_invalid_typed_params() -> None:
    """日期倒置和未知参数必须在图执行前失败。"""
    invalid_date = PlannerProposal(
        intent="检索研报",
        complexity="moderate",
        sub_tasks=[
            PlannerSubTask(
                agent="retrieval",
                task_description="检索",
                params={"date_from": "2026-08-11", "date_to": "2026-08-01"},
            )
        ],
    )
    unknown_param = PlannerProposal(
        intent="查询 DR007",
        complexity="simple",
        sub_tasks=[
            PlannerSubTask(agent="data", task_description="查询", params={"unsafe_timeout": 9999})
        ],
    )

    with pytest.raises(PlanCompileError, match="开始日期"):
        compile_plan(invalid_date, "检索研报")
    with pytest.raises(PlanCompileError, match="unsafe_timeout"):
        compile_plan(unknown_param, "查询 DR007")


def test_execution_plan_round_trip_keeps_agent_parameter_contract() -> None:
    """计划写入 checkpoint 或 SSE 前后，空分析参数也不能被误判为检索参数。"""
    proposal = PlannerProposal(
        intent="解释 DR007",
        complexity="simple",
        sub_tasks=[PlannerSubTask(agent="analysis", task_description="解释概念")],
    )

    plan = compile_plan(proposal, "DR007 是什么")
    restored = type(plan).model_validate(plan.model_dump(mode="json"))

    assert isinstance(restored.sub_tasks[0].params, AnalysisTaskParams)

    data_plan = compile_plan(
        PlannerProposal(
            intent="查询 DR007",
            complexity="simple",
            sub_tasks=[
                PlannerSubTask(
                    agent="data",
                    task_description="查询",
                    params={"rate_types": ["DR007"]},
                )
            ],
        ),
        "DR007 是多少",
    )
    assert isinstance(data_plan.sub_tasks[0].params, DataTaskParams)
