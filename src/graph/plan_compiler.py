"""Planner Proposal 到 ExecutionPlan 的纯函数编译器。

模型只提出候选任务；本模块负责把候选计划变为可执行、可审计且受策略约束的内部计划。
不依赖 LangGraph、LLM 或外部服务，因此可单独做表驱动测试。
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from pydantic import ValidationError

from src.models.schemas import (
    AnalysisTaskParams,
    CompileAction,
    DataTaskParams,
    ExecutionPlan,
    ExecutionTask,
    PlannerProposal,
    PlannerSubTask,
    RetrievalTaskParams,
    TaskAgent,
)


class PlanCompileError(ValueError):
    """候选计划不满足确定性业务约束，应该由 Planner 修正后重试。"""


def compile_plan(
    proposal: PlannerProposal,
    query: str,
    *,
    source: str = "planner",
) -> ExecutionPlan:
    """将 Planner 候选计划编译为唯一可执行计划。

    职责：补安全默认、每类 Agent 确定性合并、参数别名归一、类型和跨字段校验、
    编译路由能力及修复留痕。不会根据模型建议放开能力、超时或预算。
    """
    if source not in {"planner", "deterministic"}:
        raise PlanCompileError(f"不支持的计划来源: {source}")

    actions: list[CompileAction] = []
    tasks = _merge_duplicate_tasks(proposal.sub_tasks, actions)
    if not tasks:
        tasks = [
            PlannerSubTask(
                agent="analysis",
                task_description=f"直接回答用户问题：{query}",
                params={},
            )
        ]
        actions.append(CompileAction(code="default_analysis", message="空计划已补充分析兜底任务"))

    tool_agents = {task.agent for task in tasks if task.agent in {"retrieval", "data"}}
    if proposal.complexity == "out_of_scope" and tool_agents:
        raise PlanCompileError("out_of_scope 计划不能申请 retrieval 或 data 能力")

    execution_tasks = [_compile_task(task, actions) for task in tasks]
    capabilities = [agent for agent in ("retrieval", "data") if agent in tool_agents]
    execution_mode = _execution_mode(proposal.complexity, capabilities)
    normalized_entities = _normalize_entities(proposal.key_entities)
    if normalized_entities != proposal.key_entities:
        actions.append(CompileAction(code="normalized_entities", message="已去重并规范化关键实体"))

    proposal_payload = proposal.model_dump(mode="json")
    canonical_proposal = json.dumps(
        proposal_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    proposal_hash = sha256(canonical_proposal.encode()).hexdigest()
    plan_id = f"plan_{proposal_hash[:16]}"
    return ExecutionPlan(
        plan_id=plan_id,
        source=source,
        intent=proposal.intent.strip(),
        complexity=proposal.complexity,
        execution_mode=execution_mode,
        capabilities=capabilities,
        sub_tasks=execution_tasks,
        time_context=proposal.time_context.strip(),
        key_entities=normalized_entities,
        proposal_hash=proposal_hash,
        compile_actions=actions,
    )


def _merge_duplicate_tasks(
    tasks: list[PlannerSubTask], actions: list[CompileAction]
) -> list[PlannerSubTask]:
    """每类 Agent 最多保留一个任务；无冲突参数按确定性规则合并。"""
    merged: dict[TaskAgent, PlannerSubTask] = {}
    for task in tasks:
        current = merged.get(task.agent)
        if current is None:
            merged[task.agent] = task
            continue
        merged[task.agent] = _merge_task_pair(current, task)
        actions.append(
            CompileAction(
                code="merged_duplicate_task",
                message=f"已合并重复的 {task.agent} 候选任务",
            )
        )
    return list(merged.values())


def _merge_task_pair(first: PlannerSubTask, second: PlannerSubTask) -> PlannerSubTask:
    """合并相同 Agent 的参数；冲突标量拒绝，避免静默选一个错误值。"""
    merged_params = dict(first.params)
    for key, value in second.params.items():
        if key not in merged_params or merged_params[key] in (None, "", []):
            merged_params[key] = value
            continue
        existing = merged_params[key]
        if existing == value:
            continue
        if isinstance(existing, list) and isinstance(value, list):
            merged_params[key] = _unique_values([*existing, *value])
            continue
        raise PlanCompileError(f"重复 {first.agent} 任务的参数 {key} 存在冲突")

    descriptions = _unique_values([first.task_description, second.task_description])
    return PlannerSubTask(
        agent=first.agent,
        task_description="；".join(descriptions),
        params=merged_params,
    )


def _compile_task(task: PlannerSubTask, actions: list[CompileAction]) -> ExecutionTask:
    """用任务类型对应的 Pydantic 模型校验并规范化参数。"""
    params = _canonicalize_params(task.agent, task.params, actions)
    try:
        if task.agent == "retrieval":
            compiled_params = RetrievalTaskParams.model_validate(params)
        elif task.agent == "data":
            compiled_params = DataTaskParams.model_validate(params)
        else:
            compiled_params = AnalysisTaskParams.model_validate(params)
    except ValidationError as error:
        raise PlanCompileError(f"{task.agent} 任务参数无效: {error}") from error
    return ExecutionTask(
        agent=task.agent,
        task_description=task.task_description.strip(),
        params=compiled_params,
    )


def _canonicalize_params(
    agent: TaskAgent,
    raw_params: dict[str, Any],
    actions: list[CompileAction],
) -> dict[str, Any]:
    """将兼容期别名转换为执行契约的唯一字段名。"""
    params = dict(raw_params)
    aliases = {
        "retrieval": {"limit": "top_k"},
        "data": {
            "indicators": "rate_types",
            "currency_pair": "fx_pairs",
            "shibor_term": "shibor_terms",
            "term": "shibor_terms",
            "fixing_repo_product": "fixing_repo_products",
            "product_code": "fixing_repo_products",
            "bond_type": "bond_types",
            "macro_indicator": "macro_indicators",
            "date_from": "start_date",
            "date_to": "end_date",
        },
        "analysis": {},
    }
    for old_key, new_key in aliases[agent].items():
        if old_key not in params:
            continue
        if new_key in params and params[new_key] != params[old_key]:
            raise PlanCompileError(f"{agent} 参数 {old_key} 与 {new_key} 冲突")
        params[new_key] = params.pop(old_key)
        actions.append(
            CompileAction(
                code="normalized_param_alias",
                message=f"{agent} 参数 {old_key} 已规范为 {new_key}",
            )
        )

    if agent == "data":
        for key in (
            "rate_types",
            "fx_pairs",
            "shibor_terms",
            "fixing_repo_products",
            "bond_types",
            "macro_indicators",
        ):
            if key in params and isinstance(params[key], str):
                params[key] = [params[key]]
                actions.append(
                    CompileAction(
                        code="normalized_param_list",
                        message=f"data 参数 {key} 已规范为列表",
                    )
                )
    return params


def _execution_mode(complexity: str, capabilities: list[str]) -> str:
    """执行路由只由编译结果决定，complexity 仅作为展示和评测元数据。"""
    if not capabilities and complexity in {"simple", "out_of_scope"}:
        return "quick_answer"
    return "analysis"


def _normalize_entities(values: list[str]) -> list[str]:
    return _unique_values([value.upper() for value in values])


def _unique_values(values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = str(value).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
