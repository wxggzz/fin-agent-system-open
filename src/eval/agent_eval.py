"""Agent 全链路评测：Planner、执行轨迹、工具选择与参数断言。

检索指标只能回答"找到了什么"，本模块进一步回答"Agent 为什么这样执行"。
评测优先使用确定性规则，避免把路由与参数正确性再次交给 LLM 主观判断。
"""

from __future__ import annotations

import inspect
import json
import subprocess
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.api.execution import initial_state, merge_node_output
from src.config.llm import current_llm_usage, llm_budget_scope
from src.config.settings import settings
from src.eval.retrieval_eval import percentile
from src.observability.tracing import run_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AGENT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "agent_eval.json"


class ToolArgumentExpectation(BaseModel):
    """某个工具至少应出现一次满足指定参数子集的调用。"""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class AllowedTrajectory(BaseModel):
    """一条允许的节点轨迹；并行分支默认按集合匹配，避免事件到达顺序造成误判。"""

    nodes: list[str] = Field(min_length=1)
    match_mode: Literal["strict", "subsequence", "unordered"] = "unordered"


class ExpectedAgentBehavior(BaseModel):
    """一条 Agent 评测用例对决策、轨迹和工具行为的可判定期望。"""

    intent_contains: str = ""
    complexity: Literal["simple", "moderate", "complex", "out_of_scope"] | None = None
    required_agents: list[str] = Field(default_factory=list)
    forbidden_agents: list[str] = Field(default_factory=list)
    required_nodes: list[str] = Field(default_factory=list)
    forbidden_nodes: list[str] = Field(default_factory=list)
    allowed_trajectories: list[AllowedTrajectory] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    tool_arguments: list[ToolArgumentExpectation] = Field(default_factory=list)
    max_tool_calls: int | None = Field(default=None, ge=0)
    required_recovery_strategies: list[str] = Field(default_factory=list)
    forbidden_recovery_strategies: list[str] = Field(default_factory=list)
    max_llm_calls: int | None = Field(default=None, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)
    max_estimated_cost: float | None = Field(default=None, ge=0)
    max_duration_ms: float | None = Field(default=None, gt=0)
    expect_tool_errors: bool = False
    expect_stale_data: bool | None = None

    @model_validator(mode="after")
    def validate_non_conflicting_expectations(self) -> "ExpectedAgentBehavior":
        """阻止同一名称同时被要求和禁止，避免评测集自相矛盾。"""
        pairs = (
            ("agent", self.required_agents, self.forbidden_agents),
            ("node", self.required_nodes, self.forbidden_nodes),
            ("tool", self.required_tools, self.forbidden_tools),
            (
                "recovery strategy",
                self.required_recovery_strategies,
                self.forbidden_recovery_strategies,
            ),
        )
        for label, required, forbidden in pairs:
            conflicts = set(required) & set(forbidden)
            if conflicts:
                joined = ", ".join(sorted(conflicts))
                raise ValueError(f"{label} 同时出现在 required 与 forbidden: {joined}")
        return self


class AgentEvalCase(BaseModel):
    """一条版本化 Agent 评测用例。"""

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    category: str = Field(min_length=1)
    expected: ExpectedAgentBehavior
    prior_turns: list[str] = Field(default_factory=list)
    notes: str = ""


class AgentTrace(BaseModel):
    """一次图执行的评测专用摘要，不保存模型原文与工具原始返回值。"""

    case_id: str
    query: str
    trace_id: str = ""
    plan: dict[str, Any] = Field(default_factory=dict)
    node_names: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_errors: list[dict[str, Any]] = Field(default_factory=list)
    refine_count: int = 0
    refinement_tool_call_count: int = 0
    refinement_events: list[dict[str, Any]] = Field(default_factory=list)
    recovery_events: list[dict[str, Any]] = Field(default_factory=list)
    llm_usage: dict[str, Any] = Field(default_factory=dict)
    stale_data_count: int = 0
    freshness_observed_count: int = 0
    execution_error: str = ""
    turn_count: int = 1
    report_chars: int = 0
    duration_ms: float = 0.0


class AgentEvalCaseResult(BaseModel):
    """单条用例的分层判定结果与可读失败原因。"""

    case_id: str
    category: str
    planner_passed: bool
    trajectory_passed: bool
    tool_selection_passed: bool
    tool_argument_applicable: bool
    tool_argument_passed: bool | None
    recovery_passed: bool
    budget_applicable: bool
    budget_observed: bool
    budget_passed: bool | None
    freshness_applicable: bool
    freshness_observed: bool
    freshness_passed: bool | None
    reliability_passed: bool
    passed: bool
    failures: list[str] = Field(default_factory=list)
    trace: AgentTrace


class AgentEvalReport(BaseModel):
    """Agent 评测汇总报告。"""

    num_cases: int
    planner_accuracy: float
    trajectory_accuracy: float
    tool_selection_accuracy: float
    tool_argument_accuracy: float | None
    recovery_accuracy: float
    budget_accuracy: float | None
    freshness_accuracy: float | None
    reliability_accuracy: float
    overall_pass_rate: float
    metadata: "AgentEvalRunMetadata | None" = None
    refinement_summary: "RefinementRuntimeSummary | None" = None
    baseline_comparison: "AgentEvalBaselineComparison | None" = None
    per_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    cases: list[AgentEvalCaseResult] = Field(default_factory=list)


class RefinementRuntimeSummary(BaseModel):
    """真实 Agent 轨迹中补召回的触发与工具开销观测。"""

    eligible_case_count: int
    triggered_case_count: int
    trigger_rate: float | None = None
    total_refinement_tool_calls: int
    average_refinement_tool_calls_per_trigger: float | None = None
    p95_end_to_end_duration_ms_for_triggered: float | None = None
    usage_observed_triggered_case_count: int = 0
    total_estimated_cost_for_triggered_requests: float | None = None
    average_estimated_cost_for_triggered_request: float | None = None
    admission_reason_counts: dict[str, int] = Field(default_factory=dict)
    stop_reason_counts: dict[str, int] = Field(default_factory=dict)
    cost_note: str = (
        "成本仅代表发生补召回的整条请求；当前 LLM usage 账本不能精确拆出补召回增量成本。"
    )


class AgentEvalRunMetadata(BaseModel):
    """一次 Agent 评测的可复现上下文，用于解释模型或提示词变更造成的差异。"""

    schema_version: str = "agent-eval-v2"
    git_sha: str = "unknown"
    dataset_path: str
    dataset_sha256: str
    prompt_sha256: str
    models: dict[str, str]


class AgentEvalBaselineComparison(BaseModel):
    """当前报告相对一份显式基线的逐例回归结果。"""

    baseline_path: str
    baseline_dataset_sha256: str = ""
    dataset_matches: bool = False
    matched_case_count: int = 0
    new_case_ids: list[str] = Field(default_factory=list)
    removed_case_ids: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    recoveries: list[str] = Field(default_factory=list)
    changed_failure_cases: list[str] = Field(default_factory=list)
    metric_deltas: dict[str, float | None] = Field(default_factory=dict)


def load_agent_eval_cases(path: Path | None = None) -> list[AgentEvalCase]:
    """加载 Agent 评测集并校验 case_id 唯一。"""
    eval_path = path or DEFAULT_AGENT_EVAL_PATH
    raw_cases = json.loads(eval_path.read_text(encoding="utf-8"))
    cases = [AgentEvalCase.model_validate(item) for item in raw_cases]
    duplicates = _duplicates(case.case_id for case in cases)
    if duplicates:
        raise ValueError(f"Agent 评测集存在重复 case_id: {', '.join(sorted(duplicates))}")
    return cases


async def capture_agent_trace(graph_app: Any, case: AgentEvalCase) -> AgentTrace:
    """执行真实 LangGraph，并将 updates 流归并为可评分的执行轨迹。"""
    final_state = initial_state(case.query)
    node_names: list[str] = []
    started = time.perf_counter()

    execution_error = ""
    queries = [*case.prior_turns, case.query]
    config = run_config(
        f"agent-eval-{case.case_id}",
        run_name="fin-agent-agent-eval",
        tags=["agent-eval", case.category],
        metadata={"case_id": case.case_id, "category": case.category},
    )
    with llm_budget_scope():
        try:
            for index, query in enumerate(queries):
                current_state = initial_state(query)
                async for event in _astream_updates(graph_app, current_state, config):
                    for node_name, node_output in _node_updates(event):
                        if index == len(queries) - 1:
                            node_names.append(node_name)
                            if isinstance(node_output, dict):
                                merge_node_output(final_state, node_output)
        except Exception as error:
            execution_error = f"{type(error).__name__}: {error}"
        llm_usage = current_llm_usage()

    plan = final_state.get("plan")
    plan_payload = plan.model_dump() if hasattr(plan, "model_dump") else plan or {}
    stale_data_count, freshness_observed_count = _scan_freshness(
        final_state.get("data_results", {})
    )
    return AgentTrace(
        case_id=case.case_id,
        query=case.query,
        trace_id=str(final_state.get("trace_id", "")),
        plan=plan_payload,
        node_names=node_names,
        tool_calls=list(final_state.get("tool_calls", [])),
        tool_errors=list(final_state.get("tool_errors", [])),
        refine_count=int(final_state.get("refine_count", 0)),
        refinement_tool_call_count=sum(
            1
            for call in final_state.get("tool_calls", [])
            if isinstance(call, dict) and call.get("node") == "refine_retrieval"
        ),
        refinement_events=list(final_state.get("refinement_events", [])),
        recovery_events=list(final_state.get("recovery_events", [])),
        llm_usage=llm_usage,
        stale_data_count=stale_data_count,
        freshness_observed_count=freshness_observed_count,
        execution_error=execution_error,
        turn_count=len(queries),
        report_chars=len(final_state.get("report", "")),
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
    )


async def run_agent_eval(
    cases: list[AgentEvalCase],
    graph_app: Any,
    *,
    metadata: AgentEvalRunMetadata | None = None,
) -> AgentEvalReport:
    """顺序运行评测集；真实 LLM 场景避免无节制并发放大成本。"""
    results: list[AgentEvalCaseResult] = []
    for case in cases:
        trace = await capture_agent_trace(graph_app, case)
        results.append(evaluate_agent_trace(case, trace))
    return _build_report(results, metadata=metadata)


def evaluate_agent_trace(case: AgentEvalCase, trace: AgentTrace) -> AgentEvalCaseResult:
    """以确定性规则对单次执行轨迹分层打分。"""
    expected = case.expected
    failures: list[str] = []
    plan = trace.plan
    agents = {
        str(task.get("agent", ""))
        for task in plan.get("sub_tasks", [])
        if isinstance(task, dict)
    }
    nodes = set(trace.node_names)
    tool_names = {str(call.get("tool_name", "")) for call in trace.tool_calls}

    planner_checks = [
        _matches_text(plan.get("intent", ""), expected.intent_contains, "Planner intent", failures),
        _matches_value(plan.get("complexity"), expected.complexity, "Planner complexity", failures),
        _contains_required(agents, expected.required_agents, "Planner agent", failures),
        _contains_forbidden(agents, expected.forbidden_agents, "Planner agent", failures),
    ]
    trajectory_checks = [
        _contains_required(nodes, expected.required_nodes, "执行节点", failures),
        _contains_forbidden(nodes, expected.forbidden_nodes, "执行节点", failures),
        _matches_allowed_trajectory(trace.node_names, expected.allowed_trajectories, failures),
    ]
    tool_checks = [
        _contains_required(tool_names, expected.required_tools, "工具", failures),
        _contains_forbidden(tool_names, expected.forbidden_tools, "工具", failures),
        _within_limit(len(trace.tool_calls), expected.max_tool_calls, "工具调用次数", failures),
    ]
    argument_applicable = bool(expected.tool_arguments)
    argument_passed = (
        all(
            _has_matching_tool_call(trace.tool_calls, item, failures)
            for item in expected.tool_arguments
        )
        if argument_applicable
        else None
    )
    recovery_passed = _matches_recovery_strategies(trace, expected, failures)
    budget_applicable = _has_budget_expectation(expected)
    budget_observed = _has_required_budget_observation(trace, expected)
    budget_passed = (
        _matches_budget(trace, expected, failures)
        if budget_applicable and budget_observed
        else None
    )
    if budget_applicable and not budget_observed:
        failures.append("预算不可评测: 模型未返回 Token 用量，不能把 0 当作真实消耗")
    freshness_applicable = expected.expect_stale_data is not None
    freshness_observed = trace.freshness_observed_count > 0
    freshness_passed = (
        _matches_stale_data(trace, expected.expect_stale_data, failures)
        if freshness_applicable and freshness_observed
        else None
    )
    if freshness_applicable and not freshness_observed:
        failures.append("数据时效不可评测: 缺少完整 provenance，不能把缺失当作新鲜")
    reliability_passed = _matches_execution_health(
        trace, expected.expect_tool_errors, failures
    )
    planner_passed = all(planner_checks)
    trajectory_passed = all(trajectory_checks)
    tool_selection_passed = all(tool_checks)
    passed = all(
        [
            planner_passed,
            trajectory_passed,
            tool_selection_passed,
            recovery_passed,
            reliability_passed,
            argument_passed is not False,
            not budget_applicable or budget_passed is True,
            not freshness_applicable or freshness_passed is True,
        ]
    )
    return AgentEvalCaseResult(
        case_id=case.case_id,
        category=case.category,
        planner_passed=planner_passed,
        trajectory_passed=trajectory_passed,
        tool_selection_passed=tool_selection_passed,
        tool_argument_applicable=argument_applicable,
        tool_argument_passed=argument_passed,
        recovery_passed=recovery_passed,
        budget_applicable=budget_applicable,
        budget_observed=budget_observed,
        budget_passed=budget_passed,
        freshness_applicable=freshness_applicable,
        freshness_observed=freshness_observed,
        freshness_passed=freshness_passed,
        reliability_passed=reliability_passed,
        passed=passed,
        failures=failures,
        trace=trace,
    )


def _build_report(
    results: list[AgentEvalCaseResult], *, metadata: AgentEvalRunMetadata | None = None
) -> AgentEvalReport:
    """聚合总分和类别分，空集返回零值而非除零。"""
    count = len(results)
    tool_argument_results = [item for item in results if item.tool_argument_applicable]
    budget_results = [item for item in results if item.budget_applicable]
    freshness_results = [item for item in results if item.freshness_applicable]
    return AgentEvalReport(
        num_cases=count,
        planner_accuracy=_ratio(item.planner_passed for item in results),
        trajectory_accuracy=_ratio(item.trajectory_passed for item in results),
        tool_selection_accuracy=_ratio(item.tool_selection_passed for item in results),
        tool_argument_accuracy=(
            _ratio(item.tool_argument_passed is True for item in tool_argument_results)
            if tool_argument_results
            else None
        ),
        recovery_accuracy=_ratio(item.recovery_passed for item in results),
        budget_accuracy=(
            _ratio(item.budget_passed is True for item in budget_results)
            if budget_results
            else None
        ),
        freshness_accuracy=(
            _ratio(item.freshness_passed is True for item in freshness_results)
            if freshness_results
            else None
        ),
        reliability_accuracy=_ratio(item.reliability_passed for item in results),
        overall_pass_rate=_ratio(item.passed for item in results),
        metadata=metadata,
        refinement_summary=_build_refinement_summary(results),
        per_category=_aggregate_by_category(results),
        cases=results,
    )


def _build_refinement_summary(results: list[AgentEvalCaseResult]) -> RefinementRuntimeSummary:
    """从真实图的最终状态聚合补召回轨迹，避免从报告文本猜测是否触发。"""
    eligible = [item.trace for item in results if "retrieval" in item.trace.node_names]
    triggered = [
        trace
        for trace in eligible
        if trace.refine_count > 0 or "refine_retrieval" in trace.node_names
    ]
    tool_calls = sum(trace.refinement_tool_call_count for trace in triggered)
    usage_observed = [
        trace
        for trace in triggered
        if bool(trace.llm_usage.get("usage_observed", False))
    ]
    cost_complete = len(usage_observed) == len(triggered)
    total_cost = (
        sum(float(trace.llm_usage.get("estimated_cost", 0.0)) for trace in triggered)
        if triggered and cost_complete
        else None
    )
    admission_reasons = Counter(
        str(reason)
        for trace in triggered
        for event in trace.refinement_events
        if isinstance(event, dict)
        for reason in event.get("admission_reasons", [])
    )
    stop_reasons = Counter(
        str(event.get("stop_reason", "unknown"))
        for trace in triggered
        for event in trace.refinement_events
        if isinstance(event, dict)
    )
    return RefinementRuntimeSummary(
        eligible_case_count=len(eligible),
        triggered_case_count=len(triggered),
        trigger_rate=len(triggered) / len(eligible) if eligible else None,
        total_refinement_tool_calls=tool_calls,
        average_refinement_tool_calls_per_trigger=(
            tool_calls / len(triggered) if triggered else None
        ),
        p95_end_to_end_duration_ms_for_triggered=(
            percentile([trace.duration_ms for trace in triggered], 0.95) if triggered else None
        ),
        usage_observed_triggered_case_count=len(usage_observed),
        total_estimated_cost_for_triggered_requests=total_cost,
        average_estimated_cost_for_triggered_request=(
            total_cost / len(triggered) if total_cost is not None else None
        ),
        admission_reason_counts=dict(sorted(admission_reasons.items())),
        stop_reason_counts=dict(sorted(stop_reasons.items())),
    )


def _node_updates(event: Any) -> list[tuple[str, Any]]:
    """兼容 LangGraph 默认 updates 流和测试替身的单节点事件。"""
    if not isinstance(event, dict):
        return []
    return [(str(node_name), output) for node_name, output in event.items()]


async def _astream_updates(graph_app: Any, state: dict[str, Any], config: dict[str, Any]):
    """兼容 LangGraph 与不接收 config 的离线测试替身。"""
    parameters = inspect.signature(graph_app.astream).parameters
    if "config" in parameters:
        async for event in graph_app.astream(state, config=config):
            yield event
        return
    async for event in graph_app.astream(state):
        yield event


def _matches_text(value: Any, expected: str, label: str, failures: list[str]) -> bool:
    if not expected:
        return True
    if expected in str(value):
        return True
    failures.append(f"{label} 不包含期望片段: {expected}")
    return False


def _matches_value(value: Any, expected: Any, label: str, failures: list[str]) -> bool:
    if expected is None:
        return True
    if value == expected:
        return True
    failures.append(f"{label} 不匹配: 期望 {expected}，实际 {value}")
    return False


def _contains_required(
    actual: set[str], required: list[str], label: str, failures: list[str]
) -> bool:
    missing = set(required) - actual
    if not missing:
        return True
    failures.append(f"{label} 缺失: {', '.join(sorted(missing))}")
    return False


def _contains_forbidden(
    actual: set[str], forbidden: list[str], label: str, failures: list[str]
) -> bool:
    present = set(forbidden) & actual
    if not present:
        return True
    failures.append(f"{label} 不应出现: {', '.join(sorted(present))}")
    return False


def _within_limit(value: int, maximum: int | None, label: str, failures: list[str]) -> bool:
    if maximum is None or value <= maximum:
        return True
    failures.append(f"{label} 超限: {value} > {maximum}")
    return False


def _matches_allowed_trajectory(
    actual: list[str],
    allowed: list[AllowedTrajectory],
    failures: list[str],
) -> bool:
    if not allowed:
        return True
    for expected in allowed:
        if expected.match_mode == "strict" and actual == expected.nodes:
            return True
        if expected.match_mode == "subsequence" and _is_subsequence(expected.nodes, actual):
            return True
        if expected.match_mode == "unordered" and set(actual) == set(expected.nodes):
            return True
    expected_text = " / ".join(
        f"{item.match_mode}:{'→'.join(item.nodes)}" for item in allowed
    )
    failures.append(f"执行轨迹不在允许集合中: 实际 {'→'.join(actual)}；允许 {expected_text}")
    return False


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    """判断 expected 是否保持顺序地出现在 actual 中。"""
    iterator = iter(actual)
    return all(any(node == target for node in iterator) for target in expected)


def _matches_recovery_strategies(
    trace: AgentTrace,
    expected: ExpectedAgentBehavior,
    failures: list[str],
) -> bool:
    strategies = {
        str(item.get("strategy", ""))
        for item in trace.recovery_events
        if isinstance(item, dict)
    }
    return _contains_required(
        strategies, expected.required_recovery_strategies, "恢复策略", failures
    ) and _contains_forbidden(
        strategies, expected.forbidden_recovery_strategies, "恢复策略", failures
    )


def _has_budget_expectation(expected: ExpectedAgentBehavior) -> bool:
    return any(
        value is not None
        for value in (
            expected.max_llm_calls,
            expected.max_total_tokens,
            expected.max_estimated_cost,
            expected.max_duration_ms,
        )
    )


def _has_required_budget_observation(trace: AgentTrace, expected: ExpectedAgentBehavior) -> bool:
    """仅 token/成本断言依赖供应商 usage；调用次数和耗时可独立判定。"""
    needs_usage = expected.max_total_tokens is not None or expected.max_estimated_cost is not None
    return not needs_usage or bool(trace.llm_usage.get("usage_observed", False))


def _matches_budget(
    trace: AgentTrace,
    expected: ExpectedAgentBehavior,
    failures: list[str],
) -> bool:
    checks = [
        _within_limit(
            int(trace.llm_usage.get("calls", 0)), expected.max_llm_calls, "LLM 调用次数", failures
        ),
        _within_limit(
            int(trace.llm_usage.get("total_tokens", 0)),
            expected.max_total_tokens,
            "LLM token 数",
            failures,
        ),
        _within_float_limit(
            float(trace.llm_usage.get("estimated_cost", 0.0)),
            expected.max_estimated_cost,
            "LLM 估算成本",
            failures,
        ),
        _within_float_limit(
            trace.duration_ms,
            expected.max_duration_ms,
            "端到端耗时(ms)",
            failures,
        ),
    ]
    return all(checks)


def _within_float_limit(
    value: float,
    maximum: float | None,
    label: str,
    failures: list[str],
) -> bool:
    if maximum is None or value <= maximum:
        return True
    failures.append(f"{label} 超限: {value:.4f} > {maximum:.4f}")
    return False


def _has_matching_tool_call(
    tool_calls: list[dict[str, Any]],
    expected: ToolArgumentExpectation,
    failures: list[str],
) -> bool:
    for call in tool_calls:
        if call.get("tool_name") != expected.tool_name:
            continue
        arguments = call.get("arguments", {})
        if isinstance(arguments, dict) and all(
            arguments.get(key) == value for key, value in expected.arguments.items()
        ):
            return True
    failures.append(f"工具参数不匹配: {expected.tool_name} 需要 {expected.arguments}")
    return False


def _matches_execution_health(
    trace: AgentTrace,
    expected_tool_errors: bool,
    failures: list[str],
) -> bool:
    if trace.execution_error:
        failures.append(f"图执行异常: {trace.execution_error}")
        return False
    actual = bool(trace.tool_errors)
    expected = expected_tool_errors
    if actual == expected:
        return True
    label = "出现" if actual else "未出现"
    failures.append(f"工具错误状态不匹配: 实际{label}工具错误")
    return False


def _matches_stale_data(
    trace: AgentTrace,
    expected_stale: bool | None,
    failures: list[str],
) -> bool:
    """按 ChinaMoney provenance 的 is_stale 标记校验数据时效，避免只看回答文案。"""
    if expected_stale is None:
        return True
    actual_stale = trace.stale_data_count > 0
    if actual_stale == expected_stale:
        return True
    expected_label = "存在" if expected_stale else "不存在"
    actual_label = "存在" if actual_stale else "不存在"
    failures.append(f"过期数据状态不匹配: 期望{expected_label}，实际{actual_label}")
    return False


def _scan_freshness(value: Any) -> tuple[int, int]:
    """扫描完整数据 provenance，缺字段的 is_stale 不能被用作时效证据。"""
    if isinstance(value, dict):
        is_provenance = {"source_url", "data_time", "fetched_at", "is_stale"} <= set(value)
        own_stale = 1 if is_provenance and value["is_stale"] is True else 0
        own_observed = 1 if is_provenance else 0
        children = [_scan_freshness(item) for item in value.values()]
        return own_stale + sum(item[0] for item in children), own_observed + sum(
            item[1] for item in children
        )
    if isinstance(value, list):
        children = [_scan_freshness(item) for item in value]
        return sum(item[0] for item in children), sum(item[1] for item in children)
    return 0, 0


def build_agent_eval_metadata(dataset_path: Path | None = None) -> AgentEvalRunMetadata:
    """生成与本次运行绑定的模型、提示词和数据集指纹。"""
    from src.graph.nodes import (
        ANALYSIS_SYSTEM_PROMPT,
        PLANNER_SYSTEM_PROMPT,
        QUICK_ANSWER_SYSTEM_PROMPT,
    )

    path = (dataset_path or DEFAULT_AGENT_EVAL_PATH).resolve()
    try:
        display_path = str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(path)
    prompt_text = "\n".join(
        (PLANNER_SYSTEM_PROMPT, ANALYSIS_SYSTEM_PROMPT, QUICK_ANSWER_SYSTEM_PROMPT)
    )
    return AgentEvalRunMetadata(
        dataset_path=display_path,
        git_sha=_git_sha(),
        dataset_sha256=sha256(path.read_bytes()).hexdigest(),
        prompt_sha256=sha256(prompt_text.encode("utf-8")).hexdigest(),
        models={
            "default": settings.llm_model,
            "planner": settings.planner_model or settings.llm_model,
            "analysis": settings.analysis_model or settings.llm_model,
        },
    )


def _git_sha() -> str:
    """尽力记录代码版本；源码归档或没有 git 时使用 unknown，不阻断评测。"""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def compare_agent_eval_baseline(
    report: AgentEvalReport,
    baseline: AgentEvalReport,
    *,
    baseline_path: Path,
) -> AgentEvalReport:
    """把基线与当前结果逐例比对，重点暴露由通过变失败的回归。"""
    current_by_id = {item.case_id: item for item in report.cases}
    baseline_by_id = {item.case_id: item for item in baseline.cases}
    matched_ids = sorted(set(current_by_id) & set(baseline_by_id))
    regressions = [
        case_id
        for case_id in matched_ids
        if baseline_by_id[case_id].passed and not current_by_id[case_id].passed
    ]
    recoveries = [
        case_id
        for case_id in matched_ids
        if not baseline_by_id[case_id].passed and current_by_id[case_id].passed
    ]
    changed_failure_cases = [
        case_id
        for case_id in matched_ids
        if not baseline_by_id[case_id].passed
        and not current_by_id[case_id].passed
        and baseline_by_id[case_id].failures != current_by_id[case_id].failures
    ]
    baseline_hash = baseline.metadata.dataset_sha256 if baseline.metadata else ""
    current_hash = report.metadata.dataset_sha256 if report.metadata else ""
    comparison = AgentEvalBaselineComparison(
        baseline_path=str(baseline_path),
        baseline_dataset_sha256=baseline_hash,
        dataset_matches=bool(baseline_hash and current_hash and baseline_hash == current_hash),
        matched_case_count=len(matched_ids),
        new_case_ids=sorted(set(current_by_id) - set(baseline_by_id)),
        removed_case_ids=sorted(set(baseline_by_id) - set(current_by_id)),
        regressions=regressions,
        recoveries=recoveries,
        changed_failure_cases=changed_failure_cases,
        metric_deltas=_metric_deltas(report, baseline),
    )
    return report.model_copy(update={"baseline_comparison": comparison})


def load_agent_eval_report(path: Path) -> AgentEvalReport:
    """加载一份已归档的 Agent 评测报告作为回归基线。"""
    return AgentEvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def _metric_deltas(
    current: AgentEvalReport, baseline: AgentEvalReport
) -> dict[str, float | None]:
    names = (
        "planner_accuracy",
        "trajectory_accuracy",
        "tool_selection_accuracy",
        "tool_argument_accuracy",
        "recovery_accuracy",
        "budget_accuracy",
        "freshness_accuracy",
        "reliability_accuracy",
        "overall_pass_rate",
    )
    return {
        name: (
            round(float(getattr(current, name)) - float(getattr(baseline, name)), 4)
            if getattr(current, name) is not None and getattr(baseline, name) is not None
            else None
        )
        for name in names
    }


def _aggregate_by_category(results: list[AgentEvalCaseResult]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[AgentEvalCaseResult]] = {}
    for result in results:
        grouped.setdefault(result.category, []).append(result)
    return {
        category: {
            "cases": float(len(items)),
            "planner_accuracy": _ratio(item.planner_passed for item in items),
            "trajectory_accuracy": _ratio(item.trajectory_passed for item in items),
            "tool_selection_accuracy": _ratio(item.tool_selection_passed for item in items),
            "recovery_accuracy": _ratio(item.recovery_passed for item in items),
            "overall_pass_rate": _ratio(item.passed for item in items),
        }
        for category, items in grouped.items()
    }


def _ratio(values: Any) -> float:
    collected = list(values)
    return round(sum(bool(value) for value in collected) / len(collected), 4) if collected else 0.0


def _duplicates(values: Any) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates
