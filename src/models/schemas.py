"""Pydantic 数据模型 — Agent 结构化输出的 Schema 定义"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ========== Planner Proposal 与 Execution Plan ==========

TaskAgent = Literal["retrieval", "data", "analysis"]
ToolCapability = Literal["retrieval", "data"]
ExecutionMode = Literal["quick_answer", "analysis"]


class PlannerSubTask(BaseModel):
    """Planner 提出的候选子任务。

    这是模型边界对象，参数保留为原始 JSON；只有通过编译器后才能成为可执行任务。
    """

    model_config = ConfigDict(extra="forbid")

    agent: TaskAgent
    task_description: str = Field(min_length=1, max_length=500)
    params: dict = Field(default_factory=dict)


class PlannerProposal(BaseModel):
    """调度模型输出的候选计划，不能直接用于路由或工具调用。"""

    model_config = ConfigDict(extra="forbid")

    intent: str = Field(..., description="用户意图一句话描述")
    complexity: Literal["simple", "moderate", "complex", "out_of_scope"]
    sub_tasks: list[PlannerSubTask] = Field(default_factory=list)
    time_context: str = Field("", description="提取的时间范围")
    key_entities: list[str] = Field(default_factory=list)


class RetrievalTaskParams(BaseModel):
    """编译后的检索任务参数。"""

    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(default=None, min_length=1, max_length=500)
    doc_type: str | None = Field(default=None, min_length=1, max_length=100)
    date_from: str | None = None
    date_to: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    pool_per_variant: int | None = Field(default=None, ge=1, le=50)

    @model_validator(mode="after")
    def validate_date_range(self) -> "RetrievalTaskParams":
        _validate_date_range(self.date_from, self.date_to)
        if self.pool_per_variant is not None and self.pool_per_variant < self.top_k:
            raise ValueError("pool_per_variant 不能小于 top_k")
        return self


class DataTaskParams(BaseModel):
    """编译后的市场数据任务参数。"""

    model_config = ConfigDict(extra="forbid")

    rate_types: list[str] = Field(default_factory=list)
    fx_pairs: list[str] = Field(default_factory=list)
    shibor_terms: list[str] = Field(default_factory=list)
    fixing_repo_products: list[str] = Field(default_factory=list)
    bond_types: list[str] = Field(default_factory=list)
    macro_indicators: list[str] = Field(default_factory=list)
    start_date: str | None = None
    end_date: str | None = None
    frequency: Literal["daily", "weekly"] = "daily"
    periods: int = Field(default=3, ge=1, le=24)

    @field_validator(
        "rate_types",
        "fx_pairs",
        "shibor_terms",
        "fixing_repo_products",
        "bond_types",
        "macro_indicators",
    )
    @classmethod
    def normalize_values(cls, values: list[str]) -> list[str]:
        """去除空值并按出现顺序去重，防止重复工具调用。"""
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = str(value).strip().upper()
            if normalized and normalized not in seen:
                seen.add(normalized)
                result.append(normalized)
        return result

    @model_validator(mode="after")
    def validate_date_range(self) -> "DataTaskParams":
        _validate_date_range(self.start_date, self.end_date)
        return self


class AnalysisTaskParams(BaseModel):
    """分析任务不接受模型指定的运行时参数。"""

    model_config = ConfigDict(extra="forbid")


TaskParams = RetrievalTaskParams | DataTaskParams | AnalysisTaskParams


class ExecutionTask(BaseModel):
    """通过编译器校验后的单个执行任务。"""

    agent: TaskAgent
    task_description: str
    params: TaskParams

    @model_validator(mode="before")
    @classmethod
    def validate_params_by_agent(cls, value: Any) -> Any:
        """按 Agent 选择唯一参数模型，避免空参数在 Union 中被错误解释。"""
        if not isinstance(value, dict):
            return value
        agent = value.get("agent")
        params = value.get("params", {})
        schemas = {
            "retrieval": RetrievalTaskParams,
            "data": DataTaskParams,
            "analysis": AnalysisTaskParams,
        }
        schema = schemas.get(agent)
        if schema is None:
            return value
        normalized = dict(value)
        normalized["params"] = schema.model_validate(params)
        return normalized

    @model_validator(mode="after")
    def validate_agent_params_match(self) -> "ExecutionTask":
        """防止错误的参数类型绕过编译器进入运行期。"""
        expected = {
            "retrieval": RetrievalTaskParams,
            "data": DataTaskParams,
            "analysis": AnalysisTaskParams,
        }[self.agent]
        if not isinstance(self.params, expected):
            raise ValueError(f"{self.agent} 任务参数类型不匹配")
        return self


class CompileAction(BaseModel):
    """计划编译期间的确定性修复、拒绝或降级记录。"""

    code: str
    message: str


class ExecutionPlan(BaseModel):
    """LangGraph 和工具节点唯一可消费的内部执行计划。"""

    plan_id: str
    schema_version: Literal["execution-plan/v1"] = "execution-plan/v1"
    policy_version: Literal["plan-compiler/v1"] = "plan-compiler/v1"
    source: Literal["planner", "deterministic"]
    intent: str
    complexity: Literal["simple", "moderate", "complex", "out_of_scope"]
    execution_mode: ExecutionMode
    capabilities: list[ToolCapability] = Field(default_factory=list)
    sub_tasks: list[ExecutionTask] = Field(default_factory=list)
    time_context: str = ""
    key_entities: list[str] = Field(default_factory=list)
    proposal_hash: str
    compile_actions: list[CompileAction] = Field(default_factory=list)


def _validate_date_range(start_date: str | None, end_date: str | None) -> None:
    """校验 ISO 日期范围；未填写时交给运行时默认窗口处理。"""
    if start_date is not None:
        _parse_iso_date(start_date, "开始日期")
    if end_date is not None:
        _parse_iso_date(end_date, "结束日期")
    if start_date and end_date and start_date > end_date:
        raise ValueError("开始日期不能晚于结束日期")


def _parse_iso_date(value: str, label: str) -> None:
    """避免参数只像日期、实际无法被下游数据工具解析。"""
    from datetime import date

    try:
        date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{label}必须是 YYYY-MM-DD 格式") from error


# ========== 分析Agent输出 ==========

class KeyDataPoint(BaseModel):
    """关键数据点"""
    metric: str
    value: str
    source: str


class DrivingFactor(BaseModel):
    """驱动因素"""
    factor: str
    category: Literal["policy", "liquidity", "fundamentals", "external"]
    direction: Literal["positive", "negative", "neutral"]
    description: str
    evidence: str


class RiskItem(BaseModel):
    """风险项"""
    risk: str
    probability: Literal["high", "medium", "low"]
    impact: Literal["high", "medium", "low"]


class AnalysisOutput(BaseModel):
    """分析Agent的结构化输出"""
    title: str
    executive_summary: str = Field(..., description="3句话以内的核心结论")
    current_state: dict = Field(default_factory=dict)
    key_data_points: list[KeyDataPoint] = Field(default_factory=list)
    driving_factors: list[DrivingFactor] = Field(default_factory=list)
    outlook: dict = Field(default_factory=dict)
    risks: list[RiskItem] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    data_limitations: list[str] = Field(default_factory=list)
    disclaimer: str = "本分析基于公开数据和AI模型推理，仅供参考，不构成投资建议。"


# ========== 检索Agent输出 ==========

class RetrievalResult(BaseModel):
    """单条检索结果"""
    doc_id: str
    title: str
    source: str
    publish_date: str
    doc_type: str
    relevance_score: float = Field(ge=0, le=1)
    key_excerpt: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalOutput(BaseModel):
    """检索工具的结构化输出"""
    query: str
    total_results: int
    results: list[RetrievalResult]
    confidence: Literal["high", "medium", "low"] = "medium"
    gaps: list[str] = Field(default_factory=list)


# ========== 数据Agent输出 ==========

class InterestRatePoint(BaseModel):
    """单日利率数据点"""
    trade_date: str
    rate_value: float
    change: float | None = None


class InterestRateOutput(BaseModel):
    """利率查询工具的结构化输出"""
    rate_type: str
    period: str
    latest_value: float | None
    period_high: float | None
    period_low: float | None
    trend: str
    data: list[InterestRatePoint]


# ========== 工具错误 ==========

class ToolErrorRecord(BaseModel):
    """工具调用失败时写入状态的错误记录"""
    tool_name: str
    error_type: str
    message: str
    recoverable: bool = True
