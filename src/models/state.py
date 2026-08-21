"""LangGraph 状态定义 — 图中所有节点共享的状态"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.models.schemas import ExecutionPlan


class AgentState(TypedDict):
    """LangGraph 图的全局状态

    每个节点读取并更新这个状态字典，
    messages 字段使用 add_messages reducer 自动追加消息。
    """
    # 用户原始查询
    query: str

    # 本次图执行的 trace 标识（planner 节点播种，贯穿全程日志）
    trace_id: str

    # 对话历史（LangGraph 内置 reducer，自动追加）
    messages: Annotated[list[BaseMessage], add_messages]

    # Plan Compiler 输出的可执行任务计划（PlannerProposal 不进入图状态）
    plan: ExecutionPlan | None

    # 检索Agent输出的文档（Phase 2 使用）
    retrieved_docs: list[dict]

    # RAG 证据包（M17 使用，保持 retrieved_docs 兼容旧链路）
    evidence_pack: dict

    # 渐进式召回已执行轮数（单分支回环，无需 reducer）
    refine_count: int

    # 补召回门控、查询预算和停止原因，供观测与 Agent 评测按原因归因
    refinement_events: Annotated[list[dict], operator.add]

    # 人工审核(HITL)：是否在执行计划前请人工审批，以及审批结果
    require_approval: bool
    approval: str

    # 数据Agent输出的市场数据（Phase 2 使用）
    data_results: dict

    # 工具调用失败记录，使用 reducer 支持并行节点追加
    tool_errors: Annotated[list[dict], operator.add]

    # 实际工具调用摘要（仅保留工具名、参数、节点和结果状态），供评测与观测使用
    tool_calls: Annotated[list[dict], operator.add]

    # 重试、保底回答等恢复动作摘要，供评测与可观测性使用
    recovery_events: Annotated[list[dict], operator.add]

    # 请求级 LLM 用量与成本估算
    llm_usage: dict

    # 分析Agent输出的最终结果
    analysis: str

    # 最终报告
    report: str

    # 多轮对话历史（每轮一条 {trace_id, query, summary}）
    # 普通通道(LastValue)：由 analysis 节点按 trace_id 去重写入，配合 checkpointer 跨轮持久化
    history: list[dict]
