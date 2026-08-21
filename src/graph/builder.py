"""LangGraph 图构建 — 定义节点和边的连接关系"""

from langgraph.graph import END, START, StateGraph

from src.config.settings import settings
from src.graph.nodes import (
    REFINE_MAX_ROUNDS,
    analysis_node,
    cancelled_node,
    data_node,
    human_review_node,
    planner_node,
    quick_answer_node,
    refine_retrieval_node,
    retrieval_node,
)
from src.models.schemas import ExecutionPlan
from src.models.state import AgentState
from src.observability.tracing import traced
from src.services.rag import decide_refinement


def route_after_planner(state: AgentState) -> list[str] | str:
    """调度节点后的条件路由

    只读取 Plan Compiler 产出的 ExecutionPlan：
    - execution_mode=quick_answer → 轻量回答
    - capabilities 含 retrieval/data → 对应工具节点（可并行）
    - 其余 → analysis

    complexity 仅用于展示和评测，不能绕过编译后的执行策略。
    """
    plan: ExecutionPlan | None = state.get("plan")

    if plan:
        if plan.execution_mode == "quick_answer":
            return "quick_answer"
        next_nodes = [node for node in ("retrieval", "data") if node in plan.capabilities]
        if next_nodes:
            return next_nodes

    return "analysis"


def route_after_review(state: AgentState) -> list[str] | str:
    """人工审核后的路由：被拒绝→cancelled；否则按计划正常路由。"""
    if state.get("approval") == "rejected":
        return "cancelled"
    return route_after_planner(state)


def route_after_retrieval(state: AgentState) -> str:
    """检索节点后的有界渐进召回门控（前置到 analysis 之前）。

    把"证据是否充足"的判断放在昂贵的 analysis 之前：不足且有定向实体时先补检索，
    确保 analysis 只用最终证据跑一次，而不是先跑一遍再发现证据不足重跑。
    """
    plan: ExecutionPlan | None = state.get("plan")

    if not plan:
        return "analysis"
    if settings.refine_mode == "off":
        return "analysis"
    if state.get("refine_count", 0) >= REFINE_MAX_ROUNDS:
        return "analysis"
    decision = decide_refinement(
        query=state["query"],
        plan=plan,
        evidence_pack=state.get("evidence_pack"),
        retrieved_docs=state.get("retrieved_docs", []),
        min_document_count=settings.refine_min_document_count,
        min_average_relevance=settings.refine_min_average_relevance,
        min_source_diversity=settings.refine_min_source_diversity,
        max_queries=settings.refine_max_queries,
    )
    if decision.should_refine:
        return "refine_retrieval"
    return "analysis"


def build_graph() -> StateGraph:
    """构建 LangGraph 状态图

    Phase 3 图：Planner → [Retrieval →(证据不足)→ RefineRetrieval | Data] → Analysis → END
    低延迟分流：out_of_scope / simple 且无工具 → QuickAnswer → END

    渐进召回门控前置到 analysis 之前；analysis 用 defer=True 等所有上游分支
    （含可能更长的 retrieval→refine 链）全部汇合后只执行一次。
    """
    graph = StateGraph(AgentState)

    # 添加节点（用 traced 包装，统一记录耗时、trace_id 与输出摘要）
    graph.add_node("planner", traced("planner", planner_node))
    graph.add_node("human_review", traced("human_review", human_review_node))
    graph.add_node("retrieval", traced("retrieval", retrieval_node))
    graph.add_node("data", traced("data", data_node))
    # defer：等并行的 data 分支与可能更长的 retrieval→refine 分支都汇合后再跑一次
    graph.add_node("analysis", traced("analysis", analysis_node), defer=True)
    graph.add_node("refine_retrieval", traced("refine_retrieval", refine_retrieval_node))
    # 低延迟分流：通用问题 / 简单金融概念的轻量问答节点
    graph.add_node("quick_answer", traced("quick_answer", quick_answer_node))
    graph.add_node("cancelled", traced("cancelled", cancelled_node))

    # 连接边：planner → human_review(可选审批) → [retrieval|data|analysis|cancelled]
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "human_review")
    graph.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "retrieval": "retrieval",
            "data": "data",
            "analysis": "analysis",
            "quick_answer": "quick_answer",
            "cancelled": "cancelled",
        },
    )
    # retrieval 后先做证据充分性门控：不足→定向补召回，再汇入 analysis
    graph.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {
            "refine_retrieval": "refine_retrieval",
            "analysis": "analysis",
        },
    )
    graph.add_edge("refine_retrieval", "analysis")
    graph.add_edge("data", "analysis")
    graph.add_edge("analysis", END)
    graph.add_edge("quick_answer", END)
    graph.add_edge("cancelled", END)

    return graph


def create_app(checkpointer=None):
    """编译图为可执行应用

    传入 checkpointer（如 MemorySaver）即开启跨轮对话记忆（按 thread_id 隔离）；
    默认 None 为无状态单次执行，保持原有行为。
    """
    graph = build_graph()
    return graph.compile(checkpointer=checkpointer)
