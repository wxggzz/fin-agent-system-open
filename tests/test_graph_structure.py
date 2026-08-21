"""测试 LangGraph 图结构 — 验证节点和边的连接正确"""

from src.graph.builder import build_graph, create_app
from src.graph.plan_compiler import compile_plan
from src.models.schemas import PlannerProposal, PlannerSubTask
from src.models.state import AgentState


def test_graph_has_required_nodes():
    """验证图包含必要节点"""
    graph = build_graph()
    node_names = set(graph.nodes.keys())
    assert "planner" in node_names, "缺少 planner 节点"
    assert "retrieval" in node_names, "缺少 retrieval 节点"
    assert "data" in node_names, "缺少 data 节点"
    assert "analysis" in node_names, "缺少 analysis 节点"
    assert "refine_retrieval" in node_names, "缺少 refine_retrieval 节点"


def test_graph_compiles():
    """验证图能正常编译"""
    app = create_app()
    assert app is not None


def test_route_out_of_scope():
    """验证超出范围的查询路由到 quick_answer（低延迟分流，不走金融分析链路）"""
    from src.graph.builder import route_after_planner

    state: AgentState = {
        "query": "今天天气怎么样",
        "messages": [],
        "plan": compile_plan(
            PlannerProposal(intent="非金融问题", complexity="out_of_scope", sub_tasks=[]),
            "今天天气怎么样",
        ),
        "retrieved_docs": [],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }
    assert route_after_planner(state) == "quick_answer"


def test_route_normal_query():
    """验证正常查询路由到 analysis"""
    from src.graph.builder import route_after_planner

    state: AgentState = {
        "query": "DR007利率走势",
        "messages": [],
        "plan": compile_plan(
            PlannerProposal(
                intent="分析DR007利率走势",
                complexity="moderate",
                sub_tasks=[PlannerSubTask(agent="data", task_description="查询DR007数据")],
            ),
            "DR007利率走势",
        ),
        "retrieved_docs": [],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }
    assert route_after_planner(state) == ["data"]


def test_route_retrieval_and_data_parallel():
    """验证检索和数据任务可以并行路由"""
    from src.graph.builder import route_after_planner

    state: AgentState = {
        "query": "近期DR007走势并结合政策",
        "messages": [],
        "plan": compile_plan(
            PlannerProposal(
                intent="分析资金利率和政策影响",
                complexity="complex",
                sub_tasks=[
                    PlannerSubTask(agent="retrieval", task_description="检索政策研报"),
                    PlannerSubTask(agent="data", task_description="查询DR007数据"),
                ],
            ),
            "近期DR007走势并结合政策",
        ),
        "retrieved_docs": [],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }
    assert route_after_planner(state) == ["retrieval", "data"]


def test_route_after_retrieval_refines_when_evidence_is_insufficient():
    """验证 retrieval 后证据不足时进入单分支渐进召回（前置到 analysis 之前）。"""
    from src.graph.builder import route_after_retrieval

    state: AgentState = {
        "query": "近期DR007走势",
        "messages": [],
        "plan": compile_plan(
            PlannerProposal(
                intent="分析DR007走势",
                complexity="moderate",
                sub_tasks=[PlannerSubTask(agent="retrieval", task_description="检索DR007研报")],
                key_entities=["DR007"],
            ),
            "近期DR007走势",
        ),
        "retrieved_docs": [{"doc_id": "doc-1"}],
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }

    assert route_after_retrieval(state) == "refine_retrieval"


def test_route_after_retrieval_skips_refine_when_budget_is_used():
    """验证渐进召回达到硬上限后直接进入分析、不再补召回。"""
    from src.graph.builder import route_after_retrieval

    state: AgentState = {
        "query": "近期DR007走势",
        "messages": [],
        "plan": compile_plan(
            PlannerProposal(
                intent="分析DR007走势",
                complexity="moderate",
                sub_tasks=[PlannerSubTask(agent="retrieval", task_description="检索DR007研报")],
                key_entities=["DR007"],
            ),
            "近期DR007走势",
        ),
        "retrieved_docs": [{"doc_id": "doc-1"}],
        "refine_count": 1,
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }

    assert route_after_retrieval(state) == "analysis"
