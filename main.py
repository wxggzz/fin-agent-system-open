"""金融研报多Agent分析系统 — 命令行入口

用法：
    python main.py "帮我分析近期银行间市场利率走势"
    python main.py  # 交互模式
"""

import argparse
import asyncio
import io
import sys
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agents.tool_router import MCPToolRouter
from src.graph.builder import create_app
from src.graph.nodes import set_tool_router
from src.observability.tracing import configure_langsmith, configure_logging, run_config
from src.security.classifications import InstructionTrust
from src.security.context_firewall import firewall

# 修复 Windows 终端中文输出乱码
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")


async def run_query(
    query: str,
    transport: str = "direct",
    app=None,
    thread_id=None,
    require_approval: bool = False,
) -> None:
    """执行单次查询，打印完整流程

    传入 app + thread_id（如交互模式的带记忆图）即复用对话上下文；否则无状态单次执行。
    require_approval 为真时在终端做计划审批（HITL），需要 checkpointer。
    """
    if app is None:
        app = create_app(checkpointer=MemorySaver()) if require_approval else create_app()
    if require_approval and thread_id is None:
        thread_id = uuid4().hex
    config = run_config(
        thread_id,
        run_name="fin-agent-cli",
        tags=["cli", transport],
        metadata={"query": query},
    )

    print(f"\n{'='*60}")
    print(f"查询：{firewall.user_output(query).value}")
    print(f"工具传输：{transport}")
    print(f"{'='*60}\n")

    # 初始状态
    initial_state = {
        # CLI 同样不允许用户凭据进入 LangGraph state/checkpointer。
        "query": firewall.model_text(query, trust=InstructionTrust.UNTRUSTED_USER).value,
        "trace_id": "",
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "evidence_pack": {},
        "refine_count": 0,
        "refinement_events": [],
        "require_approval": require_approval,
        "approval": "",
        "data_results": {},
        "tool_errors": [],
        "analysis": "",
        "report": "",
    }

    async def _execute() -> None:
        if require_approval:
            await _run_with_approval(app, initial_state, config)
        else:
            await _stream_app(app, initial_state, config)

    if transport == "mcp":
        async with MCPToolRouter() as router:
            set_tool_router(router)
            try:
                await _execute()
            finally:
                set_tool_router(None)
    else:
        set_tool_router(None)
        await _execute()


async def _run_with_approval(app, initial_state: dict, config) -> None:
    """带人工审批的执行：图在计划处暂停，终端确认后用 Command(resume) 恢复。"""
    result = await app.ainvoke(initial_state, config=config)
    while isinstance(result, dict) and "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\n--- 待人工审核：执行计划 ---")
        print(f"  意图：{payload.get('intent')}")
        for task in payload.get("sub_tasks", []):
            print(f"    - [{task.get('agent')}] {task.get('task_description')}")
        decision = input("批准执行计划？(approve/reject，回车默认 approve)：").strip() or "approve"
        result = await app.ainvoke(Command(resume=decision), config=config)

    report = result.get("report", "") if isinstance(result, dict) else ""
    print(f"\n{'='*60}")
    print("分析报告：")
    print(f"{'='*60}")
    print(report)


async def _stream_app(app, initial_state: dict, config=None) -> None:
    """流式执行图并逐节点打印。"""
    async for event in app.astream(initial_state, config=config):
        for node_name, node_output in event.items():
            print(f"--- [{node_name}] 完成 ---")

            if node_name == "planner" and node_output.get("plan"):
                plan = node_output["plan"]
                print(f"  意图：{plan.intent}")
                print(f"  复杂度：{plan.complexity}")
                print(f"  子任务数：{len(plan.sub_tasks)}")
                for task in plan.sub_tasks:
                    print(f"    - [{task.agent}] {task.task_description}")
                print()

            if node_name == "retrieval":
                print(f"  检索文档数：{len(node_output.get('retrieved_docs', []))}")
                print()

            if node_name == "data":
                data_results = node_output.get("data_results", {})
                print(f"  数据类别：{', '.join(data_results.keys()) if data_results else '无'}")
                print()

            if node_output.get("tool_errors"):
                print("  工具错误：")
                for error in node_output["tool_errors"]:
                    print(f"    - [{error.get('tool_name')}] {error.get('message')}")
                print()

            if node_name == "analysis" and node_output.get("report"):
                print(f"\n{'='*60}")
                print("分析报告：")
                print(f"{'='*60}")
                print(node_output["report"])


async def interactive_mode(require_approval: bool = False) -> None:
    """交互式对话模式（多轮记忆：同一会话内累积对话历史）"""
    suffix = "，含人工审批" if require_approval else ""
    print(f"金融研报多Agent分析系统 (Phase 3 · 多轮记忆{suffix})")
    print("输入 'quit' 或 'exit' 退出\n")

    app = create_app(checkpointer=MemorySaver())
    thread_id = uuid4().hex
    while True:
        query = input("请输入问题：").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if not query:
            continue
        await run_query(query, app=app, thread_id=thread_id, require_approval=require_approval)
        print()


def main():
    configure_logging()
    configure_langsmith()
    parser = argparse.ArgumentParser(description="金融研报多Agent分析系统")
    parser.add_argument("query", nargs="*", help="用户金融分析问题")
    parser.add_argument(
        "--transport",
        choices=["direct", "mcp"],
        default="direct",
        help="工具调用传输方式：direct 为本地服务层，mcp 为 stdio MCP",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="执行计划前进行人工审批（HITL）",
    )
    args = parser.parse_args()
    query = " ".join(args.query) if args.query else None

    if query:
        asyncio.run(run_query(query, transport=args.transport, require_approval=args.approve))
    else:
        asyncio.run(interactive_mode(require_approval=args.approve))


if __name__ == "__main__":
    main()
