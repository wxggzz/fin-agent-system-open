"""图执行的共享运行时。

被 FastAPI 入口(`app.py`)与 arq worker(`jobs.py`)同时复用——把 checkpointer 构建、
工具路由 scope、初始状态、结果序列化集中在此，避免二者相互 import 造成循环依赖。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.agents.tool_router import MCPToolRouter
from src.api.schemas import AnalyzeResponse, ResponseSubTask
from src.api.serialization import summarize_analysis, summarize_node_output
from src.config.llm import current_llm_usage, llm_budget_scope
from src.config.settings import settings
from src.graph.nodes import set_tool_router
from src.observability.tracing import get_logger, run_config
from src.runtime.execution_console import (
    ExecutionSnapshot,
    ExecutionSnapshotStore,
    InMemoryExecutionSnapshotStore,
    SQLiteExecutionSnapshotStore,
    build_execution_snapshot,
)
from src.security.classifications import InstructionTrust
from src.security.context_firewall import firewall

_CHECKPOINT_MIGRATION_LOCK_ID = 20720260727
_execution_snapshot_store: ExecutionSnapshotStore | None = None


def get_execution_snapshot_store() -> ExecutionSnapshotStore:
    """获取控制台快照库；与 Tool Runtime Ledger 共用可选 SQLite 文件。"""
    global _execution_snapshot_store
    if _execution_snapshot_store is None:
        _execution_snapshot_store = (
            SQLiteExecutionSnapshotStore(settings.tool_runtime_event_db)
            if settings.tool_runtime_event_db
            else InMemoryExecutionSnapshotStore()
        )
    return _execution_snapshot_store


def reset_execution_snapshot_store() -> None:
    """重置进程级快照库，供测试隔离和应用生命周期重建使用。"""
    global _execution_snapshot_store
    _execution_snapshot_store = None


async def get_execution_snapshot(execution_id: str) -> ExecutionSnapshot | None:
    """按 execution_id 读取脱敏执行快照。"""
    return await get_execution_snapshot_store().get(execution_id)


async def persist_execution_snapshot(
    state: dict[str, Any],
    node_names: list[str],
    *,
    status: str = "completed",
) -> None:
    """尽力归档控制台快照，归档失败不得影响用户主链路。"""
    snapshot = build_execution_snapshot(state, node_names=node_names, status=status)
    if snapshot is None:
        return
    try:
        await get_execution_snapshot_store().create(snapshot)
    except ValueError:
        # 同一 execution_id 的快照保持首次写入，不覆盖历史；重复归档可安全忽略。
        return
    except Exception as error:
        get_logger().warning(
            "Execution Console 快照归档失败", extra={"error": type(error).__name__}
        )


async def build_checkpointer(stack: AsyncExitStack) -> Any:
    """按配置构建对话记忆 checkpointer：Postgres 连接池 → SQLite → MemorySaver。

    Postgres 每个 API/worker 进程持有独立连接池，数据库作为跨副本共享状态层。首次建表
    使用 advisory lock 串行化，避免多个副本同时启动时抢跑 LangGraph migration。异步资源交给
    调用方的 AsyncExitStack（FastAPI lifespan 或 worker on_shutdown）统一关闭。
    """
    if settings.checkpoint_postgres_url:
        pool = AsyncConnectionPool(
            conninfo=settings.checkpoint_postgres_url,
            min_size=settings.checkpoint_postgres_pool_min_size,
            max_size=settings.checkpoint_postgres_pool_max_size,
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        await pool.open(wait=True, timeout=settings.checkpoint_postgres_connect_timeout_seconds)
        stack.push_async_callback(pool.close)
        await _setup_postgres_checkpointer(pool)
        get_logger().info(
            "对话记忆已启用 Postgres 连接池持久化",
            extra={
                "pool_min_size": settings.checkpoint_postgres_pool_min_size,
                "pool_max_size": settings.checkpoint_postgres_pool_max_size,
            },
        )
        return AsyncPostgresSaver(pool)
    if settings.checkpoint_db:
        checkpointer = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(settings.checkpoint_db)
        )
        await checkpointer.setup()
        get_logger().info(
            "对话记忆已启用 SQLite 持久化",
            extra={"checkpoint_db": settings.checkpoint_db},
        )
        return checkpointer
    return MemorySaver()


async def _setup_postgres_checkpointer(pool: AsyncConnectionPool) -> None:
    """在跨副本互斥锁内执行 LangGraph checkpoint schema 初始化/迁移。"""
    async with pool.connection() as connection:
        await connection.execute("SELECT pg_advisory_lock(%s)", (_CHECKPOINT_MIGRATION_LOCK_ID,))
        try:
            await AsyncPostgresSaver(connection).setup()
        finally:
            await connection.execute(
                "SELECT pg_advisory_unlock(%s)", (_CHECKPOINT_MIGRATION_LOCK_ID,)
            )


def initial_state(query: str, require_approval: bool = False) -> dict[str, Any]:
    """构造 LangGraph 初始状态。"""
    # 用户问题先做密钥脱敏，但保留注入文本供 planner 前置护栏识别并拒绝。
    safe_query = firewall.model_text(query, trust=InstructionTrust.UNTRUSTED_USER).value
    return {
        "query": safe_query,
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
        "tool_calls": [],
        "recovery_events": [],
        "llm_usage": {},
        "analysis": "",
        "report": "",
    }


@asynccontextmanager
async def tool_router_scope(transport: str) -> AsyncIterator[None]:
    """按请求设置工具路由器（基于 ContextVar，并发请求间隔离）。"""
    if transport == "mcp":
        async with MCPToolRouter() as router:
            set_tool_router(router)
            try:
                yield
            finally:
                set_tool_router(None)
        return

    set_tool_router(None)
    try:
        yield
    finally:
        set_tool_router(None)


def build_response(
    query: str,
    state: dict[str, Any],
    *,
    session_id: str = "",
) -> AnalyzeResponse:
    """根据最终状态构造分析响应。"""
    plan_payload = model_to_dict(state.get("plan"))
    data_results = state.get("data_results", {})

    return AnalyzeResponse(
        query=str(firewall.user_output(query).value),
        execution_id=str(state.get("trace_id", "")),
        session_id=session_id,
        intent=plan_payload.get("intent", ""),
        complexity=plan_payload.get("complexity", ""),
        sub_tasks=[
            ResponseSubTask(
                agent=task.get("agent", ""),
                task_description=task.get("task_description", ""),
            )
            for task in plan_payload.get("sub_tasks", [])
        ],
        retrieved_doc_count=len(state.get("retrieved_docs", [])),
        data_categories=list(data_results.keys()) if data_results else [],
        tool_errors=state.get("tool_errors", []),
        llm_usage=state.get("llm_usage", {}),
        report=str(firewall.user_output(state.get("report", "")).value),
    )


def model_to_dict(value: Any) -> dict[str, Any]:
    """兼容 Pydantic 对象和普通 dict。"""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


def merge_node_output(state: dict[str, Any], node_output: dict[str, Any]) -> None:
    """把 astream 的节点增量合并成累计状态（messages/tool_errors 追加，其余覆盖）。"""
    for key, value in node_output.items():
        if key in {
            "messages",
            "tool_errors",
            "tool_calls",
            "recovery_events",
            "refinement_events",
        }:
            state.setdefault(key, [])
            state[key].extend(value)
        else:
            state[key] = value


async def stream_graph_events(
    graph_app: Any,
    query: str,
    *,
    session_id: str,
    transport: str = "direct",
    require_approval: bool = False,
    sink: dict[str, Any] | None = None,
    run_name: str = "fin-agent-stream",
    tags: list[str] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """跑图并产出规范化流事件：token / node / timing / done。

    单一事件源：同步 `/analyze/stream` 直发、异步 worker 发布到 Redis 都复用它，前端两条
    路径拿到完全一致的事件语义。传入 `sink` 字典时，迭代结束后可从中取累计的最终状态，
    用于构造完整响应（如 worker 的轮询结果）。
    """
    final_state = sink if sink is not None else {}
    final_state.update(initial_state(query, require_approval))
    node_names: list[str] = []
    config = run_config(
        session_id,
        run_name=run_name,
        tags=tags if tags is not None else ["stream", transport],
        metadata={"query": query, "session_id": session_id},
    )
    try:
        with llm_budget_scope():
            async with tool_router_scope(transport):
                async for mode, chunk in graph_app.astream(
                    initial_state(query, require_approval),
                    config=config,
                    stream_mode=["updates", "custom"],
                ):
                    if mode == "custom":
                        if isinstance(chunk, dict):
                            ctype = chunk.get("type")
                            if ctype in {"analysis_token", "quick_answer_token"}:
                                # Analysis / quick_answer 均逐 token 生成，统一对外为 token 事件。
                                safe_delta = str(firewall.user_output(chunk.get("delta", "")).value)
                                yield {
                                    "event": "token",
                                    "data": {"delta": safe_delta},
                                }
                            elif ctype == "node_timing":
                                yield {
                                    "event": "timing",
                                    "data": {
                                        "node": chunk.get("node", ""),
                                        "ms": chunk.get("ms", 0),
                                    },
                                }
                        continue
                    for node_name, node_output in chunk.items():  # mode == "updates"
                        node_names.append(node_name)
                        merge_node_output(final_state, node_output)
                        yield {
                            "event": "node",
                            "data": summarize_node_output(node_name, node_output),
                        }
            final_state["llm_usage"] = current_llm_usage()
    except Exception as error:
        final_state["llm_usage"] = current_llm_usage()
        final_state.setdefault("tool_errors", []).append(
            {
                "tool_name": "graph",
                "error_type": type(error).__name__,
                "message": "图执行异常，详见安全日志。",
                "recoverable": False,
            }
        )
        await persist_execution_snapshot(final_state, node_names, status="failed")
        raise
    await persist_execution_snapshot(final_state, node_names)
    yield {
        "event": "done",
        "data": {
            "execution_id": str(final_state.get("trace_id", "")),
            "report": str(firewall.user_output(final_state.get("report", "")).value),
            "analysis": summarize_analysis(
                str(firewall.user_output(final_state.get("analysis", "")).value)
            ),
            "llm_usage": final_state.get("llm_usage", {}),
        },
    }
