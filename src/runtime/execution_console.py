"""Execution Console 的脱敏执行快照存储。

事件账本只记录工具状态机；本模块额外保存一次图执行的计划、节点、证据和结果摘要，
让排障人员可以按 execution_id 查看"为何执行"和"工具执行了什么"，而不保存原始问题、
完整报告或工具原始返回。
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field


class ExecutionSnapshot(BaseModel):
    """单次 Agent 执行的脱敏、不可覆盖控制台快照。"""

    schema_version: str = "execution-console/v1"
    execution_id: str
    status: str
    completed_at: str
    plan: dict[str, Any] = Field(default_factory=dict)
    node_names: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)
    data_categories: list[str] = Field(default_factory=list)
    tool_errors: list[dict[str, Any]] = Field(default_factory=list)
    recovery_events: list[dict[str, Any]] = Field(default_factory=list)
    llm_usage: dict[str, Any] = Field(default_factory=dict)
    report_summary: str = ""


class ExecutionSnapshotStore(Protocol):
    """控制台快照只允许创建和查询，不允许覆盖历史执行。"""

    async def create(self, snapshot: ExecutionSnapshot) -> None:
        """首次创建快照；同 execution_id 已存在时拒绝覆盖。"""

    async def get(self, execution_id: str) -> ExecutionSnapshot | None:
        """按 execution_id 读取已归档快照。"""


class InMemoryExecutionSnapshotStore:
    """单进程演示和测试使用的内存快照库。"""

    def __init__(self) -> None:
        self._snapshots: dict[str, ExecutionSnapshot] = {}
        self._lock = asyncio.Lock()

    async def create(self, snapshot: ExecutionSnapshot) -> None:
        async with self._lock:
            if snapshot.execution_id in self._snapshots:
                raise ValueError(f"执行快照已存在，禁止覆盖：{snapshot.execution_id}")
            self._snapshots[snapshot.execution_id] = snapshot

    async def get(self, execution_id: str) -> ExecutionSnapshot | None:
        async with self._lock:
            return self._snapshots.get(execution_id)


class SQLiteExecutionSnapshotStore:
    """本地测试环境 SQLite 快照库；与 Ledger 可共用同一个数据库文件。"""

    def __init__(self, database: str) -> None:
        self.database = database
        self._setup_lock = asyncio.Lock()
        self._ready = False

    async def create(self, snapshot: ExecutionSnapshot) -> None:
        await self._ensure_setup()
        await asyncio.to_thread(self._create_sync, snapshot)

    async def get(self, execution_id: str) -> ExecutionSnapshot | None:
        await self._ensure_setup()
        return await asyncio.to_thread(self._get_sync, execution_id)

    async def _ensure_setup(self) -> None:
        if self._ready:
            return
        async with self._setup_lock:
            if self._ready:
                return
            await asyncio.to_thread(self._setup_sync)
            self._ready = True

    def _setup_sync(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_execution_snapshots (
                    execution_id TEXT PRIMARY KEY,
                    completed_at TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_execution_snapshots_completed
                ON agent_execution_snapshots (completed_at DESC)
                """
            )

    def _create_sync(self, snapshot: ExecutionSnapshot) -> None:
        with self._connect() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO agent_execution_snapshots
                    (execution_id, completed_at, snapshot_json)
                    VALUES (?, ?, ?)
                    """,
                    (
                        snapshot.execution_id,
                        snapshot.completed_at,
                        snapshot.model_dump_json(ensure_ascii=False),
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(f"执行快照已存在，禁止覆盖：{snapshot.execution_id}") from error

    def _get_sync(self, execution_id: str) -> ExecutionSnapshot | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT snapshot_json FROM agent_execution_snapshots WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        return ExecutionSnapshot.model_validate_json(row["snapshot_json"]) if row else None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        return connection


def build_execution_snapshot(
    state: dict[str, Any],
    *,
    node_names: list[str],
    status: str = "completed",
) -> ExecutionSnapshot | None:
    """将最终 AgentState 投影为控制台安全摘要，避免把原始敏感内容落盘。"""
    execution_id = str(state.get("trace_id", "")).strip()
    if not execution_id:
        return None
    plan = _compact_plan(_model_to_dict(state.get("plan")))
    evidence_pack = state.get("evidence_pack", {})
    data_results = state.get("data_results", {})
    return ExecutionSnapshot(
        execution_id=execution_id,
        status=status,
        completed_at=datetime.now(UTC).isoformat(),
        plan=plan,
        node_names=list(node_names),
        tool_calls=[
            _compact_tool_call(item)
            for item in state.get("tool_calls", [])
            if isinstance(item, dict)
        ],
        evidence=_compact_evidence(evidence_pack),
        data_categories=sorted(data_results) if isinstance(data_results, dict) else [],
        tool_errors=[dict(item) for item in state.get("tool_errors", []) if isinstance(item, dict)],
        recovery_events=[
            dict(item) for item in state.get("recovery_events", []) if isinstance(item, dict)
        ],
        llm_usage=_safe_usage(state.get("llm_usage", {})),
        report_summary=_report_summary(state.get("report", "")),
    )


def _compact_tool_call(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": str(item.get("node", "")),
        "tool_name": str(item.get("tool_name", "")),
        "status": str(item.get("status", "")),
        "runtime_status": str(item.get("runtime_status", "")),
        "execution_id": str(item.get("execution_id", "")),
        "call_id": str(item.get("call_id", "")),
        "duration_ms": item.get("duration_ms"),
        "error_type": str(item.get("error_type", "")),
        "arguments": _safe_arguments(item.get("arguments", {})),
    }


def _compact_evidence(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        "coverage": str(value.get("coverage", "")),
        "gaps": [str(item) for item in value.get("gaps", [])],
        "items": [
            {
                "evidence_id": str(item.get("evidence_id", "")),
                "doc_id": str(item.get("doc_id", "")),
                "title": str(item.get("title", "")),
                "source": str(item.get("source", "")),
                "publish_date": str(item.get("publish_date", "")),
                "support_type": str(item.get("support_type", "")),
            }
            for item in value.get("items", [])
            if isinstance(item, dict)
        ],
    }


def _compact_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """执行计划只保留路由和授权事实；检索 Query 与任务自然语言不进入回放快照。"""
    return {
        "plan_id": str(plan.get("plan_id", "")),
        "schema_version": str(plan.get("schema_version", "")),
        "policy_version": str(plan.get("policy_version", "")),
        "source": str(plan.get("source", "")),
        "intent": str(plan.get("intent", "")),
        "complexity": str(plan.get("complexity", "")),
        "execution_mode": str(plan.get("execution_mode", "")),
        "capabilities": [str(item) for item in plan.get("capabilities", [])],
        "time_context": str(plan.get("time_context", "")),
        "key_entities": [str(item) for item in plan.get("key_entities", [])],
        "compile_actions": [
            {
                "code": str(item.get("code", "")),
                "message": str(item.get("message", "")),
            }
            for item in plan.get("compile_actions", [])
            if isinstance(item, dict)
        ],
        "sub_tasks": [
            {
                "agent": str(item.get("agent", "")),
                "params": _safe_arguments(item.get("params", {})),
            }
            for item in plan.get("sub_tasks", [])
            if isinstance(item, dict)
        ],
    }


def _safe_arguments(value: Any) -> dict[str, Any]:
    """仅保留工具治理所需的结构化参数，主动丢弃 Query、内容与任何凭据字段。"""
    if not isinstance(value, dict):
        return {}
    forbidden = {"query", "text", "content", "prompt", "api_key", "authorization", "token"}
    result: dict[str, Any] = {}
    for key, item in value.items():
        normalized_key = str(key).lower()
        if normalized_key in forbidden or "secret" in normalized_key:
            continue
        if isinstance(item, (str, int, float, bool)) or item is None:
            result[str(key)] = item
        elif isinstance(item, list) and all(
            isinstance(entry, (str, int, float, bool)) for entry in item
        ):
            result[str(key)] = item[:20]
    return result


def _safe_usage(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    allowed = {"prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost", "models"}
    return {key: value[key] for key in allowed if key in value}


def _report_summary(value: Any) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text[:300]


def _model_to_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return dict(value) if isinstance(value, dict) else {}
