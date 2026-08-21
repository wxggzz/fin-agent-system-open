"""追加式 Execution Event Ledger。

这是轻量运行时账本，不替代 OpenTelemetry trace 或安全审计日志：它只记录工具执行状态机中
可验证的关键事实。所有事件只允许插入，调用方不能更新既有记录。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol
from uuid import uuid4

EventType = Literal[
    "execution_created",
    "tool_started",
    "tool_succeeded",
    "tool_failed",
    "tool_rejected",
    "invariant_violated",
]


@dataclass(frozen=True)
class ExecutionEvent:
    """不可变的运行时事件；sequence 由 EventStore 按 execution_id 原子递增。"""

    event_id: str
    execution_id: str
    sequence: int
    event_type: EventType
    tool_name: str
    timestamp: str
    metadata: dict[str, Any]


class EventStore(Protocol):
    """追加式账本最小接口。"""

    async def append(
        self,
        execution_id: str,
        event_type: EventType,
        *,
        tool_name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionEvent:
        """追加事件并分配严格递增的 sequence。"""

    async def ensure_execution_created(self, execution_id: str) -> ExecutionEvent | None:
        """若该执行尚无事件则原子追加 execution_created；已有时不覆盖或重复写入。"""

    async def list_events(self, execution_id: str) -> list[ExecutionEvent]:
        """按 sequence 返回完整执行时间线。"""


class InMemoryEventStore:
    """测试和单进程演示使用的追加式内存账本。"""

    def __init__(self) -> None:
        self._events: dict[str, list[ExecutionEvent]] = {}
        self._lock = asyncio.Lock()

    async def append(
        self,
        execution_id: str,
        event_type: EventType,
        *,
        tool_name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionEvent:
        async with self._lock:
            events = self._events.setdefault(execution_id, [])
            event = _new_event(
                execution_id,
                sequence=len(events) + 1,
                event_type=event_type,
                tool_name=tool_name,
                metadata=metadata,
            )
            events.append(event)
            return event

    async def ensure_execution_created(self, execution_id: str) -> ExecutionEvent | None:
        async with self._lock:
            events = self._events.setdefault(execution_id, [])
            if events:
                return None
            event = _new_event(
                execution_id,
                sequence=1,
                event_type="execution_created",
                tool_name="",
                metadata={},
            )
            events.append(event)
            return event

    async def list_events(self, execution_id: str) -> list[ExecutionEvent]:
        async with self._lock:
            return list(self._events.get(execution_id, []))


class SQLiteEventStore:
    """本地可复跑的 SQLite 账本，使用唯一约束和短事务保证追加顺序。"""

    def __init__(self, database: str) -> None:
        self.database = database
        self._setup_lock = asyncio.Lock()
        self._ready = False

    async def append(
        self,
        execution_id: str,
        event_type: EventType,
        *,
        tool_name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionEvent:
        await self._ensure_setup()
        return await asyncio.to_thread(
            self._append_sync,
            execution_id,
            event_type,
            tool_name,
            metadata or {},
        )

    async def ensure_execution_created(self, execution_id: str) -> ExecutionEvent | None:
        await self._ensure_setup()
        return await asyncio.to_thread(self._ensure_execution_created_sync, execution_id)

    async def list_events(self, execution_id: str) -> list[ExecutionEvent]:
        await self._ensure_setup()
        return await asyncio.to_thread(self._list_events_sync, execution_id)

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
                CREATE TABLE IF NOT EXISTS agent_runtime_events (
                    event_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    UNIQUE (execution_id, sequence)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_runtime_events_execution_sequence
                ON agent_runtime_events (execution_id, sequence)
                """
            )

    def _append_sync(
        self,
        execution_id: str,
        event_type: EventType,
        tool_name: str,
        metadata: dict[str, Any],
    ) -> ExecutionEvent:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) AS current_sequence "
                    "FROM agent_runtime_events WHERE execution_id = ?",
                    (execution_id,),
                ).fetchone()
                event = _new_event(
                    execution_id,
                    sequence=int(row["current_sequence"]) + 1,
                    event_type=event_type,
                    tool_name=tool_name,
                    metadata=metadata,
                )
                connection.execute(
                    """
                    INSERT INTO agent_runtime_events
                    (event_id, execution_id, sequence, event_type, tool_name, timestamp,
                     metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.execution_id,
                        event.sequence,
                        event.event_type,
                        event.tool_name,
                        event.timestamp,
                        json.dumps(event.metadata, ensure_ascii=False, sort_keys=True),
                    ),
                )
                connection.commit()
                return event
            except Exception:
                connection.rollback()
                raise

    def _ensure_execution_created_sync(self, execution_id: str) -> ExecutionEvent | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT 1 FROM agent_runtime_events WHERE execution_id = ? LIMIT 1",
                    (execution_id,),
                ).fetchone()
                if row is not None:
                    connection.commit()
                    return None
                event = _new_event(
                    execution_id,
                    sequence=1,
                    event_type="execution_created",
                    tool_name="",
                    metadata={},
                )
                connection.execute(
                    """
                    INSERT INTO agent_runtime_events
                    (event_id, execution_id, sequence, event_type, tool_name, timestamp,
                     metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.execution_id,
                        event.sequence,
                        event.event_type,
                        event.tool_name,
                        event.timestamp,
                        json.dumps(event.metadata, ensure_ascii=False, sort_keys=True),
                    ),
                )
                connection.commit()
                return event
            except Exception:
                connection.rollback()
                raise

    def _list_events_sync(self, execution_id: str) -> list[ExecutionEvent]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT event_id, execution_id, sequence, event_type, tool_name, timestamp,
                       metadata_json
                FROM agent_runtime_events WHERE execution_id = ? ORDER BY sequence ASC
                """,
                (execution_id,),
            ).fetchall()
        return [
            ExecutionEvent(
                event_id=str(row["event_id"]),
                execution_id=str(row["execution_id"]),
                sequence=int(row["sequence"]),
                event_type=str(row["event_type"]),
                tool_name=str(row["tool_name"]),
                timestamp=str(row["timestamp"]),
                metadata=json.loads(str(row["metadata_json"])),
            )
            for row in rows
        ]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection


def _new_event(
    execution_id: str,
    *,
    sequence: int,
    event_type: EventType,
    tool_name: str,
    metadata: dict[str, Any] | None,
) -> ExecutionEvent:
    return ExecutionEvent(
        event_id=uuid4().hex,
        execution_id=execution_id,
        sequence=sequence,
        event_type=event_type,
        tool_name=tool_name,
        timestamp=datetime.now(UTC).isoformat(),
        metadata=dict(metadata or {}),
    )
