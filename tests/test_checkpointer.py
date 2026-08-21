"""测试生产 checkpointer 的连接池、迁移锁与资源生命周期（全程离线）。"""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager

import pytest

from src.api import execution
from src.config.settings import settings


class _FakeConnection:
    """记录 advisory lock SQL 的轻量连接替身。"""

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[int, ...]]] = []

    async def execute(self, query: str, params: tuple[int, ...]) -> None:
        self.executed.append((query, params))


class _FakePool:
    """模拟 psycopg_pool 生命周期，不连接真实 Postgres。"""

    instances: list["_FakePool"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.connection_value = _FakeConnection()
        self.open_calls: list[tuple[bool, float]] = []
        self.closed = False
        self.__class__.instances.append(self)

    async def open(self, *, wait: bool, timeout: float) -> None:
        self.open_calls.append((wait, timeout))

    async def close(self) -> None:
        self.closed = True

    @asynccontextmanager
    async def connection(self):
        yield self.connection_value


class _FakeSaver:
    """区分迁移阶段的单连接 saver 与运行阶段的连接池 saver。"""

    instances: list["_FakeSaver"] = []

    def __init__(self, connection) -> None:
        self.connection = connection
        self.setup_called = False
        self.__class__.instances.append(self)

    async def setup(self) -> None:
        self.setup_called = True


@pytest.mark.asyncio
async def test_postgres_checkpointer_uses_pool_and_serializes_migration(monkeypatch):
    """多副本共享库时，应由连接池承载运行时并以 advisory lock 串行首次迁移。"""
    _FakePool.instances.clear()
    _FakeSaver.instances.clear()
    monkeypatch.setattr(settings, "checkpoint_postgres_url", "postgresql://test")
    monkeypatch.setattr(settings, "checkpoint_postgres_pool_min_size", 2)
    monkeypatch.setattr(settings, "checkpoint_postgres_pool_max_size", 6)
    monkeypatch.setattr(settings, "checkpoint_postgres_connect_timeout_seconds", 9.0)
    monkeypatch.setattr(execution, "AsyncConnectionPool", _FakePool)
    monkeypatch.setattr(execution, "AsyncPostgresSaver", _FakeSaver)

    async with AsyncExitStack() as stack:
        checkpointer = await execution.build_checkpointer(stack)
        pool = _FakePool.instances[0]

        assert checkpointer.connection is pool
        assert pool.kwargs["min_size"] == 2
        assert pool.kwargs["max_size"] == 6
        assert pool.open_calls == [(True, 9.0)]
        assert _FakeSaver.instances[0].setup_called is True
        assert pool.connection_value.executed[0][0] == "SELECT pg_advisory_lock(%s)"
        assert pool.connection_value.executed[-1][0] == "SELECT pg_advisory_unlock(%s)"

    assert pool.closed is True
