"""测试工具路由器在并发任务间的隔离（set_tool_router 并发安全）。"""

from __future__ import annotations

import asyncio

import pytest

from src.graph.nodes import (
    get_runtime_tool_router,
    reset_runtime_dependencies,
    set_tool_router,
)


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


@pytest.mark.asyncio
async def test_tool_router_isolated_across_concurrent_tasks():
    """两个并发任务各设不同 router，互不干扰（ContextVar 隔离；旧的进程全局会串）。"""
    sentinel_a = object()
    sentinel_b = object()
    results: dict[str, object] = {}

    async def worker(name: str, router: object) -> None:
        set_tool_router(router)  # type: ignore[arg-type]
        await asyncio.sleep(0.01)  # 让出，使两任务交错执行
        results[name] = get_runtime_tool_router()

    await asyncio.gather(worker("a", sentinel_a), worker("b", sentinel_b))

    assert results["a"] is sentinel_a
    assert results["b"] is sentinel_b


@pytest.mark.asyncio
async def test_default_router_is_shared_singleton():
    """未设置覆盖值时返回进程级共享的同一个默认路由器（不每次重建）。"""
    set_tool_router(None)
    first = get_runtime_tool_router()
    second = get_runtime_tool_router()
    assert first is second
