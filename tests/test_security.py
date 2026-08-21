"""测试 API 鉴权与限流（均为 opt-in）。"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api.app import create_api
from src.api.security import (
    FixedWindowRateLimiter,
    RedisFixedWindowRateLimiter,
    verify_api_key,
)
from src.config.settings import settings
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory
from tests.test_graph_phase2 import FakeLLM


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


def test_rate_limiter_allows_within_limit_and_blocks_over():
    """同一 client 超过上限即拒绝；不同 client 独立计数。"""
    limiter = FixedWindowRateLimiter(2)
    assert limiter.allow("c1") is True
    assert limiter.allow("c1") is True
    assert limiter.allow("c1") is False
    assert limiter.allow("c2") is True


def test_rate_limiter_disabled_when_limit_zero():
    """limit<=0 时恒放行。"""
    limiter = FixedWindowRateLimiter(0)
    assert all(limiter.allow("c") for _ in range(50))


@pytest.mark.asyncio
async def test_redis_rate_limiter_blocks_across_shared_counter():
    """Redis 限流器用共享计数，超过窗口上限即拒绝。"""
    redis = _FakeRedis()
    limiter = RedisFixedWindowRateLimiter(redis, 2, key_prefix="test")

    assert await limiter.allow("client-a") is True
    assert await limiter.allow("client-a") is True
    assert await limiter.allow("client-a") is False
    assert await limiter.allow("client-b") is True
    assert redis.expire_calls


@pytest.mark.asyncio
async def test_redis_rate_limiter_fail_open_and_fail_closed():
    """Redis 异常时可配置 fail-open 或 fail-closed。"""
    fail_open = RedisFixedWindowRateLimiter(_FailingRedis(), 1, key_prefix="test")
    fail_closed = RedisFixedWindowRateLimiter(
        _FailingRedis(),
        1,
        key_prefix="test",
        fail_open=False,
    )

    assert await fail_open.allow("client") is True
    assert await fail_closed.allow("client") is False


def test_auth_rejects_missing_and_wrong_key(monkeypatch):
    """配置了 api_keys 后，缺失或错误的 key 返回 401（不触图）。"""
    monkeypatch.setattr(settings, "api_keys", "secret-1,secret-2")
    client = TestClient(create_api())

    missing = client.post("/analyze", json={"query": "DR007是什么"})
    assert missing.status_code == 401

    wrong = client.post(
        "/analyze",
        json={"query": "DR007是什么"},
        headers={"X-API-Key": "bad-key"},
    )
    assert wrong.status_code == 401


def test_auth_accepts_valid_key(monkeypatch):
    """带正确 key 时放行。"""
    monkeypatch.setattr(settings, "api_keys", "secret-1")
    set_llm_factory(lambda **_: FakeLLM(_planner_payload()))
    client = TestClient(create_api())

    ok = client.post(
        "/analyze",
        json={"query": "DR007是什么"},
        headers={"X-API-Key": "secret-1"},
    )
    assert ok.status_code == 200


def test_health_open_without_key(monkeypatch):
    """健康检查不受鉴权约束。"""
    monkeypatch.setattr(settings, "api_keys", "secret-1")
    client = TestClient(create_api())
    assert client.get("/health").status_code == 200


def test_rate_limit_returns_429_after_limit(monkeypatch):
    """超过每分钟上限返回 429。"""
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
    set_llm_factory(lambda **_: FakeLLM(_planner_payload()))
    client = TestClient(create_api())

    first = client.post("/analyze", json={"query": "DR007是什么"})
    assert first.status_code == 200
    second = client.post("/analyze", json={"query": "DR007是什么"})
    assert second.status_code == 429


def test_require_auth_without_keys_refuses_startup(monkeypatch):
    """REQUIRE_AUTH=true 但没配 API_KEYS：拒绝启动（fail-fast，而非静默裸奔）。"""
    monkeypatch.setattr(settings, "require_auth", True)
    monkeypatch.setattr(settings, "api_keys", "")
    with pytest.raises(RuntimeError):
        create_api()


def test_require_auth_with_keys_starts_and_enforces(monkeypatch):
    """REQUIRE_AUTH=true 且配了 key：正常启动，缺 key 401、带正确 key 放行。"""
    monkeypatch.setattr(settings, "require_auth", True)
    monkeypatch.setattr(settings, "api_keys", "secret-1")
    set_llm_factory(lambda **_: FakeLLM(_planner_payload()))
    client = TestClient(create_api())

    assert client.post("/analyze", json={"query": "DR007是什么"}).status_code == 401
    ok = client.post(
        "/analyze",
        json={"query": "DR007是什么"},
        headers={"X-API-Key": "secret-1"},
    )
    assert ok.status_code == 200


@pytest.mark.asyncio
async def test_verify_api_key_blocks_defensively_when_required_but_unset(monkeypatch):
    """防御：require_auth=true 但运行期无可用 key 时，鉴权拒绝(503)而非放行。"""
    monkeypatch.setattr(settings, "require_auth", True)
    monkeypatch.setattr(settings, "api_keys", "")
    with pytest.raises(HTTPException) as exc:
        await verify_api_key(None)
    assert exc.value.status_code == 503


def _planner_payload() -> dict:
    """概念题：走 quick_answer，不调工具，测试更轻。"""
    return {
        "intent": "解释概念",
        "complexity": "simple",
        "sub_tasks": [
            {"agent": "analysis", "task_description": "直接解释", "params": {}}
        ],
        "time_context": "2026-05",
        "key_entities": [],
    }


class _FakeRedis:
    """最小 Redis fake：只实现限流器用到的 incr/expire。"""

    def __init__(self):
        self.values: dict[str, int] = {}
        self.expire_calls: list[tuple[str, int]] = []

    async def incr(self, key: str) -> int:
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]

    async def expire(self, key: str, seconds: int) -> None:
        self.expire_calls.append((key, seconds))


class _FailingRedis:
    """模拟 Redis 不可用。"""

    async def incr(self, _key: str) -> int:
        raise RuntimeError("redis down")
