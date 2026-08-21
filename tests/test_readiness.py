"""测试测试环境存活与就绪探针。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import app as app_module, readiness
from src.api.app import create_api
from src.api.jobs import record_worker_heartbeat, worker_heartbeat_key
from src.config.settings import settings


class _FakeRedis:
    """最小 Redis 替身。"""

    def __init__(self, *, ping_result: bool = True, values: dict[str, str] | None = None):
        self.ping_result = ping_result
        self.values = values or {}
        self.set_calls: list[tuple[str, str, int]] = []

    async def ping(self) -> bool:
        return self.ping_result

    async def get(self, key: str):
        return self.values.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.values[key] = value
        self.set_calls.append((key, value, ex))


class _FakeApp:
    """只提供 readiness 所需 state 的轻量应用替身。"""

    def __init__(self, redis_client=None):
        self.state = SimpleNamespace(redis_client=redis_client)


@pytest.mark.asyncio
async def test_readiness_is_ready_for_local_memory_mode(monkeypatch):
    """本地内存模式只要求 LLM 配置，不要求未启用的外部状态层。"""
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "retriever_backend", "bm25")
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "checkpoint_postgres_url", "")
    monkeypatch.setattr(settings, "checkpoint_db", "")
    monkeypatch.setattr(settings, "require_worker_heartbeat", False)

    report = await readiness.build_readiness_report(_FakeApp())

    assert report["status"] == "ready"
    assert report["failed_checks"] == []
    assert report["checks"]["redis"]["status"] == "skipped"
    assert report["checks"]["worker"]["status"] == "skipped"


@pytest.mark.asyncio
async def test_readiness_fails_when_required_worker_is_missing(monkeypatch):
    """要求 worker 心跳时，不能因为 Redis 可连通就误判整套系统已就绪。"""
    fake_redis = _FakeRedis()
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "retriever_backend", "bm25")
    monkeypatch.setattr(settings, "redis_url", "redis://test")
    monkeypatch.setattr(settings, "checkpoint_postgres_url", "")
    monkeypatch.setattr(settings, "require_worker_heartbeat", True)

    report = await readiness.build_readiness_report(_FakeApp(fake_redis))

    assert report["status"] == "not_ready"
    assert report["checks"]["redis"]["status"] == "ok"
    assert report["checks"]["worker"]["status"] == "failed"
    assert "worker" in report["failed_checks"]


@pytest.mark.asyncio
async def test_worker_heartbeat_writes_ttl(monkeypatch):
    """worker 心跳必须带 TTL，异常退出后才能自动从就绪探针中消失。"""
    fake_redis = _FakeRedis()
    monkeypatch.setattr(settings, "worker_heartbeat_seconds", 3)

    await record_worker_heartbeat(fake_redis)

    assert fake_redis.set_calls
    key, value, ttl = fake_redis.set_calls[0]
    assert key == worker_heartbeat_key()
    assert value.isdigit()
    assert ttl == 10


def test_live_and_ready_endpoints(monkeypatch):
    """live 永远只反映进程存活；ready 按依赖报告决定 HTTP 状态码。"""

    async def ready_report(_app):
        return {"status": "ready", "checks": {}, "failed_checks": []}

    monkeypatch.setattr(app_module, "build_readiness_report", ready_report)
    client = TestClient(create_api())

    assert client.get("/health/live").json() == {"status": "ok"}
    ready_response = client.get("/health/ready")
    assert ready_response.status_code == 200
    assert ready_response.json()["status"] == "ready"


def test_ready_endpoint_returns_503_when_dependency_fails(monkeypatch):
    """依赖不可用时应返回 503，而不是把存活误报为就绪。"""

    async def not_ready_report(_app):
        return {
            "status": "not_ready",
            "checks": {"redis": {"status": "failed", "detail": "Redis 不可用"}},
            "failed_checks": ["redis"],
        }

    monkeypatch.setattr(app_module, "build_readiness_report", not_ready_report)
    client = TestClient(create_api())

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["failed_checks"] == ["redis"]
