"""类生产测试环境集成验证。

运行前需要先启动 ES、Redis、Postgres、API 和 worker，并显式设置
RUN_INTEGRATION_TESTS=1；默认跳过，保证离线单测不依赖 Docker 或公网。
"""

from __future__ import annotations

import os

import httpx
import pytest
import redis.asyncio as redis

from src.config.settings import settings

pytestmark = pytest.mark.integration


def _require_test_environment() -> None:
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("需要 RUN_INTEGRATION_TESTS=1 的真实测试环境")
    required = {
        "REDIS_URL": settings.redis_url,
        "CHECKPOINT_POSTGRES_URL": settings.checkpoint_postgres_url,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        pytest.skip("缺少测试环境配置：" + ", ".join(missing))


@pytest.mark.asyncio
async def test_test_environment_dependencies_and_api():
    """真实依赖与 API 就绪探针应一致，且 ES 索引中必须已有可检索语料。"""
    _require_test_environment()
    base_url = os.getenv("TEST_API_URL", "http://127.0.0.1:8000").rstrip("/")

    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        assert (await client.get("/health/live")).status_code == 200
        ready = await client.get("/health/ready")
        assert ready.status_code == 200, ready.text
        assert ready.json()["status"] == "ready"

    from elasticsearch import AsyncElasticsearch
    from psycopg import AsyncConnection

    es = AsyncElasticsearch(hosts=[settings.es_url])
    try:
        assert await es.ping()
        count = await es.count(index=settings.es_index)
        assert int(count["count"]) > 0, "请先向 ES 建入样例或脱敏研报索引"
    finally:
        await es.close()

    redis_client = redis.from_url(settings.redis_url)
    try:
        assert await redis_client.ping()
    finally:
        await redis_client.aclose()

    async with await AsyncConnection.connect(settings.checkpoint_postgres_url) as connection:
        async with connection.cursor() as cursor:
            await cursor.execute("SELECT to_regclass('public.checkpoint_migrations')")
            assert await cursor.fetchone() == ("checkpoint_migrations",)
