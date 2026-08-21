"""测试环境就绪探针：区分进程存活和依赖可用。"""

from __future__ import annotations

from typing import Any

import redis.asyncio as redis

from src.config.settings import settings


async def build_readiness_report(app: Any) -> dict[str, Any]:
    """检查当前启用的依赖，返回不包含密钥或连接串的就绪报告。"""
    checks = {
        "llm": _check_llm_configuration(),
        "elasticsearch": await _check_elasticsearch(),
        "redis": await _check_redis(app),
        "postgres": await _check_postgres(),
        "worker": await _check_worker(app),
    }
    failed = [name for name, result in checks.items() if result["status"] == "failed"]
    return {
        "status": "ready" if not failed else "not_ready",
        "checks": checks,
        "failed_checks": failed,
    }


def _check_llm_configuration() -> dict[str, str]:
    """只校验 LLM 配置存在，不为健康检查额外产生模型调用费用。"""
    if settings.llm_api_key:
        return {"status": "ok", "detail": "已配置模型访问凭据，未主动发起付费探测"}
    return {"status": "failed", "detail": "未配置 LLM_API_KEY"}


async def _check_elasticsearch() -> dict[str, str]:
    """仅在 ES 为当前检索后端时探测其连通性。"""
    if settings.retriever_backend != "es":
        return {"status": "skipped", "detail": "当前检索后端不是 Elasticsearch"}

    try:
        from elasticsearch import AsyncElasticsearch

        client = AsyncElasticsearch(hosts=[settings.es_url])
        try:
            if not await client.ping():
                return {"status": "failed", "detail": "Elasticsearch ping 返回 false"}
            return {"status": "ok", "detail": "Elasticsearch 可连接"}
        finally:
            await client.close()
    except Exception as error:
        return {"status": "failed", "detail": f"Elasticsearch 不可用：{type(error).__name__}"}


async def _check_redis(app: Any) -> dict[str, str]:
    """检查配置的 Redis；未启用共享状态层时不把它视为失败。"""
    if not settings.redis_url:
        return {"status": "skipped", "detail": "未配置 Redis，使用本地状态层"}

    client, close_after = _redis_client(app)
    try:
        if not await client.ping():
            return {"status": "failed", "detail": "Redis ping 返回 false"}
        return {"status": "ok", "detail": "Redis 可连接"}
    except Exception as error:
        return {"status": "failed", "detail": f"Redis 不可用：{type(error).__name__}"}
    finally:
        if close_after:
            await client.aclose()


async def _check_postgres() -> dict[str, str]:
    """检查 Postgres checkpointer 的连通性和 LangGraph schema，不把空数据库误判为就绪。"""
    if not settings.checkpoint_postgres_url:
        if settings.checkpoint_db:
            return {"status": "skipped", "detail": "使用 SQLite checkpointer"}
        return {"status": "skipped", "detail": "未配置 Postgres checkpointer"}

    try:
        from psycopg import AsyncConnection
        from psycopg.rows import dict_row

        async with await AsyncConnection.connect(
            settings.checkpoint_postgres_url, row_factory=dict_row
        ) as connection:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    "SELECT to_regclass('public.checkpoint_migrations') AS table_name"
                )
                row = await cursor.fetchone()
        if not row or row["table_name"] is None:
            return {"status": "failed", "detail": "Postgres 已连接但 checkpoint schema 未初始化"}
        return {"status": "ok", "detail": "Postgres 可连接，checkpoint schema 已就绪"}
    except Exception as error:
        return {"status": "failed", "detail": f"Postgres 不可用：{type(error).__name__}"}


async def _check_worker(app: Any) -> dict[str, str]:
    """按开关检查 arq worker 心跳，避免只有队列连接却没有消费者。"""
    if not settings.require_worker_heartbeat:
        return {"status": "skipped", "detail": "未要求 worker 心跳"}
    if not settings.redis_url:
        return {"status": "failed", "detail": "要求 worker 心跳但未配置 Redis"}

    from src.api.jobs import worker_heartbeat_key

    client, close_after = _redis_client(app)
    try:
        heartbeat = await client.get(worker_heartbeat_key())
        if heartbeat:
            return {"status": "ok", "detail": "检测到存活 worker 心跳"}
        return {"status": "failed", "detail": "未检测到存活 worker 心跳"}
    except Exception as error:
        return {"status": "failed", "detail": f"worker 心跳检查失败：{type(error).__name__}"}
    finally:
        if close_after:
            await client.aclose()


def _redis_client(app: Any) -> tuple[Any, bool]:
    """优先复用 API 生命周期中的 Redis 连接；没有时创建短连接探测。"""
    client = getattr(getattr(app, "state", None), "redis_client", None)
    if client is not None:
        return client, False
    return redis.from_url(settings.redis_url, encoding="utf-8", decode_responses=False), True
