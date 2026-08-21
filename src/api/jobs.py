"""arq 异步任务队列：把耗时的整图分析从同步请求路径挪到后台 worker。

动机：一次完整分析要跑两次 LLM（数十秒），同步 `/analyze` 会长时间占住连接、放大超时
与背压问题。改为 `POST /jobs` 提交即返回 `job_id`，worker 进程消费队列跑图、结果写回
arq 结果后端，客户端用 `GET /jobs/{id}`(轮询) 或 `/jobs/{id}/stream`(SSE) 取结果。

幂等：带 `Idempotency-Key` 时用其派生确定性 `job_id`，arq 以 `_job_id` 去重——去重窗口
即结果保留时长(`JOB_RESULT_TTL_SECONDS`)，客户端网络重试不会重复入队、重复烧 token。
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, suppress
from hashlib import sha256
from typing import Any
from uuid import uuid4

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from arq.jobs import Job, JobStatus

from src.api.execution import build_checkpointer, build_response, stream_graph_events
from src.config.settings import settings
from src.graph.builder import create_app as create_graph_app
from src.graph.nodes import reset_default_tool_router
from src.observability.tracing import configure_logging, get_logger
from src.security.safe_error import safe_error_payload, safe_error_summary
from src.services.runtime_cache import configure_runtime_cache_redis

JOB_FUNCTION = "run_analysis_job"

# arq JobStatus → 对外稳定状态串（与 /analyze 的语义对齐）
_STATUS_MAP = {
    JobStatus.deferred: "queued",
    JobStatus.queued: "queued",
    JobStatus.in_progress: "in_progress",
    JobStatus.complete: "complete",
    JobStatus.not_found: "not_found",
}
# 终态（供 SSE 跟随判定收尾）；_TERMINAL_OK 走 done 事件，其余走 error
_TERMINAL_OK = {"complete", "completed", "awaiting_approval"}
_TERMINAL_STATUSES = _TERMINAL_OK | {"failed", "not_found"}


async def run_analysis_job(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """arq 任务体：流式跑整图，逐事件发布到 Redis 供 SSE 实时消费，并返回可序列化结果。

    注意：异步任务路径不支持 HITL（require_approval）；需要人工审批走同步 /analyze + /resume。
    """
    graph_app = ctx["graph_app"]
    redis = ctx.get("redis")
    job_id = ctx["job_id"]
    query = payload["query"]
    transport = payload.get("transport", "direct")
    # public session_id 只用于客户端关联；图/checkpointer 始终使用私有 thread_id。
    session_id = payload.get("session_id") or ""
    thread_id = payload.get("thread_id") or job_id
    key = events_key(job_id)
    final_state: dict[str, Any] = {}
    try:
        async for event in stream_graph_events(
            graph_app,
            query,
            session_id=thread_id,
            transport=transport,
            require_approval=payload.get("require_approval", False),
            sink=final_state,
            run_name="fin-agent-job",
            tags=["job", transport],
        ):
            if event["event"] == "done":
                event["data"]["session_id"] = session_id
            await _publish_event(redis, key, event)
        return {
            "ok": True,
            "status": "completed",
            "result": build_response(query, final_state, session_id=session_id).model_dump(),
        }
    except Exception as error:  # worker 内不裸抛：发布 error 事件解锁 SSE，并返回结构化失败
        safe_error = safe_error_payload(error)
        await _publish_event(redis, key, {"event": "error", "data": safe_error})
        get_logger().error(
            "异步分析任务失败",
            extra={"error": safe_error_summary(error)},
        )
        return {"ok": False, "status": "failed", "error": safe_error}


# --- 入队 / 查询（供 FastAPI 端点调用） ---------------------------------------


def _redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(settings.redis_url)


async def create_arq_pool() -> ArqRedis | None:
    """建 arq 连接池；未配置 REDIS_URL 时返回 None（异步任务不可用）。"""
    if not settings.redis_url:
        return None
    return await create_pool(_redis_settings())


def job_id_for(idempotency_key: str | None) -> str:
    """有 Idempotency-Key 则派生确定性 job_id（供 arq 去重），否则随机。"""
    if idempotency_key:
        return "idem-" + sha256(idempotency_key.encode("utf-8")).hexdigest()[:40]
    return uuid4().hex


async def enqueue_analysis(
    pool: ArqRedis,
    payload: dict[str, Any],
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """把一次分析入队，返回 job_id；同 job_id 已存在时标记 deduplicated（幂等命中）。"""
    job_id = job_id_for(idempotency_key)
    job = await pool.enqueue_job(
        JOB_FUNCTION,
        payload,
        _job_id=job_id,
        _expires=settings.job_result_ttl_seconds,
    )
    return {"job_id": job_id, "status": "queued", "deduplicated": job is None}


async def fetch_job(pool: ArqRedis, job_id: str) -> dict[str, Any]:
    """查询任务状态；完成则附带结果（或失败原因）。"""
    job = Job(job_id, redis=pool)
    status = await job.status()
    out: dict[str, Any] = {"job_id": job_id, "status": _STATUS_MAP.get(status, str(status))}
    if status != JobStatus.complete:
        return out

    info = await job.result_info()
    if info is None:
        return out
    if not info.success:  # worker 之外的异常（超时/中止等）
        return {
            "job_id": job_id,
            "status": "failed",
            "error": {"code": "JOB_FAILED", "message": "任务执行失败，请稍后重试。"},
        }
    payload = info.result
    if isinstance(payload, dict):
        out.update(payload)
        # worker 用 "completed"/"failed"/"awaiting_approval" 表达业务结局，优先于队列态
        out["status"] = payload.get("status", out["status"])
    return out


# --- 实时事件流（worker 发布 / SSE 消费） --------------------------------------


def events_key(job_id: str) -> str:
    """worker 发布流事件、SSE 消费的 Redis 列表键。"""
    return f"{settings.redis_key_prefix}:jobs:{job_id}:events"


def worker_heartbeat_key() -> str:
    """worker 存活心跳键；API 就绪探针据此确认有真实消费者。"""
    return f"{settings.redis_key_prefix}:worker:heartbeat"


async def record_worker_heartbeat(redis_client: Any) -> None:
    """写入带 TTL 的心跳。worker 异常退出后，心跳会自动过期。"""
    interval = max(settings.worker_heartbeat_seconds, 1)
    await redis_client.set(
        worker_heartbeat_key(),
        str(int(time.time())),
        ex=max(interval * 3, 10),
    )


async def _heartbeat_loop(redis_client: Any) -> None:
    """持续刷新心跳；Redis 短暂异常只记录告警，不中断 worker。"""
    interval = max(settings.worker_heartbeat_seconds, 1)
    while True:
        try:
            await record_worker_heartbeat(redis_client)
        except Exception as error:
            get_logger().warning(
                "worker 心跳写入失败",
                extra={"error": safe_error_summary(error)},
            )
        await asyncio.sleep(interval)


async def _publish_event(redis: Any | None, key: str, event: dict[str, Any]) -> None:
    """把一个流事件追加到 Redis 列表（best-effort：无 redis 或失败都不影响任务本身）。"""
    if redis is None:
        return
    try:
        await redis.rpush(key, json.dumps(event, ensure_ascii=False))
        await redis.expire(key, settings.job_result_ttl_seconds)
    except Exception as error:
        get_logger().warning(
            "发布任务流事件失败",
            extra={"error": safe_error_summary(error)},
        )


async def iter_job_events(
    pool: ArqRedis,
    job_id: str,
    *,
    block_seconds: int = 1,
    max_seconds: float = 600.0,
):
    """跟随任务事件流：优先阻塞消费 worker 发布的实时事件；缓冲为空时查最终状态，终态则
    补一个 done/error 事件收尾（覆盖"客户端连接晚于任务、事件已过期"的情况）。"""
    key = events_key(job_id)
    deadline = time.monotonic() + max_seconds
    while time.monotonic() < deadline:
        raw = await pool.blpop([key], timeout=block_seconds)
        if raw is None:  # 无新事件：看任务是否已终态
            snapshot = await fetch_job(pool, job_id)
            status = snapshot.get("status", "")
            if status in _TERMINAL_STATUSES:
                yield {"event": "done" if status in _TERMINAL_OK else "error", "data": snapshot}
                return
            continue
        event = json.loads(raw[1])
        yield event
        if event.get("event") in {"done", "error"}:
            return
    yield {"event": "error", "data": {"job_id": job_id, "status": "timeout"}}


# --- arq worker 进程入口（`arq src.api.jobs.WorkerSettings`） -------------------


async def _on_startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    stack = AsyncExitStack()
    ctx["_stack"] = stack
    redis_client = ctx.get("redis")
    configure_runtime_cache_redis(redis_client)
    reset_default_tool_router()
    ctx["graph_app"] = create_graph_app(checkpointer=await build_checkpointer(stack))
    if redis_client is not None:
        await record_worker_heartbeat(redis_client)
        ctx["heartbeat_task"] = asyncio.create_task(_heartbeat_loop(redis_client))
    get_logger().info("arq worker 就绪：图与 checkpointer 已加载")


async def _on_shutdown(ctx: dict[str, Any]) -> None:
    heartbeat_task: asyncio.Task[None] | None = ctx.get("heartbeat_task")
    if heartbeat_task is not None:
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat_task
    redis_client = ctx.get("redis")
    if redis_client is not None:
        with suppress(Exception):
            await redis_client.delete(worker_heartbeat_key())
    stack: AsyncExitStack | None = ctx.get("_stack")
    if stack is not None:
        await stack.aclose()
    configure_runtime_cache_redis(None)
    reset_default_tool_router()


class WorkerSettings:
    """arq worker 配置；`redis_settings` 在无 REDIS_URL 时回落默认值以保证模块可导入。"""

    functions = [run_analysis_job]
    on_startup = _on_startup
    on_shutdown = _on_shutdown
    redis_settings = (
        RedisSettings.from_dsn(settings.redis_url) if settings.redis_url else RedisSettings()
    )
    keep_result = float(settings.job_result_ttl_seconds)
    max_jobs = settings.job_worker_concurrency
