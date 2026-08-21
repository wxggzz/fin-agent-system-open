"""运行时缓存基础设施：L1 内存、可选 Redis L2 与进程内 single-flight。

离线评测使用 JSON 快照保证无密钥可复现；线上请求则复用本模块，避免把高频查询向量和
重排分数反复请求模型服务。Redis 失败时缓存必须 fail-open，业务仍可继续执行。
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from time import monotonic, perf_counter
from typing import Any

from src.config.settings import settings
from src.observability.metrics import observe_histogram, record_runtime_cache_event
from src.security.metadata_filter import hmac_identifier

CacheBatchLoader = Callable[[list[str]], Awaitable[dict[str, str]]]


class RuntimeValueCache:
    """JSON 字符串值的两级运行时缓存。

    single-flight 的范围是单个 Python 进程：同一键并发 miss 时只有 leader 调用上游，
    waiter 复用结果。跨副本通过 Redis 共享已完成结果；分布式锁留待有真实热点和压测证据时
    再引入，避免为了缓存把 Redis 锁变成新的可用性风险。
    """

    def __init__(
        self,
        namespace: str,
        *,
        redis_client: Any | None = None,
        l1_ttl_seconds: float | None = None,
        max_entries: int | None = None,
    ) -> None:
        self.namespace = namespace
        self.redis_client = redis_client
        self.l1_ttl_seconds = (
            l1_ttl_seconds
            if l1_ttl_seconds is not None
            else settings.runtime_cache_l1_ttl_seconds
        )
        self.max_entries = (
            max_entries if max_entries is not None else settings.runtime_cache_l1_max_entries
        )
        self._l1: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._inflight: dict[str, asyncio.Future[str]] = {}

    async def get(self, key: str) -> str | None:
        """按 L1、Redis L2 顺序读取；缓存故障不影响主流程。"""
        now = monotonic()
        async with self._lock:
            cached = self._l1.get(key)
            if cached is not None:
                expires_at, value = cached
                if expires_at > now:
                    self._l1.move_to_end(key)
                    record_runtime_cache_event(self.namespace, "l1", "hit")
                    return value
                self._l1.pop(key, None)
        record_runtime_cache_event(self.namespace, "l1", "miss")

        if self.redis_client is None:
            return None
        try:
            value = await self.redis_client.get(key)
        except Exception:
            record_runtime_cache_event(self.namespace, "l2", "error")
            return None
        if value is None:
            record_runtime_cache_event(self.namespace, "l2", "miss")
            return None

        text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
        await self._put_l1(key, text)
        record_runtime_cache_event(self.namespace, "l2", "hit")
        return text

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        """写 L1，并尽力写 Redis L2。"""
        await self._put_l1(key, value)
        record_runtime_cache_event(self.namespace, "l1", "write")
        if self.redis_client is None:
            return
        try:
            await self.redis_client.set(key, value, ex=max(int(ttl_seconds), 1))
            record_runtime_cache_event(self.namespace, "l2", "write")
        except Exception:
            record_runtime_cache_event(self.namespace, "l2", "error")

    async def delete(self, key: str) -> None:
        """删除损坏缓存值；失败不影响调用方回退上游。"""
        async with self._lock:
            self._l1.pop(key, None)
        if self.redis_client is None:
            return
        try:
            await self.redis_client.delete(key)
        except Exception:
            record_runtime_cache_event(self.namespace, "l2", "error")

    async def get_or_load_many(
        self,
        keys: list[str],
        *,
        ttl_seconds: int,
        loader: CacheBatchLoader,
    ) -> dict[str, str]:
        """批量读缓存，并对相同 key 的并发 miss 合并为一次上游批调用。"""
        unique_keys = list(dict.fromkeys(keys))
        values: dict[str, str] = {}
        missing: list[str] = []
        for key in unique_keys:
            cached = await self.get(key)
            if cached is None:
                missing.append(key)
            else:
                values[key] = cached
        if not missing:
            return values

        futures: dict[str, asyncio.Future[str]] = {}
        leaders: list[str] = []
        async with self._lock:
            loop = asyncio.get_running_loop()
            for key in missing:
                future = self._inflight.get(key)
                if future is None:
                    future = loop.create_future()
                    self._inflight[key] = future
                    leaders.append(key)
                    record_runtime_cache_event(self.namespace, "singleflight", "leader")
                else:
                    record_runtime_cache_event(self.namespace, "singleflight", "waiter")
                futures[key] = future

        if leaders:
            await self._resolve_leaders(leaders, ttl_seconds, loader)
        loaded = await asyncio.gather(*(asyncio.shield(future) for future in futures.values()))
        values.update(zip(futures, loaded, strict=True))
        return values

    async def _resolve_leaders(
        self,
        leaders: list[str],
        ttl_seconds: int,
        loader: CacheBatchLoader,
    ) -> None:
        start = perf_counter()
        try:
            produced = await loader(leaders)
            missing_keys = [key for key in leaders if key not in produced]
            if missing_keys:
                raise ValueError(f"缓存加载器未返回全部键: {len(missing_keys)}")
            for key in leaders:
                value = produced[key]
                await self.set(key, value, ttl_seconds)
                future = self._inflight[key]
                if not future.done():
                    future.set_result(value)
            observe_histogram(
                "fin_agent_runtime_cache_load_duration_seconds",
                perf_counter() - start,
                {"cache": self.namespace, "status": "ok"},
            )
        except Exception as error:
            for key in leaders:
                future = self._inflight.get(key)
                if future is not None and not future.done():
                    future.set_exception(error)
            observe_histogram(
                "fin_agent_runtime_cache_load_duration_seconds",
                perf_counter() - start,
                {"cache": self.namespace, "status": "error"},
            )
        finally:
            async with self._lock:
                for key in leaders:
                    self._inflight.pop(key, None)

    async def _put_l1(self, key: str, value: str) -> None:
        expires_at = monotonic() + self.l1_ttl_seconds
        async with self._lock:
            self._l1[key] = (expires_at, value)
            self._l1.move_to_end(key)
            while len(self._l1) > self.max_entries:
                self._l1.popitem(last=False)


_runtime_redis_client: Any | None = None


def configure_runtime_cache_redis(redis_client: Any | None) -> None:
    """由 API/worker 生命周期注入共享 Redis 客户端，避免缓存层私建无法关闭的连接。"""
    global _runtime_redis_client
    _runtime_redis_client = redis_client


def build_runtime_value_cache(namespace: str) -> RuntimeValueCache:
    """按环境配置构造运行时缓存，不配置 Redis 时自动退化为 L1 内存。"""
    use_redis = settings.runtime_cache_backend != "memory" and _runtime_redis_client is not None
    if settings.runtime_cache_backend == "redis" and _runtime_redis_client is None:
        record_runtime_cache_event(namespace, "l2", "unavailable")
    return RuntimeValueCache(namespace, redis_client=_runtime_redis_client if use_redis else None)


def runtime_cache_key(namespace: str, model_id: str, payload: str) -> str:
    """生成不含 query/文档明文的版本化 Redis key。"""
    model_hash = hmac_identifier(model_id)
    payload_hash = hmac_identifier(payload)
    return (
        f"{settings.redis_key_prefix}:runtime-cache:{namespace}:"
        f"{settings.runtime_cache_key_version}:{model_hash}:{payload_hash}"
    )
