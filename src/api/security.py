"""API 安全：API Key 鉴权 + 进程内限流（均为 opt-in，默认关闭=开放）。"""

from __future__ import annotations

import hashlib
import inspect
import time
from collections import defaultdict
from typing import Any

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from src.config.settings import settings

_api_key_header = APIKeyHeader(name=settings.api_key_header, auto_error=False)


def _allowed_keys() -> set[str]:
    return {key.strip() for key in settings.api_keys.split(",") if key.strip()}


def has_configured_keys() -> bool:
    """是否配置了至少一个可用 API Key（供启动期生产就绪自检使用）。"""
    return bool(_allowed_keys())


async def verify_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """校验 API Key；未配置 api_keys 时放行（本地/演示默认开放）。

    防御：当 require_auth=True 却没有可用 Key（配置漂移或绕过启动自检直接构造 app）时，
    拒绝所有请求而非静默放行，避免"要求鉴权却裸奔"。
    """
    allowed = _allowed_keys()
    if not allowed:
        if settings.require_auth:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="服务要求鉴权（REQUIRE_AUTH）但未配置 API Key",
            )
        return
    if api_key not in allowed:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效或缺失的 API Key",
        )


class FixedWindowRateLimiter:
    """进程内滑动窗口限流：60s 窗口内每个 client_id 至多 limit 次。"""

    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self.window = 60.0
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, client_id: str) -> bool:
        """记录一次请求并返回是否放行。limit<=0 时恒放行。"""
        if self.limit <= 0:
            return True
        now = time.monotonic()
        recent = [hit for hit in self._hits[client_id] if now - hit < self.window]
        if len(recent) >= self.limit:
            self._hits[client_id] = recent
            return False
        recent.append(now)
        self._hits[client_id] = recent
        return True


class RedisFixedWindowRateLimiter:
    """Redis 共享固定窗口限流，适合多副本部署。

    Redis key 形如 `{prefix}:rate:{client_hash}:{minute_window}`。多个 API 副本共享同一
    Redis 后，请求计数不再被单进程隔离。
    """

    def __init__(
        self,
        redis_client: Any,
        limit_per_minute: int,
        *,
        key_prefix: str,
        fail_open: bool = True,
    ):
        self.redis = redis_client
        self.limit = limit_per_minute
        self.key_prefix = key_prefix.rstrip(":")
        self.fail_open = fail_open

    async def allow(self, client_id: str) -> bool:
        """记录一次请求并返回是否放行。Redis 异常时按 fail_open 策略处理。"""
        if self.limit <= 0:
            return True
        try:
            key = self._key(client_id)
            count = int(await self.redis.incr(key))
            if count == 1:
                await self.redis.expire(key, 60)
            return count <= self.limit
        except Exception:
            return self.fail_open

    def _key(self, client_id: str) -> str:
        digest = hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:24]
        window = int(time.time() // 60)
        return f"{self.key_prefix}:rate:{digest}:{window}"


async def enforce_rate_limit(request: Request) -> None:
    """按 API Key（优先）或来源 IP 限流，超限抛 429。"""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    client_id = request.headers.get(settings.api_key_header) or (
        request.client.host if request.client else "anonymous"
    )
    allowed = limiter.allow(client_id)
    if inspect.isawaitable(allowed):
        allowed = await allowed
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="请求过于频繁，请稍后再试",
        )
