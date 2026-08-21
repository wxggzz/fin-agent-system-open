"""中国货币网数据客户端：缓存、快照、抓取与解析分发。"""

from __future__ import annotations

import json
import ssl
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from src.config.settings import settings
from src.services.chinamoney.parsers import parse_chinamoney_payload
from src.services.chinamoney.schemas import ChinaMoneyError, LiveMarketDataOutput
from src.services.chinamoney.sources import PARSER_VERSION, get_source

FetchJson = Callable[[str], Awaitable[dict[str, Any]]]


def chinamoney_ssl_context() -> ssl.SSLContext:
    """兼容中国货币网联调环境的 TLS 连接。"""
    context = ssl.create_default_context()
    context.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
    return context


class ChinaMoneyClient:
    """中国货币网数据服务客户端。"""

    def __init__(
        self,
        *,
        fetcher: FetchJson | None = None,
        redis_client: Any | None = None,
        snapshot_dir: str | Path | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.fetcher = fetcher
        self.redis_client = redis_client
        self.snapshot_dir = Path(snapshot_dir or settings.chinamoney_snapshot_dir)
        self.timeout_seconds = timeout_seconds or settings.chinamoney_timeout_seconds
        self.max_retries = (
            max_retries if max_retries is not None else settings.chinamoney_max_retries
        )
        self._memory_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    async def query(self, source_id: str, selector: str | None = None) -> LiveMarketDataOutput:
        """查询并解析一个数据源。"""
        source = get_source(source_id)
        cache_key = self._cache_key(source_id)
        cached = await self._read_cache(cache_key, source.cache_ttl_seconds)
        if cached is not None:
            return parse_chinamoney_payload(
                cached["payload"],
                source,
                fetched_at=cached["fetched_at"],
                from_cache=True,
                snapshot_hash=cached["snapshot_hash"],
                selector=selector,
            )

        try:
            payload = await self._fetch_with_retry(source.url)
            fetched_at = _utc_now()
            snapshot_hash = snapshot_hash_for_payload(payload)
            envelope = {
                "payload": payload,
                "fetched_at": fetched_at,
                "snapshot_hash": snapshot_hash,
            }
            output = parse_chinamoney_payload(
                payload,
                source,
                fetched_at=fetched_at,
                from_cache=False,
                snapshot_hash=snapshot_hash,
                selector=selector,
            )
            await self._write_cache(cache_key, envelope, source.cache_ttl_seconds)
            self._write_snapshot(source_id, envelope)
            return output
        except Exception as error:
            snapshot = self._read_snapshot(source_id)
            if snapshot is not None:
                output = parse_chinamoney_payload(
                    snapshot["payload"],
                    source,
                    fetched_at=snapshot["fetched_at"],
                    from_cache=True,
                    snapshot_hash=snapshot["snapshot_hash"],
                    selector=selector,
                )
                message = f"实时链路失败，已使用最近成功快照：{error}"
                return output.model_copy(update={"warnings": [*output.warnings, message]})
            if isinstance(error, ChinaMoneyError):
                raise
            raise ChinaMoneyError(type(error).__name__, str(error)) from error

    async def _fetch_with_retry(self, url: str) -> dict[str, Any]:
        last_error: Exception | None = None
        attempts = max(self.max_retries, 0) + 1
        for _ in range(attempts):
            try:
                if self.fetcher is not None:
                    return await self.fetcher(url)
                return await self._http_fetch(url)
            except Exception as error:
                last_error = error
        assert last_error is not None
        if isinstance(last_error, ChinaMoneyError):
            raise last_error
        raise ChinaMoneyError("network_error", str(last_error)) from last_error

    async def _http_fetch(self, url: str) -> dict[str, Any]:
        full_url = f"{url}?t={int(datetime.now().timestamp() * 1000)}"
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                verify=chinamoney_ssl_context(),
            ) as client:
                response = await client.get(
                    full_url,
                    headers={
                        "User-Agent": "Mozilla/5.0",
                        "Referer": "https://www.chinamoney.org.cn/",
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as error:
            raise ChinaMoneyError("timeout", str(error)) from error
        except httpx.HTTPStatusError as error:
            raise ChinaMoneyError("http_error", str(error)) from error
        except json.JSONDecodeError as error:
            raise ChinaMoneyError("json_decode_error", str(error)) from error
        if not isinstance(payload, dict):
            raise ChinaMoneyError("schema_error", "中国货币网返回内容不是 JSON 对象")
        return payload

    async def _read_cache(
        self,
        cache_key: str,
        ttl_seconds: int,
    ) -> dict[str, Any] | None:
        if self.redis_client is not None:
            try:
                cached = await self.redis_client.get(cache_key)
                if cached:
                    text = cached.decode("utf-8") if isinstance(cached, bytes) else cached
                    return json.loads(text)
            except Exception:
                pass
        cached_memory = self._memory_cache.get(cache_key)
        if cached_memory and monotonic() - cached_memory[0] <= ttl_seconds:
            return cached_memory[1]
        return None

    async def _write_cache(
        self,
        cache_key: str,
        envelope: dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        self._memory_cache[cache_key] = (monotonic(), envelope)
        if self.redis_client is None:
            return
        try:
            await self.redis_client.set(
                cache_key,
                json.dumps(envelope, ensure_ascii=False),
                ex=ttl_seconds,
            )
        except Exception:
            return

    def _read_snapshot(self, source_id: str) -> dict[str, Any] | None:
        path = self.snapshot_dir / f"{source_id}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def _write_snapshot(self, source_id: str, envelope: dict[str, Any]) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / f"{source_id}.json"
        path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _cache_key(source_id: str) -> str:
        return f"{settings.redis_key_prefix}:chinamoney:{source_id}:{PARSER_VERSION}"


def snapshot_hash_for_payload(payload: dict[str, Any]) -> str:
    """计算原始快照哈希。"""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
