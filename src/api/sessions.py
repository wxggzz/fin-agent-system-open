"""匿名访客 Cookie、会话表与 LangGraph thread_id 的受控映射。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import sqlite3
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

from fastapi import Request, Response
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from src.config.settings import settings
from src.observability.metrics import record_session_event
from src.security.metadata_filter import hmac_identifier

_COOKIE_VERSION = "v1"
_COOKIE_SEPARATOR = "."
_SESSION_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_SESSION_MIGRATION_LOCK_ID = 20720260817


class SessionNotFoundError(Exception):
    """会话不存在、过期或不属于当前匿名访客时统一抛出，避免泄露存在性。"""


@dataclass(frozen=True)
class VisitorIdentity:
    """已验证的匿名访客标识及待下发 Cookie。"""

    visitor_id: str
    cookie_value: str
    should_set_cookie: bool


@dataclass(frozen=True)
class SessionRecord:
    """公开会话 ID 与内部 LangGraph thread_id 的映射记录。"""

    session_id: str
    thread_id: str
    created_at: int
    last_seen_at: int
    expires_at: int


@dataclass(frozen=True)
class ResolvedSession:
    """一次 HTTP 请求解析后的访客与受权会话。"""

    visitor: VisitorIdentity
    visitor_hash: str
    record: SessionRecord
    created: bool


class SessionStore(Protocol):
    """会话表抽象；本地 SQLite、测试内存与生产 Postgres 使用同一契约。"""

    async def resolve(
        self,
        visitor_hash: str,
        *,
        requested_session_id: str | None,
        create_new: bool,
    ) -> tuple[SessionRecord, bool]:
        """校验会话归属；未指定时复用当前访客最近有效会话或新建。"""


class InMemorySessionStore:
    """未配置持久化数据库时的开发/测试回退，不跨进程也不跨重启。"""

    def __init__(self, ttl_seconds: int | None = None) -> None:
        self.ttl_seconds = ttl_seconds or settings.anonymous_session_ttl_seconds
        self._records: dict[str, tuple[str, SessionRecord]] = {}
        self._lock = asyncio.Lock()

    async def resolve(
        self,
        visitor_hash: str,
        *,
        requested_session_id: str | None,
        create_new: bool,
    ) -> tuple[SessionRecord, bool]:
        now = int(time.time())
        async with self._lock:
            self._records = {
                key: item for key, item in self._records.items() if item[1].expires_at > now
            }
            if requested_session_id:
                record = self._owned_record(visitor_hash, requested_session_id)
                return self._renew(record, now), False
            if not create_new:
                candidates = [
                    record
                    for owner_hash, record in self._records.values()
                    if owner_hash == visitor_hash and record.expires_at > now
                ]
                if candidates:
                    current = max(
                        candidates,
                        key=lambda record: (
                            record.last_seen_at,
                            record.created_at,
                            record.session_id,
                        ),
                    )
                    return self._renew(current, now), False
            record = _new_record(now, self.ttl_seconds)
            self._records[record.session_id] = (visitor_hash, record)
            return record, True

    def _owned_record(self, visitor_hash: str, session_id: str) -> SessionRecord:
        item = self._records.get(session_id)
        if item is None or item[0] != visitor_hash:
            raise SessionNotFoundError("会话不存在或无访问权限")
        return item[1]

    def _renew(self, record: SessionRecord, now: int) -> SessionRecord:
        renewed = SessionRecord(
            session_id=record.session_id,
            thread_id=record.thread_id,
            created_at=record.created_at,
            last_seen_at=now,
            expires_at=now + self.ttl_seconds,
        )
        owner_hash, _ = self._records[record.session_id]
        self._records[record.session_id] = (owner_hash, renewed)
        return renewed


class SqliteSessionStore:
    """SQLite 会话表；每次操作短连接并用事务保证同访客并发建会话不重复。"""

    def __init__(self, database: str, ttl_seconds: int | None = None) -> None:
        self.database = database
        self.ttl_seconds = ttl_seconds or settings.anonymous_session_ttl_seconds

    async def setup(self) -> None:
        """初始化会话表和按访客查询的索引。"""
        await asyncio.to_thread(self._setup_sync)

    async def resolve(
        self,
        visitor_hash: str,
        *,
        requested_session_id: str | None,
        create_new: bool,
    ) -> tuple[SessionRecord, bool]:
        return await asyncio.to_thread(
            self._resolve_sync,
            visitor_hash,
            requested_session_id,
            create_new,
        )

    def _setup_sync(self) -> None:
        with self._connect() as connection:
            _create_session_table_sqlite(connection)

    def _resolve_sync(
        self,
        visitor_hash: str,
        requested_session_id: str | None,
        create_new: bool,
    ) -> tuple[SessionRecord, bool]:
        now = int(time.time())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("DELETE FROM agent_sessions WHERE expires_at <= ?", (now,))
                if requested_session_id:
                    row = connection.execute(
                        """
                        SELECT session_id, thread_id, created_at, last_seen_at, expires_at
                        FROM agent_sessions
                        WHERE session_id = ? AND visitor_hash = ? AND expires_at > ?
                        """,
                        (requested_session_id, visitor_hash, now),
                    ).fetchone()
                    if row is None:
                        raise SessionNotFoundError("会话不存在或无访问权限")
                    record = _record_from_row(row)
                    renewed = _renew_record(record, now, self.ttl_seconds)
                    _update_session_sqlite(connection, renewed)
                    connection.commit()
                    return renewed, False

                if not create_new:
                    row = connection.execute(
                        """
                        SELECT session_id, thread_id, created_at, last_seen_at, expires_at
                        FROM agent_sessions
                        WHERE visitor_hash = ? AND expires_at > ?
                        ORDER BY last_seen_at DESC, created_at DESC, session_id DESC
                        LIMIT 1
                        """,
                        (visitor_hash, now),
                    ).fetchone()
                    if row is not None:
                        record = _renew_record(_record_from_row(row), now, self.ttl_seconds)
                        _update_session_sqlite(connection, record)
                        connection.commit()
                        return record, False

                record = _new_record(now, self.ttl_seconds)
                connection.execute(
                    """
                    INSERT INTO agent_sessions
                    (session_id, visitor_hash, thread_id, created_at, last_seen_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.session_id,
                        visitor_hash,
                        record.thread_id,
                        record.created_at,
                        record.last_seen_at,
                        record.expires_at,
                    ),
                )
                connection.commit()
                return record, True
            except Exception:
                connection.rollback()
                raise

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection


class PostgresSessionStore:
    """Postgres 会话表；API 多副本通过共享表解析同一访客会话。"""

    def __init__(self, pool: AsyncConnectionPool, ttl_seconds: int | None = None) -> None:
        self.pool = pool
        self.ttl_seconds = ttl_seconds or settings.anonymous_session_ttl_seconds

    async def setup(self) -> None:
        """用 advisory lock 串行化首次 DDL，避免副本同时启动冲突。"""
        async with self.pool.connection() as connection:
            await connection.execute("SELECT pg_advisory_lock(%s)", (_SESSION_MIGRATION_LOCK_ID,))
            try:
                await connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_sessions (
                        session_id TEXT PRIMARY KEY,
                        visitor_hash TEXT NOT NULL,
                        thread_id TEXT NOT NULL UNIQUE,
                        created_at BIGINT NOT NULL,
                        last_seen_at BIGINT NOT NULL,
                        expires_at BIGINT NOT NULL
                    )
                    """
                )
                await connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_agent_sessions_visitor_last_seen
                    ON agent_sessions (visitor_hash, last_seen_at DESC)
                    """
                )
            finally:
                await connection.execute(
                    "SELECT pg_advisory_unlock(%s)", (_SESSION_MIGRATION_LOCK_ID,)
                )

    async def resolve(
        self,
        visitor_hash: str,
        *,
        requested_session_id: str | None,
        create_new: bool,
    ) -> tuple[SessionRecord, bool]:
        now = int(time.time())
        async with self.pool.connection() as connection:
            async with connection.transaction():
                # 同一匿名访客的“复用最近会话 / 新建会话”决策串行化，避免并发首请求创建多条记录。
                await connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (visitor_hash,)
                )
                await connection.execute(
                    "DELETE FROM agent_sessions WHERE expires_at <= %s", (now,)
                )
                if requested_session_id:
                    row = await _fetchone(
                        connection,
                        """
                        SELECT session_id, thread_id, created_at, last_seen_at, expires_at
                        FROM agent_sessions
                        WHERE session_id = %s AND visitor_hash = %s AND expires_at > %s
                        FOR UPDATE
                        """,
                        (requested_session_id, visitor_hash, now),
                    )
                    if row is None:
                        raise SessionNotFoundError("会话不存在或无访问权限")
                    record = _renew_record(_record_from_row(row), now, self.ttl_seconds)
                    await _update_session_postgres(connection, record)
                    return record, False

                if not create_new:
                    row = await _fetchone(
                        connection,
                        """
                        SELECT session_id, thread_id, created_at, last_seen_at, expires_at
                        FROM agent_sessions
                        WHERE visitor_hash = %s AND expires_at > %s
                        ORDER BY last_seen_at DESC, created_at DESC, session_id DESC
                        LIMIT 1
                        FOR UPDATE
                        """,
                        (visitor_hash, now),
                    )
                    if row is not None:
                        record = _renew_record(_record_from_row(row), now, self.ttl_seconds)
                        await _update_session_postgres(connection, record)
                        return record, False

                record = _new_record(now, self.ttl_seconds)
                await connection.execute(
                    """
                    INSERT INTO agent_sessions
                    (session_id, visitor_hash, thread_id, created_at, last_seen_at, expires_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.session_id,
                        visitor_hash,
                        record.thread_id,
                        record.created_at,
                        record.last_seen_at,
                        record.expires_at,
                    ),
                )
                return record, True


async def build_session_store(stack: AsyncExitStack) -> SessionStore:
    """按 checkpointer 的持久化配置创建同一类会话表存储。"""
    if settings.checkpoint_postgres_url:
        pool = AsyncConnectionPool(
            conninfo=settings.checkpoint_postgres_url,
            min_size=1,
            max_size=2,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        await pool.open(wait=True, timeout=settings.checkpoint_postgres_connect_timeout_seconds)
        stack.push_async_callback(pool.close)
        store = PostgresSessionStore(pool)
        await store.setup()
        return store
    if settings.checkpoint_db:
        store = SqliteSessionStore(settings.checkpoint_db)
        await store.setup()
        return store
    return InMemorySessionStore()


async def resolve_anonymous_session(
    request: Request,
    store: SessionStore,
    *,
    requested_session_id: str | None,
    create_new: bool,
) -> ResolvedSession:
    """从签名 Cookie 解析访客并校验其会话归属，返回仅服务端可见的 thread_id。"""
    visitor = resolve_visitor(request)
    visitor_hash = _visitor_hash(visitor.visitor_id)
    # “新会话”语义优先于客户端附带的旧 ID，避免二义性，也不让前端状态错误复用旧会话。
    if create_new:
        requested_session_id = None
    try:
        record, created = await store.resolve(
            visitor_hash,
            requested_session_id=requested_session_id,
            create_new=create_new,
        )
    except SessionNotFoundError:
        record_session_event("rejected")
        raise
    record_session_event("created" if created else "reused")
    return ResolvedSession(
        visitor=visitor,
        visitor_hash=visitor_hash,
        record=record,
        created=created,
    )


def resolve_visitor(request: Request) -> VisitorIdentity:
    """验证 Cookie；缺失、过期或篡改时静默换发新匿名访客标识。"""
    raw = request.cookies.get(settings.anonymous_cookie_name, "")
    visitor_id = _verify_cookie(raw)
    if visitor_id is not None:
        return VisitorIdentity(visitor_id=visitor_id, cookie_value=raw, should_set_cookie=False)
    visitor_id = uuid4().hex
    return VisitorIdentity(
        visitor_id=visitor_id,
        cookie_value=_sign_cookie(visitor_id),
        should_set_cookie=True,
    )


def set_visitor_cookie(response: Response, visitor: VisitorIdentity) -> None:
    """仅在新建或失效 Cookie 时下发 HttpOnly 匿名访客 Cookie。"""
    if not visitor.should_set_cookie:
        return
    response.set_cookie(
        key=settings.anonymous_cookie_name,
        value=visitor.cookie_value,
        max_age=settings.anonymous_cookie_max_age_seconds,
        httponly=True,
        secure=settings.anonymous_cookie_secure or settings.app_environment == "production",
        samesite="lax",
        path="/",
    )


def validate_session_id(session_id: str | None) -> str | None:
    """只接受服务端签发的 32 位十六进制会话 ID，避免把任意客户端字符串带入持久层。"""
    if session_id is None:
        return None
    if not _SESSION_ID_PATTERN.fullmatch(session_id):
        raise SessionNotFoundError("会话不存在或无访问权限")
    return session_id


def _sign_cookie(visitor_id: str) -> str:
    issued_at = str(int(time.time()))
    payload = f"{_COOKIE_VERSION}{_COOKIE_SEPARATOR}{visitor_id}{_COOKIE_SEPARATOR}{issued_at}"
    signature = _sign(payload)
    return f"{payload}{_COOKIE_SEPARATOR}{signature}"


def _verify_cookie(raw: str) -> str | None:
    parts = raw.split(_COOKIE_SEPARATOR)
    if len(parts) != 4 or parts[0] != _COOKIE_VERSION:
        return None
    _version, visitor_id, issued_at, signature = parts
    if not _SESSION_ID_PATTERN.fullmatch(visitor_id) or not issued_at.isdigit():
        return None
    now = int(time.time())
    issued = int(issued_at)
    if issued > now + 60 or now - issued > settings.anonymous_cookie_max_age_seconds:
        return None
    payload = _COOKIE_SEPARATOR.join(parts[:3])
    if not hmac.compare_digest(signature, _sign(payload)):
        return None
    return visitor_id


def _sign(payload: str) -> str:
    digest = hmac.new(
        _cookie_secret().encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _cookie_secret() -> str:
    return settings.anonymous_cookie_secret or settings.security_hmac_key


def _visitor_hash(visitor_id: str) -> str:
    """会话表仅保存访客 HMAC，不把 Cookie 主体当作可查询标识落库。"""
    return hmac_identifier(f"anonymous-visitor:{visitor_id}")


def _new_record(now: int, ttl_seconds: int) -> SessionRecord:
    return SessionRecord(
        session_id=uuid4().hex,
        thread_id=uuid4().hex,
        created_at=now,
        last_seen_at=now,
        expires_at=now + ttl_seconds,
    )


def _renew_record(record: SessionRecord, now: int, ttl_seconds: int) -> SessionRecord:
    return SessionRecord(
        session_id=record.session_id,
        thread_id=record.thread_id,
        created_at=record.created_at,
        last_seen_at=now,
        expires_at=now + ttl_seconds,
    )


def _create_session_table_sqlite(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_sessions (
            session_id TEXT PRIMARY KEY,
            visitor_hash TEXT NOT NULL,
            thread_id TEXT NOT NULL UNIQUE,
            created_at INTEGER NOT NULL,
            last_seen_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_sessions_visitor_last_seen
        ON agent_sessions (visitor_hash, last_seen_at DESC)
        """
    )


def _record_from_row(row: Any) -> SessionRecord:
    return SessionRecord(
        session_id=str(row["session_id"]),
        thread_id=str(row["thread_id"]),
        created_at=int(row["created_at"]),
        last_seen_at=int(row["last_seen_at"]),
        expires_at=int(row["expires_at"]),
    )


def _update_session_sqlite(connection: sqlite3.Connection, record: SessionRecord) -> None:
    connection.execute(
        """
        UPDATE agent_sessions SET last_seen_at = ?, expires_at = ? WHERE session_id = ?
        """,
        (record.last_seen_at, record.expires_at, record.session_id),
    )


async def _fetchone(connection: Any, query: str, params: tuple[Any, ...]) -> Any | None:
    async with connection.cursor() as cursor:
        await cursor.execute(query, params)
        return await cursor.fetchone()


async def _update_session_postgres(connection: Any, record: SessionRecord) -> None:
    await connection.execute(
        """
        UPDATE agent_sessions SET last_seen_at = %s, expires_at = %s WHERE session_id = %s
        """,
        (record.last_seen_at, record.expires_at, record.session_id),
    )
