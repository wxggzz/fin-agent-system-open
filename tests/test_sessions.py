"""匿名访客 Cookie、会话表和内部 LangGraph thread_id 的隔离测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import Response

from src.api.sessions import (
    InMemorySessionStore,
    SessionNotFoundError,
    SqliteSessionStore,
    resolve_anonymous_session,
    resolve_visitor,
    set_visitor_cookie,
)
from src.config.settings import settings


@pytest.mark.asyncio
async def test_in_memory_session_uses_public_id_and_private_thread_id() -> None:
    """浏览器会话 ID 不能等同于内部图 thread_id，且同访客默认复用最近会话。"""
    store = InMemorySessionStore()
    request = SimpleNamespace(cookies={})

    first = await resolve_anonymous_session(
        request, store, requested_session_id=None, create_new=False
    )
    next_request = SimpleNamespace(
        cookies={settings.anonymous_cookie_name: first.visitor.cookie_value}
    )
    second = await resolve_anonymous_session(
        next_request, store, requested_session_id=None, create_new=False
    )

    assert first.created is True
    assert first.record.session_id == second.record.session_id
    assert first.record.thread_id == second.record.thread_id
    assert first.record.session_id != first.record.thread_id
    assert len(first.record.session_id) == 32


@pytest.mark.asyncio
async def test_new_session_overrides_a_client_carried_old_session_id() -> None:
    """点击“新会话”时即使前端误带旧 ID，也不能意外复用旧 checkpoint。"""
    store = InMemorySessionStore()
    first = await resolve_anonymous_session(
        SimpleNamespace(cookies={}), store, requested_session_id=None, create_new=False
    )
    current_request = SimpleNamespace(
        cookies={settings.anonymous_cookie_name: first.visitor.cookie_value}
    )
    second = await resolve_anonymous_session(
        current_request,
        store,
        requested_session_id=first.record.session_id,
        create_new=True,
    )

    assert second.created is True
    assert second.record.session_id != first.record.session_id
    assert second.record.thread_id != first.record.thread_id


@pytest.mark.asyncio
async def test_other_visitor_cannot_claim_public_session_id() -> None:
    """持有公开 session_id 但没有对应签名 Cookie 时统一拒绝，避免会话越权。"""
    store = InMemorySessionStore()
    owner = await resolve_anonymous_session(
        SimpleNamespace(cookies={}), store, requested_session_id=None, create_new=False
    )

    with pytest.raises(SessionNotFoundError):
        await resolve_anonymous_session(
            SimpleNamespace(cookies={}),
            store,
            requested_session_id=owner.record.session_id,
            create_new=False,
        )


@pytest.mark.asyncio
async def test_sqlite_session_table_persists_public_private_mapping(tmp_path) -> None:
    """SQLite 重建 store 后仍可按同访客复用映射，验证会话表而非单纯内存字典。"""
    database = str(tmp_path / "checkpoint.db")
    first_store = SqliteSessionStore(database)
    await first_store.setup()
    first = await resolve_anonymous_session(
        SimpleNamespace(cookies={}), first_store, requested_session_id=None, create_new=False
    )

    second_store = SqliteSessionStore(database)
    await second_store.setup()
    second = await resolve_anonymous_session(
        SimpleNamespace(cookies={settings.anonymous_cookie_name: first.visitor.cookie_value}),
        second_store,
        requested_session_id=first.record.session_id,
        create_new=False,
    )

    assert second.record.session_id == first.record.session_id
    assert second.record.thread_id == first.record.thread_id


def test_tampered_cookie_is_replaced_and_has_safe_flags() -> None:
    """Cookie 签名失败时不信任旧值，并以下发 HttpOnly/SameSite Cookie 的方式恢复匿名访客。"""
    visitor = resolve_visitor(
        SimpleNamespace(cookies={settings.anonymous_cookie_name: "v1.tampered.1.signature"})
    )
    response = Response()
    set_visitor_cookie(response, visitor)

    cookie = response.headers["set-cookie"].lower()
    assert visitor.should_set_cookie is True
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
