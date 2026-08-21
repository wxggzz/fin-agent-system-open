"""安全审计日志：记录高风险事件，不落明文密钥和原始敏感输入。"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from src.security.metadata_filter import hmac_identifier, sanitize_log_fields

SECURITY_LOGGER_NAME = "fin_agent.security"

_audit_context: ContextVar["SecurityAuditContext | None"] = ContextVar(
    "security_audit_context",
    default=None,
)


@dataclass(frozen=True)
class SecurityAuditContext:
    """请求级安全审计上下文。"""

    request_id: str
    path: str
    client_id: str
    api_key_hash: str = ""


@contextmanager
def security_audit_scope(context: SecurityAuditContext):
    """设置请求级安全审计上下文。"""
    token = _audit_context.set(context)
    try:
        yield
    finally:
        _audit_context.reset(token)


def hash_sensitive(value: str) -> str:
    """对敏感值做不可逆短哈希，便于关联但不泄漏原文。"""
    return hmac_identifier(value)


def audit_security_event(
    event_type: str,
    *,
    trace_id: str = "",
    query: str = "",
    risk_type: str = "",
    blocked: bool = False,
    message: str = "",
    extra: dict[str, Any] | None = None,
) -> None:
    """写一条结构化安全审计日志。"""
    context = _audit_context.get()
    payload = {
        "event_type": event_type,
        "trace_id": trace_id,
        "query_hash": hash_sensitive(query),
        "risk_type": risk_type,
        "blocked": blocked,
        "event_message": message,
        "request_id": context.request_id if context else "",
        "path": context.path if context else "",
        "client_id": context.client_id if context else "",
        "api_key_hash": context.api_key_hash if context else "",
    }
    if extra:
        payload.update(sanitize_log_fields(extra))
    logging.getLogger(SECURITY_LOGGER_NAME).warning("安全审计事件", extra=payload)
