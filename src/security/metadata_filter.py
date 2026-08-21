"""日志、追踪和证据元数据的最小化与白名单处理。"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from src.config.settings import settings
from src.security.secret_scanner import redact_secrets

EVIDENCE_METADATA_ALLOWLIST = frozenset(
    {
        "source_url",
        "source_domain",
        "publish_date",
        "doc_type",
        "retrieved_at",
        "content_hash",
        "source_id",
        "risk_flags",
    }
)

_IDENTIFIER_FIELDS = {
    "query": "query_hash",
    "session_id": "session_hash",
    "thread_id": "thread_hash",
    "context_id": "context_hash",
    "client_id": "client_hash",
    "tenant_id": "tenant_hash",
    "api_key": "api_key_hash",
}
_TRACE_ALLOWLIST = {
    "intent",
    "node",
    "tool_name",
    "status",
    "category",
    "case_id",
    "dataset_version",
    "backend",
    "model",
    "document_count",
    "query_chars",
    "policy_actions",
    "risk_flags",
    "error_code",
}


def hmac_identifier(value: str) -> str:
    """生成不可逆的稳定关联标识，绝不把原标识写到观测系统。"""
    if not value:
        return ""
    digest = hmac.new(
        settings.security_hmac_key.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:32]


def filter_evidence_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """仅保留可引用来源字段，显式丢弃 Header、Cookie、内部路径等运行细节。"""
    if not metadata:
        return {}
    selected = {key: metadata[key] for key in EVIDENCE_METADATA_ALLOWLIST if key in metadata}
    cleaned, _ = redact_secrets(selected)
    return cleaned


def sanitize_trace_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """把追踪元数据缩减为可检索但无明文内容的字段。"""
    if not metadata:
        return {}
    output: dict[str, Any] = {}
    for key, value in metadata.items():
        if key in _IDENTIFIER_FIELDS:
            text = str(value)
            output[_IDENTIFIER_FIELDS[key]] = hmac_identifier(text)
            if key == "query":
                output["query_chars"] = len(text)
            continue
        if key in _TRACE_ALLOWLIST:
            cleaned, _ = redact_secrets(value)
            output[key] = cleaned
    return output


def sanitize_log_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """日志额外字段复用追踪最小化规则，未知字段只保留脱敏后的标量。"""
    output = sanitize_trace_metadata(fields)
    for key, value in fields.items():
        if key in _IDENTIFIER_FIELDS or key in _TRACE_ALLOWLIST:
            continue
        cleaned, _ = redact_secrets(value)
        if isinstance(cleaned, (str, int, float, bool, type(None))):
            output[key] = cleaned
    return output
