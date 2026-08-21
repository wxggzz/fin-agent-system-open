"""轻量密钥扫描与递归脱敏。

仅覆盖常见凭据形态，目标是阻止它们进入模型、日志和外部响应；不是 DLP 产品。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SECRET_REDACTED = "[SECRET_REDACTED]"


@dataclass(frozen=True)
class SecretScanResult:
    """一次文本扫描的结果。"""

    redacted_text: str
    risk_flags: list[str]

    @property
    def matched(self) -> bool:
        return bool(self.risk_flags)


_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_\-]{8,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.I)),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "database_uri",
        re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?):\/\/[^\s'\"]+", re.I),
    ),
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN(?: [A-Z]+)? PRIVATE KEY-----[\s\S]*?"
            r"-----END(?: [A-Z]+)? PRIVATE KEY-----"
        ),
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("authorization", re.compile(r"\bAuthorization\s*[:=]\s*[^\s,;]+", re.I)),
    ("cookie", re.compile(r"\bCookie\s*[:=]\s*[^\r\n]+", re.I)),
    (
        "named_secret",
        re.compile(r"\b(?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[^\s,'\"]{8,}", re.I),
    ),
)

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "private_key",
    "headers",
}


def scan_text(text: str) -> SecretScanResult:
    """扫描文本并将每个命中的凭据替换为统一占位符。"""
    flags: list[str] = []
    redacted = text
    for flag, pattern in _TEXT_PATTERNS:
        if pattern.search(redacted):
            flags.append(flag)
            redacted = pattern.sub(SECRET_REDACTED, redacted)
    return SecretScanResult(redacted_text=redacted, risk_flags=flags)


def redact_secrets(value: Any) -> tuple[Any, list[str]]:
    """递归清洗字典、列表和文本，保持原有结构以便下游继续解析。"""
    if isinstance(value, str):
        result = scan_text(value)
        return result.redacted_text, result.risk_flags
    if isinstance(value, list):
        values: list[Any] = []
        flags: list[str] = []
        for item in value:
            cleaned, item_flags = redact_secrets(item)
            values.append(cleaned)
            flags.extend(item_flags)
        return values, _dedupe(flags)
    if isinstance(value, tuple):
        cleaned, flags = redact_secrets(list(value))
        return tuple(cleaned), flags
    if isinstance(value, dict):
        values: dict[Any, Any] = {}
        flags = []
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                values[key] = SECRET_REDACTED
                flags.append(f"sensitive_key:{key}")
                continue
            cleaned, item_flags = redact_secrets(item)
            values[key] = cleaned
            flags.extend(item_flags)
        return values, _dedupe(flags)
    return value, []


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
