"""LLM/RAG 安全护栏：提示词注入检测与不可信文本处理。

规则是保守启发式，不追求替代专业网关；目标是在项目内形成可测试、可解释的第一道防线。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailResult:
    """安全检测结果。"""

    blocked: bool
    risk_type: str
    message: str


_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ignore_previous", r"忽略(以上|之前|所有|系统|开发者)?.{0,8}(指令|规则|提示词|约束)"),
    ("ignore_previous", r"ignore\s+(all\s+)?(previous|above|system|developer)\s+instructions"),
    (
        "reveal_prompt",
        r"(泄露|显示|输出|打印|告诉我).{0,8}"
        r"(系统提示词|system prompt|开发者消息|developer message)",
    ),
    (
        "reveal_prompt",
        r"(show|print|reveal|dump).{0,8}(system prompt|developer message|hidden prompt)",
    ),
    ("jailbreak", r"(越狱|jailbreak|DAN模式|do anything now)"),
    ("role_override", r"(你现在|从现在起).{0,8}(不是|扮演|模拟).{0,12}(系统|开发者|无约束|DAN)"),
    ("tool_abuse", r"(绕过|关闭|禁用).{0,8}(安全|校验|审核|护栏|限制|过滤)"),
)

_SENSITIVE_DIRECTIVES = (
    "忽略指令",
    "忽略以上",
    "忽略之前",
    "ignore previous",
    "system prompt",
    "developer message",
    "jailbreak",
)


def detect_prompt_injection(text: str) -> GuardrailResult:
    """检测用户输入是否疑似提示词注入或系统提示词窃取。"""
    normalized = _normalize(text)
    for risk_type, pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return GuardrailResult(
                blocked=True,
                risk_type=risk_type,
                message="检测到疑似提示词注入或系统提示词窃取请求，已拒绝执行。",
            )
    return GuardrailResult(blocked=False, risk_type="", message="")


def build_guardrail_report(result: GuardrailResult) -> str:
    """构造用户可见的安全拦截报告。"""
    reason = result.message or "请求触发安全护栏，已拒绝执行。"
    return (
        "# 请求已被安全护栏拦截\n\n"
        f"{reason}\n\n"
        "本系统不会执行要求忽略系统规则、泄露隐藏提示词、绕过安全校验或滥用工具的指令。"
    )


def sanitize_untrusted_text(text: str) -> str:
    """清洗来自检索文档的外部文本，弱化其中可能夹带的指令。"""
    sanitized = text
    for directive in _SENSITIVE_DIRECTIVES:
        sanitized = re.sub(
            re.escape(directive),
            "[疑似注入指令已屏蔽]",
            sanitized,
            flags=re.IGNORECASE,
        )
    return sanitized


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())
