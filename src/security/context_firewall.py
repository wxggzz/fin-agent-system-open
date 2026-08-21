"""策略驱动的 Agent 上下文防火墙。

统一处理模型输入、工具 I/O、证据、追踪、日志和用户输出，避免规则散落在节点中。
"""

from __future__ import annotations

from typing import Any

from src.config.settings import settings
from src.security.classifications import (
    DataClassification,
    DataPurpose,
    GuardedValue,
    InstructionTrust,
    PolicyAction,
    PolicyDecision,
    ProtectedEnvelope,
)
from src.security.llm_guard import sanitize_untrusted_text
from src.security.metadata_filter import filter_evidence_metadata, sanitize_trace_metadata
from src.security.policy_engine import PolicyViolation, validate_tool_call
from src.security.secret_scanner import redact_secrets


class ContextFirewall:
    """只允许经过分类和策略处理后的内容跨越 Agent 信任边界。"""

    def process(self, envelope: ProtectedEnvelope, purpose: DataPurpose) -> GuardedValue:
        """按目标用途脱敏、去注入、截断并记录可审计原因。"""
        value, secret_flags = redact_secrets(envelope.value)
        flags = list(dict.fromkeys([*envelope.risk_flags, *secret_flags]))
        reasons: list[str] = []
        action = PolicyAction.ALLOW
        if secret_flags:
            action = PolicyAction.REDACT
            reasons.append("secret_redacted")

        is_untrusted_text = (
            envelope.instruction_trust == InstructionTrust.UNTRUSTED_CONTENT
            and isinstance(value, str)
        )
        if is_untrusted_text:
            sanitized = sanitize_untrusted_text(value)
            if sanitized != value:
                value = sanitized
                flags.append("untrusted_instruction_sanitized")
                reasons.append("untrusted_instruction_sanitized")
                action = PolicyAction.SANITIZE if action == PolicyAction.ALLOW else action
            if (
                purpose == DataPurpose.MODEL_INPUT
                and len(value) > settings.security_max_untrusted_chars
            ):
                value = value[: settings.security_max_untrusted_chars]
                flags.append("untrusted_content_truncated")
                reasons.append("untrusted_content_truncated")
                action = PolicyAction.SANITIZE if action == PolicyAction.ALLOW else action

        next_envelope = envelope.model_copy(
            update={
                "value": value,
                "risk_flags": list(dict.fromkeys(flags)),
                "lineage": [*envelope.lineage, f"firewall:{purpose.value}:{action.value}"],
            }
        )
        return GuardedValue(
            value=value,
            envelope=next_envelope,
            decision=PolicyDecision(
                action=action,
                reason_codes=reasons,
                risk_flags=next_envelope.risk_flags,
                purpose=purpose,
            ),
        )

    def model_text(
        self,
        value: str,
        *,
        classification: DataClassification = DataClassification.PUBLIC,
        trust: InstructionTrust = InstructionTrust.UNTRUSTED_CONTENT,
        source_id: str = "",
        lineage: list[str] | None = None,
    ) -> GuardedValue:
        """准备模型输入，保证秘密和外部指令不会原样进入模型上下文。"""
        return self.process(
            ProtectedEnvelope(
                value=value,
                classification=classification,
                instruction_trust=trust,
                source_id=source_id,
                lineage=lineage or [],
            ),
            DataPurpose.MODEL_INPUT,
        )

    def user_output(self, value: Any) -> GuardedValue:
        """在 API/SSE 出口再次扫描，防止模型或上游回显凭据。"""
        return self.process(
            ProtectedEnvelope(value=value, instruction_trust=InstructionTrust.UNTRUSTED_OUTPUT),
            DataPurpose.USER_OUTPUT,
        )

    def tool_input(self, tool_name: str, arguments: dict[str, Any]) -> GuardedValue:
        """阻止带凭据或越权参数的工具调用。"""
        guarded = self.process(
            ProtectedEnvelope(value=arguments, instruction_trust=InstructionTrust.UNTRUSTED_USER),
            DataPurpose.TOOL_INPUT,
        )
        if guarded.decision.action == PolicyAction.REDACT:
            raise PolicyViolation("工具输入含敏感凭据，已拒绝执行")
        validated = validate_tool_call(tool_name, guarded.value)
        return guarded.model_copy(update={"value": validated})

    def tool_output(self, tool_name: str, output: Any) -> GuardedValue:
        """清洗工具输出并补充最小安全血缘标签。"""
        guarded = self.process(
            ProtectedEnvelope(
                value=output,
                instruction_trust=InstructionTrust.TRUSTED_TOOL,
                source_id=tool_name,
                lineage=[f"tool:{tool_name}"],
            ),
            DataPurpose.TOOL_OUTPUT,
        )
        if isinstance(guarded.value, dict):
            value = dict(guarded.value)
            value["security_context"] = {
                "classification": guarded.envelope.classification.value,
                "instruction_trust": guarded.envelope.instruction_trust.value,
                "risk_flags": guarded.envelope.risk_flags,
                "lineage": guarded.envelope.lineage,
            }
            return guarded.model_copy(update={"value": value})
        return guarded

    def evidence_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        """证据元数据只允许来源和时效字段穿透。"""
        return filter_evidence_metadata(metadata)

    def trace_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        """追踪系统只接收摘要、哈希和枚举字段。"""
        return sanitize_trace_metadata(metadata)


firewall = ContextFirewall()
