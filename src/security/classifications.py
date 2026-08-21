"""上下文防火墙使用的数据分类、可信度和策略结果模型。"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DataClassification(str, Enum):
    """数据按传播风险划分的最小集合。"""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    SECRET = "secret"


class InstructionTrust(str, Enum):
    """文本内容是否可以被当作指令执行。"""

    TRUSTED_SYSTEM = "trusted_system"
    TRUSTED_TOOL = "trusted_tool"
    UNTRUSTED_USER = "untrusted_user"
    UNTRUSTED_CONTENT = "untrusted_content"
    UNTRUSTED_OUTPUT = "untrusted_output"


class DataPurpose(str, Enum):
    """数据即将进入的处理目的。"""

    MODEL_INPUT = "model_input"
    TOOL_INPUT = "tool_input"
    TOOL_OUTPUT = "tool_output"
    TRACE_METADATA = "trace_metadata"
    LOG = "log"
    USER_OUTPUT = "user_output"
    EVIDENCE = "evidence"


class PolicyAction(str, Enum):
    """策略处理动作。"""

    ALLOW = "allow"
    SANITIZE = "sanitize"
    REDACT = "redact"
    BLOCK = "block"


class ProtectedEnvelope(BaseModel):
    """带来源、分类和处理链路的数据封套。"""

    value: Any
    classification: DataClassification = DataClassification.PUBLIC
    instruction_trust: InstructionTrust = InstructionTrust.UNTRUSTED_CONTENT
    source_id: str = ""
    risk_flags: list[str] = Field(default_factory=list)
    lineage: list[str] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    """防火墙的可审计判定，不保存原始敏感内容。"""

    action: PolicyAction
    reason_codes: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    purpose: DataPurpose


class GuardedValue(BaseModel):
    """策略执行后的安全值和判定。"""

    value: Any
    envelope: ProtectedEnvelope
    decision: PolicyDecision
