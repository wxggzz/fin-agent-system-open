"""RAG 证据链路的数据模型。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.security.classifications import DataClassification, InstructionTrust


class QueryVariant(BaseModel):
    """单条检索改写查询。"""

    query: str
    intent: Literal["original", "entity", "semantic", "policy", "data", "time_range"]
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str = ""


class QueryRewriteOutput(BaseModel):
    """查询改写输出，供多路召回使用。"""

    original_query: str
    variants: list[QueryVariant]
    key_entities: list[str] = Field(default_factory=list)
    time_context: str = ""
    risk_flags: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    """证据包中的单条证据。"""

    evidence_id: str
    doc_id: str
    title: str
    source: str
    publish_date: str
    doc_type: str
    excerpt: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    matched_variant: str
    support_type: Literal["fact", "policy", "market_view", "risk", "background"]
    risk_flags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    classification: DataClassification = DataClassification.PUBLIC
    instruction_trust: InstructionTrust = InstructionTrust.UNTRUSTED_CONTENT
    lineage: list[str] = Field(default_factory=list)


class EvidencePack(BaseModel):
    """一次 RAG 检索形成的可审计证据包。"""

    query: str
    variants: list[QueryVariant]
    items: list[EvidenceItem]
    coverage: Literal["high", "medium", "low"]
    gaps: list[str] = Field(default_factory=list)
