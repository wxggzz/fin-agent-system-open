"""Evidence Pack 构造逻辑。"""

from __future__ import annotations

from typing import Any

from src.security.classifications import DataClassification, InstructionTrust
from src.security.context_firewall import firewall
from src.services.rag.schemas import EvidenceItem, EvidencePack, QueryVariant


class EvidencePackBuilder:
    """把检索文档整理为面向分析节点的证据包。"""

    def build(
        self,
        *,
        query: str,
        variants: list[QueryVariant],
        docs: list[dict[str, Any]],
        variant_by_doc_id: dict[str, QueryVariant],
        top_k: int = 5,
        gaps: list[str] | None = None,
    ) -> EvidencePack:
        """构造 EvidencePack，保持输入排序并生成稳定证据编号。"""
        items: list[EvidenceItem] = []
        for index, doc in enumerate(docs[:top_k], start=1):
            doc_id = str(doc.get("doc_id", ""))
            variant = variant_by_doc_id.get(doc_id) or _fallback_variant(variants)
            excerpt = str(doc.get("key_excerpt", ""))
            guarded = firewall.model_text(
                excerpt,
                classification=DataClassification.PUBLIC,
                trust=InstructionTrust.UNTRUSTED_CONTENT,
                source_id=doc_id,
                lineage=["retrieval", f"document:{doc_id}"],
            )
            safe_excerpt = str(guarded.value)
            risk_flags = list(guarded.envelope.risk_flags)
            if "untrusted_instruction_sanitized" in risk_flags:
                risk_flags = [
                    flag for flag in risk_flags if flag != "untrusted_instruction_sanitized"
                ]
                risk_flags.append("prompt_injection_sanitized")

            items.append(
                EvidenceItem(
                    evidence_id=f"E{index}",
                    doc_id=doc_id,
                    title=str(doc.get("title", "")),
                    source=str(doc.get("source", "")),
                    publish_date=str(doc.get("publish_date", "")),
                    doc_type=str(doc.get("doc_type", "")),
                    excerpt=safe_excerpt,
                    relevance_score=float(doc.get("relevance_score") or 0.0),
                    matched_variant=variant.query,
                    support_type=_infer_support_type(doc),
                    risk_flags=risk_flags,
                    metadata=firewall.evidence_metadata(dict(doc.get("metadata") or {})),
                    classification=guarded.envelope.classification,
                    instruction_trust=guarded.envelope.instruction_trust,
                    lineage=guarded.envelope.lineage,
                )
            )

        pack_gaps = list(gaps or [])
        if not items:
            pack_gaps.append("未构造出可用证据，分析节点只能基于其他上下文保守回答。")
        elif len(items) < top_k:
            pack_gaps.append(f"证据数量少于目标 top_k：{len(items)} < {top_k}。")

        return EvidencePack(
            query=query,
            variants=variants,
            items=items,
            coverage=_coverage(items, top_k),
            gaps=_dedupe_gaps(pack_gaps),
        )


def _fallback_variant(variants: list[QueryVariant]) -> QueryVariant:
    if variants:
        return variants[0]
    return QueryVariant(query="", intent="original", weight=1.0)


def _infer_support_type(doc: dict[str, Any]) -> str:
    """按文档类型和摘要关键词粗分证据用途。"""
    doc_type = str(doc.get("doc_type", "")).lower()
    title = str(doc.get("title", ""))
    excerpt = str(doc.get("key_excerpt", ""))
    text = f"{title} {excerpt}"
    if "policy" in doc_type or any(keyword in text for keyword in ("央行", "政策", "降准", "降息")):
        return "policy"
    if any(keyword in text for keyword in ("风险", "扰动", "压力", "不确定")):
        return "risk"
    if any(keyword in text for keyword in ("走势", "收益率", "资金面", "市场", "配置")):
        return "market_view"
    if any(keyword in text for keyword in ("定义", "是什么", "背景")):
        return "background"
    return "fact"


def _coverage(items: list[EvidenceItem], top_k: int) -> str:
    support_types = {item.support_type for item in items}
    if len(items) >= top_k and len(support_types) >= 2:
        return "high"
    if len(items) >= 2:
        return "medium"
    return "low"


def _dedupe_gaps(gaps: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for gap in gaps:
        if not gap or gap in seen:
            continue
        seen.add(gap)
        result.append(gap)
    return result
