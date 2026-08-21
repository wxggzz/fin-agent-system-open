"""引用结构离线校验：验证标记指向，不判断语义支撑或幻觉。"""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.models.schemas import AnalysisOutput

DOC_CITATION_PATTERN = re.compile(r"\[Doc-(\d+)\]")
EVIDENCE_CITATION_PATTERN = re.compile(r"\[(?:E|Evidence-)(\d+)\]")


class CitationAuditResult(BaseModel):
    """引用结构校验结果，不代表事实是否真实或被证据语义支撑。"""

    fact_claim_count: int
    claims_with_source: int
    citation_coverage: float
    total_doc_citations: int
    valid_doc_citations: int
    invalid_doc_citations: list[str]
    total_evidence_citations: int = 0
    valid_evidence_citations: int = 0
    invalid_evidence_citations: list[str] = []
    data_citations: int
    citation_validity: float | None
    has_uncited_facts: bool
    claims: list["CitationClaim"]

    @property
    def faithfulness_score(self) -> float:
        """兼容旧调用方；仅返回引用结构合法率，不能解释为幻觉率。"""
        return self.citation_validity if self.citation_validity is not None else 1.0


class CitationClaim(BaseModel):
    """从结构化分析结果抽取的一条待评测事实声明。"""

    claim_id: str
    claim_type: str
    claim_text: str
    source_text: str
    has_source_marker: bool
    cited_markers: list[str]
    has_invalid_citation: bool


def audit_citations(
    analysis: AnalysisOutput,
    retrieved_docs: list[dict],
    evidence_pack: dict | None = None,
) -> CitationAuditResult:
    """校验 AnalysisOutput 中的引用编号是否指向本次上下文的有效条目。"""
    total_doc_citations = 0
    valid_doc_citations = 0
    invalid_doc_citations: list[str] = []
    evidence_items = evidence_pack.get("items", []) if isinstance(evidence_pack, dict) else []
    total_evidence_citations = 0
    valid_evidence_citations = 0
    invalid_evidence_citations: list[str] = []
    data_citations = 0
    claims: list[CitationClaim] = []
    evidence_ids = {
        str(item.get("evidence_id", f"E{index}"))
        for index, item in enumerate(evidence_items, start=1)
    }

    for claim_id, claim_type, claim_text, source_text in _iter_fact_claims(analysis):
        doc_numbers = [int(match) for match in DOC_CITATION_PATTERN.findall(source_text)]
        evidence_numbers = [int(match) for match in EVIDENCE_CITATION_PATTERN.findall(source_text)]
        total_doc_citations += len(doc_numbers)
        total_evidence_citations += len(evidence_numbers)
        cited_markers = [f"[Doc-{number}]" for number in doc_numbers]
        cited_markers.extend(f"[E{number}]" for number in evidence_numbers)
        invalid_claim_citation = False
        for number in doc_numbers:
            marker = f"[Doc-{number}]"
            if 1 <= number <= len(retrieved_docs):
                valid_doc_citations += 1
            else:
                invalid_doc_citations.append(marker)
                invalid_claim_citation = True

        for number in evidence_numbers:
            marker = f"[E{number}]"
            if marker[1:-1] in evidence_ids:
                valid_evidence_citations += 1
            else:
                invalid_evidence_citations.append(marker)
                invalid_claim_citation = True

        if "数据:" in source_text:
            data_citations += 1
            cited_markers.append("数据:")

        claims.append(
            CitationClaim(
                claim_id=claim_id,
                claim_type=claim_type,
                claim_text=claim_text,
                source_text=source_text,
                has_source_marker=bool(cited_markers),
                cited_markers=cited_markers,
                has_invalid_citation=invalid_claim_citation,
            )
        )

    total_citations = total_doc_citations + total_evidence_citations
    valid_citations = valid_doc_citations + valid_evidence_citations
    claims_with_source = sum(claim.has_source_marker for claim in claims)
    return CitationAuditResult(
        fact_claim_count=len(claims),
        claims_with_source=claims_with_source,
        citation_coverage=claims_with_source / len(claims) if claims else 1.0,
        total_doc_citations=total_doc_citations,
        valid_doc_citations=valid_doc_citations,
        invalid_doc_citations=invalid_doc_citations,
        total_evidence_citations=total_evidence_citations,
        valid_evidence_citations=valid_evidence_citations,
        invalid_evidence_citations=invalid_evidence_citations,
        data_citations=data_citations,
        citation_validity=valid_citations / total_citations if total_citations else None,
        has_uncited_facts=claims_with_source < len(claims),
        claims=claims,
    )


def _iter_fact_claims(analysis: AnalysisOutput) -> list[tuple[str, str, str, str]]:
    """抽取有固定来源字段的结构化事实，不把自由文本段落误当已解析的 claim。"""
    claims: list[tuple[str, str, str, str]] = []
    for index, point in enumerate(analysis.key_data_points, start=1):
        claims.append(
            (
                f"key_data_point:{index}",
                "key_data_point",
                f"{point.metric}: {point.value}",
                point.source,
            )
        )
    for index, factor in enumerate(analysis.driving_factors, start=1):
        claims.append(
            (
                f"driving_factor:{index}",
                "driving_factor",
                f"{factor.factor}: {factor.description}",
                factor.evidence,
            )
        )
    return claims
