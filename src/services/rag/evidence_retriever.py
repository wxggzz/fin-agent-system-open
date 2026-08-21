"""多路召回与 Evidence Pack 组合服务。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from src.models.schemas import RetrievalOutput
from src.services.fusion import reciprocal_rank_fusion
from src.services.rag.evidence import EvidencePackBuilder
from src.services.rag.query_rewrite import DeterministicQueryRewriteService
from src.services.rag.schemas import EvidencePack, QueryVariant

ToolSearchFn = Callable[[str, dict[str, Any] | None, int], Awaitable[RetrievalOutput]]


class EvidenceRetriever:
    """基于现有检索能力构造证据包。"""

    def __init__(
        self,
        search_fn: ToolSearchFn,
        rewrite_service: DeterministicQueryRewriteService | None = None,
        builder: EvidencePackBuilder | None = None,
    ):
        self.search_fn = search_fn
        self.rewrite_service = rewrite_service or DeterministicQueryRewriteService()
        self.builder = builder or EvidencePackBuilder()

    async def search_evidence(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        key_entities: list[str] | None = None,
        time_context: str = "",
        top_k: int = 5,
        pool_per_variant: int = 10,
    ) -> EvidencePack:
        """执行 query rewrite、多路检索、RRF 融合和证据包构造。"""
        rewrite = self.rewrite_service.rewrite(
            query,
            key_entities=key_entities,
            time_context=time_context,
        )
        variant_outputs: list[tuple[QueryVariant, RetrievalOutput]] = []
        for variant in rewrite.variants:
            output = await self.search_fn(variant.query, filters, pool_per_variant)
            variant_outputs.append((variant, output))

        docs, variant_by_doc_id, gaps = _merge_outputs(variant_outputs, top_k)
        gaps.extend(output_gap for output in variant_outputs for output_gap in output[1].gaps)
        return self.builder.build(
            query=query,
            variants=rewrite.variants,
            docs=docs,
            variant_by_doc_id=variant_by_doc_id,
            top_k=top_k,
            gaps=[*rewrite.risk_flags, *gaps],
        )


def _merge_outputs(
    variant_outputs: list[tuple[QueryVariant, RetrievalOutput]],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, QueryVariant], list[str]]:
    """用 RRF 合并多路召回，按 doc_id 去重。"""
    docs_by_id: dict[str, dict[str, Any]] = {}
    variant_by_doc_id: dict[str, QueryVariant] = {}
    rankings: list[list[str]] = []
    weights: list[float] = []

    for variant, output in variant_outputs:
        ranking: list[str] = []
        for result in output.results:
            doc = result.model_dump()
            doc_id = doc.get("doc_id", "")
            if not doc_id:
                continue
            ranking.append(doc_id)
            current = docs_by_id.get(doc_id)
            if current is None or doc.get("relevance_score", 0) > current.get(
                "relevance_score", 0
            ):
                docs_by_id[doc_id] = doc
                variant_by_doc_id[doc_id] = variant
        if ranking:
            rankings.append(ranking)
            weights.append(variant.weight)

    if not rankings:
        return [], {}, ["多路召回没有返回可用文档。"]

    fused_scores = reciprocal_rank_fusion(rankings, weights=weights)
    sorted_doc_ids = sorted(
        docs_by_id,
        key=lambda doc_id: (
            -fused_scores.get(doc_id, 0.0),
            -float(docs_by_id[doc_id].get("relevance_score") or 0.0),
            docs_by_id[doc_id].get("publish_date", ""),
            doc_id,
        ),
    )
    return [docs_by_id[doc_id] for doc_id in sorted_doc_ids[:top_k]], variant_by_doc_id, []
