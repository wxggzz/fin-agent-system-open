"""测试多路召回 EvidenceRetriever。"""

import pytest

from src.models.schemas import RetrievalOutput, RetrievalResult
from src.services.rag import EvidenceRetriever


@pytest.mark.asyncio
async def test_evidence_retriever_merges_multi_query_results_with_rrf():
    """同一问题的多路召回应按 doc_id 去重并保留匹配 variant。"""
    calls: list[str] = []

    async def search_fn(query: str, filters: dict | None, top_k: int) -> RetrievalOutput:
        calls.append(query)
        if "流动性边际收敛" in query:
            results = [_result("D2", "流动性报告", 0.95), _result("D1", "资金面周报", 0.7)]
        else:
            results = [_result("D1", "资金面周报", 0.9), _result("D3", "债市周报", 0.6)]
        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence="high",
            gaps=[],
        )

    pack = await EvidenceRetriever(search_fn).search_evidence("钱紧怎么看？", top_k=3)

    assert len(calls) >= 2
    doc_ids = [item.doc_id for item in pack.items]
    assert doc_ids[0] == "D1"
    assert set(doc_ids) == {"D1", "D2", "D3"}
    assert all(item.matched_variant for item in pack.items)
    assert pack.coverage in {"medium", "high"}


def _result(doc_id: str, title: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        doc_id=doc_id,
        title=title,
        source="测试来源",
        publish_date="2026-06-01",
        doc_type="research",
        relevance_score=score,
        key_excerpt=f"{title} 摘要",
        metadata={},
    )
