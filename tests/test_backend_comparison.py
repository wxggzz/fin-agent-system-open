"""测试真实后端对比评测的通用统计逻辑。"""

from __future__ import annotations

import pytest

from src.eval.backend_comparison import run_backend_comparison
from src.eval.dataset import EvalCase
from src.models.schemas import RetrievalOutput, RetrievalResult


class _StubRetriever:
    """返回固定排序的最小检索器。"""

    def __init__(self, doc_ids: list[str]):
        self.doc_ids = doc_ids

    async def search(self, query: str, filters=None, top_k: int = 5) -> RetrievalOutput:
        results = [
            RetrievalResult(
                doc_id=doc_id,
                title=doc_id,
                source="测试",
                publish_date="2026-01-01",
                doc_type="research_report",
                relevance_score=1.0,
                key_excerpt="测试",
            )
            for doc_id in self.doc_ids[:top_k]
        ]
        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence="high",
            gaps=[],
        )


@pytest.mark.asyncio
async def test_backend_comparison_contains_quality_and_latency():
    """同一用例集必须能比较不同后端的命中质量和平均延迟。"""
    cases = [
        EvalCase(
            query_id="q1",
            query="测试问题",
            relevant_doc_ids=["doc-hit"],
            relevance={"doc-hit": 3},
            category="factual_lookup",
        )
    ]
    report = await run_backend_comparison(
        {
            "es_bm25": _StubRetriever(["doc-hit"]),
            "es_knn": _StubRetriever(["doc-miss"]),
        },
        cases,
    )

    rows = {row.backend: row for row in report.overall}
    assert rows["es_bm25"].recall_at_k == 1.0
    assert rows["es_knn"].recall_at_k == 0.0
    assert rows["es_bm25"].ndcg_at_k == 1.0
    assert rows["es_bm25"].average_latency_ms >= 0
    assert rows["es_bm25"].p95_latency_ms >= 0
    assert report.per_category["factual_lookup"][0].backend == "es_bm25"
