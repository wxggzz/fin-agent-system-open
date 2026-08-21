"""测试 Reranker 精排后端。"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.eval.ablation import run_ablation
from src.models.schemas import RetrievalOutput, RetrievalResult
from src.services.embeddings import EmbeddingCache, HashingEmbedder
from src.services.reranking import HashingReranker, RerankCache
from src.services.retrieval import RerankRetriever, build_retriever
from tests.semantic_hashing import SemanticHashingEmbedder


class StaticBaseRetriever:
    """返回固定粗排顺序的测试检索器。"""

    def __init__(self, results: list[RetrievalResult]):
        self.results = results

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        return RetrievalOutput(
            query=query,
            total_results=min(top_k, len(self.results)),
            results=self.results[:top_k],
            confidence="high",
            gaps=[],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        return RetrievalOutput(
            query=entity_name,
            total_results=0,
            results=[],
            confidence="low",
            gaps=[],
        )

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        return {"doc_id": doc_id, "include_full_text": include_full_text}


class CountingReranker:
    """记录调用次数和输入文档的测试 reranker。"""

    model_id = "counting-reranker"

    def __init__(self):
        self.calls: list[list[str]] = []

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append(documents)
        return [0.5 + index * 0.1 for index, _document in enumerate(documents)]


@pytest.mark.asyncio
async def test_rerank_retriever_search_reorders_candidates(tmp_path):
    """RerankRetriever 应能改变粗排顺序并尊重 top_k。"""
    base = StaticBaseRetriever(
        [
            _result(
                "DOC-LOW",
                "弱相关文档",
                "同业存单发行平稳，市场成交一般。",
            ),
            _result(
                "DOC-HIGH",
                "强相关文档",
                "流动性边际收敛，融入难度抬升，银行间资金面中性偏紧。",
            ),
            _result(
                "DOC-MID",
                "普通相关文档",
                "资金面总体平稳，DR007 小幅波动。",
            ),
        ]
    )
    retriever = RerankRetriever(
        base=base,
        reranker=HashingReranker(embedder=SemanticHashingEmbedder()),
        cache=RerankCache(tmp_path / "rerank.json"),
        candidate_pool=3,
    )

    output = await retriever.search("资金紧张", top_k=2)

    assert isinstance(output, RetrievalOutput)
    assert output.total_results == 2
    assert [result.doc_id for result in output.results][0] == "DOC-HIGH"
    assert [result.doc_id for result in output.results] != ["DOC-LOW", "DOC-HIGH"]
    assert all(0.0 <= result.relevance_score <= 1.0 for result in output.results)


@pytest.mark.asyncio
async def test_rerank_cache_round_trip_and_only_calls_missing_documents(tmp_path):
    """RerankCache 应支持持久化，并只对未命中文档调用 reranker。"""
    cache_path = tmp_path / "rerank.json"
    cache = RerankCache(cache_path)
    reranker = CountingReranker()

    cache.put(reranker.model_id, "query", "doc-a", 0.9)
    scores = await cache.rerank_with_cache(reranker, "query", ["doc-a", "doc-b", "doc-c"])

    assert scores == [0.9, 0.5, 0.6]
    assert reranker.calls == [["doc-b", "doc-c"]]

    cache.save()
    reloaded = RerankCache(cache_path)
    assert reloaded.get(reranker.model_id, "query", "doc-a") == 0.9
    assert reloaded.get(reranker.model_id, "query", "doc-b") == 0.5
    assert json.loads(cache_path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_build_retriever_rerank_backend_searches_offline(tmp_path):
    """build_retriever('rerank') 应能用离线 reranker 完成检索。"""
    retriever = build_retriever(
        backend="rerank",
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
        reranker=HashingReranker(),
        rerank_cache=RerankCache(tmp_path / "rerank.json"),
    )

    output = await retriever.search("缺钱时哪些文档说明资金面收敛？", top_k=3)

    assert isinstance(output, RetrievalOutput)
    assert 1 <= output.total_results <= 3
    assert all(0.0 <= result.relevance_score <= 1.0 for result in output.results)


@pytest.mark.asyncio
async def test_run_ablation_with_rerank_backend_outputs_delta(tmp_path):
    """消融评测加入 rerank 后应输出 rerank 行和 rerank-dense delta。"""
    report = await run_ablation(
        backends=["bm25", "dense", "hybrid", "rerank"],
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
        reranker=HashingReranker(),
        rerank_cache=RerankCache(tmp_path / "rerank.json"),
        k=5,
    )

    assert {row.backend for row in report.overall} == {"bm25", "dense", "hybrid", "rerank"}
    assert {row.backend for row in report.hard_subset} == {
        "bm25",
        "dense",
        "hybrid",
        "rerank",
    }
    assert set(report.delta_rerank_minus_dense) == {
        "overall_recall_at_k",
        "overall_mrr",
        "hard_subset_recall_at_k",
        "hard_subset_mrr",
    }


def _result(doc_id: str, title: str, key_excerpt: str) -> RetrievalResult:
    return RetrievalResult(
        doc_id=doc_id,
        title=title,
        source="测试语料",
        publish_date="2026-05-01",
        doc_type="research",
        relevance_score=0.1,
        key_excerpt=key_excerpt,
        metadata={},
    )
