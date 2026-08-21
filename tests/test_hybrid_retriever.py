"""测试 HybridRetriever 融合机制"""

import json

import pytest

from src.services.embeddings import EmbeddingCache
from src.services.retrieval import DenseRetriever, HybridRetriever, InMemoryRetriever


class StubEmbedder:
    """测试内手工构造向量，让 query 与目标文档最近。"""

    model_id = "stub-embedder"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            if text == "散户问法" or "语义目标" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors


@pytest.mark.asyncio
async def test_hybrid_recovers_document_that_bm25_misses(tmp_path):
    """BM25 top1 漏掉语义目标时，Hybrid 应能把目标融入 top1。"""
    reports_path = tmp_path / "reports.json"
    reports_path.write_text(
        json.dumps(
            [
                {
                    "doc_id": "DOC-001",
                    "title": "关键词干扰文档",
                    "source": "测试语料",
                    "publish_date": "2026-05-02",
                    "doc_type": "research_report",
                    "institution": "测试机构",
                    "entities": ["测试"],
                    "content": "散户问法 高频关键词，但这不是目标答案。",
                },
                {
                    "doc_id": "DOC-002",
                    "title": "目标文档",
                    "source": "测试语料",
                    "publish_date": "2026-05-01",
                    "doc_type": "research_report",
                    "institution": "测试机构",
                    "entities": ["测试"],
                    "content": "语义目标：这里才是应该被向量召回的答案。",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    lexical = InMemoryRetriever(reports_path)
    dense = DenseRetriever(
        embedder=StubEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
        reports_path=reports_path,
    )
    hybrid = HybridRetriever(lexical=lexical, dense=dense)

    bm25_output = await lexical.search("散户问法", top_k=1)
    hybrid_output = await hybrid.search("散户问法", top_k=1)

    assert bm25_output.results[0].doc_id == "DOC-001"
    assert hybrid_output.results[0].doc_id == "DOC-002"
