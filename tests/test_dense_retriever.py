"""测试 DenseRetriever 离线行为"""

import pytest

from src.models.schemas import RetrievalOutput
from src.services.embeddings import EmbeddingCache, HashingEmbedder
from src.services.retrieval import DenseRetriever


@pytest.mark.asyncio
async def test_dense_retriever_returns_schema_and_scores(tmp_path):
    """DenseRetriever 应返回标准检索输出且分数位于 0 到 1。"""
    retriever = DenseRetriever(
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
    )

    output = await retriever.search("最近开始缺钱了吗？", top_k=3)

    assert isinstance(output, RetrievalOutput)
    assert len(output.results) == 3
    assert all(0 <= result.relevance_score <= 1 for result in output.results)


@pytest.mark.asyncio
async def test_dense_retriever_different_queries_have_different_rankings(tmp_path):
    """不同语义问题应产生不同排序。"""
    retriever = DenseRetriever(
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
    )

    liquidity = await retriever.search("最近开始缺钱了吗？", top_k=5)
    rate_cut = await retriever.search("市场是不是有降息预期？", top_k=5)

    assert [item.doc_id for item in liquidity.results] != [
        item.doc_id for item in rate_cut.results
    ]


@pytest.mark.asyncio
async def test_dense_retriever_is_deterministic_and_respects_filters(tmp_path):
    """同一查询应稳定，过滤条件和 top_k 应生效。"""
    retriever = DenseRetriever(
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
    )

    first = await retriever.search("市场是不是有降息预期？", top_k=4)
    second = await retriever.search("市场是不是有降息预期？", top_k=4)
    filtered = await retriever.search(
        "市场是不是有降息预期？",
        filters={"doc_type": "policy"},
        top_k=3,
    )

    assert [item.doc_id for item in first.results] == [item.doc_id for item in second.results]
    assert len(filtered.results) == 3
    assert {item.doc_type for item in filtered.results} == {"policy"}


@pytest.mark.asyncio
async def test_dense_retriever_implements_entity_and_document_methods(tmp_path):
    """DenseRetriever 应完整实现 Retriever Protocol 的三个方法。"""
    retriever = DenseRetriever(
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
    )

    entity_output = await retriever.search_by_entity("DR007", limit=2)
    document = await retriever.get_document(entity_output.results[0].doc_id)

    assert entity_output.results
    assert document["doc_id"] == entity_output.results[0].doc_id
    assert "content" not in document
