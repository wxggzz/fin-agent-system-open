"""测试 Milvus 向量检索后端（含本机 Milvus Lite 真集成）。"""

from __future__ import annotations

import pytest

from src.models.schemas import RetrievalOutput
from src.services.milvus_retriever import MilvusRetriever, build_filter_expr


def test_build_filter_expr():
    """过滤表达式拼接：空过滤为空串，多条用 && 连接。"""
    assert build_filter_expr({}) == ""
    expr = build_filter_expr(
        {"doc_type": "policy", "date_from": "2026-05-01", "date_to": "2026-05-31"}
    )
    assert 'doc_type == "policy"' in expr
    assert 'publish_date >= "2026-05-01"' in expr
    assert 'publish_date <= "2026-05-31"' in expr
    assert "&&" in expr


@pytest.mark.asyncio
async def test_search_by_entity_delegates_to_lexical():
    """实体检索委托词法后端，不触 Milvus（离线）。"""
    retriever = MilvusRetriever(client=object(), collection="x")
    out = await retriever.search_by_entity("DR007", limit=5)
    assert isinstance(out, RetrievalOutput)
    assert out.total_results >= 1


@pytest.mark.asyncio
async def test_milvus_round_trip_with_milvus_lite(tmp_path):
    """端到端：本机 Milvus Lite 建索引 + 向量检索（HashingEmbedder，全离线）。"""
    pytest.importorskip("pymilvus")
    try:
        from pymilvus import MilvusClient

        client = MilvusClient(str(tmp_path / "milvus.db"))
    except Exception as error:  # milvus-lite 不可用（平台/依赖）时跳过
        pytest.skip(f"Milvus Lite 不可用：{error}")

    from src.services.embeddings import EmbeddingCache, HashingEmbedder

    embedder = HashingEmbedder()
    cache = EmbeddingCache(tmp_path / "emb.json")

    from src.services.milvus_retriever import index_corpus

    count = await index_corpus(
        client=client,
        collection="test_reports",
        embedder=embedder,
        cache=cache,
    )
    assert count > 0

    retriever = MilvusRetriever(
        client=client,
        collection="test_reports",
        embedder=embedder,
        cache=cache,
    )
    out = await retriever.search("资金面紧张 钱紧 流动性收敛", top_k=3)

    assert 1 <= out.total_results <= 3
    assert all(0.0 <= result.relevance_score <= 1.0 for result in out.results)
    assert all(result.doc_id for result in out.results)
