"""测试 Elasticsearch 检索后端（离线，注入 mock client）。"""

from __future__ import annotations

from typing import Any

import pytest

from src.services.embeddings import EmbeddingCache, HashingEmbedder
from src.services.es_retriever import ElasticsearchRetriever, build_search_query


class FakeES:
    """最小 ES 客户端替身：记录调用、返回预设结果。"""

    def __init__(self, hits: list[dict] | None = None, source: dict | None = None):
        self._hits = hits or []
        self._source = source or {}
        self.last_search: dict[str, Any] | None = None

    async def search(self, **kwargs):
        self.last_search = kwargs
        return {"hits": {"hits": self._hits}}

    async def get(self, index, id):
        return {"_source": self._source}


def _doc(doc_id: str, title: str, content: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": title,
        "source": "测试ES",
        "publish_date": "2026-05-20",
        "doc_type": "research_report",
        "content": content,
        "institution": "测试",
        "entities": ["DR007"],
    }


def test_build_search_query_with_filters():
    """带过滤时生成 multi_match + term + range。"""
    query = build_search_query(
        "DR007 走势",
        {"doc_type": "policy", "date_from": "2026-05-01", "date_to": "2026-05-31"},
    )
    multi_match = query["bool"]["must"][0]["multi_match"]
    assert multi_match["query"] == "DR007 走势"
    assert "title^2" in multi_match["fields"]
    filters = query["bool"]["filter"]
    assert {"term": {"doc_type": "policy"}} in filters
    assert {"range": {"publish_date": {"gte": "2026-05-01", "lte": "2026-05-31"}}} in filters


def test_build_search_query_no_filters():
    """无过滤时 filter 为空。"""
    query = build_search_query("DR007", {})
    assert query["bool"]["filter"] == []


@pytest.mark.asyncio
async def test_search_maps_hits_and_normalizes_score():
    """ES hits 映射为 RetrievalResult，_score 按最大值归一化。"""
    hits = [
        {"_id": "d1", "_score": 4.0, "_source": _doc("d1", "高分文档", "DR007 资金面收敛")},
        {"_id": "d2", "_score": 2.0, "_source": _doc("d2", "中分文档", "其它内容")},
    ]
    retriever = ElasticsearchRetriever(client=FakeES(hits=hits), index="test-idx")
    out = await retriever.search("DR007 走势", top_k=5)

    assert out.total_results == 2
    assert [r.doc_id for r in out.results] == ["d1", "d2"]
    assert out.results[0].relevance_score == 1.0
    assert out.results[1].relevance_score == 0.5


@pytest.mark.asyncio
async def test_search_passes_index_and_size():
    """检索请求带上正确的 index 与 size。"""
    fake = FakeES(hits=[])
    retriever = ElasticsearchRetriever(client=fake, index="test-idx")
    out = await retriever.search("无结果", top_k=3)

    assert out.total_results == 0
    assert out.gaps
    assert fake.last_search == {
        "index": "test-idx",
        "query": build_search_query("无结果", {}),
        "size": 3,
    }


@pytest.mark.asyncio
async def test_get_document_pops_content_unless_full_text():
    """get_document 默认不返回全文，include_full_text 时返回。"""
    retriever = ElasticsearchRetriever(client=FakeES(source=_doc("d1", "文档", "全文内容")))
    meta = await retriever.get_document("d1")
    assert "content" not in meta
    full = await retriever.get_document("d1", include_full_text=True)
    assert full["content"] == "全文内容"


@pytest.mark.asyncio
async def test_search_validates_args():
    """空 query 或越界 top_k 抛错。"""
    retriever = ElasticsearchRetriever(client=FakeES())
    with pytest.raises(ValueError):
        await retriever.search("", top_k=5)
    with pytest.raises(ValueError):
        await retriever.search("x", top_k=99)


@pytest.mark.asyncio
async def test_knn_mode_embeds_query_and_sends_knn(tmp_path):
    """knn 模式把 query 向量化后只发 knn（无 BM25 query）。"""
    hits = [{"_id": "d1", "_score": 0.9, "_source": _doc("d1", "向量命中", "DR007 资金面")}]
    fake = FakeES(hits=hits)
    retriever = ElasticsearchRetriever(
        client=fake,
        index="vec-idx",
        mode="knn",
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "emb.json"),
    )

    out = await retriever.search("资金面紧张", top_k=3)

    assert out.total_results == 1
    assert "query" not in fake.last_search
    knn = fake.last_search["knn"]
    assert knn["field"] == "embedding"
    assert knn["k"] == 3
    assert isinstance(knn["query_vector"], list) and len(knn["query_vector"]) == 256


@pytest.mark.asyncio
async def test_hybrid_mode_sends_both_query_and_knn(tmp_path):
    """hybrid 模式同时发 BM25 query 与 kNN，过滤作用于两者。"""
    fake = FakeES(hits=[])
    retriever = ElasticsearchRetriever(
        client=fake,
        index="hyb-idx",
        mode="hybrid",
        embedder=HashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "emb.json"),
    )

    await retriever.search("DR007 走势", filters={"doc_type": "policy"}, top_k=5)

    assert {"term": {"doc_type": "policy"}} in fake.last_search["query"]["bool"]["filter"]
    assert fake.last_search["knn"]["filter"]["bool"]["filter"] == [
        {"term": {"doc_type": "policy"}}
    ]
