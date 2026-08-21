"""Elasticsearch 检索后端：把 `Retriever` Protocol 接到真实 ES（BM25 / kNN / hybrid）。

价值：与内存版 BM25/dense 共用同一套 `Retriever` 接口与 `RetrievalResult` 映射，
`build_retriever(backend="es")` 一接，LangGraph 节点 / MCP 工具契约 / 评测主流程全部零改动
即可切到生产级 ES——依赖倒置的兑现。一个引擎里就能做词法（BM25）、向量（kNN）和二者融合。

三种模式（`ES_MODE`）：
- `bm25`：`multi_match` 词法检索（默认）。
- `knn`：把 query 向量化后做 ES kNN 向量检索（需索引时写入 `dense_vector`）。
- `hybrid`：同一次请求里 BM25 + kNN 一起打，ES 合并打分。

`elasticsearch` 是可选依赖（`pyproject` 的 `rag` extra），仅在真正构造 ES 客户端时才导入；
测试通过注入 mock client 完全离线。真实索引/查询需要运行中的 ES（见 docker-compose 的 es profile）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config.settings import settings
from src.models.schemas import RetrievalOutput
from src.services.corpus import (
    _confidence,
    default_reports_path,
    document_text_for_embedding,
    document_to_result,
    load_documents,
    tokenize,
)
from src.services.embeddings import (
    Embedder,
    EmbeddingCache,
    EmbeddingCacheStore,
    RuntimeEmbeddingCache,
    build_embedder,
)

# ES 索引映射：text 走 BM25 分析，keyword 用于精确过滤（kNN 模式建索引时再补 dense_vector）
_BASE_PROPERTIES: dict[str, Any] = {
    "doc_id": {"type": "keyword"},
    "title": {"type": "text"},
    "content": {"type": "text"},
    "source": {"type": "keyword"},
    "doc_type": {"type": "keyword"},
    "publish_date": {"type": "keyword"},
    "institution": {"type": "keyword"},
    "entities": {"type": "keyword"},
}


def _validate_search_args(query: str, top_k: int) -> None:
    if not query.strip():
        raise ValueError("query 不能为空")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k 必须在 1 到 50 之间")


def _filter_clauses(filters: dict[str, Any]) -> list[dict[str, Any]]:
    """doc_type/日期过滤子句，BM25 query 与 kNN filter 共用。"""
    clauses: list[dict[str, Any]] = []
    if filters.get("doc_type"):
        clauses.append({"term": {"doc_type": filters["doc_type"]}})

    date_range: dict[str, str] = {}
    if filters.get("date_from"):
        date_range["gte"] = filters["date_from"]
    if filters.get("date_to"):
        date_range["lte"] = filters["date_to"]
    if date_range:
        clauses.append({"range": {"publish_date": date_range}})
    return clauses


def build_search_query(query: str, filters: dict[str, Any]) -> dict[str, Any]:
    """构造 ES bool 查询：multi_match BM25 + doc_type/日期过滤。"""
    return {
        "bool": {
            "must": [
                {"multi_match": {"query": query, "fields": ["title^2", "content", "entities"]}}
            ],
            "filter": _filter_clauses(filters),
        }
    }


class ElasticsearchRetriever:
    """ES 检索（BM25 / kNN 向量 / hybrid），同形于 Retriever Protocol。"""

    def __init__(
        self,
        client: Any | None = None,
        index: str | None = None,
        mode: str | None = None,
        embedder: Embedder | None = None,
        cache: EmbeddingCacheStore | None = None,
    ):
        self._client = client  # 可注入（测试用 mock）；为 None 时生产环境懒建
        self.index = index or settings.es_index
        self.mode = (mode or settings.es_mode).lower()
        self._embedder = embedder
        self._cache = cache

    @property
    def client(self) -> Any:
        if self._client is None:
            from elasticsearch import AsyncElasticsearch

            self._client = AsyncElasticsearch(hosts=[settings.es_url])
        return self._client

    async def _embed_query(self, query: str) -> list[float]:
        if self._embedder is None:
            self._embedder = build_embedder()
        if self._cache is None:
            self._cache = RuntimeEmbeddingCache()
        vectors = await self._cache.embed_with_cache(self._embedder, [query])
        return vectors[0]

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """按 mode 组合 BM25/kNN 检索，_score 归一化后映射为统一 RetrievalResult。"""
        _validate_search_args(query, top_k)
        filters = filters or {}
        query_tokens = tokenize(query)

        body: dict[str, Any] = {"index": self.index, "size": top_k}
        if self.mode in ("bm25", "hybrid"):
            body["query"] = build_search_query(query, filters)
        if self.mode in ("knn", "hybrid"):
            knn: dict[str, Any] = {
                "field": "embedding",
                "query_vector": await self._embed_query(query),
                "k": top_k,
                "num_candidates": max(top_k * 10, 50),
            }
            clauses = _filter_clauses(filters)
            if clauses:
                knn["filter"] = {"bool": {"filter": clauses}}
            body["knn"] = knn

        response = await self.client.search(**body)
        hits = response.get("hits", {}).get("hits", [])
        max_score = max((hit.get("_score") or 0.0) for hit in hits) if hits else 0.0
        results = []
        for hit in hits:
            doc = hit.get("_source", {})
            raw = hit.get("_score") or 0.0
            normalized = raw / max_score if max_score > 0 else 0.0
            results.append(document_to_result(doc, normalized, query_tokens))

        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=[] if results else ["未在 ES 索引中检索到相关文档"],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """按 entities（keyword）精确匹配。"""
        if not entity_name.strip():
            raise ValueError("entity_name 不能为空")
        response = await self.client.search(
            index=self.index,
            query={"term": {"entities": entity_name}},
            size=limit,
        )
        hits = response.get("hits", {}).get("hits", [])
        results = [
            document_to_result(hit.get("_source", {}), 1.0, tokenize(entity_name))
            for hit in hits
        ]
        return RetrievalOutput(
            query=entity_name,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), min(limit, 5)),
            gaps=[] if results else [f"未找到实体 {entity_name} 的相关文档"],
        )

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """按文档 ID 从 ES 读取元数据或全文。"""
        response = await self.client.get(index=self.index, id=doc_id)
        doc = dict(response.get("_source", {}))
        doc.pop("embedding", None)
        if not include_full_text:
            doc.pop("content", None)
        return doc


async def index_corpus(
    client: Any | None = None,
    index: str | None = None,
    embedder: Embedder | None = None,
    cache: EmbeddingCache | None = None,
    reports_path: Path | None = None,
) -> int:
    """把样例语料建索引到 ES（需要运行中的 ES）。传 embedder 时同时写入向量（kNN/hybrid）。"""
    es = client
    if es is None:
        from elasticsearch import AsyncElasticsearch

        es = AsyncElasticsearch(hosts=[settings.es_url])
    target_index = index or settings.es_index
    documents = load_documents(reports_path or default_reports_path())

    properties = dict(_BASE_PROPERTIES)
    vectors: list[list[float]] | None = None
    if embedder is not None:
        selected_cache = cache or EmbeddingCache()
        texts = [document_text_for_embedding(doc) for doc in documents]
        vectors = await selected_cache.embed_with_cache(embedder, texts)
        properties["embedding"] = {
            "type": "dense_vector",
            "dims": len(vectors[0]) if vectors else 0,
            "index": True,
            "similarity": "cosine",
        }

    if await es.indices.exists(index=target_index):
        await es.indices.delete(index=target_index)
    await es.indices.create(index=target_index, mappings={"properties": properties})
    for position, doc in enumerate(documents):
        body = dict(doc)
        if vectors is not None:
            body["embedding"] = vectors[position]
        await es.index(index=target_index, id=doc["doc_id"], document=body)
    await es.indices.refresh(index=target_index)
    return len(documents)


def main() -> None:
    """CLI：把样例语料索引到 ES（ES_MODE!=bm25 时一并写入向量）。"""
    import asyncio

    embedder = build_embedder() if settings.es_mode != "bm25" else None
    count = asyncio.run(index_corpus(embedder=embedder))
    suffix = f"（含向量，mode={settings.es_mode}）" if embedder else ""
    print(f"已索引 {count} 篇文档到 ES 索引 {settings.es_index}{suffix}")


if __name__ == "__main__":
    main()
