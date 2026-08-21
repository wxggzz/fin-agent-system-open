"""Milvus 向量检索后端：把 `Retriever` Protocol 接到 Milvus（Lite 本地文件或服务）。

与内存版 `DenseRetriever` 同接口、同 `RetrievalResult` 映射；可被
`build_retriever(backend="milvus")` 直接装配，图/评测零改动即可切到 Milvus（依赖倒置）。
向量化复用项目的 `Embedder` + 缓存协议（运行时两级缓存或离线 JSON 快照）。
`search_by_entity`/`get_document` 沿用 `DenseRetriever` 的做法委托给词法检索器。

`pymilvus`/`milvus-lite` 是可选依赖（`rag` extra），仅在真正构造 MilvusClient 时导入；
测试通过注入 client 或本地 Milvus Lite 完全离线。
"""

from __future__ import annotations

import asyncio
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

_OUTPUT_FIELDS = [
    "doc_id",
    "title",
    "source",
    "publish_date",
    "doc_type",
    "content",
    "institution",
    "entities",
]


def _validate_search_args(query: str, top_k: int) -> None:
    if not query.strip():
        raise ValueError("query 不能为空")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k 必须在 1 到 50 之间")


def build_filter_expr(filters: dict[str, Any]) -> str:
    """把过滤条件拼成 Milvus 标量过滤表达式（doc_type/日期）。"""
    clauses: list[str] = []
    if filters.get("doc_type"):
        clauses.append(f'doc_type == "{filters["doc_type"]}"')
    if filters.get("date_from"):
        clauses.append(f'publish_date >= "{filters["date_from"]}"')
    if filters.get("date_to"):
        clauses.append(f'publish_date <= "{filters["date_to"]}"')
    return " && ".join(clauses)


def _entity_to_doc(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": entity.get("doc_id", ""),
        "title": entity.get("title", ""),
        "source": entity.get("source", ""),
        "publish_date": entity.get("publish_date", ""),
        "doc_type": entity.get("doc_type", ""),
        "content": entity.get("content", ""),
        "institution": entity.get("institution", ""),
        "entities": entity.get("entities", []),
    }


class MilvusRetriever:
    """基于 Milvus 向量检索（COSINE）的实现，同形于 Retriever Protocol。"""

    def __init__(
        self,
        client: Any | None = None,
        collection: str | None = None,
        embedder: Embedder | None = None,
        cache: EmbeddingCacheStore | None = None,
        reports_path: Path | None = None,
    ):
        self._client = client
        self.collection = collection or settings.milvus_collection
        self.embedder = embedder or build_embedder()
        self.cache = cache or RuntimeEmbeddingCache()
        self.reports_path = reports_path or default_reports_path()
        self._lexical: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            self._client = MilvusClient(settings.milvus_uri)
        return self._client

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """向量检索：query 向量化 → Milvus COSINE 搜索 + 标量过滤 → 统一映射。"""
        _validate_search_args(query, top_k)
        query_tokens = tokenize(query)
        query_vector = (await self.cache.embed_with_cache(self.embedder, [query]))[0]
        hits = await asyncio.to_thread(
            self.client.search,
            collection_name=self.collection,
            data=[query_vector],
            limit=top_k,
            output_fields=_OUTPUT_FIELDS,
            filter=build_filter_expr(filters or {}),
        )
        rows = hits[0] if hits else []

        results = []
        for hit in rows:
            entity = hit.get("entity", {})
            cosine = float(hit.get("distance", 0.0))
            normalized = max(0.0, min((cosine + 1) / 2, 1.0))
            results.append(document_to_result(_entity_to_doc(entity), normalized, query_tokens))

        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=[] if results else ["未在 Milvus 中检索到相关文档"],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """实体检索委托词法后端（精确字段匹配）。"""
        return await self._lexical_retriever().search_by_entity(entity_name, entity_type, limit)

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """文档读取委托词法后端。"""
        return await self._lexical_retriever().get_document(doc_id, include_full_text)

    def _lexical_retriever(self) -> Any:
        if self._lexical is None:
            from src.services.retrieval import InMemoryRetriever

            self._lexical = InMemoryRetriever(self.reports_path)
        return self._lexical


async def index_corpus(
    client: Any | None = None,
    collection: str | None = None,
    embedder: Embedder | None = None,
    cache: EmbeddingCache | None = None,
    reports_path: Path | None = None,
) -> int:
    """把样例语料向量化后建索引到 Milvus。返回已索引文档数。"""
    selected_embedder = embedder or build_embedder()
    selected_cache = cache or EmbeddingCache()
    if client is None:
        from pymilvus import MilvusClient

        client = MilvusClient(settings.milvus_uri)
    target = collection or settings.milvus_collection

    documents = load_documents(reports_path or default_reports_path())
    texts = [document_text_for_embedding(doc) for doc in documents]
    vectors = await selected_cache.embed_with_cache(selected_embedder, texts)
    dimension = len(vectors[0]) if vectors else 0

    if await asyncio.to_thread(client.has_collection, target):
        await asyncio.to_thread(client.drop_collection, target)
    await asyncio.to_thread(
        client.create_collection,
        collection_name=target,
        dimension=dimension,
        metric_type="COSINE",
    )
    rows = [
        {
            "id": index,
            "vector": vector,
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "source": doc["source"],
            "publish_date": doc["publish_date"],
            "doc_type": doc["doc_type"],
            "content": doc["content"],
            "institution": doc.get("institution", ""),
            "entities": doc.get("entities", []),
        }
        for index, (doc, vector) in enumerate(zip(documents, vectors))
    ]
    await asyncio.to_thread(client.insert, collection_name=target, data=rows)
    await asyncio.to_thread(client.flush, collection_name=target)
    return len(documents)


def main() -> None:
    """CLI：把样例语料索引到 Milvus。用法：uv run python -m src.services.milvus_retriever"""
    count = asyncio.run(index_corpus())
    print(f"已索引 {count} 篇文档到 Milvus 集合 {settings.milvus_collection}")
    print(f"Milvus URI: {settings.milvus_uri}")


if __name__ == "__main__":
    main()
