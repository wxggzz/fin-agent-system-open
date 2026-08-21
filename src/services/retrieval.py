"""金融文档检索服务：BM25、Dense、Hybrid 与 Rerank 后端"""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from src.config.settings import settings
from src.models.schemas import RetrievalOutput, RetrievalResult
from src.services.corpus import (
    _confidence,
    _date_sort_key,
    _entity_bonus,
    _match_filters,
    default_reports_path,
    document_text_for_embedding,
    document_to_result,
    load_documents,
    match_entity,
    read_document,
    tokenize,
)
from src.services.embeddings import (
    Embedder,
    EmbeddingCacheStore,
    RuntimeEmbeddingCache,
    build_embedder,
    cosine_similarity,
)
from src.services.fusion import reciprocal_rank_fusion
from src.services.reranking import (
    DashScopeReranker,
    RerankCacheStore,
    Reranker,
    RuntimeRerankCache,
)
from src.services.runtime_cache import (
    RuntimeValueCache,
    build_runtime_value_cache,
    runtime_cache_key,
)

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # 测试环境未安装依赖时使用内置 BM25
    BM25Okapi = None


class Retriever(Protocol):
    """检索服务接口，后续 ES/Milvus 实现需要保持同形。"""

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """搜索金融文档。"""

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """按金融实体精确检索文档。"""

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """按文档 ID 获取元数据或全文。"""


class CachedRetriever:
    """为只读检索结果增加运行时两级缓存，不缓存全文读取接口。"""

    def __init__(
        self,
        base: Retriever,
        *,
        cache: RuntimeValueCache | None = None,
        cache_identity: str,
    ) -> None:
        self.base = base
        self.cache = cache or build_runtime_value_cache("retrieval")
        self.cache_identity = cache_identity

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """缓存最终检索结果；索引/语料版本变化通过 cache identity 隔离。"""
        payload = _cache_payload(
            "search", {"query": query, "filters": filters or {}, "top_k": top_k}
        )
        return await self._cached_output(
            payload,
            lambda: self.base.search(query, filters=filters, top_k=top_k),
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """实体检索同样走短 TTL 缓存，避免热门实体重复请求 ES。"""
        payload = _cache_payload(
            "entity",
            {"entity_name": entity_name, "entity_type": entity_type, "limit": limit},
        )
        return await self._cached_output(
            payload,
            lambda: self.base.search_by_entity(entity_name, entity_type, limit),
        )

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """全文读取受权限与文档版本影响更大，保持委托而不进入通用查询缓存。"""
        return await self.base.get_document(doc_id, include_full_text)

    async def _cached_output(
        self,
        payload: str,
        loader: Callable[[], Awaitable[RetrievalOutput]],
    ) -> RetrievalOutput:
        key = runtime_cache_key("retrieval", self.cache_identity, payload)

        async def load(keys: list[str]) -> dict[str, str]:
            if keys != [key]:
                raise ValueError("检索缓存加载器收到非预期键")
            output = await loader()
            return {key: output.model_dump_json()}

        cached = await self.cache.get_or_load_many(
            [key],
            ttl_seconds=settings.retrieval_cache_ttl_seconds,
            loader=load,
        )
        try:
            return RetrievalOutput.model_validate_json(cached[key])
        except (TypeError, ValueError, json.JSONDecodeError):
            await self.cache.delete(key)
            return await loader()


class SimpleBM25:
    """轻量 BM25 后备实现，避免测试环境强依赖外部包。"""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.tokenized_docs = tokenized_docs
        self.k1 = k1
        self.b = b
        self.doc_freqs = [Counter(doc) for doc in tokenized_docs]
        self.doc_lengths = [len(doc) for doc in tokenized_docs]
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.idf = self._calculate_idf()

    def _calculate_idf(self) -> dict[str, float]:
        doc_count = len(self.tokenized_docs)
        term_doc_count: Counter[str] = Counter()
        for doc in self.tokenized_docs:
            term_doc_count.update(set(doc))

        return {
            term: math.log(1 + (doc_count - count + 0.5) / (count + 0.5))
            for term, count in term_doc_count.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        for index, freqs in enumerate(self.doc_freqs):
            doc_len = self.doc_lengths[index] or 1
            score = 0.0
            for token in query_tokens:
                freq = freqs.get(token, 0)
                if freq == 0:
                    continue
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / (self.avgdl or 1))
                score += self.idf.get(token, 0.0) * freq * (self.k1 + 1) / denominator
            scores.append(score)
        return scores


class InMemoryRetriever:
    """基于种子语料的内存 BM25 检索实现。"""

    def __init__(self, reports_path: Path | None = None):
        self.reports_path = reports_path or default_reports_path()
        self.documents = load_documents(self.reports_path)
        self.tokenized_docs = [
            tokenize(document_text_for_embedding(doc)) for doc in self.documents
        ]
        self.bm25 = self._build_bm25(self.tokenized_docs)

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """执行 BM25 检索，并按过滤条件裁剪结果。"""
        _validate_search_args(query, top_k)
        filters = filters or {}
        query_tokens = tokenize(query)
        raw_scores = self._score(query_tokens)
        max_score = max(raw_scores) if raw_scores else 0.0

        ranked: list[tuple[float, dict[str, Any]]] = []
        for score, doc in zip(raw_scores, self.documents):
            if not _match_filters(doc, filters):
                continue
            normalized = score / max_score if max_score > 0 else 0.0
            bonus = _entity_bonus(query, doc)
            ranked.append((min(normalized + bonus, 1.0), doc))

        ranked.sort(key=lambda item: (-item[0], _date_sort_key(item[1]), item[1]["doc_id"]))
        selected = ranked[:top_k]
        results = [self._to_result(doc, score, query_tokens) for score, doc in selected]
        gaps = [] if results else ["未在样例研报库中检索到相关文档"]

        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=gaps,
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """按实体字段进行精确匹配。"""
        _validate_entity_args(entity_name, limit)
        matched = [doc for doc in self.documents if match_entity(doc, entity_name)]
        matched.sort(key=lambda doc: (doc["publish_date"], doc["doc_id"]), reverse=True)
        results = [
            self._to_result(doc, 1.0, tokenize(entity_name))
            for doc in matched[:limit]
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
        """按文档 ID 获取单篇文档。"""
        return read_document(self.documents, doc_id, include_full_text)

    def _build_bm25(self, tokenized_docs: list[list[str]]):
        if BM25Okapi is not None:
            return BM25Okapi(tokenized_docs)
        return SimpleBM25(tokenized_docs)

    def _score(self, query_tokens: list[str]) -> list[float]:
        scores = self.bm25.get_scores(query_tokens)
        return [float(score) for score in scores]

    def _to_result(
        self,
        doc: dict[str, Any],
        score: float,
        query_tokens: list[str],
    ) -> RetrievalResult:
        return document_to_result(doc, score, query_tokens)


class DenseRetriever:
    """基于 embedding 余弦相似度的内存向量检索实现。"""

    def __init__(
        self,
        embedder: Embedder | None = None,
        cache: EmbeddingCacheStore | None = None,
        reports_path: Path | None = None,
    ):
        self.reports_path = reports_path or default_reports_path()
        self.documents = load_documents(self.reports_path)
        self.embedder = embedder or build_embedder()
        self.cache = cache or RuntimeEmbeddingCache()
        self._document_vectors: list[list[float]] | None = None
        self._lexical_delegate: InMemoryRetriever | None = None

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """执行纯向量检索。"""
        _validate_search_args(query, top_k)
        filters = filters or {}
        query_tokens = tokenize(query)
        await self._ensure_document_vectors()
        query_vector = (await self.cache.embed_with_cache(self.embedder, [query]))[0]

        ranked: list[tuple[float, dict[str, Any]]] = []
        for doc, doc_vector in zip(self.documents, self._document_vectors or []):
            if not _match_filters(doc, filters):
                continue
            cosine = cosine_similarity(query_vector, doc_vector)
            normalized = max(0.0, min((cosine + 1) / 2, 1.0))
            ranked.append((normalized, doc))

        ranked.sort(key=lambda item: (-item[0], _date_sort_key(item[1]), item[1]["doc_id"]))
        selected = ranked[:top_k]
        results = [document_to_result(doc, score, query_tokens) for score, doc in selected]
        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=[] if results else ["未在样例研报库中检索到相关文档"],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """实体检索保持精确匹配，委托 BM25 后端。"""
        return await self._lexical().search_by_entity(entity_name, entity_type, limit)

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """文档读取保持精确 ID 匹配。"""
        return await self._lexical().get_document(doc_id, include_full_text)

    async def _ensure_document_vectors(self) -> None:
        if self._document_vectors is not None:
            return
        texts = [document_text_for_embedding(doc) for doc in self.documents]
        self._document_vectors = await self.cache.embed_with_cache(self.embedder, texts)

    def _lexical(self) -> InMemoryRetriever:
        if self._lexical_delegate is None:
            self._lexical_delegate = InMemoryRetriever(self.reports_path)
        return self._lexical_delegate


class HybridRetriever:
    """BM25 与 Dense 通过 RRF 融合的检索实现。"""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        rrf_k: int = 60,
        weights: tuple[float, float] = (0.2, 0.8),
        pool: int = 50,
    ):
        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k
        self.weights = weights
        self.pool = pool

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """并行执行 BM25 与 Dense 检索后做 RRF 融合。"""
        _validate_search_args(query, top_k)
        lexical_output, dense_output = await asyncio.gather(
            self.lexical.search(query, filters=filters, top_k=self.pool),
            self.dense.search(query, filters=filters, top_k=self.pool),
        )
        rankings = [
            [result.doc_id for result in lexical_output.results],
            [result.doc_id for result in dense_output.results],
        ]
        fusion_scores = reciprocal_rank_fusion(
            rankings,
            rrf_k=self.rrf_k,
            weights=list(self.weights),
        )
        if not fusion_scores:
            return RetrievalOutput(
                query=query,
                total_results=0,
                results=[],
                confidence="low",
                gaps=["未在样例研报库中检索到相关文档"],
            )

        result_map = _merge_result_candidates(lexical_output.results, dense_output.results)
        max_score = max(fusion_scores.values())
        ordered_ids = sorted(
            fusion_scores,
            key=lambda doc_id: (-fusion_scores[doc_id], doc_id),
        )[:top_k]
        results: list[RetrievalResult] = []
        for doc_id in ordered_ids:
            candidate = result_map[doc_id].model_copy()
            candidate.relevance_score = round(fusion_scores[doc_id] / max_score, 4)
            results.append(candidate)

        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=[] if results else ["未在样例研报库中检索到相关文档"],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """实体检索委托 BM25 后端。"""
        return await self.lexical.search_by_entity(entity_name, entity_type, limit)

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """文档读取委托 BM25 后端。"""
        return await self.lexical.get_document(doc_id, include_full_text)


class RerankRetriever:
    """在现有检索器粗排结果之上增加 reranker 精排。"""

    def __init__(
        self,
        base: Retriever,
        reranker: Reranker | None = None,
        cache: RerankCacheStore | None = None,
        candidate_pool: int = 20,
    ):
        self.base = base
        self.reranker = reranker or DashScopeReranker()
        self.cache = cache or RuntimeRerankCache()
        self.candidate_pool = candidate_pool

    async def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        """先用 base 召回候选池，再用 reranker 精排截断。"""
        _validate_search_args(query, top_k)
        pool_size = min(max(top_k, self.candidate_pool), 50)
        candidate_output = await self.base.search(query, filters=filters, top_k=pool_size)
        candidates = candidate_output.results
        if not candidates:
            return RetrievalOutput(
                query=query,
                total_results=0,
                results=[],
                confidence="low",
                gaps=candidate_output.gaps or ["未在样例研报库中检索到相关文档"],
            )

        texts = [_text_for_rerank(result) for result in candidates]
        scores = await self.cache.rerank_with_cache(self.reranker, query, texts)
        normalized_scores = _normalize_scores(scores)
        ranked = sorted(
            enumerate(zip(candidates, normalized_scores)),
            key=lambda item: (-item[1][1], item[0]),
        )[:top_k]

        results: list[RetrievalResult] = []
        for _index, (candidate, score) in ranked:
            reranked = candidate.model_copy()
            reranked.relevance_score = round(score, 4)
            results.append(reranked)

        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results,
            confidence=_confidence(len(results), top_k),
            gaps=[] if results else candidate_output.gaps,
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        """实体检索委托 base 后端。"""
        return await self.base.search_by_entity(entity_name, entity_type, limit)

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, Any]:
        """文档读取委托 base 后端。"""
        return await self.base.get_document(doc_id, include_full_text)


def build_retriever(
    backend: str | None = None,
    embedder: Embedder | None = None,
    cache: EmbeddingCacheStore | None = None,
    reranker: Reranker | None = None,
    rerank_cache: RerankCacheStore | None = None,
    reports_path: Path | None = None,
) -> Retriever:
    """按配置构建检索后端，默认保持 BM25 行为。"""
    selected_backend = (backend or settings.retriever_backend).lower()
    if selected_backend == "bm25":
        retriever: Retriever = InMemoryRetriever(reports_path=reports_path)
    elif selected_backend == "dense":
        retriever = DenseRetriever(embedder=embedder, cache=cache, reports_path=reports_path)
    elif selected_backend == "hybrid":
        lexical = InMemoryRetriever(reports_path=reports_path)
        dense = DenseRetriever(embedder=embedder, cache=cache, reports_path=reports_path)
        retriever = HybridRetriever(lexical=lexical, dense=dense)
    elif selected_backend == "rerank":
        lexical = InMemoryRetriever(reports_path=reports_path)
        dense = DenseRetriever(embedder=embedder, cache=cache, reports_path=reports_path)
        base = HybridRetriever(lexical=lexical, dense=dense)
        retriever = RerankRetriever(base=base, reranker=reranker, cache=rerank_cache)
    elif selected_backend == "es":
        # 懒导入：未装 elasticsearch 时不影响其它后端
        from src.services.es_retriever import ElasticsearchRetriever

        retriever = ElasticsearchRetriever(embedder=embedder, cache=cache)
    elif selected_backend == "milvus":
        # 懒导入：未装 pymilvus 时不影响其它后端
        from src.services.milvus_retriever import MilvusRetriever

        retriever = MilvusRetriever(embedder=embedder, cache=cache)
    else:
        raise ValueError(f"未知检索后端: {selected_backend}")

    # 评测会显式传入 JSON 快照缓存，不能让短 TTL 运行时查询缓存污染它的可重复口径。
    if cache is not None or rerank_cache is not None:
        return retriever
    return CachedRetriever(
        retriever,
        cache_identity=_retrieval_cache_identity(selected_backend, reports_path),
    )


def _cache_payload(operation: str, arguments: dict[str, Any]) -> str:
    """稳定序列化检索参数，再由运行时缓存层做 HMAC，避免 key 受字典顺序影响。"""
    return json.dumps(
        {"operation": operation, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _retrieval_cache_identity(backend: str, reports_path: Path | None) -> str:
    """把后端、索引/语料和人工维护的数据版本纳入缓存隔离维度。"""
    return "|".join(
        [
            backend,
            settings.retrieval_cache_data_version,
            settings.es_index,
            settings.es_mode,
            settings.embedding_model,
            settings.reranker_model,
            str(reports_path or settings.reports_path),
        ]
    )


def _validate_search_args(query: str, top_k: int) -> None:
    if not query.strip():
        raise ValueError("query 不能为空")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k 必须在 1 到 50 之间")


def _validate_entity_args(entity_name: str, limit: int) -> None:
    if not entity_name.strip():
        raise ValueError("entity_name 不能为空")
    if limit < 1 or limit > 50:
        raise ValueError("limit 必须在 1 到 50 之间")


def _merge_result_candidates(
    lexical_results: list[RetrievalResult],
    dense_results: list[RetrievalResult],
) -> dict[str, RetrievalResult]:
    merged: dict[str, RetrievalResult] = {}
    for result in [*lexical_results, *dense_results]:
        current = merged.get(result.doc_id)
        if current is None or len(result.key_excerpt) > len(current.key_excerpt):
            merged[result.doc_id] = result
    return merged


def _text_for_rerank(result: RetrievalResult) -> str:
    """提取 reranker 使用的候选文本。"""
    return "\n".join([result.title, result.key_excerpt])


def _normalize_scores(scores: list[float]) -> list[float]:
    """把 rerank 原始分归一化到 [0, 1]。"""
    if not scores:
        return []
    if min(scores) >= 0.0 and max(scores) <= 1.0:
        return [max(0.0, min(score, 1.0)) for score in scores]

    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [1.0 if max_score > 0 else 0.0 for _score in scores]
    return [(score - min_score) / (max_score - min_score) for score in scores]
