"""测试运行时语义缓存：Redis 共享、single-flight 与故障降级。"""

from __future__ import annotations

import asyncio

import pytest

from src.models.schemas import RetrievalOutput, RetrievalResult
from src.observability.metrics import render_prometheus, reset_metrics
from src.services.embeddings import RuntimeEmbeddingCache
from src.services.reranking import RuntimeRerankCache
from src.services.retrieval import CachedRetriever
from src.services.runtime_cache import RuntimeValueCache


class FakeRedis:
    """最小 Redis 替身，验证缓存协议而不依赖真实服务。"""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key: str) -> bytes | None:
        value = self.values.get(key)
        return value.encode("utf-8") if value is not None else None

    async def set(self, key: str, value: str, ex: int) -> None:
        self.values[key] = value
        self.ttls[key] = ex

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)
        self.ttls.pop(key, None)


class BrokenRedis:
    """模拟 Redis 短暂故障，缓存必须 fail-open。"""

    async def get(self, key: str) -> None:
        raise ConnectionError("redis unavailable")

    async def set(self, key: str, value: str, ex: int) -> None:
        raise ConnectionError("redis unavailable")


class CountingEmbedder:
    model_id = "test-embedding-v1"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        await asyncio.sleep(0.01)
        return [[1.0, 0.0] for _ in texts]


class ExplodingEmbedder:
    model_id = CountingEmbedder.model_id

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("Redis 命中时不应调用 embedding 服务")


class CountingReranker:
    model_id = "test-rerank-v1"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append(documents)
        await asyncio.sleep(0.01)
        return [float(index + 1) / 10 for index, _ in enumerate(documents)]


class CountingRetriever:
    """计数检索器，验证查询结果缓存不会重复访问后端。"""

    def __init__(self) -> None:
        self.search_calls = 0

    async def search(
        self,
        query: str,
        filters: dict[str, object] | None = None,
        top_k: int = 5,
    ) -> RetrievalOutput:
        self.search_calls += 1
        await asyncio.sleep(0.01)
        return RetrievalOutput(
            query=query,
            total_results=1,
            results=[
                RetrievalResult(
                    doc_id="DOC-1",
                    title="测试研报",
                    source="测试",
                    publish_date="2026-08-01",
                    doc_type="report",
                    relevance_score=0.9,
                    key_excerpt="资金面测试摘要",
                )
            ],
            confidence="high",
            gaps=[],
        )

    async def search_by_entity(
        self,
        entity_name: str,
        entity_type: str = "auto",
        limit: int = 10,
    ) -> RetrievalOutput:
        return await self.search(entity_name, top_k=limit)

    async def get_document(
        self,
        doc_id: str,
        include_full_text: bool = False,
    ) -> dict[str, str]:
        return {"doc_id": doc_id}


@pytest.mark.asyncio
async def test_embedding_runtime_cache_singleflight_coalesces_concurrent_misses() -> None:
    """同一查询并发 miss 时，仅 leader 调用一次 embedding 服务。"""
    reset_metrics()
    cache = RuntimeEmbeddingCache(RuntimeValueCache("embedding", l1_ttl_seconds=60))
    embedder = CountingEmbedder()

    results = await asyncio.gather(
        *(cache.embed_with_cache(embedder, ["DR007"]) for _ in range(8))
    )

    assert embedder.calls == [["DR007"]]
    assert results == [[[1.0, 0.0]]] * 8
    metrics = render_prometheus()
    assert 'cache="embedding",layer="singleflight",outcome="leader"' in metrics
    assert 'cache="embedding",layer="singleflight",outcome="waiter"' in metrics


@pytest.mark.asyncio
async def test_embedding_runtime_cache_reuses_redis_across_instances_without_plaintext_key(
) -> None:
    """不同副本通过 Redis 命中，key 不包含用户 query 明文。"""
    redis = FakeRedis()
    first = RuntimeEmbeddingCache(RuntimeValueCache("embedding", redis_client=redis))
    second = RuntimeEmbeddingCache(RuntimeValueCache("embedding", redis_client=redis))
    embedder = CountingEmbedder()

    assert await first.embed_with_cache(embedder, ["美元人民币中间价"]) == [[1.0, 0.0]]
    assert await second.embed_with_cache(ExplodingEmbedder(), ["美元人民币中间价"]) == [
        [1.0, 0.0]
    ]
    assert embedder.calls == [["美元人民币中间价"]]
    assert all("美元人民币中间价" not in key for key in redis.values)
    assert set(redis.ttls.values()) == {86400}


@pytest.mark.asyncio
async def test_runtime_embedding_cache_redis_failure_does_not_break_model_call() -> None:
    """Redis 不可用时回退 L1 + 上游模型，不能把缓存故障扩大为检索故障。"""
    reset_metrics()
    cache = RuntimeEmbeddingCache(RuntimeValueCache("embedding", redis_client=BrokenRedis()))
    embedder = CountingEmbedder()

    vectors = await cache.embed_with_cache(embedder, ["Shibor"])

    assert vectors == [[1.0, 0.0]]
    assert embedder.calls == [["Shibor"]]
    assert 'cache="embedding",layer="l2",outcome="error"' in render_prometheus()


@pytest.mark.asyncio
async def test_rerank_runtime_cache_singleflight_and_redis_reuse() -> None:
    """精排分数同样按模型/查询/候选隔离，并在跨实例时复用 Redis。"""
    redis = FakeRedis()
    first = RuntimeRerankCache(RuntimeValueCache("rerank", redis_client=redis))
    second = RuntimeRerankCache(RuntimeValueCache("rerank", redis_client=redis))
    reranker = CountingReranker()

    concurrent = await asyncio.gather(
        *(first.rerank_with_cache(reranker, "资金面", ["候选A", "候选B"]) for _ in range(5))
    )
    assert reranker.calls == [["候选A", "候选B"]]
    assert concurrent == [[0.1, 0.2]] * 5

    reused = await second.rerank_with_cache(reranker, "资金面", ["候选B", "候选A"])
    assert reused == [0.2, 0.1]
    assert reranker.calls == [["候选A", "候选B"]]
    assert set(redis.ttls.values()) == {21600}


@pytest.mark.asyncio
async def test_retrieval_query_cache_coalesces_and_reuses_redis() -> None:
    """热门检索请求只访问一次后端，另一个实例可从 Redis 复用完整结果。"""
    redis = FakeRedis()
    base = CountingRetriever()
    first = CachedRetriever(
        base,
        cache=RuntimeValueCache("retrieval", redis_client=redis),
        cache_identity="es|reports-v1",
    )

    outputs = await asyncio.gather(
        *(first.search("近期 DR007 走势", {"doc_type": "report"}) for _ in range(6))
    )
    assert base.search_calls == 1
    assert all(output.results[0].doc_id == "DOC-1" for output in outputs)

    second_base = CountingRetriever()
    second = CachedRetriever(
        second_base,
        cache=RuntimeValueCache("retrieval", redis_client=redis),
        cache_identity="es|reports-v1",
    )
    cached = await second.search("近期 DR007 走势", {"doc_type": "report"})
    assert cached.results[0].doc_id == "DOC-1"
    assert second_base.search_calls == 0
    assert set(redis.ttls.values()) == {300}
