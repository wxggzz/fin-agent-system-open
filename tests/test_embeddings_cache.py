"""测试 embedding 缓存"""

import pytest

from src.services.embeddings import EmbeddingCache


class ExplodingEmbedder:
    """只要被调用就失败，用来验证全命中不触网。"""

    model_id = "test-model"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("缓存命中时不应调用 embedder")


def test_embedding_cache_put_get_and_model_isolation(tmp_path):
    """缓存 key 应包含模型 ID，避免不同模型串用。"""
    cache = EmbeddingCache(tmp_path / "embeddings.json")
    cache.put("model-a", "DR007", [1.0, 0.0])

    assert cache.get("model-a", "DR007") == [1.0, 0.0]
    assert cache.get("model-b", "DR007") is None


@pytest.mark.asyncio
async def test_embedding_cache_hit_does_not_call_embedder(tmp_path):
    """全命中时即使 embedder 会抛异常，也应直接返回缓存。"""
    cache = EmbeddingCache(tmp_path / "embeddings.json")
    cache.put("test-model", "query-a", [1.0, 0.0])
    cache.put("test-model", "query-b", [0.0, 1.0])

    vectors = await cache.embed_with_cache(ExplodingEmbedder(), ["query-a", "query-b"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_embedding_cache_save_and_load(tmp_path):
    """缓存保存后应能被新实例读取。"""
    path = tmp_path / "embeddings.json"
    cache = EmbeddingCache(path)
    cache.put("model-a", "text", [0.6, 0.8])
    cache.save()

    loaded = EmbeddingCache(path)

    assert loaded.get("model-a", "text") == [0.6, 0.8]
