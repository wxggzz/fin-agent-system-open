"""测试 BGE-M3 自托管 embedding 与 embedder 工厂（离线，注入 mock 模型）。"""

from __future__ import annotations

import pytest

from src.services.embeddings import (
    BGEM3Embedder,
    DashScopeEmbedder,
    HashingEmbedder,
    build_embedder,
)


class FakeBGEModel:
    """BGEM3FlagModel.encode 的替身：返回 dense_vecs。"""

    def __init__(self, vectors: list[list[float]]):
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return {"dense_vecs": self.vectors[: len(texts)]}


@pytest.mark.asyncio
async def test_bge_m3_encodes_and_l2_normalizes():
    """取 dense_vecs 并做 L2 归一化。"""
    model = FakeBGEModel([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
    embedder = BGEM3Embedder(model=model)

    vectors = await embedder.embed(["a", "b"])

    assert vectors[0] == [0.6, 0.8, 0.0]
    assert vectors[1] == [0.0, 0.0, 1.0]
    assert model.calls == [["a", "b"]]


@pytest.mark.asyncio
async def test_bge_m3_embed_empty_returns_empty():
    """空输入直接返回空，不触模型。"""
    model = FakeBGEModel([])
    embedder = BGEM3Embedder(model=model)
    assert await embedder.embed([]) == []
    assert model.calls == []


def test_bge_m3_model_id_defaults_to_setting():
    embedder = BGEM3Embedder(model=FakeBGEModel([]))
    assert "bge-m3" in embedder.model_id.lower()


def test_build_embedder_factory():
    """工厂按 provider 返回对应 embedder；未知 provider 抛错。"""
    assert isinstance(build_embedder("dashscope"), DashScopeEmbedder)
    assert isinstance(build_embedder("hashing"), HashingEmbedder)
    assert isinstance(build_embedder("bge-m3"), BGEM3Embedder)
    with pytest.raises(ValueError):
        build_embedder("nope")
