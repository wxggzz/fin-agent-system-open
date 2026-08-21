"""Embedding 抽象、离线实现与持久化缓存"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Protocol

from openai import AsyncOpenAI

from src.config.settings import settings
from src.services.corpus import (
    PROJECT_ROOT,
    document_text_for_embedding,
    load_documents,
    tokenize,
)
from src.services.runtime_cache import build_runtime_value_cache, runtime_cache_key

DEFAULT_EMBEDDINGS_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "embeddings.json"


class Embedder(Protocol):
    """Embedding 模型协议，返回值统一为 L2 归一化向量。"""

    model_id: str

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """批量生成文本向量。"""


class EmbeddingCacheStore(Protocol):
    """向量缓存最小协议：离线快照与线上两级缓存可以无感替换。"""

    async def embed_with_cache(self, embedder: Embedder, texts: list[str]) -> list[list[float]]:
        """命中缓存或调用 embedding 后返回与输入同序的向量。"""

    def save(self) -> None:
        """持久化离线快照；运行时缓存可为空操作。"""


class DashScopeEmbedder:
    """通过 OpenAI 兼容接口调用 DashScope embedding 模型。"""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 10,
    ):
        self.model_id = model or settings.embedding_model
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.embedding_base_url
        self.batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """调用真实 embedding 服务并返回归一化向量。"""
        if not texts:
            return []
        if not self.api_key:
            raise ValueError("缺少 LLM_API_KEY，无法调用 DashScope embedding")

        client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await client.embeddings.create(model=self.model_id, input=batch)
            vectors.extend(l2_normalize(list(item.embedding)) for item in response.data)
        return vectors


class HashingEmbedder:
    """离线确定性 embedding，用于无 Key 单测和消融兜底。"""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model_id = f"hashing-{dim}"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """用稳定 hash 将 token 映射为稀疏向量后归一化。"""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in self._tokens(text):
            bucket = _stable_bucket(token, self.dim)
            vector[bucket] += 1.0
        return l2_normalize(vector)

    def _tokens(self, text: str) -> list[str]:
        """纯哈希分词；子类可覆盖以注入语义别名（仅测试夹具用，不在生产代码里）。"""
        return tokenize(text)


class BGEM3Embedder:
    """自托管 BGE-M3 embedding（FlagEmbedding），本地推理、无需云 API。

    model 可注入（测试用 mock）；为 None 时懒加载 BGEM3FlagModel（首次下载约 2GB，需 torch）。
    encode 同步且算力密集，放到 asyncio.to_thread 跑，避免阻塞事件循环。
    """

    def __init__(
        self,
        model_name: str | None = None,
        model: Any | None = None,
        use_fp16: bool = True,
    ):
        self.model_id = model_name or settings.bge_m3_model
        self._model = model
        self.use_fp16 = use_fp16

    @property
    def model(self) -> Any:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(self.model_id, use_fp16=self.use_fp16)
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """本地编码并 L2 归一化（同步推理放到线程池）。"""
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        output = self.model.encode(texts)
        vectors = output["dense_vecs"] if isinstance(output, dict) else output
        return [l2_normalize([float(value) for value in vector]) for vector in vectors]


def build_embedder(provider: str | None = None) -> Embedder:
    """按配置构造 embedder：dashscope（云 API，默认）/ bge-m3（自托管）/ hashing（离线测试）。"""
    selected = (provider or settings.embedding_provider).lower()
    if selected == "dashscope":
        return DashScopeEmbedder()
    if selected == "bge-m3":
        return BGEM3Embedder()
    if selected == "hashing":
        return HashingEmbedder()
    raise ValueError(f"未知 embedding provider: {selected}")


class EmbeddingCache:
    """基于 JSON 文件的 embedding 持久化缓存，仅用于离线预热与可复现实验。"""

    def __init__(self, path: Path | None = None):
        self.path = path or DEFAULT_EMBEDDINGS_CACHE_PATH
        self._vectors: dict[str, list[float]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            self._vectors = {key: [float(value) for value in vector] for key, vector in raw.items()}

    def get(self, model_id: str, text: str) -> list[float] | None:
        """读取单条缓存，模型变化会自然错开 key。"""
        return self._vectors.get(self.cache_key(model_id, text))

    def put(self, model_id: str, text: str, vector: list[float]) -> None:
        """写入单条缓存。"""
        self._vectors[self.cache_key(model_id, text)] = [float(value) for value in vector]

    async def embed_with_cache(self, embedder: Embedder, texts: list[str]) -> list[list[float]]:
        """命中缓存时直接返回；仅对缺失文本调用真实 embedder。"""
        outputs: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indexes: list[int] = []

        for index, text in enumerate(texts):
            cached = self.get(embedder.model_id, text)
            if cached is not None:
                outputs[index] = cached
                continue
            missing_indexes.append(index)
            missing_texts.append(text)

        if missing_texts:
            new_vectors = await embedder.embed(missing_texts)
            for index, text, vector in zip(missing_indexes, missing_texts, new_vectors):
                normalized = l2_normalize(vector)
                self.put(embedder.model_id, text, normalized)
                outputs[index] = normalized
            self.save()

        return [vector for vector in outputs if vector is not None]

    def save(self) -> None:
        """保存缓存快照。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._vectors, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def cache_key(model_id: str, text: str) -> str:
        """生成包含模型 ID 的稳定缓存 key。"""
        payload = f"{model_id}\n{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class RuntimeEmbeddingCache:
    """线上 embedding 缓存：L1 内存 + 可选 Redis L2 + 批量 single-flight。"""

    def __init__(self, value_cache=None, ttl_seconds: int | None = None):
        self.value_cache = value_cache or build_runtime_value_cache("embedding")
        self.ttl_seconds = ttl_seconds or settings.embedding_cache_ttl_seconds

    async def embed_with_cache(self, embedder: Embedder, texts: list[str]) -> list[list[float]]:
        """按模型和文本隔离缓存，并合并并发 miss 为一次批量 embedding 请求。"""
        if not texts:
            return []
        unique_texts = list(dict.fromkeys(texts))
        key_to_text = {
            runtime_cache_key("embedding", embedder.model_id, text): text for text in unique_texts
        }

        async def load(keys: list[str]) -> dict[str, str]:
            pending_texts = [key_to_text[key] for key in keys]
            vectors = await embedder.embed(pending_texts)
            if len(vectors) != len(pending_texts):
                raise ValueError("Embedder 返回向量数量与输入文本数量不一致")
            return {
                key: json.dumps(l2_normalize(vector), ensure_ascii=False, separators=(",", ":"))
                for key, vector in zip(keys, vectors, strict=True)
            }

        payloads = await self.value_cache.get_or_load_many(
            list(key_to_text),
            ttl_seconds=self.ttl_seconds,
            loader=load,
        )
        decoded: dict[str, list[float]] = {}
        for key, payload in payloads.items():
            raw = json.loads(payload)
            if not isinstance(raw, list):
                raise ValueError("embedding 缓存值不是向量数组")
            decoded[key] = [float(value) for value in raw]
        return [decoded[runtime_cache_key("embedding", embedder.model_id, text)] for text in texts]

    def save(self) -> None:
        """运行时缓存由 TTL 管理，不写入本地快照。"""


async def warm_cache(
    embedder: Embedder | None = None,
    cache: EmbeddingCacheStore | None = None,
    reports_path: Path | None = None,
    eval_path: Path | None = None,
) -> int:
    """预热全部语料文档和评测 query 的 embedding 缓存。"""
    from src.eval.dataset import load_eval_cases

    selected_embedder = embedder or DashScopeEmbedder()
    selected_cache = cache or EmbeddingCache()
    documents = load_documents(reports_path)
    texts = [document_text_for_embedding(doc) for doc in documents]
    texts.extend(case.query for case in load_eval_cases(eval_path, reports_path))
    unique_texts = list(dict.fromkeys(texts))
    await selected_cache.embed_with_cache(selected_embedder, unique_texts)
    selected_cache.save()
    return len(unique_texts)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """计算两个归一化向量的余弦相似度。"""
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right))


def l2_normalize(vector: list[float]) -> list[float]:
    """对向量做 L2 归一化。"""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _stable_bucket(token: str, dim: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % dim
