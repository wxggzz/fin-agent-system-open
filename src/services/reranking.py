"""Reranker 抽象、离线实现与持久化缓存。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

import httpx

from src.config.settings import settings
from src.services.corpus import PROJECT_ROOT
from src.services.embeddings import HashingEmbedder, cosine_similarity
from src.services.runtime_cache import build_runtime_value_cache, runtime_cache_key

DEFAULT_RERANK_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "rerank.json"


class Reranker(Protocol):
    """Reranker 模型协议，返回值顺序必须与输入 documents 对齐。"""

    model_id: str

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """批量计算 query 与每篇候选文档的相关性分数。"""


class RerankCacheStore(Protocol):
    """精排缓存最小协议：离线快照与线上两级缓存可以无感替换。"""

    async def rerank_with_cache(
        self,
        reranker: Reranker,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """命中缓存或调用 reranker 后返回与输入同序的分数。"""


class DashScopeReranker:
    """调用 DashScope 文本排序 API 的真实 reranker。"""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        self.model_id = model or settings.reranker_model
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.reranker_base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """调用真实 rerank 服务，按输入顺序返回 relevance_score。"""
        if not documents:
            return []
        if not self.api_key:
            raise ValueError("缺少 LLM_API_KEY，无法调用 DashScope rerank")

        # 真实接口契约以 DashScope 官方文档为准；该 live 路径不进入 CI。
        payload = {
            "model": self.model_id,
            "input": {
                "query": query,
                "documents": documents,
            },
            "parameters": {"return_documents": False},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # 对瞬时网络/5xx 失败做有界重试，提升真实接口调用的稳健性。
        data = await self._post_with_retry(payload, headers)

        scores = [0.0] * len(documents)
        for item in data.get("output", {}).get("results", []):
            index = int(item.get("index", -1))
            if 0 <= index < len(scores):
                scores[index] = float(item.get("relevance_score", 0.0))
        return scores

    async def _post_with_retry(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        """对瞬时网络/5xx 失败做有界指数退避重试。"""
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(self.base_url, headers=headers, json=payload)
                    response.raise_for_status()
                    return response.json()
            except httpx.HTTPError as error:
                last_error = error
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(self.retry_backoff * attempt)
        raise last_error  # 理论不可达：循环要么 return 要么 raise


class HashingReranker:
    """离线确定性 reranker，用于无 Key 单测和消融兜底。"""

    def __init__(self, embedder: HashingEmbedder | None = None):
        self.embedder = embedder or HashingEmbedder()
        self.model_id = f"hashing-rerank-{self.embedder.model_id}"

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """复用 HashingEmbedder 的语义别名机制，用余弦相似度作为精排分。"""
        if not documents:
            return []

        vectors = await self.embedder.embed([query, *documents])
        query_vector = vectors[0]
        return [
            max(0.0, min(cosine_similarity(query_vector, doc_vector), 1.0))
            for doc_vector in vectors[1:]
        ]


class RerankCache:
    """基于 JSON 文件的 rerank 分数持久化缓存，仅用于离线消融复现。"""

    def __init__(self, path: Path | None = None):
        self.path = path or DEFAULT_RERANK_CACHE_PATH
        self._scores: dict[str, float] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            self._scores = {key: float(value) for key, value in raw.items()}

    def get(self, model_id: str, query: str, document: str) -> float | None:
        """读取单条缓存。"""
        return self._scores.get(self.cache_key(model_id, query, document))

    def put(self, model_id: str, query: str, document: str, score: float) -> None:
        """写入单条缓存。"""
        self._scores[self.cache_key(model_id, query, document)] = float(score)

    async def rerank_with_cache(
        self,
        reranker: Reranker,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """命中缓存时直接返回；仅对缺失文档调用真实 reranker。"""
        outputs: list[float | None] = [None] * len(documents)
        missing_documents: list[str] = []
        missing_indexes: list[int] = []

        for index, document in enumerate(documents):
            cached = self.get(reranker.model_id, query, document)
            if cached is not None:
                outputs[index] = cached
                continue
            missing_indexes.append(index)
            missing_documents.append(document)

        if missing_documents:
            new_scores = await reranker.rerank(query, missing_documents)
            if len(new_scores) != len(missing_documents):
                raise ValueError("Reranker 返回分数数量与输入文档数量不一致")
            for index, document, score in zip(missing_indexes, missing_documents, new_scores):
                self.put(reranker.model_id, query, document, score)
                outputs[index] = float(score)
            self.save()

        if any(score is None for score in outputs):
            raise RuntimeError("RerankCache 输出缺少分数")
        return [float(score) for score in outputs]

    def save(self) -> None:
        """保存缓存快照。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._scores, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def cache_key(model_id: str, query: str, doc_text: str) -> str:
        """生成包含模型 ID、query 和文档文本的稳定缓存 key。"""
        payload = f"{model_id}\n{query}\n{doc_text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class RuntimeRerankCache:
    """线上 rerank 缓存：L1 内存 + 可选 Redis L2 + 同键 single-flight。"""

    def __init__(self, value_cache=None, ttl_seconds: int | None = None):
        self.value_cache = value_cache or build_runtime_value_cache("rerank")
        self.ttl_seconds = ttl_seconds or settings.rerank_cache_ttl_seconds

    async def rerank_with_cache(
        self,
        reranker: Reranker,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """按模型、query、候选文本缓存分数；候选顺序不进入 key，保证命中可复用。"""
        if not documents:
            return []
        key_to_document = {
            runtime_cache_key("rerank", reranker.model_id, f"{query}\n{document}"): document
            for document in dict.fromkeys(documents)
        }

        async def load(keys: list[str]) -> dict[str, str]:
            pending_documents = [key_to_document[key] for key in keys]
            scores = await reranker.rerank(query, pending_documents)
            if len(scores) != len(pending_documents):
                raise ValueError("Reranker 返回分数数量与输入文档数量不一致")
            return {
                key: json.dumps(float(score), ensure_ascii=False)
                for key, score in zip(keys, scores, strict=True)
            }

        payloads = await self.value_cache.get_or_load_many(
            list(key_to_document),
            ttl_seconds=self.ttl_seconds,
            loader=load,
        )
        return [
            float(payloads[runtime_cache_key("rerank", reranker.model_id, f"{query}\n{document}")])
            for document in documents
        ]
