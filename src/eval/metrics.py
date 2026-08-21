"""检索评测指标纯函数"""

from __future__ import annotations

import math


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """计算 recall@k。"""
    _validate_relevant_ids(relevant_ids)
    _validate_k(k)
    ranked_ids = _deduplicate(retrieved_ids)[:k]
    hits = len(set(ranked_ids) & relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """计算 precision@k，分母固定为 k。"""
    _validate_relevant_ids(relevant_ids)
    _validate_k(k)
    ranked_ids = _deduplicate(retrieved_ids)[:k]
    hits = len(set(ranked_ids) & relevant_ids)
    return hits / k


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """计算首个相关文档的倒数排名。"""
    _validate_relevant_ids(relevant_ids)
    for index, doc_id in enumerate(_deduplicate(retrieved_ids), start=1):
        if doc_id in relevant_ids:
            return 1 / index
    return 0.0


def average_precision(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> float:
    """计算 AP@k，未给 k 时使用完整 retrieved 列表。"""
    _validate_relevant_ids(relevant_ids)
    if k is not None:
        _validate_k(k)

    ranked_ids = _deduplicate(retrieved_ids)
    if k is not None:
        ranked_ids = ranked_ids[:k]

    hit_count = 0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            hit_count += 1
            precision_sum += hit_count / index

    denominator = min(len(relevant_ids), k if k is not None else len(ranked_ids))
    if denominator == 0:
        return 0.0
    return precision_sum / denominator


def ndcg_at_k(retrieved_ids: list[str], relevance: dict[str, int], k: int) -> float:
    """计算带等级相关性的 NDCG@k，重复文档按首次出现稳定去重。"""
    _validate_k(k)
    _validate_relevance(relevance)
    ranked_ids = _deduplicate(retrieved_ids)[:k]
    dcg = sum(
        (2**relevance.get(doc_id, 0) - 1) / math.log2(index + 1)
        for index, doc_id in enumerate(ranked_ids, start=1)
    )
    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = sum(
        (2**grade - 1) / math.log2(index + 1)
        for index, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def _deduplicate(retrieved_ids: list[str]) -> list[str]:
    """按首次出现稳定去重。"""
    seen: set[str] = set()
    output: list[str] = []
    for doc_id in retrieved_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        output.append(doc_id)
    return output


def _validate_relevant_ids(relevant_ids: set[str]) -> None:
    if not relevant_ids:
        raise ValueError("relevant_ids 不能为空")


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k 必须大于 0")


def _validate_relevance(relevance: dict[str, int]) -> None:
    if not relevance:
        raise ValueError("relevance 不能为空")
    invalid = {doc_id: grade for doc_id, grade in relevance.items() if grade not in (1, 2, 3)}
    if invalid:
        raise ValueError("relevance 等级必须是 1、2 或 3")
