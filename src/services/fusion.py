"""检索结果融合策略"""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """按 RRF 公式融合多路召回结果。"""
    if not rankings:
        return {}

    selected_weights = weights or [1.0] * len(rankings)
    if len(selected_weights) != len(rankings):
        raise ValueError("weights 长度必须与 rankings 一致")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, selected_weights):
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rrf_k + rank)
    return scores
