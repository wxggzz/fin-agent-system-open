"""测试 RRF 融合策略"""

import pytest

from src.services.fusion import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_known_values():
    """RRF 应按 1-based 排名和权重计算分数。"""
    scores = reciprocal_rank_fusion(
        [["A", "B", "A"], ["B", "C"]],
        rrf_k=10,
        weights=[2.0, 1.0],
    )

    assert scores["A"] == pytest.approx(2.0 / 11)
    assert scores["B"] == pytest.approx(2.0 / 12 + 1.0 / 11)
    assert scores["C"] == pytest.approx(1.0 / 12)


def test_reciprocal_rank_fusion_rejects_weight_length_mismatch():
    """权重数量与 ranking 数量不一致时应报错。"""
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([["A"], ["B"]], weights=[1.0])


def test_reciprocal_rank_fusion_empty_rankings():
    """空输入应返回空结果。"""
    assert reciprocal_rank_fusion([]) == {}
