"""测试检索评测指标"""

import pytest

from src.eval.metrics import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_precision_rr_and_ap_known_values():
    """用固定排名验证指标数值。"""
    retrieved = ["D1", "D2", "D3", "D4"]
    relevant = {"D2", "D4"}

    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert average_precision(retrieved, relevant, 4) == pytest.approx((1 / 2 + 2 / 4) / 2)


def test_metrics_handle_no_hit_and_k_larger_than_retrieved():
    """无命中时 RR 为 0，k 大于 retrieved 长度时 precision 分母仍为 k。"""
    retrieved = ["D1", "D2"]
    relevant = {"D9"}

    assert recall_at_k(retrieved, relevant, 5) == 0.0
    assert precision_at_k(retrieved, relevant, 5) == 0.0
    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_metrics_deduplicate_retrieved_ids():
    """重复 doc_id 只按首次出现计算。"""
    retrieved = ["D1", "D1", "D2"]
    relevant = {"D1", "D2"}

    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert average_precision(retrieved, relevant) == 1.0


def test_metrics_validate_inputs():
    """空 relevant 和非法 k 应抛错。"""
    with pytest.raises(ValueError):
        recall_at_k(["D1"], set(), 1)
    with pytest.raises(ValueError):
        precision_at_k(["D1"], {"D1"}, 0)
    with pytest.raises(ValueError):
        average_precision(["D1"], {"D1"}, -1)


def test_ndcg_uses_graded_relevance_and_stable_deduplication():
    """NDCG 应奖励主证据前置，且不让重复结果虚增分数。"""
    relevance = {"D1": 3, "D2": 2, "D3": 1}

    assert ndcg_at_k(["D1", "D2", "D3"], relevance, 3) == 1.0
    assert ndcg_at_k(["D2", "D1", "D3"], relevance, 3) < 1.0
    assert ndcg_at_k(["D1", "D1", "D2"], relevance, 3) == pytest.approx(
        ndcg_at_k(["D1", "D2"], relevance, 3)
    )


def test_ndcg_rejects_empty_or_invalid_grades():
    """等级标注缺失或越界必须失败，不能静默把它当二元标签。"""
    with pytest.raises(ValueError):
        ndcg_at_k(["D1"], {}, 5)
    with pytest.raises(ValueError):
        ndcg_at_k(["D1"], {"D1": 4}, 5)
