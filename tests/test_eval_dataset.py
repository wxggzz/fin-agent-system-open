"""测试评测数据集加载与校验"""

from pathlib import Path

import pytest

from src.eval.dataset import EvalCase, load_eval_cases, load_eval_dataset_metadata, validate_cases

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_ENVIRONMENT_DATASET = PROJECT_ROOT / "data" / "eval" / "test_environment_retrieval_eval.json"
TEST_ENVIRONMENT_REPORTS = PROJECT_ROOT / "data" / "eval" / "test_environment_reports.json"


def test_load_eval_cases_success_and_categories_complete():
    """真实标注集应能加载成功，且条数和类别覆盖满足规格。"""
    cases = load_eval_cases()
    categories = {case.category for case in cases}

    assert len(cases) >= 14
    assert categories == {
        "factual_lookup",
        "trend_analysis",
        "policy_impact",
        "comparison",
        "multi_hop",
    }
    assert sum("lexical-hard" in case.notes for case in cases) >= 3


def test_validate_cases_rejects_unknown_doc_id():
    """未知 doc_id 应被校验拦截，错误信息包含 query_id 和缺失 ID。"""
    case = EvalCase(
        query_id="bad01",
        query="不存在的文档",
        relevant_doc_ids=["RPT-NOT-FOUND"],
        category="factual_lookup",
    )

    with pytest.raises(ValueError) as exc_info:
        validate_cases([case], {"RPT-202605-001"})

    message = str(exc_info.value)
    assert "bad01" in message
    assert "RPT-NOT-FOUND" in message


def test_test_environment_dataset_has_scale_and_hard_negatives():
    """测试环境集必须达到更接近生产的语料和评测规模，且包含语义难例。"""
    cases = load_eval_cases(TEST_ENVIRONMENT_DATASET, TEST_ENVIRONMENT_REPORTS)

    assert len(cases) == 50
    assert {case.category for case in cases} == {
        "factual_lookup",
        "trend_analysis",
        "policy_impact",
        "comparison",
        "multi_hop",
    }
    assert sum("lexical-hard" in case.notes for case in cases) >= 8
    assert all(set(case.relevance) == set(case.relevant_doc_ids) for case in cases)
    assert all(set(case.relevance.values()) <= {1, 2, 3} for case in cases)

    metadata = load_eval_dataset_metadata(TEST_ENVIRONMENT_DATASET)
    assert metadata.dataset_version == "test-environment-retrieval-v1"
    assert metadata.num_cases == 50
    assert metadata.has_graded_relevance is True


def test_graded_relevance_must_match_legacy_relevant_ids():
    """新版等级字段必须与旧版二元 gold 一致，避免两个真值来源漂移。"""
    with pytest.raises(ValueError, match="relevant_doc_ids"):
        EvalCase(
            query_id="bad-grade",
            query="测试",
            relevant_doc_ids=["RPT-202605-001"],
            relevance={"RPT-202605-002": 3},
            category="factual_lookup",
        )
