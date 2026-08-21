"""测试检索评测运行器"""

import pytest

from src.eval.dataset import load_eval_cases
from src.eval.retrieval_eval import RetrievalEvalReport, run_retrieval_eval
from src.services.retrieval import InMemoryRetriever


@pytest.mark.asyncio
async def test_run_retrieval_eval_with_real_dataset():
    """真实标注集应能离线跑出完整报告。"""
    cases = load_eval_cases()
    report = await run_retrieval_eval(InMemoryRetriever(), cases, k=5)

    assert isinstance(report, RetrievalEvalReport)
    assert report.num_cases == len(cases)
    assert set(report.per_category) == {case.category for case in cases}
    assert _in_unit_interval(report.mean_recall_at_k)
    assert _in_unit_interval(report.mean_precision_at_k)
    assert _in_unit_interval(report.mrr)
    assert report.mean_ndcg_at_k is None
    assert report.average_latency_ms >= 0
    assert report.p95_latency_ms >= 0
    assert all(_in_unit_interval(case.recall_at_k) for case in report.cases)
    assert all(_in_unit_interval(case.precision_at_k) for case in report.cases)
    assert all(_in_unit_interval(case.reciprocal_rank) for case in report.cases)
    assert all(case.ndcg_at_k is None for case in report.cases)

    factual_hits = [
        case
        for case in report.cases
        if case.category == "factual_lookup" and case.recall_at_k > 0
    ]
    assert len(factual_hits) >= 2


def _in_unit_interval(value: float) -> bool:
    return 0 <= value <= 1
