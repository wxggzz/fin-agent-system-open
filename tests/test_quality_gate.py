"""测试 CI 质量门禁判断逻辑。"""

from __future__ import annotations

from src.eval.ablation import AblationReport, AblationRow
from src.eval.quality_gate import evaluate_evidence_coverage, evaluate_quality_gate
from src.eval.retrieval_eval import RetrievalEvalReport
from src.services.rag.schemas import EvidencePack


def test_quality_gate_passes_with_current_shape_metrics():
    """达到最低检索与消融门槛时应通过。"""
    result = evaluate_quality_gate(_retrieval_report(), _ablation_report())

    assert result.passed is True
    assert result.failures == []
    assert "bm25_recall@k" in result.summary
    assert "evidence_coverage" in result.summary


def test_quality_gate_fails_when_metrics_regress():
    """关键指标回退时应返回失败原因，供 CI 非 0 退出。"""
    report = _retrieval_report(mean_recall_at_k=0.1, mrr=0.1, num_cases=3)
    ablation = _ablation_report(overall_delta=-0.2, hard_delta=0.0)

    result = evaluate_quality_gate(report, ablation)

    assert result.passed is False
    assert any("样本数不足" in failure for failure in result.failures)
    assert any("BM25 baseline recall" in failure for failure in result.failures)
    assert any("hybrid overall" in failure for failure in result.failures)


def test_quality_gate_fails_when_evidence_pack_is_weak():
    """证据包覆盖不足时应被质量门禁识别。"""
    weak_pack = EvidencePack(
        query="测试问题",
        variants=[],
        items=[],
        coverage="low",
        gaps=["无证据"],
    )

    result = evaluate_quality_gate(_retrieval_report(), _ablation_report(), weak_pack)

    assert result.passed is False
    assert any("Evidence Pack" in failure for failure in result.failures)


def test_evidence_coverage_passes_with_diverse_items():
    """至少两条证据且覆盖两类支撑类型时通过证据覆盖校验。"""
    pack = EvidencePack.model_validate(
        {
            "query": "测试",
            "variants": [],
            "coverage": "high",
            "gaps": [],
            "items": [
                _evidence_item("E1", "policy"),
                _evidence_item("E2", "market_view"),
            ],
        }
    )

    assert evaluate_evidence_coverage(pack) == []


def _retrieval_report(
    *,
    mean_recall_at_k: float = 0.70,
    mrr: float = 0.70,
    num_cases: int = 14,
) -> RetrievalEvalReport:
    per_category = {
        name: {"recall_at_k": 0.7, "precision_at_k": 0.3, "mrr": 0.7}
        for name in ["trend", "policy", "lookup", "compare", "multi_hop"]
    }
    return RetrievalEvalReport(
        k=5,
        num_cases=num_cases,
        mean_recall_at_k=mean_recall_at_k,
        mean_precision_at_k=0.3,
        mrr=mrr,
        per_category=per_category,
        cases=[],
    )


def _evidence_item(evidence_id: str, support_type: str) -> dict:
    return {
        "evidence_id": evidence_id,
        "doc_id": f"doc-{evidence_id}",
        "title": f"{evidence_id} 标题",
        "source": "测试来源",
        "publish_date": "2026-06-01",
        "doc_type": "research_report",
        "excerpt": "测试证据片段",
        "relevance_score": 0.9,
        "matched_variant": "测试",
        "support_type": support_type,
        "risk_flags": [],
        "metadata": {},
    }


def _ablation_report(
    *,
    overall_delta: float = 0.2,
    hard_delta: float = 0.5,
) -> AblationReport:
    rows = [
        AblationRow(backend="bm25", recall_at_k=0.7, precision_at_k=0.3, mrr=0.7),
        AblationRow(backend="dense", recall_at_k=0.9, precision_at_k=0.35, mrr=0.8),
        AblationRow(backend="hybrid", recall_at_k=0.9, precision_at_k=0.35, mrr=0.75),
    ]
    return AblationReport(
        k=5,
        num_cases=14,
        overall=rows,
        per_category={},
        hard_subset=rows,
        delta_hybrid_minus_bm25={
            "overall_recall_at_k": overall_delta,
            "overall_mrr": 0.1,
            "hard_subset_recall_at_k": hard_delta,
            "hard_subset_mrr": 0.3,
        },
    )
