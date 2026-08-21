"""测试引用忠实度校验"""

import pytest

from src.eval.citation_audit import audit_citations
from src.models.schemas import AnalysisOutput


def test_audit_citations_detects_invalid_and_uncited_facts():
    """审计器应捕获越界引用、数据引用和未标注事实。"""
    analysis = AnalysisOutput(
        title="测试报告",
        executive_summary="测试摘要",
        current_state={"description": "测试状态"},
        key_data_points=[
            {"metric": "政策", "value": "保持流动性合理充裕", "source": "[Doc-1]"},
            {"metric": "伪造引用", "value": "越界", "source": "[Doc-9]"},
            {"metric": "DR007", "value": "1.80%", "source": "数据:DR007"},
            {"metric": "无来源事实", "value": "缺少引用", "source": "无来源"},
        ],
        driving_factors=[
            {
                "factor": "政策因素",
                "category": "policy",
                "direction": "positive",
                "description": "测试因素",
                "evidence": "[Doc-2] 提到政策支持。",
            }
        ],
        outlook={},
        risks=[],
    )
    retrieved_docs = [{"doc_id": "D1"}, {"doc_id": "D2"}, {"doc_id": "D3"}]

    result = audit_citations(analysis, retrieved_docs)

    assert result.total_doc_citations == 3
    assert result.valid_doc_citations == 2
    assert result.invalid_doc_citations == ["[Doc-9]"]
    assert result.data_citations == 1
    assert result.citation_coverage == pytest.approx(4 / 5)
    assert result.citation_validity == pytest.approx(2 / 3)
    assert result.faithfulness_score == pytest.approx(2 / 3)  # 旧字段兼容别名
    assert result.fact_claim_count == 5
    assert result.has_uncited_facts is True


def test_audit_citations_marks_data_source_as_covered_but_not_structurally_verifiable():
    """数据标记可覆盖来源要求，但本审计器不把它伪装成可验证的文档引用。"""
    analysis = AnalysisOutput(
        title="纯数据报告",
        executive_summary="测试摘要",
        current_state={},
        key_data_points=[
            {"metric": "DR007", "value": "1.80%", "source": "数据:DR007"},
        ],
        driving_factors=[],
        outlook={},
        risks=[],
    )

    result = audit_citations(analysis, [])

    assert result.total_doc_citations == 0
    assert result.citation_coverage == 1.0
    assert result.citation_validity is None
    assert result.faithfulness_score == 1.0  # 兼容旧调用方
    assert result.data_citations == 1
    assert result.has_uncited_facts is False


def test_audit_citations_supports_evidence_markers():
    """审计器应同时支持 Evidence Pack 的 [E1] 引用。"""
    analysis = AnalysisOutput(
        title="证据包报告",
        executive_summary="测试摘要",
        current_state={},
        key_data_points=[
            {"metric": "政策", "value": "保持流动性合理充裕", "source": "[E1]"},
            {"metric": "伪造证据", "value": "越界", "source": "[Evidence-9]"},
        ],
        driving_factors=[],
        outlook={},
        risks=[],
    )
    evidence_pack = {"items": [{"evidence_id": "E1"}, {"evidence_id": "E2"}]}

    result = audit_citations(analysis, [], evidence_pack)

    assert result.total_evidence_citations == 2
    assert result.valid_evidence_citations == 1
    assert result.invalid_evidence_citations == ["[E9]"]
    assert result.citation_validity == pytest.approx(1 / 2)
    assert result.has_uncited_facts is False
