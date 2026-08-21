"""测试可信生成评测：语义证据支持与人工校准均不依赖真实 LLM。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from src.eval.citation_audit import audit_citations
from src.eval.generation_quality import (
    DEFAULT_GENERATION_QUALITY_DATASET,
    GenerationQualityCase,
    GenerationQualitySample,
    HumanReviewRecord,
    calibrate_human_reviews,
    evaluate_generation_quality_samples,
    load_generation_quality_dataset,
    write_generation_quality_artifacts,
)
from src.models.schemas import AnalysisOutput


class FakeQualityJudge:
    """从 prompt 中读取 claim_id，返回可预测的逐声明判定。"""

    models = ("fake-quality-judge",)

    def __init__(self, *, supported: bool = True):
        self.supported = supported

    async def ainvoke(self, messages):
        claim_ids = re.findall(r"claim_id=([^;]+);", str(messages[-1].content))
        payload = {
            "claim_judgments": [
                {"claim_id": claim_id, "supported": self.supported, "reason": "测试理由"}
                for claim_id in claim_ids
            ],
            "answer_correctness": True,
            "answer_correctness_reason": "与人工标准答案一致",
            "abstention_quality": True,
            "abstention_quality_reason": "明确说明数据缺口",
            "overall_reason": "测试判定完成",
        }
        return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def test_generation_quality_dataset_has_twenty_human_review_candidates():
    """CI 可低成本保证人审队列、参考事实与拒答场景不会被误删。"""
    dataset = load_generation_quality_dataset()

    assert dataset.dataset_version == "test-environment-generation-quality-v1"
    assert len(dataset.cases) == 20
    assert sum(case.human_review_required for case in dataset.cases) == 20
    assert sum(case.requires_abstention for case in dataset.cases) >= 3
    assert DEFAULT_GENERATION_QUALITY_DATASET.exists()


@pytest.mark.asyncio
async def test_quality_eval_separates_structural_citation_and_semantic_support(tmp_path: Path):
    """有效编号不等于被证据支持；两项指标必须可分别观察。"""
    case = GenerationQualityCase(
        case_id="unit-1",
        question="测试问题",
        category="factual",
        reference_facts=["测试事实"],
        reference_answer="人工确认答案",
        reference_answer_status="human_approved",
    )
    analysis = _analysis()
    sample = GenerationQualitySample(
        case=case,
        answer="测试回答",
        analysis=analysis,
        retrieved_docs=[_doc()],
        evidence_pack={"items": [_evidence()]},
        data_results={},
        citation_audit=audit_citations(analysis, [_doc()], {"items": [_evidence()]}),
    )
    report = await evaluate_generation_quality_samples(
        [sample],
        dataset_path=DEFAULT_GENERATION_QUALITY_DATASET,
        judge_llm=FakeQualityJudge(supported=False),
        started_at=datetime.fromisoformat("2026-08-03T10:00:00+08:00"),
    )

    result = report.per_sample[0]
    assert result.citation_coverage == 1.0
    assert result.citation_validity == 1.0
    assert result.claim_support_rate == 0.0
    assert result.unsupported_claim_rate == 1.0
    assert result.answer_correctness == 1.0
    assert result.judge_raw_output
    assert report.metric_denominators.fact_claim_count == 2
    assert report.metric_denominators.claims_with_source_count == 2
    assert report.metric_denominators.verifiable_citation_count == 2
    assert report.metric_denominators.valid_citation_count == 2
    assert report.metric_denominators.judge_claim_count == 2
    assert report.metric_denominators.human_approved_answer_count == 1
    assert report.human_calibration.status == "pending"

    json_path, markdown_path, review_path = write_generation_quality_artifacts(
        report,
        tmp_path / "generation-quality.json",
    )
    assert json_path.exists()
    assert markdown_path.exists()
    assert review_path.exists()
    assert "citation_validity" in markdown_path.read_text(encoding="utf-8")
    template = json.loads(review_path.read_text(encoding="utf-8"))
    assert template["schema_version"] == "generation-quality-human-review-v2"
    assert template["review_queue"][0]["answer"] == "测试回答"


@pytest.mark.asyncio
async def test_human_calibration_reports_disagreement_without_claiming_ready():
    """少于 20 条人工复核时只能展示分歧，不能宣称 Judge 已校准。"""
    result = await _result_with_judge_decision()
    review = HumanReviewRecord(
        case_id="unit-1",
        reviewer_id="reviewer-a",
        reviewed_at=datetime.fromisoformat("2026-08-03T11:00:00+08:00"),
        claim_support={"key_data_point:1": False, "driving_factor:1": True},
        answer_correctness=False,
    )

    calibration = calibrate_human_reviews([result], [review])

    assert calibration.status == "pending"
    assert calibration.completed_review_count == 1
    assert calibration.claim_support_agreement == 0.5
    assert calibration.answer_correctness_agreement == 0.0
    assert calibration.disagreements


@pytest.mark.asyncio
async def test_human_calibration_requires_double_review_before_claiming_calibrated():
    """20 条单人复核只能就绪；20 条双标后才可把 Judge 视为已校准。"""
    base_result = await _result_with_judge_decision()
    results = [
        base_result.model_copy(update={"case_id": f"unit-{index}"})
        for index in range(1, 21)
    ]
    one_reviewer = [
        HumanReviewRecord(
            case_id=f"unit-{index}",
            reviewer_id="reviewer-a",
            reviewed_at=datetime.fromisoformat("2026-08-03T11:00:00+08:00"),
            claim_support={"key_data_point:1": True, "driving_factor:1": True},
            answer_correctness=True,
        )
        for index in range(1, 21)
    ]
    single_review = calibrate_human_reviews(results, one_reviewer)

    assert single_review.status == "single_review_ready"
    assert single_review.double_reviewed_case_count == 0

    two_reviewer_reviews = one_reviewer + [
        HumanReviewRecord(
            case_id=f"unit-{index}",
            reviewer_id="reviewer-b",
            reviewed_at=datetime.fromisoformat("2026-08-03T11:05:00+08:00"),
            claim_support={"key_data_point:1": True, "driving_factor:1": True},
            answer_correctness=True,
        )
        for index in range(1, 21)
    ]
    calibration = calibrate_human_reviews(results, two_reviewer_reviews)

    assert calibration.status == "calibrated"
    assert calibration.completed_review_count == 20
    assert calibration.double_reviewed_case_count == 20
    assert calibration.dimensions["claim_support"].judge_f1 == 1.0
    assert calibration.dimensions["claim_support"].human_pair_agreement == 1.0
    assert calibration.dimensions["claim_support"].human_pair_cohen_kappa is None


def _analysis() -> AnalysisOutput:
    return AnalysisOutput(
        title="测试",
        executive_summary="测试摘要",
        current_state={},
        key_data_points=[{"metric": "事实", "value": "内容", "source": "[Doc-1]"}],
        driving_factors=[
            {
                "factor": "因素",
                "category": "policy",
                "direction": "neutral",
                "description": "因素描述",
                "evidence": "[E1]",
            }
        ],
        outlook={},
        risks=[],
    )


def _doc() -> dict:
    return {
        "doc_id": "doc-1",
        "title": "测试文档",
        "key_excerpt": "测试证据片段",
    }


def _evidence() -> dict:
    return {"evidence_id": "E1", "title": "测试证据", "excerpt": "测试证据片段"}


async def _result_with_judge_decision():
    """复用一次离线评测结果，减少人工构造大报告的噪声。"""
    analysis = _analysis()
    audit = audit_citations(analysis, [_doc()], {"items": [_evidence()]})
    case = GenerationQualityCase(
        case_id="unit-1",
        question="测试问题",
        category="factual",
        reference_facts=["测试事实"],
        reference_answer="人工确认答案",
        reference_answer_status="human_approved",
    )
    sample = GenerationQualitySample(
        case=case,
        answer="测试回答",
        analysis=analysis,
        retrieved_docs=[_doc()],
        evidence_pack={"items": [_evidence()]},
        data_results={},
        citation_audit=audit,
    )
    report = await evaluate_generation_quality_samples(
        [sample],
        dataset_path=DEFAULT_GENERATION_QUALITY_DATASET,
        judge_llm=FakeQualityJudge(),
    )
    return report.per_sample[0]
