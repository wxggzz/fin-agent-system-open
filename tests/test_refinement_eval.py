"""测试有界补召回策略评测，不调用真实 LLM 或外部服务。"""

from __future__ import annotations

import json

import pytest

from src.eval.dataset import EvalCase, EvalDatasetMetadata
from src.eval.refinement_eval import run_refinement_eval, write_refinement_eval_artifacts
from src.models.schemas import RetrievalOutput, RetrievalResult


class FakeRetriever:
    """按查询关键词返回确定性证据，用于验证增益与无收益分支。"""

    def __init__(self, *, policy_hit: bool) -> None:
        self.policy_hit = policy_hit
        self.queries: list[str] = []

    async def search(self, query: str, filters=None, top_k: int = 5) -> RetrievalOutput:
        self.queries.append(query)
        if "货币政策" in query and self.policy_hit:
            results = [_result("D2", "央行货币政策解读", 0.95)]
        else:
            results = [_result("D1", "DR007 市场走势", 0.9)]
        return RetrievalOutput(
            query=query,
            total_results=len(results),
            results=results[:top_k],
            confidence="high",
        )


@pytest.mark.asyncio
async def test_refinement_eval_records_quality_gain_and_query_cost():
    retriever = FakeRetriever(policy_hit=True)
    report = await run_refinement_eval(
        retriever=retriever,
        cases=[_case()],
        dataset_metadata=_metadata(),
    )

    result = report.cases[0]
    assert result.triggered is True
    assert result.refinement_query_count == 1
    assert result.added_relevant_doc_ids == ["D2"]
    assert result.recall_delta == 1.0
    assert result.quality_gain is True
    assert report.trigger_rate == 1.0
    assert report.quality_gain_rate == 1.0
    assert report.no_benefit_trigger_rate == 0.0
    assert report.per_admission_reason["missing_support_type:policy"]["quality_gain_rate"] == 1.0
    assert report.per_observed_reason["missing_support_types=policy"]["trigger_count"] == 1
    assert report.metadata.llm_cost_applicable is False
    assert any("货币政策" in query for query in retriever.queries)


@pytest.mark.asyncio
async def test_refinement_eval_exposes_no_benefit_trigger():
    report = await run_refinement_eval(
        retriever=FakeRetriever(policy_hit=False),
        cases=[_case()],
        dataset_metadata=_metadata(),
    )

    result = report.cases[0]
    assert result.triggered is True
    assert result.quality_gain is False
    assert result.no_benefit_trigger is True
    assert report.no_benefit_trigger_rate == 1.0


@pytest.mark.asyncio
async def test_refinement_eval_writes_json_and_markdown_artifacts(tmp_path):
    report = await run_refinement_eval(
        retriever=FakeRetriever(policy_hit=True),
        cases=[_case()],
        dataset_metadata=_metadata(),
    )
    json_path, markdown_path = write_refinement_eval_artifacts(
        report,
        tmp_path / "refinement-eval.json",
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["trigger_count"] == 1
    assert "无收益触发率" in markdown_path.read_text(encoding="utf-8")


def _case() -> EvalCase:
    return EvalCase(
        query_id="refine-001",
        query="DR007 走势并结合央行政策如何？",
        relevant_doc_ids=["D2"],
        relevance={"D2": 3},
        category="policy_impact",
    )


def _metadata() -> EvalDatasetMetadata:
    return EvalDatasetMetadata(
        dataset_version="refinement-test-v1",
        dataset_sha256="test-sha",
        num_cases=1,
        has_graded_relevance=True,
    )


def _result(doc_id: str, title: str, score: float) -> RetrievalResult:
    return RetrievalResult(
        doc_id=doc_id,
        title=title,
        source="测试来源",
        publish_date="2026-05-20",
        doc_type="research_report",
        relevance_score=score,
        key_excerpt=f"{title} 摘要",
    )
