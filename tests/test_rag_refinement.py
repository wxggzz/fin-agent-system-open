"""测试证据质量门控与缺口驱动补召回。"""

from __future__ import annotations

from src.graph.plan_compiler import compile_plan
from src.models.schemas import ExecutionPlan, PlannerProposal, PlannerSubTask
from src.services.rag.refinement import MAX_REFINEMENT_QUERIES, decide_refinement


def test_policy_gap_generates_targeted_query_with_time_context():
    decision = decide_refinement(
        query="近期DR007走势并结合政策如何？",
        plan=_plan(),
        evidence_pack=_pack(
            [
                _item("doc-1", "机构A", "market_view", "2026-05-20"),
                _item("doc-2", "机构B", "market_view", "2026-05-21"),
            ]
        ),
        retrieved_docs=[],
    )

    assert decision.should_refine is True
    assert decision.missing_support_types == ("policy",)
    assert decision.queries[0].focus == "policy"
    assert "DR007" in decision.queries[0].query
    assert "货币政策" in decision.queries[0].query
    assert "2026-05" in decision.queries[0].query


def test_quality_gate_detects_relevance_diversity_freshness_and_missing_evidence_type():
    decision = decide_refinement(
        query="近期DR007走势并结合政策如何？",
        plan=_plan(),
        evidence_pack=_pack(
            [
                _item("doc-1", "同一来源", "policy", "2026-04-20", relevance=0.3),
                _item("doc-2", "同一来源", "policy", "2026-04-21", relevance=0.4),
            ]
        ),
        retrieved_docs=[],
    )

    assert "average_relevance<0.55" in decision.reasons
    assert "source_diversity<2" in decision.reasons
    assert "freshness_mismatch" in decision.reasons
    assert decision.missing_support_types == ("market_view",)
    assert len(decision.queries) <= MAX_REFINEMENT_QUERIES
    assert decision.queries[0].focus == "market_view"


def test_quality_gate_skips_refinement_when_evidence_is_complete_and_fresh():
    decision = decide_refinement(
        query="近期DR007走势并结合政策如何？",
        plan=_plan(),
        evidence_pack=_pack(
            [
                _item("doc-1", "机构A", "policy", "2026-05-20"),
                _item("doc-2", "机构B", "market_view", "2026-05-21"),
            ]
        ),
        retrieved_docs=[],
    )

    assert decision.should_refine is False
    assert decision.reasons == ()
    assert decision.queries == ()


def test_diagnostic_signals_alone_do_not_amplify_retrieval_requests():
    """低相关性与单一来源必须可观测，但不应单独触发额外检索。"""
    decision = decide_refinement(
        query="DR007 走势如何？",
        plan=_plan(
            intent="分析 DR007 走势",
            sub_tasks=[PlannerSubTask(agent="retrieval", task_description="检索 DR007 市场走势")],
        ),
        evidence_pack=_pack(
            [
                _item("doc-1", "同一来源", "market_view", "2026-05-20", relevance=0.2),
                _item("doc-2", "同一来源", "market_view", "2026-05-21", relevance=0.3),
            ]
        ),
        retrieved_docs=[],
    )

    assert "average_relevance<0.55" in decision.reasons
    assert "source_diversity<2" in decision.reasons
    assert decision.admission_reasons == ()
    assert decision.should_refine is False


def test_freshness_mismatch_is_observed_but_not_an_admission_reason():
    """指定月份不匹配只提供诊断，不能仅因时效信号产生额外检索。"""
    decision = decide_refinement(
        query="2026年5月DR007走势并结合政策如何？",
        plan=_plan(),
        evidence_pack=_pack(
            [
                _item("doc-1", "机构A", "policy", "2026-04-20"),
                _item("doc-2", "机构B", "market_view", "2026-04-21"),
            ]
        ),
        retrieved_docs=[],
    )

    assert "freshness_mismatch" in decision.reasons
    assert decision.admission_reasons == ()
    assert decision.should_refine is False


def test_candidate_insufficiency_is_an_admissible_refinement_reason():
    decision = decide_refinement(
        query="DR007 走势如何？",
        plan=_plan(
            intent="分析 DR007 走势",
            sub_tasks=[PlannerSubTask(agent="retrieval", task_description="检索 DR007 市场走势")],
        ),
        evidence_pack=_pack([_item("doc-1", "机构A", "market_view", "2026-05-20")]),
        retrieved_docs=[],
    )

    assert decision.admission_reasons == ("candidate_insufficient",)
    assert decision.should_refine is True
    assert decision.queries[0].focus == "candidate_gap"


def test_quality_gate_keeps_no_entity_plan_out_of_refinement_loop():
    plan = _plan(key_entities=[])
    decision = decide_refinement(
        query="近期DR007走势并结合政策如何？",
        plan=plan,
        evidence_pack=_pack([]),
        retrieved_docs=[],
    )

    assert decision.should_refine is False
    assert decision.queries == ()


def _plan(
    *,
    intent: str = "分析DR007近期走势和政策影响",
    sub_tasks: list[PlannerSubTask] | None = None,
    key_entities: list[str] | None = None,
) -> ExecutionPlan:
    proposal = PlannerProposal(
        intent=intent,
        complexity="complex",
        sub_tasks=sub_tasks
        or [
            PlannerSubTask(agent="retrieval", task_description="检索DR007政策和市场观点"),
            PlannerSubTask(agent="analysis", task_description="综合政策与走势"),
        ],
        time_context="2026-05",
        key_entities=key_entities if key_entities is not None else ["DR007", "央行"],
    )
    return compile_plan(proposal, "近期DR007走势并结合政策如何？", source="deterministic")


def _pack(items: list[dict]) -> dict:
    return {
        "query": "近期DR007走势并结合政策如何？",
        "variants": [],
        "items": items,
        "coverage": "high",
        "gaps": [],
    }


def _item(
    doc_id: str,
    source: str,
    support_type: str,
    publish_date: str,
    *,
    relevance: float = 0.9,
) -> dict:
    return {
        "evidence_id": f"E{doc_id[-1]}",
        "doc_id": doc_id,
        "title": doc_id,
        "source": source,
        "publish_date": publish_date,
        "doc_type": "research_report",
        "excerpt": "测试证据摘要",
        "relevance_score": relevance,
        "matched_variant": "DR007",
        "support_type": support_type,
        "risk_flags": [],
        "metadata": {},
    }
