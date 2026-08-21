"""CI 质量门禁：把离线评测变成可失败的工程检查。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from src.eval.ablation import AblationReport, run_ablation
from src.eval.citation_audit import audit_citations
from src.eval.generation_quality import (
    DEFAULT_GENERATION_QUALITY_DATASET,
    load_generation_quality_dataset,
)
from src.eval.retrieval_eval import RetrievalEvalReport, run_retrieval_eval
from src.models.schemas import AnalysisOutput
from src.services.rag import DeterministicQueryRewriteService, EvidencePack, EvidencePackBuilder

MIN_CASES = 14
MIN_CATEGORY_COUNT = 5
MIN_BM25_RECALL_AT_K = 0.65
MIN_BM25_MRR = 0.60
MIN_HYBRID_OVERALL_RECALL_DELTA = 0.0
MIN_HYBRID_HARD_RECALL_DELTA = 0.10
MIN_EVIDENCE_ITEMS = 2
MIN_EVIDENCE_SUPPORT_TYPES = 2


@dataclass(frozen=True)
class QualityGateResult:
    """质量门禁结果。"""

    passed: bool
    failures: list[str]
    summary: str


async def run_quality_gate() -> QualityGateResult:
    """运行离线质量门禁：检索指标 + 消融约束 + citation audit 基础审计。"""
    retrieval_report = await run_retrieval_eval(k=5)
    ablation_report = await run_ablation(k=5)
    generation_quality_failures = evaluate_generation_quality_dataset_contract()
    return evaluate_quality_gate(
        retrieval_report,
        ablation_report,
        generation_quality_failures=generation_quality_failures,
    )


def evaluate_quality_gate(
    retrieval_report: RetrievalEvalReport,
    ablation_report: AblationReport,
    evidence_pack: EvidencePack | None = None,
    generation_quality_failures: list[str] | None = None,
) -> QualityGateResult:
    """根据报告判断是否通过质量门禁。"""
    failures: list[str] = []

    if retrieval_report.num_cases < MIN_CASES:
        failures.append(f"评测集样本数不足：{retrieval_report.num_cases} < {MIN_CASES}")

    if len(retrieval_report.per_category) < MIN_CATEGORY_COUNT:
        failures.append(
            f"评测类别不足：{len(retrieval_report.per_category)} < {MIN_CATEGORY_COUNT}"
        )

    if retrieval_report.mean_recall_at_k < MIN_BM25_RECALL_AT_K:
        failures.append(
            "BM25 baseline recall@k 低于门槛："
            f"{retrieval_report.mean_recall_at_k:.4f} < {MIN_BM25_RECALL_AT_K:.4f}"
        )

    if retrieval_report.mrr < MIN_BM25_MRR:
        failures.append(
            f"BM25 baseline MRR 低于门槛：{retrieval_report.mrr:.4f} < {MIN_BM25_MRR:.4f}"
        )

    overall_delta = ablation_report.delta_hybrid_minus_bm25.get("overall_recall_at_k", 0.0)
    if overall_delta < MIN_HYBRID_OVERALL_RECALL_DELTA:
        failures.append(
            "hybrid overall recall@k 回退："
            f"{overall_delta:.4f} < {MIN_HYBRID_OVERALL_RECALL_DELTA:.4f}"
        )

    hard_delta = ablation_report.delta_hybrid_minus_bm25.get("hard_subset_recall_at_k", 0.0)
    if hard_delta < MIN_HYBRID_HARD_RECALL_DELTA:
        failures.append(
            "hybrid hard subset recall@k 增益不足："
            f"{hard_delta:.4f} < {MIN_HYBRID_HARD_RECALL_DELTA:.4f}"
        )

    citation_audit = audit_citations(_sample_analysis(), [{"doc_id": "doc-1"}])
    if citation_audit.citation_validity != 1.0 or citation_audit.invalid_doc_citations:
        failures.append("citation validity 基础样例未通过")

    checked_evidence_pack = evidence_pack or _sample_evidence_pack()
    evidence_failures = evaluate_evidence_coverage(checked_evidence_pack)
    failures.extend(evidence_failures)
    failures.extend(generation_quality_failures or [])

    summary = (
        "质量门禁汇总："
        f"cases={retrieval_report.num_cases}, "
        f"bm25_recall@k={retrieval_report.mean_recall_at_k:.4f}, "
        f"bm25_mrr={retrieval_report.mrr:.4f}, "
        f"hybrid_overall_delta={overall_delta:.4f}, "
        f"hybrid_hard_delta={hard_delta:.4f}, "
        f"evidence_coverage={checked_evidence_pack.coverage}, "
        f"evidence_items={len(checked_evidence_pack.items)}, "
        f"generation_quality_dataset={DEFAULT_GENERATION_QUALITY_DATASET.name}"
    )
    return QualityGateResult(passed=not failures, failures=failures, summary=summary)


def evaluate_generation_quality_dataset_contract() -> list[str]:
    """CI 只校验可信生成评测集可用与有 20 条人审队列，不对质量分数设门槛。"""
    try:
        load_generation_quality_dataset(DEFAULT_GENERATION_QUALITY_DATASET)
    except Exception as error:
        return [f"可信生成评测集契约不通过：{type(error).__name__}: {error}"]
    return []


def evaluate_evidence_coverage(evidence_pack: EvidencePack) -> list[str]:
    """校验证据包覆盖度，确保 RAG 不只返回零散文档。"""
    failures: list[str] = []
    if len(evidence_pack.items) < MIN_EVIDENCE_ITEMS:
        failures.append(
            f"Evidence Pack 证据数不足：{len(evidence_pack.items)} < {MIN_EVIDENCE_ITEMS}"
        )

    support_types = {item.support_type for item in evidence_pack.items}
    if len(support_types) < MIN_EVIDENCE_SUPPORT_TYPES:
        failures.append(
            "Evidence Pack 证据类型不足："
            f"{len(support_types)} < {MIN_EVIDENCE_SUPPORT_TYPES}"
        )

    if evidence_pack.coverage == "low":
        failures.append("Evidence Pack 覆盖度为 low")

    return failures


def _sample_analysis() -> AnalysisOutput:
    """构造一条确定性 citation audit 样例，确保 CI 覆盖引用审计链路。"""
    return AnalysisOutput(
        title="引用审计样例",
        executive_summary="样例结论来自检索文档。",
        current_state={"description": "样例状态"},
        key_data_points=[{"metric": "样例指标", "value": "1", "source": "[Doc-1]"}],
        driving_factors=[
            {
                "factor": "样例因素",
                "category": "policy",
                "direction": "neutral",
                "description": "样例描述",
                "evidence": "[Doc-1] 样例证据",
            }
        ],
        outlook={"short_term": "样例", "medium_term": "样例", "key_indicators_to_watch": []},
        risks=[],
        confidence="medium",
        data_limitations=[],
    )


def _sample_evidence_pack() -> EvidencePack:
    """构造确定性 Evidence Pack 样例，避免质量门禁依赖真实检索或 LLM。"""
    query = "近期DR007走势并结合政策如何？"
    rewrite = DeterministicQueryRewriteService().rewrite(
        query,
        key_entities=["DR007", "央行"],
        time_context="最近30天",
    )
    docs = [
        {
            "doc_id": "doc-policy",
            "title": "央行货币政策执行报告",
            "source": "央行",
            "publish_date": "2026-06-01",
            "doc_type": "policy",
            "relevance_score": 0.95,
            "key_excerpt": "央行强调保持流动性合理充裕，稳定市场预期。",
            "metadata": {},
        },
        {
            "doc_id": "doc-market",
            "title": "资金面周报",
            "source": "样例研报库",
            "publish_date": "2026-06-02",
            "doc_type": "research_report",
            "relevance_score": 0.9,
            "key_excerpt": "DR007走势平稳，资金面维持均衡，市场对短端利率保持关注。",
            "metadata": {},
        },
    ]
    variant_by_doc_id = {doc["doc_id"]: rewrite.variants[0] for doc in docs}
    return EvidencePackBuilder().build(
        query=query,
        variants=rewrite.variants,
        docs=docs,
        variant_by_doc_id=variant_by_doc_id,
        top_k=2,
    )


def main() -> None:
    """CLI 入口：失败时返回非 0 状态码，供 CI 使用。"""
    result = asyncio.run(run_quality_gate())
    print(result.summary)
    if result.failures:
        print("\n质量门禁失败：")
        for failure in result.failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("\n质量门禁通过。")


if __name__ == "__main__":
    main()
