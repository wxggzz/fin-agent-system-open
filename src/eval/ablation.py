"""BM25、Dense 与 Hybrid 检索消融评测"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from src.eval.dataset import load_eval_cases
from src.eval.retrieval_eval import CaseMetrics, RetrievalEvalReport, run_retrieval_eval
from src.services.embeddings import Embedder, EmbeddingCache
from src.services.reranking import RerankCache, Reranker
from src.services.retrieval import build_retriever


class AblationRow(BaseModel):
    """单个检索后端的一行消融指标。"""

    backend: str
    recall_at_k: float
    precision_at_k: float
    mrr: float


class AblationReport(BaseModel):
    """多后端消融评测报告。"""

    k: int
    num_cases: int
    overall: list[AblationRow]
    per_category: dict[str, list[AblationRow]]
    hard_subset: list[AblationRow]
    delta_hybrid_minus_bm25: dict[str, float]
    delta_rerank_minus_dense: dict[str, float] = Field(default_factory=dict)


async def run_ablation(
    backends: list[str] | None = None,
    k: int = 5,
    embedder: Embedder | None = None,
    cache: EmbeddingCache | None = None,
    reranker: Reranker | None = None,
    rerank_cache: RerankCache | None = None,
    eval_path: Path | None = None,
    reports_path: Path | None = None,
) -> AblationReport:
    """运行多检索后端消融评测，默认保持 BM25、Dense、Hybrid 三组。"""
    selected_backends = backends or ["bm25", "dense", "hybrid"]
    cases = load_eval_cases(eval_path, reports_path)
    hard_cases = [case for case in cases if "lexical-hard" in case.notes]

    reports: dict[str, RetrievalEvalReport] = {}
    hard_reports: dict[str, RetrievalEvalReport] = {}
    for backend in selected_backends:
        retriever = build_retriever(
            backend=backend,
            embedder=embedder,
            cache=cache,
            reranker=reranker,
            rerank_cache=rerank_cache,
            reports_path=reports_path,
        )
        reports[backend] = await run_retrieval_eval(retriever=retriever, cases=cases, k=k)
        hard_reports[backend] = await run_retrieval_eval(
            retriever=retriever,
            cases=hard_cases,
            k=k,
        )

    overall = [_row_from_report(backend, reports[backend]) for backend in selected_backends]
    hard_subset = [
        _row_from_report(backend, hard_reports[backend])
        for backend in selected_backends
    ]
    return AblationReport(
        k=k,
        num_cases=len(cases),
        overall=overall,
        per_category=_per_category_rows(selected_backends, reports),
        hard_subset=hard_subset,
        delta_hybrid_minus_bm25=_delta(reports, hard_reports),
        delta_rerank_minus_dense=_delta_rerank_minus_dense(reports, hard_reports),
    )


def _row_from_report(backend: str, report: RetrievalEvalReport) -> AblationRow:
    return AblationRow(
        backend=backend,
        recall_at_k=report.mean_recall_at_k,
        precision_at_k=report.mean_precision_at_k,
        mrr=report.mrr,
    )


def _per_category_rows(
    backends: list[str],
    reports: dict[str, RetrievalEvalReport],
) -> dict[str, list[AblationRow]]:
    rows: dict[str, list[AblationRow]] = defaultdict(list)
    for backend in backends:
        for category, metrics in reports[backend].per_category.items():
            rows[category].append(
                AblationRow(
                    backend=backend,
                    recall_at_k=metrics["recall_at_k"],
                    precision_at_k=metrics["precision_at_k"],
                    mrr=metrics["mrr"],
                )
            )
    return dict(sorted(rows.items()))


def _delta(
    reports: dict[str, RetrievalEvalReport],
    hard_reports: dict[str, RetrievalEvalReport],
) -> dict[str, float]:
    if "bm25" not in reports or "hybrid" not in reports:
        return {}

    return {
        "overall_recall_at_k": (
            reports["hybrid"].mean_recall_at_k - reports["bm25"].mean_recall_at_k
        ),
        "overall_mrr": reports["hybrid"].mrr - reports["bm25"].mrr,
        "hard_subset_recall_at_k": (
            hard_reports["hybrid"].mean_recall_at_k - hard_reports["bm25"].mean_recall_at_k
        ),
        "hard_subset_mrr": hard_reports["hybrid"].mrr - hard_reports["bm25"].mrr,
    }


def _delta_rerank_minus_dense(
    reports: dict[str, RetrievalEvalReport],
    hard_reports: dict[str, RetrievalEvalReport],
) -> dict[str, float]:
    if "dense" not in reports or "rerank" not in reports:
        return {}

    return {
        "overall_recall_at_k": (
            reports["rerank"].mean_recall_at_k - reports["dense"].mean_recall_at_k
        ),
        "overall_mrr": reports["rerank"].mrr - reports["dense"].mrr,
        "hard_subset_recall_at_k": (
            hard_reports["rerank"].mean_recall_at_k - hard_reports["dense"].mean_recall_at_k
        ),
        "hard_subset_mrr": hard_reports["rerank"].mrr - hard_reports["dense"].mrr,
    }


def aggregate_cases(cases: list[CaseMetrics], k: int, backend: str) -> AblationRow:
    """按已有 case 指标聚合，用于测试和未来扩展。"""
    if not cases:
        return AblationRow(backend=backend, recall_at_k=0.0, precision_at_k=0.0, mrr=0.0)
    return AblationRow(
        backend=backend,
        recall_at_k=sum(case.recall_at_k for case in cases) / len(cases),
        precision_at_k=sum(case.precision_at_k for case in cases) / len(cases),
        mrr=sum(case.reciprocal_rank for case in cases) / len(cases),
    )
