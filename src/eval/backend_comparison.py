"""真实检索后端对比评测，记录质量和端到端检索延迟。"""

from __future__ import annotations

from pydantic import BaseModel

from src.eval.dataset import EvalCase
from src.eval.retrieval_eval import RetrievalEvalReport, run_retrieval_eval
from src.services.retrieval import Retriever


class BackendComparisonRow(BaseModel):
    """单个检索后端的质量、延迟和错误统计。"""

    backend: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float | None
    average_latency_ms: float
    p95_latency_ms: float
    total_latency_ms: float


class BackendComparisonReport(BaseModel):
    """同一评测集上的多后端对比结果。"""

    k: int
    num_cases: int
    overall: list[BackendComparisonRow]
    per_category: dict[str, list[BackendComparisonRow]]


async def run_backend_comparison(
    retrievers: dict[str, Retriever],
    cases: list[EvalCase],
    k: int = 5,
) -> BackendComparisonReport:
    """对同一批用例运行多个后端，统一统计质量与逐请求延迟分位数。"""
    if not retrievers:
        raise ValueError("至少需要一个检索后端")
    if not cases:
        raise ValueError("评测集不能为空")

    reports: dict[str, RetrievalEvalReport] = {}
    for backend, retriever in retrievers.items():
        reports[backend] = await run_retrieval_eval(retriever=retriever, cases=cases, k=k)

    return BackendComparisonReport(
        k=k,
        num_cases=len(cases),
        overall=[
            _row_from_report(backend, reports[backend])
            for backend in retrievers
        ],
        per_category=_per_category_rows(retrievers, reports),
    )


def _row_from_report(
    backend: str,
    report: RetrievalEvalReport,
) -> BackendComparisonRow:
    return BackendComparisonRow(
        backend=backend,
        recall_at_k=report.mean_recall_at_k,
        precision_at_k=report.mean_precision_at_k,
        mrr=report.mrr,
        ndcg_at_k=report.mean_ndcg_at_k,
        total_latency_ms=round(report.total_latency_ms, 2),
        average_latency_ms=round(report.average_latency_ms, 2),
        p95_latency_ms=round(report.p95_latency_ms, 2),
    )


def _per_category_rows(
    retrievers: dict[str, Retriever],
    reports: dict[str, RetrievalEvalReport],
) -> dict[str, list[BackendComparisonRow]]:
    """按类别拆分质量与同类别请求延迟。"""
    categories = sorted(
        {category for report in reports.values() for category in report.per_category}
    )
    rows: dict[str, list[BackendComparisonRow]] = {}
    for category in categories:
        category_rows: list[BackendComparisonRow] = []
        for backend in retrievers:
            metrics = reports[backend].per_category.get(category)
            if metrics is None:
                continue
            category_cases = [case for case in reports[backend].cases if case.category == category]
            category_rows.append(
                BackendComparisonRow(
                    backend=backend,
                    recall_at_k=metrics["recall_at_k"],
                    precision_at_k=metrics["precision_at_k"],
                    mrr=metrics["mrr"],
                    ndcg_at_k=metrics["ndcg_at_k"],
                    total_latency_ms=round(sum(case.latency_ms for case in category_cases), 2),
                    average_latency_ms=round(metrics["average_latency_ms"] or 0.0, 2),
                    p95_latency_ms=round(metrics["p95_latency_ms"] or 0.0, 2),
                )
            )
        rows[category] = category_rows
    return rows
