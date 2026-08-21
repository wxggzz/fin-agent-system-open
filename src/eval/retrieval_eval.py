"""检索评测运行器"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter

from pydantic import BaseModel

from src.eval.dataset import EvalCase, load_eval_cases
from src.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from src.services.retrieval import InMemoryRetriever, Retriever


class CaseMetrics(BaseModel):
    """单条用例指标。"""

    query_id: str
    category: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float | None = None
    latency_ms: float = 0.0
    retrieved_doc_ids: list[str]
    hit_doc_ids: list[str]


class RetrievalEvalReport(BaseModel):
    """检索评测报告。"""

    k: int
    num_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    mean_ndcg_at_k: float | None = None
    average_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    per_category: dict[str, dict[str, float | None]]
    cases: list[CaseMetrics]


async def run_retrieval_eval(
    retriever: Retriever | None = None,
    cases: list[EvalCase] | None = None,
    k: int = 5,
) -> RetrievalEvalReport:
    """运行离线检索评测。"""
    if k <= 0:
        raise ValueError("k 必须大于 0")

    eval_cases = cases or load_eval_cases()
    eval_retriever = retriever or InMemoryRetriever()
    case_metrics: list[CaseMetrics] = []

    for case in eval_cases:
        started_at = perf_counter()
        output = await eval_retriever.search(case.query, top_k=k)
        latency_ms = (perf_counter() - started_at) * 1000
        retrieved_doc_ids = [result.doc_id for result in output.results]
        relevant_ids = set(case.relevant_doc_ids)
        hit_doc_ids = [doc_id for doc_id in retrieved_doc_ids if doc_id in relevant_ids]
        case_metrics.append(
            CaseMetrics(
                query_id=case.query_id,
                category=case.category,
                recall_at_k=recall_at_k(retrieved_doc_ids, relevant_ids, k),
                precision_at_k=precision_at_k(retrieved_doc_ids, relevant_ids, k),
                reciprocal_rank=reciprocal_rank(retrieved_doc_ids, relevant_ids),
                ndcg_at_k=ndcg_at_k(retrieved_doc_ids, case.relevance, k)
                if case.relevance
                else None,
                latency_ms=latency_ms,
                retrieved_doc_ids=retrieved_doc_ids,
                hit_doc_ids=hit_doc_ids,
            )
        )

    return RetrievalEvalReport(
        k=k,
        num_cases=len(case_metrics),
        mean_recall_at_k=_mean([case.recall_at_k for case in case_metrics]),
        mean_precision_at_k=_mean([case.precision_at_k for case in case_metrics]),
        mrr=_mean([case.reciprocal_rank for case in case_metrics]),
        mean_ndcg_at_k=_mean_optional([case.ndcg_at_k for case in case_metrics]),
        average_latency_ms=_mean([case.latency_ms for case in case_metrics]),
        p95_latency_ms=percentile([case.latency_ms for case in case_metrics], 0.95),
        total_latency_ms=sum(case.latency_ms for case in case_metrics),
        per_category=_aggregate_by_category(case_metrics),
        cases=case_metrics,
    )


def _aggregate_by_category(cases: list[CaseMetrics]) -> dict[str, dict[str, float | None]]:
    grouped: dict[str, list[CaseMetrics]] = defaultdict(list)
    for case in cases:
        grouped[case.category].append(case)

    return {
        category: {
            "recall_at_k": _mean([case.recall_at_k for case in category_cases]),
            "precision_at_k": _mean([case.precision_at_k for case in category_cases]),
            "mrr": _mean([case.reciprocal_rank for case in category_cases]),
            "ndcg_at_k": _mean_optional([case.ndcg_at_k for case in category_cases]),
            "average_latency_ms": _mean([case.latency_ms for case in category_cases]),
            "p95_latency_ms": percentile([case.latency_ms for case in category_cases], 0.95),
        }
        for category, category_cases in sorted(grouped.items())
    }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _mean_optional(values: list[float | None]) -> float | None:
    """仅在存在等级标注时汇总 NDCG，避免把二元标签伪装成分级质量。"""
    available = [value for value in values if value is not None]
    return _mean(available) if available else None


def percentile(values: list[float], quantile: float) -> float:
    """线性插值计算分位数，避免为评测引入数值计算依赖。"""
    if not values:
        return 0.0
    if not 0 <= quantile <= 1:
        raise ValueError("quantile 必须在 0 到 1 之间")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
