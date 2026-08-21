"""有界补召回策略的离线评测与制品归档。

本模块评估的是“在已给定评测计划的前提下，允许一次补召回是否补齐了相关证据”。
它不评估真实 Planner 的理解准确率，也不会把离线运行伪装成真实 LLM 的 Token 或成本数据。
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from src.config.settings import settings
from src.eval.dataset import EvalCase, EvalDatasetMetadata
from src.eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.eval.retrieval_eval import percentile
from src.graph.plan_compiler import compile_plan
from src.models.schemas import ExecutionPlan, PlannerProposal, PlannerSubTask, RetrievalOutput
from src.services.rag import EvidencePackBuilder, EvidenceRetriever, decide_refinement
from src.services.rag.query_rewrite import DeterministicQueryRewriteService
from src.services.retrieval import Retriever

DEFAULT_INITIAL_TOP_K = 5
DEFAULT_EVIDENCE_LIMIT = 15
PROFILE_VERSION = "deterministic-refinement-profile-v1"


class RefinementCaseMetrics(BaseModel):
    """单条用例在首轮和补召回后的证据质量变化。"""

    query_id: str
    category: str
    triggered: bool
    trigger_reasons: list[str] = Field(default_factory=list)
    admission_reasons: list[str] = Field(default_factory=list)
    targeted_queries: list[str] = Field(default_factory=list)
    baseline_doc_ids: list[str]
    refined_doc_ids: list[str]
    added_relevant_doc_ids: list[str] = Field(default_factory=list)
    baseline_recall: float
    refined_recall: float
    recall_delta: float
    baseline_mrr: float
    refined_mrr: float
    mrr_delta: float
    baseline_ndcg: float | None = None
    refined_ndcg: float | None = None
    ndcg_delta: float | None = None
    quality_gain: bool
    no_benefit_trigger: bool
    initial_query_count: int
    refinement_query_count: int
    stop_reason: str
    initial_latency_ms: float
    refinement_latency_ms: float
    total_latency_ms: float


class RefinementEvalMetadata(BaseModel):
    """离线策略评测的可复现上下文与边界。"""

    schema_version: str = "refinement-eval-v1"
    dataset_version: str
    dataset_sha256: str
    profile_version: str = PROFILE_VERSION
    retriever_name: str
    initial_top_k: int
    evidence_limit: int
    gate_config: dict[str, float | int]
    llm_cost_applicable: bool = False
    llm_cost_reason: str = "离线策略评测未调用真实 Planner 或 LLM，不能报告 Token 或成本。"
    run_at: datetime


class RefinementEvalReport(BaseModel):
    """有界补召回策略评测汇总。"""

    metadata: RefinementEvalMetadata
    num_cases: int
    eligible_case_count: int
    trigger_count: int
    trigger_rate: float
    baseline_recall: float
    refined_recall: float
    recall_delta: float
    baseline_mrr: float
    refined_mrr: float
    mrr_delta: float
    baseline_ndcg: float | None = None
    refined_ndcg: float | None = None
    ndcg_delta: float | None = None
    quality_gain_count: int
    quality_gain_rate: float | None = None
    no_benefit_trigger_count: int
    no_benefit_trigger_rate: float | None = None
    average_initial_query_count: float
    average_refinement_query_count: float
    average_added_relevant_docs: float
    p95_initial_latency_ms: float
    p95_refinement_latency_ms: float | None = None
    p95_total_latency_ms: float
    per_category: dict[str, dict[str, float | int | None]]
    per_admission_reason: dict[str, dict[str, float | int | None]]
    per_observed_reason: dict[str, dict[str, float | int | None]]
    limitations: list[str]
    cases: list[RefinementCaseMetrics]


async def run_refinement_eval(
    *,
    retriever: Retriever,
    cases: list[EvalCase],
    dataset_metadata: EvalDatasetMetadata,
    initial_top_k: int = DEFAULT_INITIAL_TOP_K,
    evidence_limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> RefinementEvalReport:
    """比较首轮证据包和一次有界补召回后的证据集。

    评测计划由确定性 Profile 生成，只为隔离补召回策略本身；真实 Planner 准确率应由
    Agent 轨迹评测单独衡量。每条触发用例最多执行两条定向查询，与图运行时的上限一致。
    """
    if not cases:
        raise ValueError("补召回评测集不能为空")
    if initial_top_k <= 0 or evidence_limit <= 0:
        raise ValueError("initial_top_k 和 evidence_limit 必须大于 0")

    metrics = [
        await _run_case(
            retriever=retriever,
            case=case,
            initial_top_k=initial_top_k,
            evidence_limit=evidence_limit,
        )
        for case in cases
    ]
    triggered = [item for item in metrics if item.triggered]
    gain_cases = [item for item in triggered if item.quality_gain]
    no_benefit_cases = [item for item in triggered if item.no_benefit_trigger]
    ndcg_cases = [item for item in metrics if item.baseline_ndcg is not None]

    return RefinementEvalReport(
        metadata=RefinementEvalMetadata(
            dataset_version=dataset_metadata.dataset_version,
            dataset_sha256=dataset_metadata.dataset_sha256,
            retriever_name=type(retriever).__name__,
            initial_top_k=initial_top_k,
            evidence_limit=evidence_limit,
            gate_config={
                "min_document_count": settings.refine_min_document_count,
                "min_average_relevance": settings.refine_min_average_relevance,
                "min_source_diversity": settings.refine_min_source_diversity,
                "max_queries": settings.refine_max_queries,
                "timeout_seconds": settings.refine_timeout_seconds,
                "min_added_docs": settings.refine_min_added_docs,
            },
            run_at=datetime.now().astimezone(),
        ),
        num_cases=len(metrics),
        eligible_case_count=sum(bool(_plan_for_case(case).key_entities) for case in cases),
        trigger_count=len(triggered),
        trigger_rate=_ratio(len(triggered), len(metrics)),
        baseline_recall=_mean([item.baseline_recall for item in metrics]),
        refined_recall=_mean([item.refined_recall for item in metrics]),
        recall_delta=_mean([item.recall_delta for item in metrics]),
        baseline_mrr=_mean([item.baseline_mrr for item in metrics]),
        refined_mrr=_mean([item.refined_mrr for item in metrics]),
        mrr_delta=_mean([item.mrr_delta for item in metrics]),
        baseline_ndcg=_mean_optional([item.baseline_ndcg for item in ndcg_cases]),
        refined_ndcg=_mean_optional([item.refined_ndcg for item in ndcg_cases]),
        ndcg_delta=_mean_optional([item.ndcg_delta for item in ndcg_cases]),
        quality_gain_count=len(gain_cases),
        quality_gain_rate=_ratio(len(gain_cases), len(triggered)) if triggered else None,
        no_benefit_trigger_count=len(no_benefit_cases),
        no_benefit_trigger_rate=(
            _ratio(len(no_benefit_cases), len(triggered)) if triggered else None
        ),
        average_initial_query_count=_mean([item.initial_query_count for item in metrics]),
        average_refinement_query_count=_mean([item.refinement_query_count for item in metrics]),
        average_added_relevant_docs=_mean([len(item.added_relevant_doc_ids) for item in metrics]),
        p95_initial_latency_ms=percentile([item.initial_latency_ms for item in metrics], 0.95),
        p95_refinement_latency_ms=(
            percentile([item.refinement_latency_ms for item in triggered], 0.95)
            if triggered
            else None
        ),
        p95_total_latency_ms=percentile([item.total_latency_ms for item in metrics], 0.95),
        per_category=_per_category(metrics),
        per_admission_reason=_per_admission_reason(metrics),
        per_observed_reason=_per_observed_reason(metrics),
        limitations=[
            "本报告使用确定性评测 Profile 构造计划，只衡量补召回策略；"
            "Planner 准确率应查看 --agent 真实轨迹评测。",
            "补召回策略比首轮检索多使用检索请求，Recall/MRR 增量不是同等请求预算下的后端消融结论。",
            "离线运行未调用真实 LLM，Token 与成本不可评测；"
            "真实成本应从 AgentTrace.llm_usage 归档。",
            "延迟为串行本地检索耗时，不代表 API 端到端或并发环境的 P95。",
        ],
        cases=metrics,
    )


async def _run_case(
    *,
    retriever: Retriever,
    case: EvalCase,
    initial_top_k: int,
    evidence_limit: int,
) -> RefinementCaseMetrics:
    plan = _plan_for_case(case)
    initial_query_count = 0
    initial_latency_ms = 0.0

    async def search_initial(
        query: str,
        filters: dict[str, Any] | None,
        top_k: int,
    ) -> RetrievalOutput:
        nonlocal initial_query_count, initial_latency_ms
        started_at = perf_counter()
        output = await retriever.search(query, filters=filters, top_k=top_k)
        initial_latency_ms += (perf_counter() - started_at) * 1000
        initial_query_count += 1
        return output

    evidence_pack = await EvidenceRetriever(search_initial).search_evidence(
        case.query,
        key_entities=plan.key_entities,
        time_context=plan.time_context,
        top_k=initial_top_k,
        pool_per_variant=max(initial_top_k, 5),
    )
    baseline_docs = [item.model_dump() for item in evidence_pack.items]
    decision = decide_refinement(
        query=case.query,
        plan=plan,
        evidence_pack=evidence_pack,
        retrieved_docs=baseline_docs,
        min_document_count=settings.refine_min_document_count,
        min_average_relevance=settings.refine_min_average_relevance,
        min_source_diversity=settings.refine_min_source_diversity,
        max_queries=settings.refine_max_queries,
    )

    refinement_latency_ms = 0.0
    refinement_docs: list[dict[str, Any]] = []
    known_doc_ids = {str(doc.get("doc_id", "")) for doc in baseline_docs}
    executed_query_count = 0
    stop_reason = "query_budget_exhausted" if decision.should_refine else "not_triggered"
    try:
        async with asyncio.timeout(settings.refine_timeout_seconds):
            for target in decision.queries:
                started_at = perf_counter()
                output = await retriever.search(target.query, top_k=initial_top_k)
                refinement_latency_ms += (perf_counter() - started_at) * 1000
                executed_query_count += 1
                returned_docs = [item.model_dump() for item in output.results]
                refinement_docs.extend(returned_docs)
                newly_added = [
                    doc
                    for doc in returned_docs
                    if str(doc.get("doc_id", "")) not in known_doc_ids
                    and float(doc.get("relevance_score") or 0.0)
                    >= settings.refine_min_average_relevance
                ]
                known_doc_ids.update(str(doc.get("doc_id", "")) for doc in returned_docs)
                if len(newly_added) < settings.refine_min_added_docs:
                    stop_reason = "marginal_gain_below_minimum"
                    break
                current_docs = _merge_docs(baseline_docs, refinement_docs)
                current_pack = EvidencePackBuilder().build(
                    query=case.query,
                    variants=evidence_pack.variants,
                    docs=current_docs,
                    variant_by_doc_id={},
                    top_k=max(len(current_docs), initial_top_k),
                )
                remaining = decide_refinement(
                    query=case.query,
                    plan=plan,
                    evidence_pack=current_pack,
                    retrieved_docs=current_docs,
                    min_document_count=settings.refine_min_document_count,
                    min_average_relevance=settings.refine_min_average_relevance,
                    min_source_diversity=settings.refine_min_source_diversity,
                    max_queries=settings.refine_max_queries,
                )
                if not remaining.should_refine:
                    stop_reason = "quality_gate_satisfied"
                    break
    except TimeoutError:
        stop_reason = "timeout"

    baseline_doc_ids = [doc["doc_id"] for doc in baseline_docs][:evidence_limit]
    refined_doc_ids = _merge_doc_ids(baseline_docs, refinement_docs)[:evidence_limit]
    relevant_ids = set(case.relevant_doc_ids)
    baseline_recall = recall_at_k(baseline_doc_ids, relevant_ids, evidence_limit)
    refined_recall = recall_at_k(refined_doc_ids, relevant_ids, evidence_limit)
    baseline_mrr = reciprocal_rank(baseline_doc_ids, relevant_ids)
    refined_mrr = reciprocal_rank(refined_doc_ids, relevant_ids)
    baseline_ndcg = (
        ndcg_at_k(baseline_doc_ids, case.relevance, evidence_limit) if case.relevance else None
    )
    refined_ndcg = (
        ndcg_at_k(refined_doc_ids, case.relevance, evidence_limit) if case.relevance else None
    )
    recall_delta = refined_recall - baseline_recall
    mrr_delta = refined_mrr - baseline_mrr
    ndcg_delta = (
        refined_ndcg - baseline_ndcg
        if refined_ndcg is not None and baseline_ndcg is not None
        else None
    )
    quality_gain = recall_delta > 0 or mrr_delta > 0 or (ndcg_delta is not None and ndcg_delta > 0)
    added_relevant_doc_ids = [
        doc_id
        for doc_id in refined_doc_ids
        if doc_id not in baseline_doc_ids and doc_id in relevant_ids
    ]

    return RefinementCaseMetrics(
        query_id=case.query_id,
        category=case.category,
        triggered=decision.should_refine,
        trigger_reasons=list(decision.reasons),
        admission_reasons=list(decision.admission_reasons),
        targeted_queries=[item.query for item in decision.queries],
        baseline_doc_ids=baseline_doc_ids,
        refined_doc_ids=refined_doc_ids,
        added_relevant_doc_ids=added_relevant_doc_ids,
        baseline_recall=baseline_recall,
        refined_recall=refined_recall,
        recall_delta=recall_delta,
        baseline_mrr=baseline_mrr,
        refined_mrr=refined_mrr,
        mrr_delta=mrr_delta,
        baseline_ndcg=baseline_ndcg,
        refined_ndcg=refined_ndcg,
        ndcg_delta=ndcg_delta,
        quality_gain=quality_gain,
        no_benefit_trigger=decision.should_refine and not quality_gain,
        initial_query_count=initial_query_count,
        refinement_query_count=executed_query_count,
        stop_reason=stop_reason,
        initial_latency_ms=round(initial_latency_ms, 4),
        refinement_latency_ms=round(refinement_latency_ms, 4),
        total_latency_ms=round(initial_latency_ms + refinement_latency_ms, 4),
    )


def write_refinement_eval_artifacts(
    report: RefinementEvalReport,
    output_path: Path,
) -> tuple[Path, Path]:
    """写入 JSON 制品与可审阅 Markdown 摘要。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(_format_markdown(report), encoding="utf-8")
    return output_path, markdown_path


def _plan_for_case(case: EvalCase) -> ExecutionPlan:
    """由版本化确定性 Profile 构造评测计划，避免混入真实 Planner 的随机性。"""
    rewrite = DeterministicQueryRewriteService().rewrite(case.query)
    task_description = {
        "factual_lookup": "检索定义、背景与事实证据",
        "trend_analysis": "检索市场走势、资金面与机构观点",
        "policy_impact": "检索央行货币政策、政策传导与市场影响",
        "comparison": "检索比较对象的背景和市场观点",
        "multi_hop": "检索政策与市场走势，支持跨文档综合分析",
    }[case.category]
    proposal = PlannerProposal(
        intent=case.query,
        complexity="complex" if case.category == "multi_hop" else "moderate",
        sub_tasks=[
            PlannerSubTask(agent="retrieval", task_description=task_description),
            PlannerSubTask(agent="analysis", task_description="综合证据并输出边界"),
        ],
        time_context=_extract_time_context(case.query),
        key_entities=rewrite.key_entities,
    )
    return compile_plan(proposal, case.query, source="deterministic")


def _extract_time_context(query: str) -> str:
    """只保留明确年月，避免把“近期”错误映射为运行当天。"""
    import re

    match = re.search(r"(20\d{2})年\s*(\d{1,2})月", query)
    if not match:
        return ""
    return f"{match.group(1)}-{int(match.group(2)):02d}"


def _merge_doc_ids(*doc_groups: list[dict[str, Any]]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for docs in doc_groups:
        for doc in docs:
            doc_id = str(doc.get("doc_id", ""))
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                merged.append(doc_id)
    return merged


def _merge_docs(*doc_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按首次出现顺序合并文档，保持与图节点相同的 doc_id 去重语义。"""
    docs_by_id: dict[str, dict[str, Any]] = {}
    for docs in doc_groups:
        for doc in docs:
            doc_id = str(doc.get("doc_id", ""))
            if doc_id and doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc
    return list(docs_by_id.values())


def _per_category(metrics: list[RefinementCaseMetrics]) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[RefinementCaseMetrics]] = defaultdict(list)
    for item in metrics:
        grouped[item.category].append(item)
    return {
        category: {
            "num_cases": len(items),
            "trigger_rate": _ratio(sum(item.triggered for item in items), len(items)),
            "baseline_recall": _mean([item.baseline_recall for item in items]),
            "refined_recall": _mean([item.refined_recall for item in items]),
            "recall_delta": _mean([item.recall_delta for item in items]),
            "baseline_mrr": _mean([item.baseline_mrr for item in items]),
            "refined_mrr": _mean([item.refined_mrr for item in items]),
            "mrr_delta": _mean([item.mrr_delta for item in items]),
            "no_benefit_trigger_rate": _ratio(
                sum(item.no_benefit_trigger for item in items),
                sum(item.triggered for item in items),
            )
            if any(item.triggered for item in items)
            else None,
        }
        for category, items in sorted(grouped.items())
    }


def _per_admission_reason(
    metrics: list[RefinementCaseMetrics],
) -> dict[str, dict[str, float | int | None]]:
    """按实际触发资格统计策略收益，诊断信号不与触发资格混淆。"""
    grouped: dict[str, list[RefinementCaseMetrics]] = defaultdict(list)
    for item in metrics:
        for reason in item.admission_reasons:
            grouped[reason].append(item)
    return {
        reason: {
            "trigger_count": len(items),
            "quality_gain_rate": _ratio(
                sum(item.quality_gain for item in items), len(items)
            ),
            "no_benefit_trigger_rate": _ratio(
                sum(item.no_benefit_trigger for item in items), len(items)
            ),
            "recall_delta": _mean([item.recall_delta for item in items]),
            "mrr_delta": _mean([item.mrr_delta for item in items]),
            "average_refinement_query_count": _mean(
                [item.refinement_query_count for item in items]
            ),
            "p95_refinement_latency_ms": percentile(
                [item.refinement_latency_ms for item in items], 0.95
            ),
        }
        for reason, items in sorted(grouped.items())
    }


def _per_observed_reason(
    metrics: list[RefinementCaseMetrics],
) -> dict[str, dict[str, float | int | None]]:
    """按诊断信号统计被观察次数及实际执行收益。

    时效、相关性和来源多样性只是诊断信号，不应单独触发额外检索。此处把它们与
    准入原因分开归档，避免把“发现问题”误写成“已经执行并带来收益”。
    """
    grouped: dict[str, list[RefinementCaseMetrics]] = defaultdict(list)
    for item in metrics:
        for reason in item.trigger_reasons:
            grouped[reason].append(item)
    summaries: dict[str, dict[str, float | int | None]] = {}
    for reason, items in sorted(grouped.items()):
        triggered_items = [item for item in items if item.triggered]
        summaries[reason] = {
            "observed_count": len(items),
            "trigger_count": len(triggered_items),
            "trigger_rate_when_observed": _ratio(len(triggered_items), len(items)),
            "quality_gain_count": sum(item.quality_gain for item in items),
            "quality_gain_rate_when_triggered": (
                _ratio(sum(item.quality_gain for item in triggered_items), len(triggered_items))
                if triggered_items
                else None
            ),
            "no_benefit_trigger_rate": (
                _ratio(
                    sum(item.no_benefit_trigger for item in triggered_items),
                    len(triggered_items),
                )
                if triggered_items
                else None
            ),
            "average_refinement_query_count": _mean(
                [item.refinement_query_count for item in items]
            ),
            "p95_refinement_latency_ms": (
                percentile([item.refinement_latency_ms for item in triggered_items], 0.95)
                if triggered_items
                else None
            ),
        }
    return summaries


def _format_markdown(report: RefinementEvalReport) -> str:
    """生成面向测试环境审阅的摘要，不省略适用边界。"""
    metadata = report.metadata
    admission_rows = [
        "| {reason} | {trigger_count} | {quality_gain_rate} | {no_benefit_rate} | "
        "{recall_delta} | {mrr_delta} |".format(
            reason=reason,
            trigger_count=values["trigger_count"],
            quality_gain_rate=_format_optional(values["quality_gain_rate"]),
            no_benefit_rate=_format_optional(values["no_benefit_trigger_rate"]),
            recall_delta=_format_optional(values["recall_delta"]),
            mrr_delta=_format_optional(values["mrr_delta"]),
        )
        for reason, values in report.per_admission_reason.items()
    ]
    observed_rows = [
        "| {reason} | {observed_count} | {trigger_count} | {quality_gain_rate} | "
        "{no_benefit_rate} |".format(
            reason=reason,
            observed_count=values["observed_count"],
            trigger_count=values["trigger_count"],
            quality_gain_rate=_format_optional(values["quality_gain_rate_when_triggered"]),
            no_benefit_rate=_format_optional(values["no_benefit_trigger_rate"]),
        )
        for reason, values in report.per_observed_reason.items()
    ]
    lines = [
        "# 有界补召回策略评测",
        "",
        "## 运行信息",
        "",
        f"- 数据集版本：`{metadata.dataset_version}`",
        f"- 数据集 SHA256：`{metadata.dataset_sha256}`",
        f"- 评测计划：`{metadata.profile_version}`",
        f"- 检索器：`{metadata.retriever_name}`",
        f"- 首轮 top_k：`{metadata.initial_top_k}`；最大证据数：`{metadata.evidence_limit}`",
        f"- 门控配置：`{metadata.gate_config}`",
        f"- 运行时间：`{metadata.run_at.isoformat()}`",
        "",
        "## 汇总",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 评测用例数 | {report.num_cases} |",
        f"| 补召回触发率 | {_format_optional(report.trigger_rate)} |",
        f"| Recall 增量 | {_format_optional(report.recall_delta)} |",
        f"| MRR 增量 | {_format_optional(report.mrr_delta)} |",
        f"| 有质量增益的触发占比 | {_format_optional(report.quality_gain_rate)} |",
        f"| 无收益触发率 | {_format_optional(report.no_benefit_trigger_rate)} |",
        f"| 平均额外检索请求数 | {_format_optional(report.average_refinement_query_count)} |",
        f"| 首轮检索 P95 延迟(ms) | {_format_optional(report.p95_initial_latency_ms)} |",
        f"| 补召回增量 P95 延迟(ms) | {_format_optional(report.p95_refinement_latency_ms)} |",
        f"| 总检索 P95 延迟(ms) | {_format_optional(report.p95_total_latency_ms)} |",
        "",
        "## 按触发准入原因",
        "",
        "| 准入原因 | 触发数 | 有质量增益占比 | 无收益触发率 | Recall 增量 | MRR 增量 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *(admission_rows or ["| 无实际准入 | 0 | N/A | N/A | N/A | N/A |"]),
        "",
        "## 按诊断信号",
        "",
        "诊断信号用于观察，不等于会发起补召回。`freshness_mismatch` 等只有在同时满足候选不足或关键"
        "证据类型缺失时才可能伴随一次执行。",
        "",
        "| 诊断信号 | 观察数 | 实际触发数 | 触发后有质量增益占比 | 触发后无收益率 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(observed_rows or ["| 无诊断信号 | 0 | 0 | N/A | N/A |"]),
        "",
        "## 边界",
        "",
        *[f"- {item}" for item in report.limitations],
        "",
    ]
    return "\n".join(lines)


def _mean(values: list[float | int]) -> float:
    return sum(values) / len(values) if values else 0.0


def _mean_optional(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return _mean(present) if present else None


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _format_optional(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A"
