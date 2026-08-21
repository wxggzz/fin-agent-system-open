"""渐进式检索补召回的证据质量门控与定向查询生成。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from src.models.schemas import ExecutionPlan
from src.services.rag.schemas import EvidencePack

MIN_DOCUMENT_COUNT = 2
MIN_AVERAGE_RELEVANCE = 0.55
MIN_SOURCE_DIVERSITY = 2
MAX_REFINEMENT_QUERIES = 2

_POLICY_TERMS = ("政策", "央行", "降准", "降息", "货币政策", "公开市场操作")
_MARKET_VIEW_TERMS = ("走势", "趋势", "资金面", "市场", "影响", "利率债", "配置")
_RISK_TERMS = ("风险", "扰动", "不确定", "冲击")
_BACKGROUND_TERMS = ("定义", "是什么", "背景", "机制")
_ACTIONABLE_GAP_TERMS = ("未构造", "没有返回", "未检索", "没有可用")

RefinementFocus = Literal[
    "policy",
    "market_view",
    "risk",
    "background",
    "freshness",
    "candidate_gap",
]


@dataclass(frozen=True)
class RefinementQuery:
    """一条由证据缺口驱动的受控补召回查询。"""

    query: str
    focus: RefinementFocus
    reason: str


@dataclass(frozen=True)
class RefinementDecision:
    """证据质量门控的确定性决策，供路由与节点复用。"""

    should_refine: bool
    # 所有观测到的质量信号，用于按原因统计；它们不一定都允许额外检索。
    reasons: tuple[str, ...]
    # 只有候选不足或关键证据类型缺失才能成为实际触发条件。
    admission_reasons: tuple[str, ...]
    missing_support_types: tuple[str, ...]
    queries: tuple[RefinementQuery, ...]


def decide_refinement(
    *,
    query: str,
    plan: ExecutionPlan | None,
    evidence_pack: EvidencePack | dict[str, Any] | None,
    retrieved_docs: list[dict[str, Any]],
    min_document_count: int = MIN_DOCUMENT_COUNT,
    min_average_relevance: float = MIN_AVERAGE_RELEVANCE,
    min_source_diversity: int = MIN_SOURCE_DIVERSITY,
    max_queries: int = MAX_REFINEMENT_QUERIES,
) -> RefinementDecision:
    """按质量信号做诊断，并仅按强条件决定是否补召回。

    相关性、多样性、时效和 Gaps 均保留为诊断信号，但不能单独放大外部请求；真正允许
    补召回的强条件只有“候选不足”或“问题要求的证据类型缺失”。这样避免低价值触发。
    """
    if plan is None or not plan.key_entities:
        return RefinementDecision(False, (), (), (), ())
    if min_document_count < 1 or min_source_diversity < 1 or max_queries < 1:
        raise ValueError("补召回门控配置必须为正数")
    if not 0 <= min_average_relevance <= 1:
        raise ValueError("min_average_relevance 必须在 0 到 1 之间")

    pack = _coerce_pack(evidence_pack)
    items = pack.items if pack is not None else []
    docs = _evidence_docs(items) if items else retrieved_docs
    reasons: list[str] = []
    admission_reasons: list[str] = []

    if len(docs) < min_document_count:
        reasons.append(f"document_count<{min_document_count}")
        admission_reasons.append("candidate_insufficient")

    average_relevance = _average_relevance(docs)
    if docs and average_relevance < min_average_relevance:
        reasons.append(f"average_relevance<{min_average_relevance}")

    if len(docs) >= min_document_count and _source_count(docs) < min_source_diversity:
        reasons.append(f"source_diversity<{min_source_diversity}")

    required_support_types = _required_support_types(query, plan)
    actual_support_types = _support_types(docs)
    missing_support_types = tuple(
        support_type
        for support_type in required_support_types
        if support_type not in actual_support_types
    )
    if missing_support_types:
        reasons.append(f"missing_support_types={','.join(missing_support_types)}")
        # 保留到具体证据类型，评测才能分别观察“缺政策”和“缺市场观点”的收益。
        admission_reasons.extend(
            f"missing_support_type:{support_type}" for support_type in missing_support_types
        )

    if _is_stale_for_time_context(docs, plan.time_context):
        reasons.append("freshness_mismatch")

    if pack is not None:
        if pack.coverage == "low":
            reasons.append("coverage=low")
            if "candidate_insufficient" not in admission_reasons:
                admission_reasons.append("candidate_insufficient")
        if _has_actionable_gap(pack.gaps):
            reasons.append("actionable_retrieval_gap")

    queries = _build_refinement_queries(
        query=query,
        plan=plan,
        missing_support_types=missing_support_types,
        candidate_insufficient="candidate_insufficient" in admission_reasons,
        max_queries=max_queries,
    )
    return RefinementDecision(
        should_refine=bool(queries),
        reasons=tuple(reasons),
        admission_reasons=tuple(admission_reasons),
        missing_support_types=missing_support_types,
        queries=tuple(queries),
    )


def _coerce_pack(payload: EvidencePack | dict[str, Any] | None) -> EvidencePack | None:
    if isinstance(payload, EvidencePack):
        return payload
    if not isinstance(payload, dict) or not payload:
        return None
    try:
        return EvidencePack.model_validate(payload)
    except ValueError:
        return None


def _evidence_docs(items: list[Any]) -> list[dict[str, Any]]:
    return [item.model_dump() for item in items]


def _average_relevance(docs: list[dict[str, Any]]) -> float:
    scores = [float(doc.get("relevance_score") or 0.0) for doc in docs]
    return sum(scores) / len(scores) if scores else 0.0


def _source_count(docs: list[dict[str, Any]]) -> int:
    return len({str(doc.get("source", "")).strip() for doc in docs if doc.get("source")})


def _support_types(docs: list[dict[str, Any]]) -> set[str]:
    support_types: set[str] = set()
    for doc in docs:
        metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
        support_type = str(doc.get("support_type") or metadata.get("support_type") or "").strip()
        if support_type:
            support_types.add(support_type)
    return support_types


def _required_support_types(query: str, plan: ExecutionPlan) -> tuple[str, ...]:
    task_descriptions = [task.task_description for task in plan.sub_tasks]
    text = " ".join([query, plan.intent, *task_descriptions]).lower()
    required: list[str] = []
    if any(term in text for term in _POLICY_TERMS):
        required.append("policy")
    if any(term in text for term in _MARKET_VIEW_TERMS):
        required.append("market_view")
    if any(term in text for term in _RISK_TERMS):
        required.append("risk")
    if any(term in text for term in _BACKGROUND_TERMS):
        required.append("background")
    return tuple(dict.fromkeys(required))


def _is_stale_for_time_context(docs: list[dict[str, Any]], time_context: str) -> bool:
    """仅在 Planner 给出明确月份时检查，避免以运行当天造成不稳定判断。"""
    expected_months = set(re.findall(r"\d{4}-\d{2}", time_context))
    if not expected_months or not docs:
        return False
    publish_months = {
        str(doc.get("publish_date", ""))[:7]
        for doc in docs
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(doc.get("publish_date", "")))
    }
    return not bool(expected_months & publish_months)


def _has_actionable_gap(gaps: list[str]) -> bool:
    return any(any(term in gap for term in _ACTIONABLE_GAP_TERMS) for gap in gaps)


def _build_refinement_queries(
    *,
    query: str,
    plan: ExecutionPlan,
    missing_support_types: tuple[str, ...],
    candidate_insufficient: bool,
    max_queries: int,
) -> list[RefinementQuery]:
    """将缺失的证据类型转为检索 Query，不从 LLM 读取自由文本指令。"""
    entities = " ".join(plan.key_entities[:2])
    if not entities:
        return []
    time_context = plan.time_context.strip()
    targets: list[RefinementQuery] = []

    for support_type in missing_support_types:
        targets.append(
            RefinementQuery(
                query=_join_query(entities, _focus_terms(support_type), time_context),
                focus=support_type,
                reason=f"缺少 {support_type} 类型证据。",
            )
        )

    if candidate_insufficient and len(targets) < max_queries:
        targets.append(
            RefinementQuery(
                query=_join_query(entities, "研报解读", time_context or query),
                focus="candidate_gap",
                reason="首轮候选不足，补充基础研报候选。",
            )
        )

    result: list[RefinementQuery] = []
    seen_queries: set[str] = set()
    for target in targets:
        key = target.query.lower()
        if not key or key in seen_queries:
            continue
        seen_queries.add(key)
        result.append(target)
        if len(result) >= max_queries:
            break
    return result


def _focus_terms(support_type: str) -> str:
    return {
        "policy": "央行 货币政策 政策解读",
        "market_view": "市场走势 资金面 机构观点",
        "risk": "风险 扰动 不确定性",
        "background": "定义 背景 机制",
    }[support_type]


def _join_query(*parts: str) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())
