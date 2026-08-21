"""确定性查询改写服务。

这里先不依赖 LLM，目的是让 RAG 增强链路离线可测、行为稳定。
后续如果接入 LLM rewrite，也必须保留本模块作为失败回退。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.security.llm_guard import detect_prompt_injection
from src.services.rag.schemas import QueryRewriteOutput, QueryVariant

MAX_VARIANTS = 4
MAX_QUERY_CHARS = 120


_ENTITY_KEYWORDS = (
    "DR007",
    "FR007",
    "R001",
    "R007",
    "SHIBOR",
    "央行",
    "降准",
    "降息",
    "资金面",
    "同业存单",
    "利率债",
    "国债",
)

_SEMANTIC_EXPANSIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("钱紧", ("流动性边际收敛", "资金面收敛")),
    ("资金紧", ("流动性边际收敛", "资金面收敛")),
    ("债市走牛", ("收益率中枢下行", "利率债配置价值提升")),
    ("债券走牛", ("收益率中枢下行", "利率债配置价值提升")),
    ("降息预期", ("政策利率下调空间",)),
    ("外资流入", ("境外机构增持人民币债券",)),
)


@dataclass
class DeterministicQueryRewriteService:
    """基于规则的查询改写器。"""

    max_variants: int = MAX_VARIANTS
    synonym_groups: tuple[tuple[str, tuple[str, ...]], ...] = field(
        default_factory=lambda: _SEMANTIC_EXPANSIONS
    )

    def rewrite(
        self,
        query: str,
        *,
        key_entities: list[str] | None = None,
        time_context: str = "",
    ) -> QueryRewriteOutput:
        """把用户问题改写成多路检索查询。"""
        clean_query = _clip_query(query)
        guardrail = detect_prompt_injection(clean_query)
        original = QueryVariant(
            query=clean_query,
            intent="original",
            weight=1.0,
            reason="保留用户原始问题，作为召回基线。",
        )
        if guardrail.blocked:
            return QueryRewriteOutput(
                original_query=clean_query,
                variants=[original],
                key_entities=_unique_entities(key_entities or [], clean_query),
                time_context=time_context,
                risk_flags=[guardrail.risk_type or "prompt_injection"],
            )

        variants = [original]
        entities = _unique_entities(key_entities or [], clean_query)
        if entities:
            variants.append(
                QueryVariant(
                    query=_clip_query(" ".join(entities)),
                    intent="entity",
                    weight=0.9,
                    reason="抽取关键金融实体，提升实体召回稳定性。",
                )
            )

        for trigger, replacements in self.synonym_groups:
            if trigger not in clean_query:
                continue
            for replacement in replacements:
                variants.append(
                    QueryVariant(
                        query=_clip_query(clean_query.replace(trigger, replacement)),
                        intent="semantic",
                        weight=0.85,
                        reason=f"把口语表达“{trigger}”改写为研报常用表达。",
                    )
                )

        if time_context and not any(item.intent == "time_range" for item in variants):
            variants.append(
                QueryVariant(
                    query=_clip_query(f"{clean_query} {time_context}"),
                    intent="time_range",
                    weight=0.7,
                    reason="追加 Planner 提取的时间范围，约束近期/区间类问题。",
                )
            )

        return QueryRewriteOutput(
            original_query=clean_query,
            variants=_dedupe_variants(variants, self.max_variants),
            key_entities=entities,
            time_context=time_context,
            risk_flags=[],
        )


def _clip_query(query: str) -> str:
    """规整查询文本，限制长度，避免异常长输入污染检索。"""
    normalized = " ".join(str(query).strip().split())
    return normalized[:MAX_QUERY_CHARS]


def _unique_entities(seed_entities: list[str], query: str) -> list[str]:
    """合并 Planner 实体和规则命中的常见金融实体。"""
    entities: list[str] = []
    query_upper = query.upper()
    for entity in [*seed_entities, *_ENTITY_KEYWORDS]:
        value = str(entity).strip()
        if not value:
            continue
        if value.upper() in query_upper or value in seed_entities:
            entities.append(value.upper() if value.isascii() else value)
    return _dedupe_texts(entities)[:6]


def _dedupe_variants(variants: list[QueryVariant], limit: int) -> list[QueryVariant]:
    seen: set[str] = set()
    result: list[QueryVariant] = []
    for variant in variants:
        key = variant.query.lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(variant)
        if len(result) >= limit:
            break
    return result


def _dedupe_texts(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.upper()
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result
