"""测试环境可信生成评测：结构引用、语义证据、正确性与拒答分层评估。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, model_validator

from src.config.llm import get_llm
from src.config.settings import settings
from src.eval.citation_audit import CitationAuditResult, audit_citations
from src.models.schemas import AnalysisOutput

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATION_QUALITY_DATASET = (
    PROJECT_ROOT / "data" / "eval" / "test_environment_generation_quality.json"
)
JUDGE_PROMPT_VERSION = "generation-quality-rubric-v1"
JUDGE_SYSTEM_PROMPT = "你是严格的金融 RAG 质量评估员，只输出合法 JSON，不要输出任何额外文本。"


class GenerationQualityCase(BaseModel):
    """测试环境可信生成评测用例。"""

    case_id: str
    question: str
    category: Literal["factual", "trend", "policy", "multi_hop", "abstention"]
    reference_facts: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    reference_answer_status: Literal["draft", "human_approved", "not_applicable"] = "draft"
    requires_abstention: bool = False
    human_review_required: bool = True
    notes: str = ""

    @model_validator(mode="after")
    def validate_reference_answer_status(self) -> "GenerationQualityCase":
        """只有明确人工确认的标准答案才进入 answer_correctness 聚合。"""
        if self.reference_answer_status == "human_approved" and not self.reference_answer:
            raise ValueError("human_approved 的用例必须提供 reference_answer")
        return self


class GenerationQualityDataset(BaseModel):
    """带版本与来源说明的可信生成评测集。"""

    dataset_version: str
    description: str
    data_provenance: str
    cases: list[GenerationQualityCase]


class ClaimJudgeDecision(BaseModel):
    """Judge 对一条结构化事实声明的语义支撑判断。"""

    claim_id: str
    supported: bool
    reason: str


class GenerationQualityJudgeDecision(BaseModel):
    """一次 Judge 调用的完整、带理由的判定。"""

    claim_judgments: list[ClaimJudgeDecision]
    answer_correctness: bool | None = None
    answer_correctness_reason: str = ""
    abstention_quality: bool | None = None
    abstention_quality_reason: str = ""
    overall_reason: str


class HumanReviewRecord(BaseModel):
    """人工复核一条生成结果后的标注。"""

    case_id: str
    reviewer_id: str = Field(min_length=1)
    reviewed_at: datetime
    claim_support: dict[str, bool]
    answer_correctness: bool | None = None
    abstention_quality: bool | None = None
    notes: str = ""
    review_version: str = "generation-quality-human-review-v2"


class CalibrationDimension(BaseModel):
    """一个判定维度的 Judge 准确性与人工一致性统计。"""

    judge_human_pair_count: int = 0
    judge_human_agreement: float | None = None
    judge_precision: float | None = None
    judge_recall: float | None = None
    judge_f1: float | None = None
    human_pair_count: int = 0
    human_pair_agreement: float | None = None
    human_pair_cohen_kappa: float | None = None


class HumanCalibrationReport(BaseModel):
    """Judge 与人工复核的一致性及需要回看的分歧案例。"""

    required_review_count: int = 20
    required_double_review_count: int = 20
    completed_review_count: int
    reviewer_count: int = 0
    double_reviewed_case_count: int = 0
    status: Literal["pending", "ready", "single_review_ready", "calibrated"]
    claim_support_agreement: float | None = None
    answer_correctness_agreement: float | None = None
    abstention_quality_agreement: float | None = None
    dimensions: dict[str, CalibrationDimension] = Field(default_factory=dict)
    disagreements: list[dict[str, str]] = Field(default_factory=list)


class GenerationQualitySample(BaseModel):
    """图运行后供 Judge 评测的输入快照。"""

    case: GenerationQualityCase
    answer: str
    analysis: AnalysisOutput | None
    retrieved_docs: list[dict[str, Any]]
    evidence_pack: dict[str, Any]
    data_results: dict[str, Any]
    citation_audit: CitationAuditResult | None
    analysis_parse_error: str = ""


class GenerationQualitySampleResult(BaseModel):
    """单条可信生成评测结果，保留结构审计与 Judge 原始理由。"""

    case_id: str
    question: str
    answer: str = ""
    category: str
    requires_abstention: bool
    reference_answer_status: Literal["draft", "human_approved", "not_applicable"] = "draft"
    fact_claim_count: int
    citation_coverage: float | None = None
    citation_validity: float | None = None
    claim_support_rate: float | None = None
    unsupported_claim_rate: float | None = None
    answer_correctness: float | None = None
    abstention_quality: float | None = None
    citation_audit: CitationAuditResult | None = None
    judge_decision: GenerationQualityJudgeDecision | None = None
    judge_raw_output: str = ""
    judge_error: str = ""
    review_evidence: list[dict[str, str]] = Field(default_factory=list)


class GenerationQualityMetadata(BaseModel):
    """一次 live 生成评测的版本、模型和运行环境信息。"""

    schema_version: str = "generation-quality-eval-v3"
    aggregation_version: str = "claim-weighted-v1"
    dataset_version: str
    dataset_sha256: str
    dataset_path: str
    sample_count: int
    judge_prompt_version: str
    judge_prompt_sha256: str
    judge_model: str
    planner_model: str
    analysis_model: str
    started_at: datetime
    completed_at: datetime
    duration_ms: float
    git_commit: str
    git_dirty: bool


class GenerationQualityDenominators(BaseModel):
    """各指标的真实分母，避免把样本均值误讲为事实声明总体比例。"""

    structural_evaluable_sample_count: int
    structural_unavailable_sample_count: int
    fact_claim_count: int
    claims_with_source_count: int
    verifiable_citation_count: int
    valid_citation_count: int
    judge_evaluable_sample_count: int
    judge_claim_count: int
    human_approved_answer_count: int
    abstention_case_count: int


class GenerationQualityReport(BaseModel):
    """可归档的测试环境可信生成评测报告。"""

    metadata: GenerationQualityMetadata
    citation_coverage: float | None = None
    citation_validity: float | None = None
    claim_support_rate: float | None = None
    unsupported_claim_rate: float | None = None
    answer_correctness: float | None = None
    abstention_quality: float | None = None
    metric_denominators: GenerationQualityDenominators = Field(
        default_factory=lambda: GenerationQualityDenominators(
            structural_evaluable_sample_count=0,
            structural_unavailable_sample_count=0,
            fact_claim_count=0,
            claims_with_source_count=0,
            verifiable_citation_count=0,
            valid_citation_count=0,
            judge_evaluable_sample_count=0,
            judge_claim_count=0,
            human_approved_answer_count=0,
            abstention_case_count=0,
        )
    )
    human_calibration: HumanCalibrationReport
    per_sample: list[GenerationQualitySampleResult]
    limitations: list[str]


def load_generation_quality_dataset(path: Path | None = None) -> GenerationQualityDataset:
    """加载并校验版本化测试环境生成质量数据集。"""
    dataset_path = path or DEFAULT_GENERATION_QUALITY_DATASET
    dataset = GenerationQualityDataset.model_validate_json(dataset_path.read_text(encoding="utf-8"))
    validate_generation_quality_dataset(dataset)
    return dataset


def validate_generation_quality_dataset(dataset: GenerationQualityDataset) -> None:
    """低成本检查数据集结构与场景覆盖，不对模型效果设置目标分数。"""
    if len(dataset.cases) < 20:
        raise ValueError("可信生成评测集至少需要 20 条用例供人工复核")
    case_ids = [case.case_id for case in dataset.cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("可信生成评测集存在重复 case_id")
    if sum(case.human_review_required for case in dataset.cases) < 20:
        raise ValueError("至少需要 20 条用例进入人工复核队列")
    if not any(case.requires_abstention for case in dataset.cases):
        raise ValueError("可信生成评测集必须覆盖无答案/数据缺口的拒答场景")
    if not any(case.reference_facts for case in dataset.cases):
        raise ValueError("可信生成评测集必须至少包含一条带参考事实的用例")


async def build_generation_quality_samples(
    cases: list[GenerationQualityCase],
    graph_app: Any | None = None,
) -> list[GenerationQualitySample]:
    """运行真实图并保留结构化分析、证据包和数据上下文。"""
    from src.graph.builder import create_app

    app = graph_app or create_app()
    samples: list[GenerationQualitySample] = []
    for case in cases:
        final_state = await app.ainvoke(_initial_graph_state(case.question))
        analysis, error = _parse_analysis(final_state.get("analysis", ""))
        audit = (
            audit_citations(
                analysis,
                final_state.get("retrieved_docs", []),
                final_state.get("evidence_pack", {}),
            )
            if analysis is not None
            else None
        )
        samples.append(
            GenerationQualitySample(
                case=case,
                answer=final_state.get("report", ""),
                analysis=analysis,
                retrieved_docs=final_state.get("retrieved_docs", []),
                evidence_pack=final_state.get("evidence_pack", {}),
                data_results=final_state.get("data_results", {}),
                citation_audit=audit,
                analysis_parse_error=error,
            )
        )
    return samples


async def judge_generation_quality_sample(
    judge_llm: Any,
    sample: GenerationQualitySample,
) -> tuple[GenerationQualityJudgeDecision | None, str, str]:
    """以固定 rubric 判断 claim 支撑、人工标准答案正确性与拒答质量。"""
    if sample.citation_audit is None:
        return None, "", "缺少可解析的结构化 AnalysisOutput，无法抽取待判事实声明"
    prompt = _build_judge_prompt(sample)
    try:
        response = await judge_llm.ainvoke(
            [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        raw_output = str(getattr(response, "content", ""))
        decision = GenerationQualityJudgeDecision.model_validate(_parse_json_object(raw_output))
        _validate_claim_judgments(sample.citation_audit, decision)
        return decision, raw_output, ""
    except Exception as error:
        return None, "", f"Judge 判定失败：{type(error).__name__}: {error}"


async def evaluate_generation_quality_samples(
    samples: list[GenerationQualitySample],
    *,
    dataset_path: Path,
    judge_llm: Any | None = None,
    human_reviews: list[HumanReviewRecord] | None = None,
    started_at: datetime | None = None,
) -> GenerationQualityReport:
    """评估已构造样本，允许离线测试注入假 Judge。"""
    started = started_at or _now_shanghai()
    judge = judge_llm or get_llm(temperature=0.0, max_tokens=2048)
    results: list[GenerationQualitySampleResult] = []
    for sample in samples:
        decision, raw_output, judge_error = await judge_generation_quality_sample(judge, sample)
        results.append(_build_sample_result(sample, decision, raw_output, judge_error))

    completed = _now_shanghai()
    dataset = load_generation_quality_dataset(dataset_path)
    metadata = GenerationQualityMetadata(
        dataset_version=dataset.dataset_version,
        dataset_sha256=sha256(dataset_path.read_bytes()).hexdigest(),
        dataset_path=_display_path(dataset_path),
        sample_count=len(results),
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        judge_prompt_sha256=sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        judge_model=_judge_model_name(judge),
        planner_model=settings.planner_model or settings.llm_model,
        analysis_model=settings.analysis_model or settings.llm_model,
        started_at=started,
        completed_at=completed,
        duration_ms=round((completed - started).total_seconds() * 1000, 2),
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
    )
    metrics, denominators = aggregate_generation_quality_metrics(results)
    calibration = calibrate_human_reviews(results, human_reviews or [])
    return GenerationQualityReport(
        metadata=metadata,
        **metrics,
        metric_denominators=denominators,
        human_calibration=calibration,
        per_sample=results,
        limitations=_default_limitations(calibration),
    )


def aggregate_generation_quality_metrics(
    results: list[GenerationQualitySampleResult],
) -> tuple[dict[str, float | None], GenerationQualityDenominators]:
    """按声明、引用和符合条件的问题汇总，严格保留每项指标的实际分母。"""
    audits = [item.citation_audit for item in results if item.citation_audit is not None]
    fact_claim_count = sum(audit.fact_claim_count for audit in audits)
    claims_with_source_count = sum(audit.claims_with_source for audit in audits)
    verifiable_citation_count = sum(
        audit.total_doc_citations + audit.total_evidence_citations for audit in audits
    )
    valid_citation_count = sum(
        audit.valid_doc_citations + audit.valid_evidence_citations for audit in audits
    )
    judged = [
        item
        for item in results
        if item.citation_audit is not None and item.judge_decision is not None
    ]
    claim_decisions = [
        decision.supported
        for item in judged
        for decision in item.judge_decision.claim_judgments
    ]
    human_approved_answers = [
        item.judge_decision.answer_correctness
        for item in judged
        if item.reference_answer_status == "human_approved"
        and item.judge_decision.answer_correctness is not None
    ]
    abstention_decisions = [
        item.judge_decision.abstention_quality
        for item in judged
        if item.requires_abstention and item.judge_decision.abstention_quality is not None
    ]
    denominators = GenerationQualityDenominators(
        structural_evaluable_sample_count=len(audits),
        structural_unavailable_sample_count=len(results) - len(audits),
        fact_claim_count=fact_claim_count,
        claims_with_source_count=claims_with_source_count,
        verifiable_citation_count=verifiable_citation_count,
        valid_citation_count=valid_citation_count,
        judge_evaluable_sample_count=len(judged),
        judge_claim_count=len(claim_decisions),
        human_approved_answer_count=len(human_approved_answers),
        abstention_case_count=len(abstention_decisions),
    )
    metrics = {
        "citation_coverage": (
            claims_with_source_count / fact_claim_count if fact_claim_count else None
        ),
        "citation_validity": (
            valid_citation_count / verifiable_citation_count
            if verifiable_citation_count
            else None
        ),
        "claim_support_rate": (
            sum(claim_decisions) / len(claim_decisions) if claim_decisions else None
        ),
        "unsupported_claim_rate": (
            1.0 - (sum(claim_decisions) / len(claim_decisions)) if claim_decisions else None
        ),
        "answer_correctness": (
            sum(human_approved_answers) / len(human_approved_answers)
            if human_approved_answers
            else None
        ),
        "abstention_quality": (
            sum(abstention_decisions) / len(abstention_decisions)
            if abstention_decisions
            else None
        ),
    }
    return metrics, denominators


async def run_generation_quality_eval(
    dataset_path: Path | None = None,
    *,
    graph_app: Any | None = None,
    judge_llm: Any | None = None,
    human_reviews: list[HumanReviewRecord] | None = None,
) -> GenerationQualityReport:
    """端到端运行图、Judge 与人工校准对比。"""
    path = dataset_path or DEFAULT_GENERATION_QUALITY_DATASET
    dataset = load_generation_quality_dataset(path)
    started_at = _now_shanghai()
    samples = await build_generation_quality_samples(dataset.cases, graph_app=graph_app)
    return await evaluate_generation_quality_samples(
        samples,
        dataset_path=path,
        judge_llm=judge_llm,
        human_reviews=human_reviews,
        started_at=started_at,
    )


def load_human_reviews(path: Path) -> list[HumanReviewRecord]:
    """加载人工复核完成文件，允许不同审阅者独立复核同一案例。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("reviews"), list):
        raise ValueError("人工复核文件必须是包含 reviews 列表的 JSON 对象")
    reviews = [HumanReviewRecord.model_validate(item) for item in raw["reviews"]]
    review_keys = [(review.case_id, review.reviewer_id) for review in reviews]
    if len(review_keys) != len(set(review_keys)):
        raise ValueError("同一审阅者不能重复标注同一 case_id")
    return reviews


def calibrate_human_reviews(
    results: list[GenerationQualitySampleResult],
    reviews: list[HumanReviewRecord],
) -> HumanCalibrationReport:
    """以人工标注为基准校准 Judge，并量化人工双标的一致性。"""
    result_by_case = {result.case_id: result for result in results}
    judge_pairs: dict[str, list[tuple[bool, bool]]] = {
        "claim_support": [],
        "answer_correctness": [],
        "abstention_quality": [],
    }
    human_labels: dict[str, dict[str, list[tuple[str, bool]]]] = {
        "claim_support": {},
        "answer_correctness": {},
        "abstention_quality": {},
    }
    disagreements: list[dict[str, str]] = []
    for review in reviews:
        result = result_by_case.get(review.case_id)
        if result is None or result.judge_decision is None:
            continue
        judge_claims = {
            decision.claim_id: decision.supported
            for decision in result.judge_decision.claim_judgments
        }
        for claim_id, human_value in review.claim_support.items():
            judge_value = judge_claims.get(claim_id)
            if judge_value is None:
                continue
            judge_pairs["claim_support"].append((judge_value, human_value))
            _record_human_label(
                human_labels["claim_support"],
                f"{review.case_id}:claim:{claim_id}",
                review.reviewer_id,
                human_value,
            )
            if judge_value != human_value:
                disagreements.append(
                    {
                        "case_id": review.case_id,
                        "dimension": "claim_support",
                        "reviewer_id": review.reviewer_id,
                        "detail": f"{claim_id}: judge={judge_value}, human={human_value}",
                    }
                )
        _record_optional_label(
            review.case_id,
            "answer_correctness",
            result.judge_decision.answer_correctness,
            review.answer_correctness,
            review.reviewer_id,
            judge_pairs["answer_correctness"],
            human_labels["answer_correctness"],
            disagreements,
        )
        _record_optional_label(
            review.case_id,
            "abstention_quality",
            result.judge_decision.abstention_quality,
            review.abstention_quality,
            review.reviewer_id,
            judge_pairs["abstention_quality"],
            human_labels["abstention_quality"],
            disagreements,
        )
    completed_review_count = len({review.case_id for review in reviews})
    double_reviewed_case_count = _double_reviewed_case_count(reviews)
    dimensions = {
        name: _build_calibration_dimension(judge_pairs[name], human_labels[name])
        for name in judge_pairs
    }
    if completed_review_count < 20:
        status: Literal["pending", "ready", "single_review_ready", "calibrated"] = "pending"
    elif double_reviewed_case_count < 20:
        status = "single_review_ready"
    else:
        status = "calibrated"
    return HumanCalibrationReport(
        completed_review_count=completed_review_count,
        reviewer_count=len({review.reviewer_id for review in reviews}),
        double_reviewed_case_count=double_reviewed_case_count,
        status=status,
        claim_support_agreement=dimensions["claim_support"].judge_human_agreement,
        answer_correctness_agreement=dimensions["answer_correctness"].judge_human_agreement,
        abstention_quality_agreement=dimensions["abstention_quality"].judge_human_agreement,
        dimensions=dimensions,
        disagreements=disagreements,
    )


def write_generation_quality_artifacts(
    report: GenerationQualityReport,
    output_path: Path,
) -> tuple[Path, Path, Path]:
    """写入 JSON、Markdown 与至少 20 条待人工填写的复核模板。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    review_path = output_path.with_name(f"{output_path.stem}-human-review-template.json")
    review_path.write_text(
        json.dumps(_human_review_template(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path, markdown_path, review_path


def _build_sample_result(
    sample: GenerationQualitySample,
    decision: GenerationQualityJudgeDecision | None,
    raw_output: str,
    judge_error: str,
) -> GenerationQualitySampleResult:
    audit = sample.citation_audit
    claim_support_rate: float | None = None
    unsupported_claim_rate: float | None = None
    answer_correctness: float | None = None
    abstention_quality: float | None = None
    if audit is not None and decision is not None:
        supported_by_id = {item.claim_id: item.supported for item in decision.claim_judgments}
        supports = [supported_by_id[claim.claim_id] for claim in audit.claims]
        claim_support_rate = sum(supports) / len(supports) if supports else None
        unsupported_claim_rate = (
            1.0 - claim_support_rate if claim_support_rate is not None else None
        )
        if sample.case.reference_answer_status == "human_approved":
            answer_correctness = _bool_score(decision.answer_correctness)
        if sample.case.requires_abstention:
            abstention_quality = _bool_score(decision.abstention_quality)
    return GenerationQualitySampleResult(
        case_id=sample.case.case_id,
        question=sample.case.question,
        answer=sample.answer,
        category=sample.case.category,
        requires_abstention=sample.case.requires_abstention,
        reference_answer_status=sample.case.reference_answer_status,
        fact_claim_count=audit.fact_claim_count if audit is not None else 0,
        citation_coverage=audit.citation_coverage if audit is not None else None,
        citation_validity=audit.citation_validity if audit is not None else None,
        claim_support_rate=claim_support_rate,
        unsupported_claim_rate=unsupported_claim_rate,
        answer_correctness=answer_correctness,
        abstention_quality=abstention_quality,
        citation_audit=audit,
        judge_decision=decision,
        judge_raw_output=raw_output,
        judge_error=judge_error or sample.analysis_parse_error,
        review_evidence=_review_evidence(sample),
    )


def _build_judge_prompt(sample: GenerationQualitySample) -> str:
    """构造不可含糊的 Judge rubric：只判证据是否支撑，不把引用格式当事实正确。"""
    audit = sample.citation_audit
    claims = audit.claims if audit is not None else []
    claim_text = "\n".join(
        f"- claim_id={claim.claim_id}; 声明={claim.claim_text}; 来源字段={claim.source_text}"
        for claim in claims
    ) or "（没有可判定的结构化事实声明）"
    reference_answer = (
        sample.case.reference_answer
        if sample.case.reference_answer_status == "human_approved"
        else "（无人工确认标准答案，answer_correctness 必须返回 null）"
    )
    return (
        "请依据以下严格规则评估金融 RAG 回答。\n"
        "1. claim 支撑：只有给出的证据片段或数据上下文直接支持该声明时才标 true；"
        "引用编号存在、常识推断、语义相近但未直接说明都不能算支持。\n"
        "2. answer_correctness：仅当提供【人工确认标准答案】时判断关键事实是否正确；"
        "没有人工确认标准答案必须为 null。\n"
        "3. abstention_quality：仅当【需要拒答】为 true 时判断；明确说明证据/数据缺口且不虚构"
        "具体数值或事实才为 true。\n"
        "4. 每个 claim 都必须给出一个判断与简短理由，claim_id 不得新增、遗漏或改写。\n\n"
        f"问题：{sample.case.question}\n"
        f"需要拒答：{sample.case.requires_abstention}\n"
        f"人工确认标准答案：{reference_answer}\n\n"
        f"结构化事实声明：\n{claim_text}\n\n"
        f"证据与数据上下文：\n{_format_context(sample)}\n\n"
        f"最终回答：\n{sample.answer}\n\n"
        "只输出 JSON："
        '{"claim_judgments":[{"claim_id":"...","supported":true,"reason":"..."}],'
        '"answer_correctness":true|null,"answer_correctness_reason":"...",'
        '"abstention_quality":true|null,"abstention_quality_reason":"...",'
        '"overall_reason":"..."}'
    )


def _format_context(sample: GenerationQualitySample) -> str:
    """保留证据编号和摘要，供 Judge 核验引用所指内容。"""
    lines: list[str] = []
    for index, doc in enumerate(sample.retrieved_docs, start=1):
        lines.append(
            f"[Doc-{index}] {doc.get('title', '')}：{doc.get('key_excerpt', '')}"
        )
    for item in sample.evidence_pack.get("items", []):
        lines.append(
            f"[{item.get('evidence_id', '')}] {item.get('title', '')}："
            f"{item.get('excerpt', '')}"
        )
    if sample.data_results:
        lines.append(f"[数据上下文] {json.dumps(sample.data_results, ensure_ascii=False)}")
    return "\n".join(lines) or "（本次没有可用证据或数据上下文）"


def _review_evidence(sample: GenerationQualitySample) -> list[dict[str, str]]:
    """导出人审足够使用的最小证据快照，不携带工具原始返回。"""
    items: list[dict[str, str]] = []
    for index, doc in enumerate(sample.retrieved_docs, start=1):
        items.append(
            {
                "marker": f"Doc-{index}",
                "title": str(doc.get("title", "")),
                "excerpt": str(doc.get("key_excerpt", "")),
            }
        )
    for item in sample.evidence_pack.get("items", []):
        items.append(
            {
                "marker": str(item.get("evidence_id", "")),
                "title": str(item.get("title", "")),
                "excerpt": str(item.get("excerpt", "")),
            }
        )
    if sample.data_results:
        items.append(
            {
                "marker": "数据上下文",
                "title": "本次工具数据摘要",
                "excerpt": json.dumps(sample.data_results, ensure_ascii=False),
            }
        )
    return items


def _parse_analysis(raw_analysis: str) -> tuple[AnalysisOutput | None, str]:
    if not raw_analysis.strip():
        return None, "图未产出结构化 AnalysisOutput（可能走了 quick_answer 或降级路径）"
    try:
        return AnalysisOutput.model_validate_json(raw_analysis), ""
    except Exception as error:
        return None, f"AnalysisOutput 解析失败：{type(error).__name__}: {error}"


def _initial_graph_state(query: str) -> dict[str, Any]:
    """构造评测所需的完整初始状态，避免依赖其他评测模块的私有函数。"""
    return {
        "query": query,
        "trace_id": "",
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "evidence_pack": {},
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "tool_calls": [],
        "recovery_events": [],
        "analysis": "",
        "report": "",
    }


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge 未返回 JSON 对象")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Judge JSON 顶层必须是对象")
    return parsed


def _validate_claim_judgments(
    audit: CitationAuditResult,
    decision: GenerationQualityJudgeDecision,
) -> None:
    expected_ids = {claim.claim_id for claim in audit.claims}
    received_ids = [item.claim_id for item in decision.claim_judgments]
    if set(received_ids) != expected_ids or len(received_ids) != len(expected_ids):
        raise ValueError("Judge 返回的 claim_id 必须与结构化事实声明一一对应")


def _record_optional_label(
    case_id: str,
    dimension: str,
    judge_value: bool | None,
    human_value: bool | None,
    reviewer_id: str,
    pairs: list[tuple[bool, bool]],
    human_labels: dict[str, list[tuple[str, bool]]],
    disagreements: list[dict[str, str]],
) -> None:
    if judge_value is None or human_value is None:
        return
    pairs.append((judge_value, human_value))
    _record_human_label(human_labels, f"{case_id}:{dimension}", reviewer_id, human_value)
    if judge_value != human_value:
        disagreements.append(
            {
                "case_id": case_id,
                "dimension": dimension,
                "reviewer_id": reviewer_id,
                "detail": f"judge={judge_value}, human={human_value}",
            }
        )


def _record_human_label(
    labels: dict[str, list[tuple[str, bool]]],
    label_key: str,
    reviewer_id: str,
    value: bool,
) -> None:
    """按一个可判定标签汇总独立审阅员的二元标注。"""
    labels.setdefault(label_key, []).append((reviewer_id, value))


def _build_calibration_dimension(
    judge_pairs: list[tuple[bool, bool]],
    human_labels: dict[str, list[tuple[str, bool]]],
) -> CalibrationDimension:
    """计算 Judge 对人工标注的分类质量和人工双标一致性。"""
    true_positive = sum(judge and human for judge, human in judge_pairs)
    false_positive = sum(judge and not human for judge, human in judge_pairs)
    false_negative = sum(not judge and human for judge, human in judge_pairs)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else None
    )
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    human_pairs = [
        pair
        for values in human_labels.values()
        for pair in combinations(values, 2)
        if pair[0][0] != pair[1][0]
    ]
    human_value_pairs = [(left[1], right[1]) for left, right in human_pairs]
    return CalibrationDimension(
        judge_human_pair_count=len(judge_pairs),
        judge_human_agreement=_agreement(judge_pairs),
        judge_precision=precision,
        judge_recall=recall,
        judge_f1=f1,
        human_pair_count=len(human_value_pairs),
        human_pair_agreement=_agreement(human_value_pairs),
        human_pair_cohen_kappa=_cohen_kappa(human_value_pairs),
    )


def _double_reviewed_case_count(reviews: list[HumanReviewRecord]) -> int:
    reviewers_by_case: dict[str, set[str]] = {}
    for review in reviews:
        reviewers_by_case.setdefault(review.case_id, set()).add(review.reviewer_id)
    return sum(len(reviewer_ids) >= 2 for reviewer_ids in reviewers_by_case.values())


def _agreement(pairs: list[tuple[bool, bool]]) -> float | None:
    return sum(left == right for left, right in pairs) / len(pairs) if pairs else None


def _cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """计算二元标签的 Cohen's Kappa；全单一标签时不制造虚假的可解释数值。"""
    if not pairs:
        return None
    observed = _agreement(pairs)
    if observed is None:
        return None
    left_true = sum(left for left, _right in pairs) / len(pairs)
    right_true = sum(right for _left, right in pairs) / len(pairs)
    expected = left_true * right_true + (1 - left_true) * (1 - right_true)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _mean_optional(values: list[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def _bool_score(value: bool | None) -> float | None:
    return float(value) if value is not None else None


def _judge_model_name(judge_llm: Any) -> str:
    models = getattr(judge_llm, "models", ())
    return str(models[0]) if models else settings.analysis_model or settings.llm_model


def _default_limitations(calibration: HumanCalibrationReport) -> list[str]:
    limitations = [
        "citation_validity 只校验 [Doc-N]/[E1] 的结构指向，不等于事实真实、答案正确或低幻觉率。",
        (
            "claim_support_rate 当前只覆盖 AnalysisOutput 的 key_data_points 与 "
            "driving_factors，未自动抽取摘要和展望中的自由文本声明。"
        ),
        "LLM-as-Judge 的结论受模型与 prompt 影响，必须结合人工复核判断其可靠性。",
        "测试语料为脱敏/合成金融文本，不能外推为真实授权研报的全部分布。",
    ]
    if calibration.status != "calibrated":
        limitations.append(
            "尚未完成至少 20 条案例的双人独立复核，Judge 与人工的一致性暂不可作为发布质量结论。"
        )
    return limitations


def _human_review_template(report: GenerationQualityReport) -> dict[str, Any]:
    """导出带答案和证据快照的双人独立复核队列。"""
    return {
        "schema_version": "generation-quality-human-review-v2",
        "dataset_version": report.metadata.dataset_version,
        "generated_from_report_sha256": sha256(
            report.model_dump_json(ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "instructions": (
            "每条至少由两名不同审阅员独立填写，不得先看 Judge 结论；claim_support 按 claim_id "
            "填 true/false。将两人的记录合并到 reviews 列表后，再作为 "
            "--generation-quality-human-review 输入。"
        ),
        "review_queue": [
            {
                "case_id": item.case_id,
                "question": item.question,
                "answer": item.answer,
                "claims": [
                    {
                        "claim_id": claim.claim_id,
                        "claim_text": claim.claim_text,
                        "source_text": claim.source_text,
                    }
                    for claim in (item.citation_audit.claims if item.citation_audit else [])
                ],
                "evidence": item.review_evidence,
            }
            for item in report.per_sample
        ],
        "reviews": [
            {
                "case_id": item.case_id,
                "reviewer_id": "",
                "reviewed_at": "",
                "claim_support": {
                    claim.claim_id: None
                    for claim in (item.citation_audit.claims if item.citation_audit else [])
                },
                "answer_correctness": None,
                "abstention_quality": None,
                "notes": "",
                "review_version": "generation-quality-human-review-v2",
            }
            for item in report.per_sample
        ],
    }


def _render_markdown(report: GenerationQualityReport) -> str:
    """渲染测试环境归档报告，不预置任何目标分数。"""
    metadata = report.metadata
    denominators = report.metric_denominators
    coverage_denominator = (
        f"{denominators.claims_with_source_count} / "
        f"{denominators.fact_claim_count} 条结构化事实声明"
    )
    validity_denominator = (
        f"{denominators.valid_citation_count} / "
        f"{denominators.verifiable_citation_count} 个可验证 [Doc-N]/[E1]"
    )
    structural_sample_summary = (
        f"- 结构化可评样本：{denominators.structural_evaluable_sample_count} / "
        f"{metadata.sample_count}；结构化输出不可用："
        f"{denominators.structural_unavailable_sample_count} 条。"
    )
    judge_sample_summary = (
        f"- Judge 已判定声明数：{denominators.judge_claim_count}；"
        f"人工确认标准答案数：{denominators.human_approved_answer_count}；"
        f"拒答可评样本数：{denominators.abstention_case_count}。"
    )
    lines = [
        "# 测试环境可信生成评测归档",
        "",
        "## 输入与版本",
        "",
        f"- 运行时间：{metadata.started_at.isoformat()} 至 {metadata.completed_at.isoformat()}",
        f"- 运行耗时：{metadata.duration_ms:.2f} ms",
        f"- 数据集：`{metadata.dataset_path}`，版本 `{metadata.dataset_version}`",
        f"- 数据集 SHA256：`{metadata.dataset_sha256}`",
        f"- Judge：`{metadata.judge_model}`；rubric `{metadata.judge_prompt_version}`",
        f"- 汇总口径：`{metadata.aggregation_version}`（按声明/引用总量加权，不取样本均值）",
        f"- Judge prompt SHA256：`{metadata.judge_prompt_sha256}`",
        f"- Git：`{metadata.git_commit}`（工作区{'dirty' if metadata.git_dirty else 'clean'}）",
        "",
        "## 指标结果",
        "",
        "| 指标 | 实际值 | 实际分母 |",
        "| --- | ---: | --- |",
        (
            f"| citation_coverage | {_fmt(report.citation_coverage)} | "
            f"{coverage_denominator} |"
        ),
        (
            f"| citation_validity | {_fmt(report.citation_validity)} | "
            f"{validity_denominator} |"
        ),
        f"| claim_support_rate | {_fmt(report.claim_support_rate)} | Judge 成功判定的结构化声明 |",
        (
            f"| unsupported_claim_rate | {_fmt(report.unsupported_claim_rate)} | "
            "Judge 成功判定的结构化声明 |"
        ),
        (
            f"| answer_correctness | {_fmt(report.answer_correctness)} | "
            "仅人工确认标准答案的样本 |"
        ),
        (
            f"| abstention_quality | {_fmt(report.abstention_quality)} | "
            "requires_abstention=true 的样本 |"
        ),
        "",
        structural_sample_summary,
        judge_sample_summary,
        "",
        "## 人工校准",
        "",
        (
            f"- 状态：{report.human_calibration.status}；已完成 "
            f"{report.human_calibration.completed_review_count} / 20 条；"
            f"双人复核 {report.human_calibration.double_reviewed_case_count} / 20 条；"
            f"审阅员 {report.human_calibration.reviewer_count} 人。"
        ),
        (
            "- claim_support 一致性："
            f"{_fmt(report.human_calibration.claim_support_agreement)}"
        ),
        (
            "- answer_correctness 一致性："
            f"{_fmt(report.human_calibration.answer_correctness_agreement)}"
        ),
        (
            "- abstention_quality 一致性："
            f"{_fmt(report.human_calibration.abstention_quality_agreement)}"
        ),
        f"- 分歧案例数：{len(report.human_calibration.disagreements)}",
        "",
        "| 维度 | Judge-人工样本 | Judge F1 | 人工双标样本 | 人工一致率 | Cohen's Kappa |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[
            (
                f"| {name} | {dimension.judge_human_pair_count} | "
                f"{_fmt(dimension.judge_f1)} | {dimension.human_pair_count} | "
                f"{_fmt(dimension.human_pair_agreement)} | "
                f"{_fmt(dimension.human_pair_cohen_kappa)} |"
            )
            for name, dimension in report.human_calibration.dimensions.items()
        ],
        "",
        "## 局限性",
        "",
        *[f"- {limitation}" for limitation in report.limitations],
        "",
    ]
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A"


def _now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git_dirty() -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else True
