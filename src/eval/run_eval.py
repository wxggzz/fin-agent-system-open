"""评测 harness CLI 入口"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langgraph.checkpoint.memory import MemorySaver

from src.config.settings import settings
from src.eval.ablation import AblationReport, run_ablation
from src.eval.agent_eval import (
    DEFAULT_AGENT_EVAL_PATH,
    AgentEvalReport,
    build_agent_eval_metadata,
    compare_agent_eval_baseline,
    load_agent_eval_cases,
    load_agent_eval_report,
    run_agent_eval,
)
from src.eval.backend_comparison import BackendComparisonReport, run_backend_comparison
from src.eval.citation_audit import audit_citations
from src.eval.dataset import load_eval_cases, load_eval_dataset_metadata
from src.eval.generation_eval import GenerationEvalReport, run_generation_eval
from src.eval.generation_quality import (
    DEFAULT_GENERATION_QUALITY_DATASET,
    GenerationQualityReport,
    load_human_reviews,
    run_generation_quality_eval,
    write_generation_quality_artifacts,
)
from src.eval.refinement_eval import (
    RefinementEvalReport,
    run_refinement_eval,
    write_refinement_eval_artifacts,
)
from src.eval.retrieval_eval import RetrievalEvalReport, run_retrieval_eval
from src.eval.security_eval import run_security_eval, write_security_eval_artifact
from src.eval.test_environment import (
    ArchivedTestEnvironmentRetrievalReport,
    build_test_environment_metadata,
    write_test_environment_artifacts,
)
from src.graph.builder import create_app
from src.models.schemas import AnalysisOutput
from src.services.embeddings import EmbeddingCache, HashingEmbedder
from src.services.reranking import DashScopeReranker, HashingReranker, RerankCache
from src.services.retrieval import InMemoryRetriever, RerankRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "eval_report.json"
DEFAULT_ABLATION_REPORT_PATH = PROJECT_ROOT / "docs" / "ablation_report.json"
DEFAULT_GENERATION_REPORT_PATH = PROJECT_ROOT / "docs" / "generation_eval_report.json"
DEFAULT_GENERATION_DATASET = PROJECT_ROOT / "data" / "eval" / "generation_eval.json"
DEFAULT_AGENT_EVAL_REPORT_PATH = PROJECT_ROOT / "docs" / "agent_eval_report.json"
DEFAULT_ES_ABLATION_REPORT_PATH = PROJECT_ROOT / "docs" / "es_ablation_report.json"
DEFAULT_REFINEMENT_REPORT_PATH = PROJECT_ROOT / "docs" / "refinement_eval_report.json"
TEST_ENVIRONMENT_ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts" / "test-environment"
TEST_ENVIRONMENT_EVAL_DATASET = (
    PROJECT_ROOT / "data" / "eval" / "test_environment_retrieval_eval.json"
)
TEST_ENVIRONMENT_REPORTS = PROJECT_ROOT / "data" / "eval" / "test_environment_reports.json"


async def main_async() -> None:
    """运行 CLI。"""
    parser = argparse.ArgumentParser(description="金融 Agent 离线评测 harness")
    parser.add_argument("--k", type=int, default=5, help="检索评测 top-k")
    parser.add_argument("--ablation", action="store_true", help="运行 BM25/Dense/Hybrid 消融评测")
    parser.add_argument(
        "--refinement",
        action="store_true",
        help="运行有界补召回策略评测（离线，不调用真实 Planner 或 LLM）",
    )
    parser.add_argument(
        "--refinement-es-mode",
        choices=["bm25", "knn", "hybrid"],
        default=None,
        help="补召回策略评测改用真实 ES 指定模式；需显式环境变量确认",
    )
    parser.add_argument(
        "--es-ablation",
        action="store_true",
        help="在真实 ES 上比较 BM25/kNN/hybrid（需要已就绪的 ES 索引）",
    )
    parser.add_argument(
        "--es-rerank",
        action="store_true",
        help="ES 对比中追加真实 rerank（需要 LLM_API_KEY，会产生 API 成本）",
    )
    parser.add_argument("--rerank", action="store_true", help="消融评测中追加离线 rerank 后端")
    parser.add_argument(
        "--live-rerank",
        action="store_true",
        help="消融评测中追加真实 DashScope gte-rerank 后端（需要 LLM_API_KEY 联网）",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="RAGAS 式端到端生成质量评估（LLM-as-judge，需要 LLM_API_KEY 联网）",
    )
    parser.add_argument(
        "--generation-quality",
        action="store_true",
        help="运行测试环境可信生成评测（真实图 + LLM-as-Judge，需要显式开关）",
    )
    parser.add_argument(
        "--security",
        action="store_true",
        help="运行策略驱动上下文防火墙安全评测（离线、确定性）",
    )
    parser.add_argument(
        "--generation-quality-dataset",
        type=Path,
        default=DEFAULT_GENERATION_QUALITY_DATASET,
        help="可信生成评测数据集路径",
    )
    parser.add_argument(
        "--generation-quality-human-review",
        type=Path,
        default=None,
        help="已完成的人工复核 JSON；用于校准 Judge 并输出分歧案例",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="运行 Agent 决策/轨迹/工具参数评测（需要 LLM_API_KEY 联网）",
    )
    parser.add_argument(
        "--agent-dataset",
        type=Path,
        default=None,
        help="Agent 评测数据集路径；默认使用 data/eval/agent_eval.json",
    )
    parser.add_argument(
        "--agent-baseline",
        type=Path,
        default=None,
        help="与指定 Agent 评测 JSON 基线逐例比较，输出回归和恢复案例",
    )
    parser.add_argument(
        "--write-agent-baseline",
        type=Path,
        default=None,
        help="将本次 Agent 评测结果显式归档为后续回归基线",
    )
    parser.add_argument("--live", action="store_true", help="可选真实 LLM 引用审计冒烟")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="评测 JSON 报告输出路径",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="检索评测数据集路径；默认使用基础离线集",
    )
    parser.add_argument(
        "--reports-path",
        type=Path,
        default=None,
        help="检索语料路径；可传扩展语料清单",
    )
    parser.add_argument(
        "--test-environment",
        action="store_true",
        help="使用 50 篇脱敏样例、50 条场景问题的测试环境评测集",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="消融评测使用纯 Hashing embedding，不调用外部 embedding 服务",
    )
    args = parser.parse_args()

    if args.security:
        report = run_security_eval()
        json_path, markdown_path = write_security_eval_artifact(report)
        print("上下文防火墙安全评测")
        for name, value in report.metrics.items():
            print(f"- {name}: {value:.3f}")
        print(f"JSON 安全评测报告已写入: {json_path}")
        print(f"Markdown 安全评测报告已写入: {markdown_path}")
        return
    if args.agent:
        await _run_agent_eval(args)
        return
    if args.generation_quality:
        await _run_generation_quality_eval(args)
        return
    if args.ragas:
        await _run_ragas_eval(args)
        return
    if args.es_rerank and not args.es_ablation:
        parser.error("--es-rerank 只能与 --es-ablation 一起使用")
    if args.refinement and (args.ablation or args.es_ablation):
        parser.error("--refinement 不能与检索后端消融同时运行")
    if args.refinement_es_mode and not args.refinement:
        parser.error("--refinement-es-mode 只能与 --refinement 一起使用")

    eval_path, reports_path = _resolve_retrieval_paths(args, parser)
    offline_embedder = HashingEmbedder() if args.offline else None

    if args.refinement:
        cases = load_eval_cases(eval_path, reports_path)
        client = None
        if args.refinement_es_mode:
            _require_real_es_eval_switch(args, parser)
            retriever, client = await _build_es_refinement_retriever(args.refinement_es_mode)
        else:
            retriever = InMemoryRetriever(reports_path=reports_path)
        try:
            report = await run_refinement_eval(
                retriever=retriever,
                cases=cases,
                dataset_metadata=load_eval_dataset_metadata(eval_path),
            )
        finally:
            if client is not None:
                await client.close()
        output = _resolve_refinement_output_path(args)
        json_path, markdown_path = write_refinement_eval_artifacts(report, output)
        print(_format_refinement_table(report))
        print(f"\nJSON 补召回策略报告已写入: {json_path}")
        print(f"Markdown 补召回策略报告已写入: {markdown_path}")
        return

    if args.es_ablation:
        _require_real_es_eval_switch(args, parser)
        started_at = _now_shanghai() if args.test_environment else None
        output = _resolve_es_output_path(args)
        report = await _run_es_ablation(
            eval_path=eval_path,
            reports_path=reports_path,
            k=args.k,
            include_rerank=args.es_rerank,
        )
        if args.test_environment:
            completed_at = _now_shanghai()
            archived_report = ArchivedTestEnvironmentRetrievalReport(
                metadata=build_test_environment_metadata(
                    reports_path=reports_path,
                    dataset_path=eval_path,
                    backends=[row.backend for row in report.overall],
                    top_k=args.k,
                    started_at=started_at,
                    completed_at=completed_at,
                ),
                results=report,
                limitations=_test_environment_limitations(),
            )
            json_path, markdown_path = write_test_environment_artifacts(archived_report, output)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                report.model_dump_json(ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            json_path, markdown_path = output, None
        print(_format_backend_comparison_table(report))
        print(f"\nJSON ES 对比报告已写入: {json_path}")
        if markdown_path:
            print(f"Markdown 测试环境报告已写入: {markdown_path}")
        return

    if args.ablation:
        output = args.output or DEFAULT_ABLATION_REPORT_PATH
        if args.live_rerank:
            # 真实 gte-rerank：用默认持久缓存 data/cache/rerank.json，便于离线复现真实分数
            report = await run_ablation(
                backends=["bm25", "dense", "hybrid", "rerank"],
                k=args.k,
                reranker=DashScopeReranker(),
                rerank_cache=RerankCache(),
                embedder=offline_embedder,
                eval_path=eval_path,
                reports_path=reports_path,
            )
        elif args.rerank:
            with tempfile.TemporaryDirectory() as temp_dir:
                report = await run_ablation(
                    backends=["bm25", "dense", "hybrid", "rerank"],
                    k=args.k,
                    embedder=offline_embedder,
                    cache=EmbeddingCache(Path(temp_dir) / "embeddings.json"),
                    reranker=HashingReranker(),
                    rerank_cache=RerankCache(Path(temp_dir) / "rerank.json"),
                    eval_path=eval_path,
                    reports_path=reports_path,
                )
        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                report = await run_ablation(
                    k=args.k,
                    embedder=offline_embedder,
                    cache=(
                        EmbeddingCache(Path(temp_dir) / "embeddings.json")
                        if args.offline
                        else None
                    ),
                    eval_path=eval_path,
                    reports_path=reports_path,
                )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
        print(_format_ablation_table(report))
        print(f"\nJSON 消融报告已写入: {output}")
        return

    output = args.output or DEFAULT_REPORT_PATH
    cases = load_eval_cases(eval_path, reports_path)
    report = await run_retrieval_eval(
        retriever=InMemoryRetriever(reports_path=reports_path),
        cases=cases,
        k=args.k,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    print(_format_report_table(report))
    print(f"\nJSON 报告已写入: {output}")

    if args.live:
        await _run_live_audit()


def _format_report_table(report: RetrievalEvalReport) -> str:
    lines = [
        f"检索评测汇总（k={report.k}, cases={report.num_cases}）",
        "",
        "| scope | recall@k | precision@k | MRR |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| overall | {_fmt(report.mean_recall_at_k)} | "
            f"{_fmt(report.mean_precision_at_k)} | {_fmt(report.mrr)} |"
        ),
    ]
    for category, metrics in report.per_category.items():
        lines.append(
            f"| {category} | {_fmt(metrics['recall_at_k'])} | "
            f"{_fmt(metrics['precision_at_k'])} | {_fmt(metrics['mrr'])} |"
        )
    return "\n".join(lines)


def _format_ablation_table(report: AblationReport) -> str:
    lines = [
        f"检索后端消融评测（k={report.k}, cases={report.num_cases}）",
        "",
        "overall:",
        *_format_rows(report.overall),
        "",
        "hard_subset:",
        *_format_rows(report.hard_subset),
        "",
        "delta_hybrid_minus_bm25:",
    ]
    for metric, value in report.delta_hybrid_minus_bm25.items():
        lines.append(f"- {metric}: {_fmt(value)}")

    if report.delta_rerank_minus_dense:
        lines.append("")
        lines.append("delta_rerank_minus_dense:")
        for metric, value in report.delta_rerank_minus_dense.items():
            lines.append(f"- {metric}: {_fmt(value)}")

    lines.append("")
    lines.append("per_category:")
    for category, rows in report.per_category.items():
        lines.append(f"\n{category}:")
        lines.extend(_format_rows(rows))
    return "\n".join(lines)


def _format_rows(rows: list) -> list[str]:
    lines = [
        "| backend | recall@k | precision@k | MRR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.backend} | {_fmt(row.recall_at_k)} | "
            f"{_fmt(row.precision_at_k)} | {_fmt(row.mrr)} |"
        )
    return lines


def _format_backend_comparison_table(report: BackendComparisonReport) -> str:
    """输出真实 ES 后端对比表，延迟包含向量化和精排时间。"""
    lines = [
        f"ES 检索后端对比（k={report.k}, cases={report.num_cases}）",
        "",
        "| backend | recall@k | precision@k | MRR | NDCG@k | avg latency(ms) | P95 latency(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.overall:
        lines.append(
            f"| {row.backend} | {_fmt(row.recall_at_k)} | {_fmt(row.precision_at_k)} | "
            f"{_fmt(row.mrr)} | {_fmt_optional(row.ndcg_at_k)} | {row.average_latency_ms:.2f} | "
            f"{row.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def _format_refinement_table(report: RefinementEvalReport) -> str:
    """输出有界补召回策略的核心收益、开销与无收益触发率。"""
    lines = [
        f"有界补召回策略评测（cases={report.num_cases}）",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 补召回触发率 | {_fmt(report.trigger_rate)} |",
        f"| Recall 增量 | {_fmt(report.recall_delta)} |",
        f"| MRR 增量 | {_fmt(report.mrr_delta)} |",
        f"| 有质量增益的触发占比 | {_fmt_optional(report.quality_gain_rate)} |",
        f"| 无收益触发率 | {_fmt_optional(report.no_benefit_trigger_rate)} |",
        f"| 平均额外检索请求数 | {_fmt(report.average_refinement_query_count)} |",
        f"| 首轮检索 P95(ms) | {_fmt(report.p95_initial_latency_ms)} |",
        f"| 补召回 P95(ms) | {_fmt_optional(report.p95_refinement_latency_ms)} |",
        f"| 总检索 P95(ms) | {_fmt(report.p95_total_latency_ms)} |",
    ]
    return "\n".join(lines)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _fmt_optional(value: float | None) -> str:
    return _fmt(value) if value is not None else "N/A"


def _resolve_retrieval_paths(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> tuple[Path | None, Path | None]:
    """解析基础或测试环境评测集，避免两种入口混用造成结果不可解释。"""
    if args.test_environment and (args.dataset or args.reports_path):
        parser.error("--test-environment 不能与 --dataset 或 --reports-path 同时使用")
    if args.test_environment:
        return TEST_ENVIRONMENT_EVAL_DATASET, TEST_ENVIRONMENT_REPORTS
    return args.dataset, args.reports_path


def _require_real_es_eval_switch(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """防止本地命令或 CI 意外连接真实 ES 并产生外部调用。"""
    environment_variable = "RUN_TEST_ENVIRONMENT_EVAL" if args.test_environment else "RUN_ES_EVAL"
    if os.getenv(environment_variable) != "1":
        parser.error(
            f"真实 ES 评测需要显式设置 {environment_variable}=1；"
            "离线 CI 请使用默认评测或 --ablation --offline"
        )


def _resolve_es_output_path(args: argparse.Namespace) -> Path:
    """测试环境的默认制品路径按运行日期归档，普通 ES 对比保持旧路径。"""
    if args.output:
        return args.output
    if args.test_environment:
        date = _now_shanghai().date().isoformat()
        return TEST_ENVIRONMENT_ARTIFACTS_ROOT / date / "retrieval-eval.json"
    return DEFAULT_ES_ABLATION_REPORT_PATH


def _resolve_refinement_output_path(args: argparse.Namespace) -> Path:
    """补召回策略评测也按测试环境日期归档，默认离线报告仍写入 docs。"""
    if args.output:
        return args.output
    if args.test_environment:
        date = _now_shanghai().date().isoformat()
        return TEST_ENVIRONMENT_ARTIFACTS_ROOT / date / "refinement-eval.json"
    return DEFAULT_REFINEMENT_REPORT_PATH


def _now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _test_environment_limitations() -> list[str]:
    """与报告一同固化当次结论的适用边界，避免把测试集结果泛化为生产效果。"""
    return [
        "语料为 50 篇脱敏/合成测试文本，不代表真实授权研报的机构表达、时间跨度或噪声分布。",
        "等级相关性由现有 gold 文档顺序补充为开发期初标，尚未完成独立双人标注与一致性检验。",
        "延迟来自本次串行查询，受 ES 部署、缓存、embedding 服务和网络状态影响，不能替代并发压测。",
        "结果仅描述本次 Git 版本、索引、embedding 配置和评测集；后续变更必须重新运行并归档。",
    ]


def _load_ragas_questions() -> list[str]:
    data = json.loads(DEFAULT_GENERATION_DATASET.read_text(encoding="utf-8"))
    return list(data.get("questions", []))


def _format_generation_table(report: GenerationEvalReport) -> str:
    lines = [
        f"RAGAS 式端到端生成质量评估（样本数={report.num_samples}）",
        "",
        "| 指标 | 分数 |",
        "| --- | ---: |",
        f"| faithfulness | {_fmt(report.faithfulness)} |",
        f"| answer_relevancy | {_fmt(report.answer_relevancy)} |",
        f"| context_relevance | {_fmt(report.context_relevance)} |",
    ]
    return "\n".join(lines)


def _format_generation_quality_table(report: GenerationQualityReport) -> str:
    """输出可信生成评测汇总；N/A 表示当前样本或人工标注尚不可评。"""
    denominators = report.metric_denominators
    validity_denominator = (
        f"{denominators.valid_citation_count}/"
        f"{denominators.verifiable_citation_count} 个引用"
    )
    return "\n".join(
        [
            f"测试环境可信生成评测（样本数={report.metadata.sample_count}）",
            "",
            "| 指标 | 实际值 | 分母 |",
            "| --- | ---: | --- |",
            (
                f"| citation_coverage | {_fmt_optional(report.citation_coverage)} | "
                f"{denominators.claims_with_source_count}/{denominators.fact_claim_count} 条声明 |"
            ),
            (
                f"| citation_validity | {_fmt_optional(report.citation_validity)} | "
                f"{validity_denominator} |"
            ),
            (
                f"| claim_support_rate | {_fmt_optional(report.claim_support_rate)} | "
                f"{denominators.judge_claim_count} 条声明 |"
            ),
            (
                f"| unsupported_claim_rate | {_fmt_optional(report.unsupported_claim_rate)} | "
                f"{denominators.judge_claim_count} 条声明 |"
            ),
            (
                f"| answer_correctness | {_fmt_optional(report.answer_correctness)} | "
                f"{denominators.human_approved_answer_count} 条人工标准答案 |"
            ),
            (
                f"| abstention_quality | {_fmt_optional(report.abstention_quality)} | "
                f"{denominators.abstention_case_count} 条拒答问题 |"
            ),
            "",
            (
                "结构化可评样本："
                f"{denominators.structural_evaluable_sample_count}/{report.metadata.sample_count}；"
                f"不可用：{denominators.structural_unavailable_sample_count}。"
            ),
            (
                "人工校准："
                f"{report.human_calibration.status}，"
                f"{report.human_calibration.completed_review_count}/20 条已完成，"
                f"分歧 {len(report.human_calibration.disagreements)} 条。"
            ),
        ]
    )


def _format_agent_eval_table(report: AgentEvalReport) -> str:
    """输出 Agent 各层确定性评分，便于定位是决策还是回答退化。"""
    lines = [
        f"Agent 全链路评测（样本数={report.num_cases}）",
        "",
        "| 层级 | 通过率 |",
        "| --- | ---: |",
        f"| Planner 决策 | {_fmt(report.planner_accuracy)} |",
        f"| 执行轨迹 | {_fmt(report.trajectory_accuracy)} |",
        f"| 工具选择 | {_fmt(report.tool_selection_accuracy)} |",
        (
            f"| 工具参数 | {_fmt(report.tool_argument_accuracy)} |"
            if report.tool_argument_accuracy is not None
            else "| 工具参数 | N/A |"
        ),
        f"| 恢复策略 | {_fmt(report.recovery_accuracy)} |",
        (
            f"| 预算约束 | {_fmt(report.budget_accuracy)} |"
            if report.budget_accuracy is not None
            else "| 预算约束 | N/A |"
        ),
        (
            f"| 数据时效 | {_fmt(report.freshness_accuracy)} |"
            if report.freshness_accuracy is not None
            else "| 数据时效 | N/A |"
        ),
        f"| 失败降级 | {_fmt(report.reliability_accuracy)} |",
        f"| 整体用例 | {_fmt(report.overall_pass_rate)} |",
    ]
    if report.per_category:
        lines.extend(
            ["", "按类别：", "", "| 类别 | cases | overall pass rate |", "| --- | ---: | ---: |"]
        )
        for category, metrics in report.per_category.items():
            lines.append(
                f"| {category} | {int(metrics['cases'])} | "
                f"{_fmt(metrics['overall_pass_rate'])} |"
            )
    if report.refinement_summary:
        summary = report.refinement_summary
        lines.extend(
            [
                "",
                "补召回运行态观测：",
                (
                    "- 可检索案例 / 已触发: "
                    f"{summary.eligible_case_count} / {summary.triggered_case_count}"
                ),
                (
                    "- 触发率: "
                    f"{_fmt_optional(summary.trigger_rate)}；补召回工具调用: "
                    f"{summary.total_refinement_tool_calls}"
                ),
                (
                    "- 触发案例端到端 P95(ms): "
                    f"{_fmt_optional(summary.p95_end_to_end_duration_ms_for_triggered)}"
                ),
                (
                    "- 发生补召回的整请求成本: "
                    f"{_fmt_optional(summary.total_estimated_cost_for_triggered_requests)}"
                ),
            ]
        )
    if report.baseline_comparison:
        comparison = report.baseline_comparison
        lines.extend(
            [
                "",
                "基线对比：",
                f"- 数据集一致: {'是' if comparison.dataset_matches else '否/基线缺少元数据'}",
                f"- 匹配案例: {comparison.matched_case_count}",
                f"- 新增失败回归: {len(comparison.regressions)}"
                + (f"（{', '.join(comparison.regressions)}）" if comparison.regressions else ""),
                f"- 已恢复案例: {len(comparison.recoveries)}"
                + (f"（{', '.join(comparison.recoveries)}）" if comparison.recoveries else ""),
            ]
        )
    return "\n".join(lines)


async def _run_ragas_eval(args: argparse.Namespace) -> None:
    if not os.getenv("LLM_API_KEY"):
        print("\n--ragas 需要 LLM_API_KEY（端到端评估要真实 LLM），已跳过。")
        return
    questions = _load_ragas_questions()
    report = await run_generation_eval(questions)
    output = args.output or DEFAULT_GENERATION_REPORT_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    print(_format_generation_table(report))
    print(f"\nJSON 生成质量报告已写入: {output}")


async def _run_generation_quality_eval(args: argparse.Namespace) -> None:
    """执行会产生模型调用成本的可信生成评测，并导出人工复核队列。"""
    if os.getenv("RUN_TEST_ENVIRONMENT_GENERATION_EVAL") != "1":
        print(
            "\n--generation-quality 需要显式设置 "
            "RUN_TEST_ENVIRONMENT_GENERATION_EVAL=1，已跳过。"
        )
        return
    if not settings.llm_api_key:
        print("\n--generation-quality 需要 LLM_API_KEY，已跳过。")
        return
    human_reviews = (
        load_human_reviews(args.generation_quality_human_review)
        if args.generation_quality_human_review
        else []
    )
    report = await run_generation_quality_eval(
        args.generation_quality_dataset,
        human_reviews=human_reviews,
    )
    output = args.output or (
        TEST_ENVIRONMENT_ARTIFACTS_ROOT
        / _now_shanghai().date().isoformat()
        / "generation-quality.json"
    )
    json_path, markdown_path, review_path = write_generation_quality_artifacts(report, output)
    print(_format_generation_quality_table(report))
    print(f"\nJSON 可信生成报告已写入: {json_path}")
    print(f"Markdown 可信生成报告已写入: {markdown_path}")
    print(f"人工复核模板已写入: {review_path}")


async def _run_agent_eval(args: argparse.Namespace) -> None:
    """运行真实图的 Agent 决策评测；无凭据时显式跳过而不是伪造结果。"""
    if not os.getenv("LLM_API_KEY"):
        print("\n--agent 需要 LLM_API_KEY（会运行真实 Planner 与 Agent 图），已跳过。")
        return
    # 多轮评测用例共享 thread_id，必须给图配置 checkpointer 才能验证历史记忆。
    dataset_path = args.agent_dataset or DEFAULT_AGENT_EVAL_PATH
    report = await run_agent_eval(
        load_agent_eval_cases(dataset_path),
        create_app(checkpointer=MemorySaver()),
        metadata=build_agent_eval_metadata(dataset_path),
    )
    if args.agent_baseline:
        report = compare_agent_eval_baseline(
            report,
            load_agent_eval_report(args.agent_baseline),
            baseline_path=args.agent_baseline,
        )
    output = args.output or DEFAULT_AGENT_EVAL_REPORT_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_agent_baseline:
        args.write_agent_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_agent_baseline.write_text(
            report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(_format_agent_eval_table(report))
    print(f"\nJSON Agent 评测报告已写入: {output}")
    if args.write_agent_baseline:
        print(f"Agent 回归基线已归档: {args.write_agent_baseline}")


async def _run_es_ablation(
    *,
    eval_path: Path | None,
    reports_path: Path | None,
    k: int,
    include_rerank: bool,
) -> BackendComparisonReport:
    """复用同一 ES client 比较多种检索模式，避免评测本身制造连接噪声。"""
    from elasticsearch import AsyncElasticsearch

    from src.config.settings import settings
    from src.services.es_retriever import ElasticsearchRetriever
    from src.services.reranking import DashScopeReranker

    if include_rerank and not settings.llm_api_key:
        raise ValueError("--es-rerank 需要 LLM_API_KEY，避免无凭据时产生误导性空结果")

    client = AsyncElasticsearch(hosts=[settings.es_url])
    try:
        if not await client.ping():
            raise RuntimeError(f"ES 不可用: {settings.es_url}")
        if not await client.indices.exists(index=settings.es_index):
            raise RuntimeError(
                f"ES 索引不存在: {settings.es_index}；请先执行 "
                "`uv run python -m src.services.es_retriever`"
            )

        retrievers = {
            "es_bm25": ElasticsearchRetriever(client=client, mode="bm25"),
            "es_knn": ElasticsearchRetriever(client=client, mode="knn"),
            "es_hybrid": ElasticsearchRetriever(client=client, mode="hybrid"),
        }
        if include_rerank:
            retrievers["es_hybrid_rerank"] = RerankRetriever(
                base=retrievers["es_hybrid"],
                reranker=DashScopeReranker(),
            )
        return await run_backend_comparison(
            retrievers=retrievers,
            cases=load_eval_cases(eval_path, reports_path),
            k=k,
        )
    finally:
        await client.close()


async def _build_es_refinement_retriever(mode: str):
    """构造补召回策略评测的真实 ES 检索器，复用生产索引而不重建连接。"""
    from elasticsearch import AsyncElasticsearch

    from src.services.es_retriever import ElasticsearchRetriever

    client = AsyncElasticsearch(hosts=[settings.es_url])
    try:
        if not await client.ping():
            raise RuntimeError(f"ES 不可用: {settings.es_url}")
        if not await client.indices.exists(index=settings.es_index):
            raise RuntimeError(
                f"ES 索引不存在: {settings.es_index}；请先执行 "
                "`uv run python -m src.services.es_retriever`"
            )
    except Exception:
        await client.close()
        raise
    return ElasticsearchRetriever(client=client, mode=mode), client


async def _run_live_audit() -> None:
    if os.getenv("RUN_LIVE_TESTS") != "1" or not os.getenv("LLM_API_KEY"):
        print("\n--live 已请求，但未设置 RUN_LIVE_TESTS=1 或 LLM_API_KEY，已跳过真实图审计。")
        return

    app = create_app()
    final_state = await app.ainvoke(
        {
            "query": "近期DR007走势并结合政策如何？",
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
    )
    analysis = AnalysisOutput.model_validate_json(final_state["analysis"])
    audit = audit_citations(
        analysis,
        final_state["retrieved_docs"],
        final_state.get("evidence_pack"),
    )
    print("\n真实图引用审计：")
    print(audit.model_dump_json(ensure_ascii=False, indent=2))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
