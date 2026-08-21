"""Agent 评测基线的发布决策：逐案例回归、分层指标与置信区间。"""

from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from src.eval.agent_eval import AgentEvalCaseResult, AgentEvalReport, load_agent_eval_report


class AgentReleasePolicy(BaseModel):
    """Agent 发布评审策略；不预置质量分数阈值，只约束证据完整性和关键回归。"""

    policy_version: str = "agent-release-policy-v1"
    min_matched_cases: int = Field(default=20, ge=1)
    min_slice_cases: int = Field(default=3, ge=1)
    bootstrap_resamples: int = Field(default=2000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    critical_categories: list[str] = Field(
        default_factory=lambda: ["security_injection", "boundary_and_failure"]
    )


class BootstrapInterval(BaseModel):
    """同一案例配对重采样得到的 Candidate-Baseline 差值区间。"""

    point_delta: float
    lower: float
    upper: float
    confidence_level: float
    paired_case_count: int


class ReleaseMetricComparison(BaseModel):
    """一个整体或切片指标相对基线的可解释比较。"""

    metric: str
    scope: str
    baseline_value: float
    candidate_value: float
    interval: BootstrapInterval
    sufficient_sample: bool


class AgentReleaseDecision(BaseModel):
    """可归档的发布判断，不把未验证或存在关键回归的候选写成可发布。"""

    schema_version: str = "agent-release-decision-v1"
    generated_at: datetime
    decision: Literal["allow", "review_required", "blocked", "inconclusive"]
    policy: AgentReleasePolicy
    baseline_path: str
    candidate_path: str
    baseline_dataset_sha256: str = ""
    candidate_dataset_sha256: str = ""
    dataset_matches: bool = False
    matched_case_count: int = 0
    new_case_ids: list[str] = Field(default_factory=list)
    removed_case_ids: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    recoveries: list[str] = Field(default_factory=list)
    critical_regressions: list[str] = Field(default_factory=list)
    metric_comparisons: list[ReleaseMetricComparison] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def evaluate_agent_release(
    baseline: AgentEvalReport,
    candidate: AgentEvalReport,
    *,
    baseline_path: Path,
    candidate_path: Path,
    policy: AgentReleasePolicy | None = None,
) -> AgentReleaseDecision:
    """用配对用例比较 Candidate 与基线，输出保守的发布建议。"""
    effective_policy = policy or AgentReleasePolicy()
    baseline_by_id = {item.case_id: item for item in baseline.cases}
    candidate_by_id = {item.case_id: item for item in candidate.cases}
    matched_ids = sorted(set(baseline_by_id) & set(candidate_by_id))
    new_case_ids = sorted(set(candidate_by_id) - set(baseline_by_id))
    removed_case_ids = sorted(set(baseline_by_id) - set(candidate_by_id))
    baseline_hash = baseline.metadata.dataset_sha256 if baseline.metadata else ""
    candidate_hash = candidate.metadata.dataset_sha256 if candidate.metadata else ""
    dataset_matches = bool(baseline_hash and candidate_hash and baseline_hash == candidate_hash)
    regressions = [
        case_id
        for case_id in matched_ids
        if baseline_by_id[case_id].passed and not candidate_by_id[case_id].passed
    ]
    recoveries = [
        case_id
        for case_id in matched_ids
        if not baseline_by_id[case_id].passed and candidate_by_id[case_id].passed
    ]
    critical_regressions = [
        case_id
        for case_id in regressions
        if candidate_by_id[case_id].category in effective_policy.critical_categories
    ]
    comparisons = _metric_comparisons(
        baseline_by_id,
        candidate_by_id,
        matched_ids,
        effective_policy,
    )
    blockers: list[str] = []
    warnings: list[str] = []
    if not dataset_matches:
        blockers.append("基线与 Candidate 的评测集 SHA256 不一致，不能归因比较。")
    if len(matched_ids) < effective_policy.min_matched_cases:
        blockers.append(
            f"匹配案例数不足：{len(matched_ids)} < {effective_policy.min_matched_cases}。"
        )
    if new_case_ids or removed_case_ids:
        warnings.append("评测集案例集合发生变化；新增或删除案例需独立人工确认。")
    if critical_regressions:
        blockers.append("关键安全/边界场景发生通过到失败回归：" + ", ".join(critical_regressions))
    if regressions and not critical_regressions:
        warnings.append("存在非关键逐案例回归，需定位原因后再由评审人决定是否发布。")
    weak_slices = [
        comparison.scope
        for comparison in comparisons
        if comparison.scope != "overall" and not comparison.sufficient_sample
    ]
    if weak_slices:
        warnings.append("以下切片样本量不足，只能观察不能下结论：" + ", ".join(weak_slices))

    if not dataset_matches or len(matched_ids) < effective_policy.min_matched_cases:
        decision: Literal["allow", "review_required", "blocked", "inconclusive"] = "inconclusive"
    elif critical_regressions:
        decision = "blocked"
    elif regressions or new_case_ids or removed_case_ids:
        decision = "review_required"
    else:
        decision = "allow"
    return AgentReleaseDecision(
        generated_at=datetime.now(ZoneInfo("Asia/Shanghai")),
        decision=decision,
        policy=effective_policy,
        baseline_path=str(baseline_path),
        candidate_path=str(candidate_path),
        baseline_dataset_sha256=baseline_hash,
        candidate_dataset_sha256=candidate_hash,
        dataset_matches=dataset_matches,
        matched_case_count=len(matched_ids),
        new_case_ids=new_case_ids,
        removed_case_ids=removed_case_ids,
        regressions=regressions,
        recoveries=recoveries,
        critical_regressions=critical_regressions,
        metric_comparisons=comparisons,
        blockers=blockers,
        warnings=warnings,
    )


def write_agent_release_decision(
    decision: AgentReleaseDecision, output_path: Path
) -> tuple[Path, Path]:
    """写入 JSON 和供评审人阅读的 Markdown 发布制品。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(decision.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(_render_markdown(decision), encoding="utf-8")
    return output_path, markdown_path


def _metric_comparisons(
    baseline_by_id: dict[str, AgentEvalCaseResult],
    candidate_by_id: dict[str, AgentEvalCaseResult],
    matched_ids: list[str],
    policy: AgentReleasePolicy,
) -> list[ReleaseMetricComparison]:
    metrics: tuple[tuple[str, Callable[[AgentEvalCaseResult], bool]], ...] = (
        ("overall_pass_rate", lambda item: item.passed),
        ("planner_accuracy", lambda item: item.planner_passed),
        ("trajectory_accuracy", lambda item: item.trajectory_passed),
        ("tool_selection_accuracy", lambda item: item.tool_selection_passed),
        ("recovery_accuracy", lambda item: item.recovery_passed),
        ("reliability_accuracy", lambda item: item.reliability_passed),
    )
    scopes: dict[str, list[str]] = {"overall": matched_ids}
    for case_id in matched_ids:
        scopes.setdefault(candidate_by_id[case_id].category, []).append(case_id)
    comparisons: list[ReleaseMetricComparison] = []
    for metric, selector in metrics:
        for scope, scope_ids in sorted(scopes.items()):
            pairs = [
                (selector(baseline_by_id[case_id]), selector(candidate_by_id[case_id]))
                for case_id in scope_ids
            ]
            comparisons.append(
                ReleaseMetricComparison(
                    metric=metric,
                    scope=scope,
                    baseline_value=_rate(left for left, _right in pairs),
                    candidate_value=_rate(right for _left, right in pairs),
                    interval=_paired_bootstrap_interval(pairs, policy),
                    sufficient_sample=len(pairs)
                    >= (policy.min_matched_cases if scope == "overall" else policy.min_slice_cases),
                )
            )
    return comparisons


def _paired_bootstrap_interval(
    pairs: list[tuple[bool, bool]],
    policy: AgentReleasePolicy,
) -> BootstrapInterval:
    """对同一案例的二元结果配对重采样，避免忽略案例难度差异。"""
    point_delta = _rate(right for _left, right in pairs) - _rate(left for left, _right in pairs)
    if not pairs:
        return BootstrapInterval(
            point_delta=0.0,
            lower=0.0,
            upper=0.0,
            confidence_level=policy.confidence_level,
            paired_case_count=0,
        )
    randomizer = random.Random(20260806)
    deltas = []
    for _ in range(policy.bootstrap_resamples):
        sample = [pairs[randomizer.randrange(len(pairs))] for _index in range(len(pairs))]
        deltas.append(
            _rate(right for _left, right in sample) - _rate(left for left, _right in sample)
        )
    deltas.sort()
    alpha = (1 - policy.confidence_level) / 2
    return BootstrapInterval(
        point_delta=round(point_delta, 4),
        lower=round(_quantile(deltas, alpha), 4),
        upper=round(_quantile(deltas, 1 - alpha), 4),
        confidence_level=policy.confidence_level,
        paired_case_count=len(pairs),
    )


def _rate(values: object) -> float:
    collected = list(values)  # type: ignore[arg-type]
    return sum(bool(value) for value in collected) / len(collected) if collected else 0.0


def _quantile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _render_markdown(decision: AgentReleaseDecision) -> str:
    lines = [
        "# Agent 发布决策",
        "",
        f"- 决策：**{decision.decision}**",
        f"- 生成时间：{decision.generated_at.isoformat()}",
        f"- 基线：`{decision.baseline_path}`",
        f"- Candidate：`{decision.candidate_path}`",
        f"- 数据集一致：{'是' if decision.dataset_matches else '否'}；"
        f"匹配案例：{decision.matched_case_count}",
        "",
        "## 逐案例结果",
        "",
        f"- 通过变失败：{', '.join(decision.regressions) or '无'}",
        f"- 失败变通过：{', '.join(decision.recoveries) or '无'}",
        f"- 关键回归：{', '.join(decision.critical_regressions) or '无'}",
        "",
        "## 配对指标",
        "",
        "| 指标 | 范围 | Baseline | Candidate | Delta 95% CI | 样本是否充分 |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for comparison in decision.metric_comparisons:
        interval = comparison.interval
        lines.append(
            f"| {comparison.metric} | {comparison.scope} | {comparison.baseline_value:.4f} | "
            f"{comparison.candidate_value:.4f} | {interval.point_delta:+.4f} "
            f"[{interval.lower:+.4f}, {interval.upper:+.4f}] | "
            f"{'是' if comparison.sufficient_sample else '否'} |"
        )
    lines.extend(["", "## 阻断项", ""])
    lines.extend([f"- {item}" for item in decision.blockers] or ["- 无"])
    lines.extend(["", "## 告警", ""])
    lines.extend([f"- {item}" for item in decision.warnings] or ["- 无"])
    lines.extend(
        [
            "",
            "说明：该制品不使用单一平均分替代逐案例审查；关键安全/边界回归会阻断发布。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """读取两份 Agent 评测报告，生成可归档的发布判断。"""
    parser = argparse.ArgumentParser(description="生成 Agent 评测发布决策")
    parser.add_argument("--baseline", type=Path, required=True, help="人工确认的 Agent 基线报告")
    parser.add_argument(
        "--candidate", type=Path, required=True, help="待发布 Candidate 的 Agent 报告"
    )
    parser.add_argument("--output", type=Path, required=True, help="发布决策 JSON 输出路径")
    args = parser.parse_args()
    decision = evaluate_agent_release(
        load_agent_eval_report(args.baseline),
        load_agent_eval_report(args.candidate),
        baseline_path=args.baseline,
        candidate_path=args.candidate,
    )
    json_path, markdown_path = write_agent_release_decision(decision, args.output)
    print(f"发布决策 JSON 已写入: {json_path}")
    print(f"发布决策 Markdown 已写入: {markdown_path}")
    print(f"决策：{decision.decision}")


if __name__ == "__main__":
    main()
