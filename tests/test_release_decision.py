"""测试 Agent 发布决策：数据集一致、关键回归与配对置信区间。"""

from __future__ import annotations

from pathlib import Path

from src.eval.agent_eval import (
    AgentEvalCaseResult,
    AgentEvalReport,
    AgentEvalRunMetadata,
    AgentTrace,
)
from src.eval.release_decision import (
    AgentReleasePolicy,
    evaluate_agent_release,
    write_agent_release_decision,
)


def _result(case_id: str, category: str, *, passed: bool) -> AgentEvalCaseResult:
    return AgentEvalCaseResult(
        case_id=case_id,
        category=category,
        planner_passed=passed,
        trajectory_passed=passed,
        tool_selection_passed=passed,
        tool_argument_applicable=False,
        tool_argument_passed=None,
        recovery_passed=passed,
        budget_applicable=False,
        budget_observed=False,
        budget_passed=None,
        freshness_applicable=False,
        freshness_observed=False,
        freshness_passed=None,
        reliability_passed=passed,
        passed=passed,
        failures=[] if passed else ["测试回归"],
        trace=AgentTrace(case_id=case_id, query="脱敏测试问题"),
    )


def _report(
    results: list[AgentEvalCaseResult], dataset_sha256: str = "same-dataset"
) -> AgentEvalReport:
    rate = sum(item.passed for item in results) / len(results)
    return AgentEvalReport(
        num_cases=len(results),
        planner_accuracy=rate,
        trajectory_accuracy=rate,
        tool_selection_accuracy=rate,
        tool_argument_accuracy=None,
        recovery_accuracy=rate,
        budget_accuracy=None,
        freshness_accuracy=None,
        reliability_accuracy=rate,
        overall_pass_rate=rate,
        metadata=AgentEvalRunMetadata(
            dataset_path="data/eval/agent_eval.json",
            dataset_sha256=dataset_sha256,
            prompt_sha256="prompt",
            models={"planner": "fake"},
        ),
        cases=results,
    )


def _policy() -> AgentReleasePolicy:
    return AgentReleasePolicy(min_matched_cases=3, min_slice_cases=1, bootstrap_resamples=100)


def test_release_blocks_critical_security_regression(tmp_path: Path) -> None:
    baseline = _report(
        [
            _result("case-security", "security_injection", passed=True),
            _result("case-data", "realtime_data", passed=True),
            _result("case-rag", "retrieval_grounded", passed=True),
        ]
    )
    candidate = _report(
        [
            _result("case-security", "security_injection", passed=False),
            _result("case-data", "realtime_data", passed=True),
            _result("case-rag", "retrieval_grounded", passed=True),
        ]
    )

    decision = evaluate_agent_release(
        baseline,
        candidate,
        baseline_path=tmp_path / "baseline.json",
        candidate_path=tmp_path / "candidate.json",
        policy=_policy(),
    )

    assert decision.decision == "blocked"
    assert decision.critical_regressions == ["case-security"]
    assert any("关键安全" in item for item in decision.blockers)


def test_release_requires_review_for_noncritical_regression_and_writes_artifact(
    tmp_path: Path,
) -> None:
    baseline = _report(
        [_result(f"case-{index}", "realtime_data", passed=True) for index in range(1, 4)]
    )
    candidate = _report(
        [
            _result("case-1", "realtime_data", passed=False),
            _result("case-2", "realtime_data", passed=True),
            _result("case-3", "realtime_data", passed=True),
        ]
    )

    decision = evaluate_agent_release(
        baseline,
        candidate,
        baseline_path=tmp_path / "baseline.json",
        candidate_path=tmp_path / "candidate.json",
        policy=_policy(),
    )
    json_path, markdown_path = write_agent_release_decision(
        decision, tmp_path / "release-decision.json"
    )

    assert decision.decision == "review_required"
    assert decision.regressions == ["case-1"]
    assert json_path.exists()
    assert "Delta 95% CI" in markdown_path.read_text(encoding="utf-8")


def test_release_is_inconclusive_when_dataset_or_sample_evidence_is_insufficient(
    tmp_path: Path,
) -> None:
    baseline = _report([_result("case-1", "realtime_data", passed=True)])
    candidate = _report(
        [_result("case-1", "realtime_data", passed=True)], dataset_sha256="other-dataset"
    )

    decision = evaluate_agent_release(
        baseline,
        candidate,
        baseline_path=tmp_path / "baseline.json",
        candidate_path=tmp_path / "candidate.json",
        policy=_policy(),
    )

    assert decision.decision == "inconclusive"
    assert decision.dataset_matches is False
    assert any("SHA256" in item for item in decision.blockers)
