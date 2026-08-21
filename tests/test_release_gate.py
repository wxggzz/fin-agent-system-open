"""测试 EvalOps 发布闸门的不可覆盖记录和人工复核边界。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.release_gate import (
    append_release_review,
    create_release_record,
    load_release_view,
    write_release_record,
)
from tests.test_release_decision import _report, _result


def _write_report(path: Path, *, security_passed: bool, data_passed: bool) -> None:
    report = _report(
        [
            _result("case-security", "security_injection", passed=security_passed),
            _result("case-data", "realtime_data", passed=data_passed),
            _result("case-rag", "retrieval_grounded", passed=True),
        ]
    )
    path.write_text(report.model_dump_json(ensure_ascii=False), encoding="utf-8")


def test_release_gate_creates_immutable_record_and_allows_review(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    _write_report(baseline_path, security_passed=True, data_passed=True)
    _write_report(candidate_path, security_passed=True, data_passed=False)

    record = create_release_record(
        release_id="candidate-01",
        baseline_report_path=baseline_path,
        candidate_report_path=candidate_path,
        policy=_policy(),
    )
    write_release_record(record, tmp_path / "releases")
    pending = load_release_view(tmp_path / "releases", "candidate-01")
    reviewed = append_release_review(
        root=tmp_path / "releases",
        release_id="candidate-01",
        action="approve",
        reviewer_id="reviewer-a",
        note="已核对非关键数据场景回归原因。",
    )

    assert record.status == "review_required"
    assert pending.effective_status == "review_required"
    assert reviewed.effective_status == "approved"
    assert reviewed.reviews[0].reviewer_id == "reviewer-a"
    assert (tmp_path / "releases" / "candidate-01" / "reviews.jsonl").exists()

    with pytest.raises(FileExistsError):
        write_release_record(record, tmp_path / "releases")
    with pytest.raises(ValueError, match="已经完成一次人工复核"):
        append_release_review(
            root=tmp_path / "releases",
            release_id="candidate-01",
            action="reject",
            reviewer_id="reviewer-b",
        )


def test_release_gate_never_allows_manual_override_of_blocked(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    _write_report(baseline_path, security_passed=True, data_passed=True)
    _write_report(candidate_path, security_passed=False, data_passed=True)
    record = create_release_record(
        release_id="candidate-blocked",
        baseline_report_path=baseline_path,
        candidate_report_path=candidate_path,
        policy=_policy(),
    )
    write_release_record(record, tmp_path / "releases")

    blocked_view = load_release_view(tmp_path / "releases", "candidate-blocked")
    assert blocked_view.effective_status == "blocked"
    with pytest.raises(ValueError, match="不能绕过"):
        append_release_review(
            root=tmp_path / "releases",
            release_id="candidate-blocked",
            action="approve",
            reviewer_id="reviewer-a",
        )


def test_release_gate_artifacts_are_json_readable(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    _write_report(baseline_path, security_passed=True, data_passed=True)
    _write_report(candidate_path, security_passed=True, data_passed=True)
    record = create_release_record(
        release_id="candidate-pass",
        baseline_report_path=baseline_path,
        candidate_report_path=candidate_path,
        policy=_policy(),
    )
    json_path, _markdown_path = write_release_record(record, tmp_path / "releases")

    assert json.loads(json_path.read_text(encoding="utf-8"))["status"] == "allowed"


def _policy():
    from src.eval.release_decision import AgentReleasePolicy

    return AgentReleasePolicy(min_matched_cases=3, min_slice_cases=1, bootstrap_resamples=100)
