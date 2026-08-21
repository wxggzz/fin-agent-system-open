"""EvalOps 发布闸门：不可覆盖的发布制品与受限人工评审。

``release_decision`` 负责比较基线与 Candidate；本模块将比较结果落为一次不可覆盖的
发布记录，并只允许评审人处理 ``review_required``，不能人工放行 ``blocked`` 或
``inconclusive`` 的候选。
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from src.eval.agent_eval import load_agent_eval_report
from src.eval.release_decision import (
    AgentReleaseDecision,
    AgentReleasePolicy,
    evaluate_agent_release,
    write_agent_release_decision,
)

ReleaseStatus = Literal["allowed", "review_required", "blocked", "inconclusive"]
ReviewAction = Literal["approve", "reject"]
_RELEASE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{2,79}$")


class ReleaseRecord(BaseModel):
    """一次 Candidate 与基线比较后的不可变发布记录。"""

    schema_version: str = "evalops-release/v1"
    release_id: str
    created_at: datetime
    baseline_report: str
    candidate_report: str
    status: ReleaseStatus
    decision: AgentReleaseDecision


class ReleaseReviewEvent(BaseModel):
    """人工对待复核发布记录追加的审批事件。"""

    schema_version: str = "evalops-release-review/v1"
    release_id: str
    action: ReviewAction
    reviewer_id: str = Field(min_length=2, max_length=100)
    note: str = Field(default="", max_length=1000)
    reviewed_at: datetime


class ReleaseView(BaseModel):
    """供 API 和控制台展示的发布记录视图。"""

    record: ReleaseRecord
    reviews: list[ReleaseReviewEvent] = Field(default_factory=list)
    effective_status: Literal[
        "allowed", "review_required", "approved", "rejected", "blocked", "inconclusive"
    ]


def create_release_record(
    *,
    release_id: str,
    baseline_report_path: Path,
    candidate_report_path: Path,
    policy: AgentReleasePolicy | None = None,
) -> ReleaseRecord:
    """比较两份 Agent 评测报告，生成尚未写盘的发布记录。"""
    _validate_release_id(release_id)
    decision = evaluate_agent_release(
        load_agent_eval_report(baseline_report_path),
        load_agent_eval_report(candidate_report_path),
        baseline_path=baseline_report_path,
        candidate_path=candidate_report_path,
        policy=policy,
    )
    return ReleaseRecord(
        release_id=release_id,
        created_at=_now(),
        baseline_report=str(baseline_report_path),
        candidate_report=str(candidate_report_path),
        status=_status_from_decision(decision),
        decision=decision,
    )


def write_release_record(record: ReleaseRecord, root: Path) -> tuple[Path, Path]:
    """原子创建发布记录与人读 Markdown；同 ID 禁止覆盖。"""
    release_dir = _release_dir(root, record.release_id)
    release_dir.mkdir(parents=True, exist_ok=False)
    json_path = release_dir / "release.json"
    markdown_path = release_dir / "release.md"
    json_path.write_text(
        record.model_dump_json(ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_render_release_markdown(record), encoding="utf-8")

    # 复用原有决策渲染，方便离线查看完整配对指标。
    write_agent_release_decision(record.decision, release_dir / "decision.json")
    return json_path, markdown_path


def load_release_view(root: Path, release_id: str) -> ReleaseView:
    """读取不可变发布记录及按时间追加的人工复核事件。"""
    _validate_release_id(release_id)
    release_dir = _release_dir(root, release_id)
    record_path = release_dir / "release.json"
    if not record_path.exists():
        raise FileNotFoundError(f"未找到发布记录：{release_id}")
    record = ReleaseRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
    reviews = _load_review_events(release_dir / "reviews.jsonl")
    return ReleaseView(
        record=record,
        reviews=reviews,
        effective_status=_effective_status(record.status, reviews),
    )


def append_release_review(
    *,
    root: Path,
    release_id: str,
    action: ReviewAction,
    reviewer_id: str,
    note: str = "",
) -> ReleaseView:
    """只允许人工处置待复核发布；阻断和证据不足不能被人工绕过。"""
    view = load_release_view(root, release_id)
    if view.record.status != "review_required":
        raise ValueError(
            "只有 review_required 的发布记录允许人工审批；blocked/inconclusive 不能绕过"
        )
    if view.reviews:
        raise ValueError("该发布记录已经完成一次人工复核，禁止覆盖历史决定")
    event = ReleaseReviewEvent(
        release_id=release_id,
        action=action,
        reviewer_id=reviewer_id,
        note=note,
        reviewed_at=_now(),
    )
    reviews_path = _release_dir(root, release_id) / "reviews.jsonl"
    with reviews_path.open("a", encoding="utf-8") as stream:
        stream.write(event.model_dump_json(ensure_ascii=False) + "\n")
    return load_release_view(root, release_id)


def _status_from_decision(decision: AgentReleaseDecision) -> ReleaseStatus:
    mapping: dict[str, ReleaseStatus] = {
        "allow": "allowed",
        "review_required": "review_required",
        "blocked": "blocked",
        "inconclusive": "inconclusive",
    }
    return mapping[decision.decision]


def _effective_status(
    status: ReleaseStatus,
    reviews: list[ReleaseReviewEvent],
) -> Literal["allowed", "review_required", "approved", "rejected", "blocked", "inconclusive"]:
    if status != "review_required":
        return status
    if not reviews:
        return "review_required"
    return "approved" if reviews[-1].action == "approve" else "rejected"


def _release_dir(root: Path, release_id: str) -> Path:
    return root / release_id


def _validate_release_id(value: str) -> None:
    if not _RELEASE_ID_PATTERN.fullmatch(value):
        raise ValueError("release_id 只能包含字母、数字、下划线或短横线，长度为 3-80")


def _load_review_events(path: Path) -> list[ReleaseReviewEvent]:
    if not path.exists():
        return []
    return [
        ReleaseReviewEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _render_release_markdown(record: ReleaseRecord) -> str:
    decision = record.decision
    return "\n".join(
        [
            "# EvalOps 发布记录",
            "",
            f"- 发布 ID：`{record.release_id}`",
            f"- 状态：**{record.status}**",
            f"- 创建时间：{record.created_at.isoformat()}",
            f"- 基线报告：`{record.baseline_report}`",
            f"- Candidate 报告：`{record.candidate_report}`",
            f"- 匹配案例：{decision.matched_case_count}",
            f"- 关键回归：{', '.join(decision.critical_regressions) or '无'}",
            "",
            "## 发布规则",
            "",
            "- `allowed`：无回归且证据完整，可进入下一阶段发布流程。",
            "- `review_required`：存在非关键回归或用例变更，必须人工明确批准或拒绝。",
            "- `blocked`：安全/边界关键回归，不能由人工审批绕过。",
            "- `inconclusive`：数据集不一致或样本量不足，不能形成发布结论。",
            "",
            "完整的配对指标、置信区间和阻断原因见同目录 `decision.md`。",
            "",
        ]
    )


def _now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def main() -> None:
    """提供本地可复跑的创建和人工复核 CLI。"""
    parser = argparse.ArgumentParser(description="Agent EvalOps 发布闸门")
    subparsers = parser.add_subparsers(dest="command", required=True)
    create_parser = subparsers.add_parser("create", help="比较报告并创建不可覆盖的发布记录")
    create_parser.add_argument("--release-id", required=True)
    create_parser.add_argument("--baseline", type=Path, required=True)
    create_parser.add_argument("--candidate", type=Path, required=True)
    create_parser.add_argument("--root", type=Path, default=Path("artifacts/evalops/releases"))
    review_parser = subparsers.add_parser("review", help="对待复核记录追加人工决定")
    review_parser.add_argument("--release-id", required=True)
    review_parser.add_argument("--reviewer", required=True)
    review_parser.add_argument("--action", choices=["approve", "reject"], required=True)
    review_parser.add_argument("--note", default="")
    review_parser.add_argument("--root", type=Path, default=Path("artifacts/evalops/releases"))
    args = parser.parse_args()

    if args.command == "create":
        record = create_release_record(
            release_id=args.release_id,
            baseline_report_path=args.baseline,
            candidate_report_path=args.candidate,
        )
        json_path, _markdown_path = write_release_record(record, args.root)
        print(f"发布记录已创建：{json_path}")
        print(f"状态：{record.status}")
        return
    view = append_release_review(
        root=args.root,
        release_id=args.release_id,
        action=args.action,
        reviewer_id=args.reviewer,
        note=args.note,
    )
    print(f"人工复核已追加：{view.effective_status}")


if __name__ == "__main__":
    main()
