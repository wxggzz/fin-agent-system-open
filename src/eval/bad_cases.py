"""Bad Case 回流：从失败制品进入候选池，经人工审核后晋升为正式 Agent 评测。"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, model_validator

from src.eval.agent_eval import AgentEvalCase, AgentEvalReport, load_agent_eval_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BAD_CASE_REGISTRY = PROJECT_ROOT / "data" / "eval" / "bad_case_candidates.json"
DEFAULT_AGENT_EVAL_DATASET = PROJECT_ROOT / "data" / "eval" / "agent_eval.json"

BadCaseStatus = Literal[
    "candidate",
    "annotated",
    "reviewed",
    "promoted",
    "rejected",
    "retired",
]
BadCaseSource = Literal[
    "agent_eval_failure",
    "generation_quality_disagreement",
    "fault_drill",
    "manual",
    "production_shadow",
]


class BadCaseCandidate(BaseModel):
    """一个待审核坏例；不得默认等同于可进入 CI 的金标用例。"""

    candidate_id: str = Field(min_length=1)
    source_type: BadCaseSource
    source_reference: str = Field(min_length=1)
    source_snapshot_sha256: str = ""
    source_case_id: str = ""
    category: str = ""
    query_sha256: str = ""
    sanitized_query: str = ""
    failure_summary: list[str] = Field(default_factory=list)
    observed_at: datetime
    status: BadCaseStatus = "candidate"
    reviewed_by: str = ""
    reviewed_at: datetime | None = None
    review_notes: str = ""
    proposed_agent_case: AgentEvalCase | None = None
    promoted_case_id: str = ""
    promoted_at: datetime | None = None

    @model_validator(mode="after")
    def validate_reviewed_candidate(self) -> "BadCaseCandidate":
        """审核/晋升状态必须有人工补充的脱敏问题和预期行为。"""
        requires_proposal = self.status in {"reviewed", "promoted"}
        if requires_proposal and self.proposed_agent_case is None:
            raise ValueError("reviewed/promoted 坏例必须提供 proposed_agent_case")
        if self.proposed_agent_case is not None:
            if not self.sanitized_query:
                raise ValueError("有 proposed_agent_case 时必须提供脱敏后的 sanitized_query")
            if self.proposed_agent_case.query != self.sanitized_query:
                raise ValueError("proposed_agent_case.query 必须等于审核后的 sanitized_query")
        if self.status == "promoted" and not self.promoted_case_id:
            raise ValueError("promoted 坏例必须记录 promoted_case_id")
        return self


class BadCaseRegistry(BaseModel):
    """版本化候选池；只有 promoted 后的副本才属于正式评测集。"""

    schema_version: str = "bad-case-registry-v1"
    dataset_version: str = "bad-case-candidates-v1"
    description: str
    candidates: list[BadCaseCandidate] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_candidate_ids(self) -> "BadCaseRegistry":
        candidate_ids = [item.candidate_id for item in self.candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("坏例候选池存在重复 candidate_id")
        return self


def load_bad_case_registry(path: Path | None = None) -> BadCaseRegistry:
    """加载候选池；文件不存在时返回空注册表，方便首次导入。"""
    registry_path = path or DEFAULT_BAD_CASE_REGISTRY
    if not registry_path.exists():
        return BadCaseRegistry(description="待人工审核的 Agent 失败案例，不直接进入 CI。")
    return BadCaseRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))


def write_bad_case_registry(registry: BadCaseRegistry, path: Path | None = None) -> Path:
    """持久化候选池。"""
    registry_path = path or DEFAULT_BAD_CASE_REGISTRY
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        registry.model_dump_json(ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return registry_path


def import_agent_eval_failures(
    report: AgentEvalReport,
    registry: BadCaseRegistry,
    *,
    source_reference: str,
    source_snapshot_sha256: str,
) -> tuple[BadCaseRegistry, int]:
    """从 Agent 失败报告导入候选，不复制原始问题、回答或工具返回值。"""
    existing_ids = {item.candidate_id for item in registry.candidates}
    candidates = list(registry.candidates)
    imported = 0
    for result in report.cases:
        if result.passed:
            continue
        candidate_id = _candidate_id(
            source_snapshot_sha256,
            result.case_id,
            result.category,
            result.failures,
        )
        if candidate_id in existing_ids:
            continue
        candidates.append(
            BadCaseCandidate(
                candidate_id=candidate_id,
                source_type="agent_eval_failure",
                source_reference=source_reference,
                source_snapshot_sha256=source_snapshot_sha256,
                source_case_id=result.case_id,
                category=result.category,
                query_sha256=sha256(result.trace.query.encode("utf-8")).hexdigest(),
                failure_summary=[_redact_text(item) for item in result.failures],
                observed_at=_now_shanghai(),
            )
        )
        existing_ids.add(candidate_id)
        imported += 1
    return registry.model_copy(update={"candidates": candidates}), imported


def review_bad_case(
    registry: BadCaseRegistry,
    *,
    candidate_id: str,
    reviewer_id: str,
    proposal: AgentEvalCase,
    review_notes: str = "",
) -> BadCaseRegistry:
    """人工审核候选并补齐可判定的 Agent 预期行为。"""
    updated = []
    found = False
    for candidate in registry.candidates:
        if candidate.candidate_id != candidate_id:
            updated.append(candidate)
            continue
        if candidate.status not in {"candidate", "annotated"}:
            raise ValueError(f"坏例 {candidate_id} 当前状态为 {candidate.status}，不能再次审核")
        updated.append(
            candidate.model_copy(
                update={
                    "status": "reviewed",
                    "sanitized_query": proposal.query,
                    "reviewed_by": reviewer_id,
                    "reviewed_at": _now_shanghai(),
                    "review_notes": review_notes,
                    "proposed_agent_case": proposal,
                }
            )
        )
        found = True
    if not found:
        raise ValueError(f"未找到坏例候选：{candidate_id}")
    return registry.model_copy(update={"candidates": updated})


def promote_bad_case(
    registry: BadCaseRegistry,
    *,
    candidate_id: str,
    agent_dataset_path: Path | None = None,
) -> tuple[BadCaseRegistry, list[AgentEvalCase]]:
    """将已审核候选显式晋升为正式 Agent 评测用例。"""
    dataset_path = agent_dataset_path or DEFAULT_AGENT_EVAL_DATASET
    existing_cases = _load_agent_dataset(dataset_path)
    existing_case_ids = {case.case_id for case in existing_cases}
    updated: list[BadCaseCandidate] = []
    found = False
    for candidate in registry.candidates:
        if candidate.candidate_id != candidate_id:
            updated.append(candidate)
            continue
        if candidate.status != "reviewed" or candidate.proposed_agent_case is None:
            raise ValueError("只有 reviewed 且具备预期行为的坏例才能晋升")
        proposal = candidate.proposed_agent_case
        if proposal.case_id in existing_case_ids:
            raise ValueError(f"正式 Agent 评测集已存在 case_id：{proposal.case_id}")
        existing_cases.append(proposal)
        existing_case_ids.add(proposal.case_id)
        updated.append(
            candidate.model_copy(
                update={
                    "status": "promoted",
                    "promoted_case_id": proposal.case_id,
                    "promoted_at": _now_shanghai(),
                }
            )
        )
        found = True
    if not found:
        raise ValueError(f"未找到可晋升的 reviewed 坏例：{candidate_id}")
    return registry.model_copy(update={"candidates": updated}), existing_cases


def write_promoted_agent_dataset(cases: list[AgentEvalCase], path: Path) -> Path:
    """写入经唯一性校验后的正式 Agent 用例清单。"""
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("正式 Agent 评测集存在重复 case_id")
    path.write_text(
        json.dumps([case.model_dump() for case in cases], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _load_agent_dataset(path: Path) -> list[AgentEvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases_raw = raw["cases"] if isinstance(raw, dict) else raw
    if not isinstance(cases_raw, list):
        raise ValueError("正式 Agent 评测集必须是用例列表或包含 cases 的对象")
    return [AgentEvalCase.model_validate(item) for item in cases_raw]


def _candidate_id(
    source_snapshot_sha256: str,
    source_case_id: str,
    category: str,
    failures: list[str],
) -> str:
    payload = "\n".join([source_snapshot_sha256, source_case_id, category, *failures])
    return f"bad-{sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _redact_text(value: str) -> str:
    """候选池的失败摘要做基础密钥脱敏；真实生产仍应在入池前经过 DLP。"""
    redacted = re.sub(r"\bsk-[A-Za-z0-9_-]+\b", "[REDACTED_API_KEY]", value)
    return re.sub(
        r"(?i)(api[_ -]?key|authorization)\s*[:=]\s*(?:bearer\s+)?\S+",
        r"\1=[REDACTED]",
        redacted,
    )


def _now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def main() -> None:
    """提供失败导入、人工审核和显式晋升三个受控动作。"""
    parser = argparse.ArgumentParser(description="管理 Agent 评测 Bad Case 回流")
    subparsers = parser.add_subparsers(dest="command", required=True)
    import_parser = subparsers.add_parser("import-agent-failures", help="导入 Agent 评测失败案例")
    import_parser.add_argument("--report", type=Path, required=True, help="Agent 评测报告 JSON")
    import_parser.add_argument("--registry", type=Path, default=DEFAULT_BAD_CASE_REGISTRY)
    review_parser = subparsers.add_parser("review", help="人工审核并补充预期行为")
    review_parser.add_argument("--registry", type=Path, default=DEFAULT_BAD_CASE_REGISTRY)
    review_parser.add_argument("--candidate-id", required=True)
    review_parser.add_argument("--reviewer-id", required=True)
    review_parser.add_argument(
        "--proposal", type=Path, required=True, help="脱敏后的 AgentEvalCase JSON"
    )
    review_parser.add_argument("--notes", default="")
    promote_parser = subparsers.add_parser("promote", help="晋升 reviewed 坏例到正式评测集")
    promote_parser.add_argument("--registry", type=Path, default=DEFAULT_BAD_CASE_REGISTRY)
    promote_parser.add_argument("--candidate-id", required=True)
    promote_parser.add_argument("--agent-dataset", type=Path, default=DEFAULT_AGENT_EVAL_DATASET)
    promote_parser.add_argument("--apply", action="store_true", help="确认写入正式评测集和候选池")
    args = parser.parse_args()

    registry = load_bad_case_registry(args.registry)
    if args.command == "import-agent-failures":
        source_sha = sha256(args.report.read_bytes()).hexdigest()
        updated, imported = import_agent_eval_failures(
            load_agent_eval_report(args.report),
            registry,
            source_reference=str(args.report),
            source_snapshot_sha256=source_sha,
        )
        write_bad_case_registry(updated, args.registry)
        print(f"已导入 {imported} 条坏例候选：{args.registry}")
        return
    if args.command == "review":
        proposal = AgentEvalCase.model_validate_json(args.proposal.read_text(encoding="utf-8"))
        updated = review_bad_case(
            registry,
            candidate_id=args.candidate_id,
            reviewer_id=args.reviewer_id,
            proposal=proposal,
            review_notes=args.notes,
        )
        write_bad_case_registry(updated, args.registry)
        print(f"候选已审核：{args.candidate_id}")
        return

    updated, cases = promote_bad_case(
        registry,
        candidate_id=args.candidate_id,
        agent_dataset_path=args.agent_dataset,
    )
    proposal = next(
        item.proposed_agent_case
        for item in updated.candidates
        if item.candidate_id == args.candidate_id
    )
    if not args.apply:
        print(
            f"预演通过：将新增 {proposal.case_id if proposal else 'unknown'}；传 --apply 后写入。"
        )
        return
    write_promoted_agent_dataset(cases, args.agent_dataset)
    write_bad_case_registry(updated, args.registry)
    print(f"坏例已晋升：{proposal.case_id if proposal else 'unknown'}")


if __name__ == "__main__":
    main()
