"""评测数据集加载与校验"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.services.corpus import load_documents

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
DEFAULT_REPORTS_PATH = PROJECT_ROOT / "data" / "sample_reports" / "reports.json"

EvalCategory = Literal[
    "factual_lookup",
    "trend_analysis",
    "policy_impact",
    "comparison",
    "multi_hop",
]


class EvalCase(BaseModel):
    """单条检索评测用例。"""

    query_id: str
    query: str
    relevant_doc_ids: list[str] = Field(min_length=1)
    relevance: dict[str, int] = Field(default_factory=dict)
    category: EvalCategory
    notes: str = ""

    @model_validator(mode="after")
    def validate_graded_relevance(self) -> "EvalCase":
        """有等级标注时，保证它与旧字段指向同一批相关文档。"""
        if not self.relevance:
            return self
        invalid = {
            doc_id: grade for doc_id, grade in self.relevance.items() if grade not in (1, 2, 3)
        }
        if invalid:
            raise ValueError("relevance 等级必须是 1、2 或 3")
        if set(self.relevant_doc_ids) != set(self.relevance):
            raise ValueError("relevance 的文档集合必须与 relevant_doc_ids 一致")
        return self


class EvalDatasetMetadata(BaseModel):
    """评测数据集的可归档元数据。"""

    dataset_version: str
    dataset_sha256: str
    num_cases: int
    has_graded_relevance: bool


def load_eval_cases(
    path: Path | None = None,
    reports_path: Path | None = None,
) -> list[EvalCase]:
    """加载评测数据集并校验 relevant_doc_ids 是否真实存在。"""
    eval_path = path or DEFAULT_EVAL_PATH
    raw_cases, _ = _load_raw_cases(eval_path)

    cases = [EvalCase.model_validate(raw_case) for raw_case in raw_cases]
    validate_cases(cases, load_corpus_doc_ids(reports_path))
    return cases


def load_eval_dataset_metadata(path: Path | None = None) -> EvalDatasetMetadata:
    """读取数据集版本与内容哈希，不改变旧版列表数据集的加载方式。"""
    eval_path = path or DEFAULT_EVAL_PATH
    raw_cases, manifest = _load_raw_cases(eval_path)
    cases = [EvalCase.model_validate(raw_case) for raw_case in raw_cases]
    return EvalDatasetMetadata(
        dataset_version=str(manifest.get("dataset_version", "legacy-unversioned")),
        dataset_sha256=sha256(eval_path.read_bytes()).hexdigest(),
        num_cases=len(cases),
        has_graded_relevance=bool(cases) and all(bool(case.relevance) for case in cases),
    )


def load_corpus_doc_ids(reports_path: Path | None = None) -> set[str]:
    """从样例语料或扩展语料清单读取真实 doc_id 集合。"""
    reports = load_documents(reports_path or DEFAULT_REPORTS_PATH)
    return {report["doc_id"] for report in reports}


def validate_cases(cases: list[EvalCase], known_doc_ids: set[str]) -> None:
    """校验评测用例中的相关文档 ID。"""
    for case in cases:
        unknown_ids = set(case.relevant_doc_ids) - known_doc_ids
        if unknown_ids:
            missing = ", ".join(sorted(unknown_ids))
            raise ValueError(f"评测用例 {case.query_id} 引用了不存在的 doc_id: {missing}")


def _load_raw_cases(eval_path: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    """兼容旧版列表与带版本信息的新版评测清单。"""
    with eval_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    if isinstance(raw, list):
        return raw, {}
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        return raw["cases"], raw
    raise ValueError("评测数据集必须是用例列表，或包含 cases 的评测清单")
