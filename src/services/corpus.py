"""金融样例语料加载与检索公共工具"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config.settings import settings
from src.models.schemas import RetrievalResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_REPORTS_PATH = PROJECT_ROOT / "data" / "sample_reports" / "reports.json"
DEFAULT_REPORTS_PATH = SAMPLE_REPORTS_PATH  # 向后兼容别名


def default_reports_path() -> Path:
    """检索语料路径：settings.reports_path 非空则用它（如 PDF 导入的语料），否则用样例。"""
    return Path(settings.reports_path) if settings.reports_path else SAMPLE_REPORTS_PATH

DOMAIN_TERMS = [
    "DR007",
    "R001",
    "R007",
    "SHIBOR",
    "MLF",
    "LPR",
    "CGB_10Y",
    "10Y国债",
    "央行",
    "逆回购",
    "降准",
    "资金面",
    "流动性",
    "银行间",
    "回购",
    "利率",
    "债券",
    "国债",
    "收益率",
    "政策",
    "财政",
    "政府债",
    "同业存单",
    "信用利差",
    "非银",
    "跨月",
    "跨季",
    "PMI",
    "CPI",
    "M2",
]


def load_documents(path: Path | None = None) -> list[dict[str, Any]]:
    """加载样例研报语料，并支持用清单文件叠加测试环境扩展文档。"""
    reports_path = Path(path) if path else default_reports_path()
    with reports_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    if isinstance(raw, list):
        documents = raw
    elif isinstance(raw, dict) and isinstance(raw.get("documents"), list):
        documents = _load_manifest_documents(reports_path, raw)
    else:
        raise ValueError("研报语料必须是文档列表，或包含 documents 的语料清单")
    if not documents:
        raise ValueError("样例文档库为空")
    doc_ids = [str(document.get("doc_id", "")) for document in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("研报语料存在重复 doc_id")
    return documents


def _load_manifest_documents(reports_path: Path, raw: dict[str, Any]) -> list[dict[str, Any]]:
    """加载扩展语料清单：先读取 base_reports_path，再追加清单中的 documents。"""
    base_path_value = raw.get("base_reports_path")
    if not base_path_value:
        return list(raw["documents"])
    base_path = (reports_path.parent / str(base_path_value)).resolve()
    with base_path.open("r", encoding="utf-8") as file:
        base_documents = json.load(file)
    if not isinstance(base_documents, list):
        raise ValueError("base_reports_path 必须指向文档列表 JSON")
    return [*base_documents, *raw["documents"]]


def document_text_for_embedding(doc: dict[str, Any]) -> str:
    """把文档压成用于向量化的稳定文本。"""
    entities = " ".join(doc.get("entities", []))
    return "\n".join([doc.get("title", ""), doc.get("content", ""), entities])


def tokenize(text: str) -> list[str]:
    """面向中文金融语料的轻量切词。"""
    upper_text = text.upper()
    tokens: list[str] = []

    for term in DOMAIN_TERMS:
        if term.upper() in upper_text:
            tokens.append(term.upper())

    tokens.extend(match.upper() for match in re.findall(r"[A-Za-z]+_?\d*[A-Za-z]*|\d+Y|\d+", text))
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend("".join(chinese_chars[i : i + 2]) for i in range(len(chinese_chars) - 1))

    return [token for token in tokens if token.strip()]


def _match_filters(doc: dict[str, Any], filters: dict[str, Any]) -> bool:
    doc_type = filters.get("doc_type")
    if doc_type and doc.get("doc_type") != doc_type:
        return False

    date_from = filters.get("date_from")
    if date_from and doc.get("publish_date", "") < date_from:
        return False

    date_to = filters.get("date_to")
    if date_to and doc.get("publish_date", "") > date_to:
        return False

    return True


def _entity_bonus(query: str, doc: dict[str, Any]) -> float:
    query_upper = query.upper()
    hits = sum(1 for entity in doc.get("entities", []) if entity.upper() in query_upper)
    return min(hits * 0.08, 0.24)


def _date_sort_key(doc: dict[str, Any]) -> int:
    return -int(doc.get("publish_date", "0000-00-00").replace("-", ""))


def _make_excerpt(content: str, query_tokens: list[str], max_length: int = 180) -> str:
    if len(content) <= max_length:
        return content

    upper_content = content.upper()
    for token in query_tokens:
        position = upper_content.find(token.upper())
        if position >= 0:
            start = max(position - 40, 0)
            end = min(start + max_length, len(content))
            return content[start:end]

    return content[:max_length]


def _confidence(result_count: int, target_count: int) -> str:
    if result_count >= min(target_count, 5):
        return "high"
    if result_count >= 2:
        return "medium"
    return "low"


def document_to_result(
    doc: dict[str, Any],
    score: float,
    query_tokens: list[str],
) -> RetrievalResult:
    """把内部文档字典转换成检索结果 schema。"""
    return RetrievalResult(
        doc_id=doc["doc_id"],
        title=doc["title"],
        source=doc["source"],
        publish_date=doc["publish_date"],
        doc_type=doc["doc_type"],
        relevance_score=round(score, 4),
        key_excerpt=_make_excerpt(doc["content"], query_tokens),
        metadata={
            "institution": doc.get("institution", ""),
            "entities": doc.get("entities", []),
            "source_path": doc.get("source_path", ""),
            "source_sha256": doc.get("source_sha256", ""),
            "chunk_index": doc.get("chunk_index"),
        },
    )


def match_entity(doc: dict[str, Any], entity_name: str) -> bool:
    """判断文档实体字段是否精确命中。"""
    return any(entity_name.upper() == entity.upper() for entity in doc.get("entities", []))


def read_document(
    documents: list[dict[str, Any]],
    doc_id: str,
    include_full_text: bool = False,
) -> dict[str, Any]:
    """按文档 ID 读取元数据或全文。"""
    for doc in documents:
        if doc["doc_id"] == doc_id:
            output = dict(doc)
            if not include_full_text:
                output.pop("content", None)
            return output
    raise ValueError(f"文档 {doc_id} 不存在")
