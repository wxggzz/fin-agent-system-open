"""真实研报 PDF ingest pipeline：PDF → 抽文本 → 分块 → 检索语料(reports.json 格式)。

产物与样例语料同构，可被任意检索后端消费：导入后设 `REPORTS_PATH=<输出路径>`，
in-memory / dense / hybrid / rerank 即用它；ES / Milvus 用各自的 `index_corpus(reports_path=...)`。

`pypdf` 是可选依赖（`rag` extra），仅在真正抽 PDF 文本时导入；分块/抽取/建记录均为纯函数，
`extractor` 可注入，便于离线测试。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.services.corpus import DOMAIN_TERMS

Extractor = Callable[[Path], str]


def _utc_now() -> str:
    """返回 UTC ISO 时间，供 manifest / audit 使用。"""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """计算文件 SHA256，用于去重、幂等和审计追踪。"""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: str | Path | None) -> dict[str, Any]:
    """读取 ingest manifest；不存在时返回空结构。"""
    if path is None:
        return {"version": 1, "files": {}}
    manifest_path = Path(path)
    if not manifest_path.exists():
        return {"version": 1, "files": {}}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def write_manifest(path: str | Path | None, manifest: dict[str, Any]) -> None:
    """写出 ingest manifest。"""
    if path is None:
        return
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def append_audit_log(path: str | Path | None, event: dict[str, Any]) -> None:
    """追加一行 JSONL ingest 审计日志。"""
    if path is None:
        return
    audit_path = Path(path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": _utc_now(), **event}
    with audit_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """滑动窗口分块（先折叠空白，再按字符切分并保留 overlap 重叠）。"""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= size:
        return [normalized]

    step = max(size - overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        chunks.append(normalized[start : start + size])
        if start + size >= len(normalized):
            break
        start += step
    return chunks


def _infer_date(text: str) -> str:
    """从文本里推断发布日期（YYYY-MM-DD；只到月则补 01）。"""
    full = re.search(r"(20\d{2})[-/年.](\d{1,2})[-/月.](\d{1,2})", text)
    if full:
        return f"{full.group(1)}-{int(full.group(2)):02d}-{int(full.group(3)):02d}"
    month = re.search(r"(20\d{2})[-/年.](\d{1,2})", text)
    if month:
        return f"{month.group(1)}-{int(month.group(2)):02d}-01"
    return ""


def _extract_entities(text: str) -> list[str]:
    """复用领域词表，把文本里出现的金融实体抽出来当 entities。"""
    upper = text.upper()
    return [term for term in DOMAIN_TERMS if term.upper() in upper]


def build_records(
    pdf_path: str | Path,
    text: str,
    source: str = "PDF导入",
    doc_type: str = "research_report",
    size: int = 800,
    overlap: int = 100,
    source_hash: str = "",
) -> list[dict[str, Any]]:
    """把一篇 PDF 的文本切块并构造成 reports.json 格式的记录列表。"""
    path = Path(pdf_path)
    stem = path.stem
    chunks = chunk_text(text, size, overlap)
    publish_date = _infer_date(text) or _infer_date(stem)
    records: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        title = f"{stem}（第{index + 1}段）" if len(chunks) > 1 else stem
        doc_id = f"{stem}-{index:03d}"
        if source_hash:
            doc_id = f"{stem}-{source_hash[:8]}-{index:03d}"
        records.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source": source,
                "publish_date": publish_date,
                "doc_type": doc_type,
                "content": chunk,
                "institution": source,
                "entities": _extract_entities(chunk),
                "source_path": str(path),
                "source_sha256": source_hash,
                "chunk_index": index,
            }
        )
    return records


def extract_pdf_text(path: Path) -> str:
    """用 pypdf 抽取整篇 PDF 文本（懒导入，可选依赖）。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def ingest_pdfs(
    input_dir: str | Path,
    output_path: str | Path,
    source: str = "PDF导入",
    doc_type: str = "research_report",
    size: int = 800,
    overlap: int = 100,
    extractor: Extractor | None = None,
    manifest_path: str | Path | None = None,
    audit_log_path: str | Path | None = None,
    skip_unchanged: bool = False,
    fail_fast: bool = False,
) -> int:
    """把目录下所有 PDF 导入为检索语料，写出 reports.json 格式。返回记录数。"""
    extract = extractor or extract_pdf_text
    pdfs = sorted(Path(input_dir).glob("*.pdf"))
    output = Path(output_path)
    existing_records = _load_existing_records(output)
    manifest = load_manifest(manifest_path)
    files = manifest.setdefault("files", {})
    records: list[dict[str, Any]] = []

    for pdf in pdfs:
        source_hash = sha256_file(pdf)
        source_key = str(pdf.resolve())
        existing = files.get(source_key, {})
        cached_records = _records_by_source_hash(existing_records, source_hash)

        if (
            skip_unchanged
            and cached_records
            and existing.get("source_sha256") == source_hash
            and existing.get("status") == "success"
        ):
            records.extend(cached_records)
            append_audit_log(
                audit_log_path,
                {
                    "event": "skip_unchanged",
                    "source_path": source_key,
                    "source_sha256": source_hash,
                    "chunk_count": len(cached_records),
                    "status": "skipped",
                },
            )
            continue

        try:
            pdf_records = build_records(
                pdf,
                extract(pdf),
                source=source,
                doc_type=doc_type,
                size=size,
                overlap=overlap,
                source_hash=source_hash,
            )
        except Exception as error:
            files[source_key] = _manifest_entry(
                pdf,
                source_hash=source_hash,
                chunk_count=0,
                status="failed",
                error=str(error),
            )
            append_audit_log(
                audit_log_path,
                {
                    "event": "ingest_failed",
                    "source_path": source_key,
                    "source_sha256": source_hash,
                    "chunk_count": 0,
                    "status": "failed",
                    "error": str(error),
                },
            )
            if fail_fast:
                write_manifest(manifest_path, manifest)
                raise
            continue

        records.extend(pdf_records)
        files[source_key] = _manifest_entry(
            pdf,
            source_hash=source_hash,
            chunk_count=len(pdf_records),
            status="success",
            error="",
        )
        append_audit_log(
            audit_log_path,
            {
                "event": "ingest_success",
                "source_path": source_key,
                "source_sha256": source_hash,
                "chunk_count": len(pdf_records),
                "status": "success",
            },
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["updated_at"] = _utc_now()
    manifest["output_path"] = str(output)
    write_manifest(manifest_path, manifest)
    return len(records)


def _load_existing_records(path: Path) -> list[dict[str, Any]]:
    """读取旧 reports.json，用于 skip-unchanged 时复用未变化文件的分块。"""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _records_by_source_hash(
    records: list[dict[str, Any]],
    source_hash: str,
) -> list[dict[str, Any]]:
    """按 source_sha256 从旧语料中取出某个 PDF 的分块。"""
    return [record for record in records if record.get("source_sha256") == source_hash]


def _manifest_entry(
    pdf: Path,
    *,
    source_hash: str,
    chunk_count: int,
    status: str,
    error: str,
) -> dict[str, Any]:
    """生成单个 PDF 的 manifest 条目。"""
    return {
        "source_path": str(pdf.resolve()),
        "source_sha256": source_hash,
        "chunk_count": chunk_count,
        "status": status,
        "error": error,
        "updated_at": _utc_now(),
    }


def main() -> None:
    """CLI：把一个目录里的 PDF 研报导入为检索语料。"""
    import argparse

    parser = argparse.ArgumentParser(description="把 PDF 研报导入为检索语料(reports.json 格式)")
    parser.add_argument("input_dir", help="存放 PDF 的目录")
    parser.add_argument("--output", default="data/ingested/reports.json", help="输出 JSON 路径")
    parser.add_argument("--source", default="PDF导入", help="来源/机构标注")
    parser.add_argument("--doc-type", default="research_report", help="文档类型")
    parser.add_argument("--chunk-size", type=int, default=800, help="分块字符数")
    parser.add_argument("--overlap", type=int, default=100, help="块间重叠字符数")
    parser.add_argument("--manifest", default="data/ingested/manifest.json", help="导入清单路径")
    parser.add_argument(
        "--audit-log",
        default="data/ingested/ingest_audit.jsonl",
        help="审计日志路径",
    )
    parser.add_argument(
        "--skip-unchanged",
        action="store_true",
        help="跳过哈希未变化且已有分块的 PDF",
    )
    parser.add_argument("--fail-fast", action="store_true", help="单个 PDF 失败时立即中断")
    args = parser.parse_args()

    count = ingest_pdfs(
        args.input_dir,
        args.output,
        source=args.source,
        doc_type=args.doc_type,
        size=args.chunk_size,
        overlap=args.overlap,
        manifest_path=args.manifest,
        audit_log_path=args.audit_log,
        skip_unchanged=args.skip_unchanged,
        fail_fast=args.fail_fast,
    )
    print(f"已从 {args.input_dir} 导入 {count} 段，写入 {args.output}")
    print(f"清单：{args.manifest}；审计日志：{args.audit_log}")
    print(f"使用：设 REPORTS_PATH={args.output}（in-memory/dense/hybrid 即用）")
    print("ES/Milvus：用 index_corpus(reports_path=...) 索引该语料")


if __name__ == "__main__":
    main()
