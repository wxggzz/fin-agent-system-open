"""测试 PDF ingest pipeline（纯函数离线 + 真实 PDF 抽取冒烟）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingest.pdf_ingest import build_records, chunk_text, ingest_pdfs, sha256_file


def test_chunk_text_window_and_overlap():
    chunks = chunk_text("a" * 1000, size=400, overlap=100)
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert len(chunks) == 3
    assert chunks[-1].endswith("a")


def test_chunk_text_short_and_empty():
    assert chunk_text("短文本") == ["短文本"]
    assert chunk_text("   ") == []


def test_build_records_shape_and_metadata():
    text = "央行2026年5月20日开展逆回购，DR007 资金面收敛。" * 30
    records = build_records("某研报-2026.pdf", text, source="测试机构")

    assert records
    first = records[0]
    assert first["doc_id"].startswith("某研报-2026-")
    assert first["source"] == "测试机构"
    assert first["publish_date"] == "2026-05-20"
    assert "DR007" in first["entities"]
    assert "央行" in first["entities"]
    assert first["doc_type"] == "research_report"
    assert first["content"]


def test_ingest_pdfs_with_injected_extractor(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4")
    texts = {"a": "DR007 走势分析 " * 50, "b": "降息预期升温 " * 50}

    def fake_extractor(path: Path) -> str:
        return texts[path.stem]

    output = tmp_path / "out" / "reports.json"
    count = ingest_pdfs(tmp_path, output, extractor=fake_extractor)

    assert count >= 2
    data = json.loads(output.read_text(encoding="utf-8"))
    assert len(data) == count
    assert any(doc["doc_id"].startswith("a-") for doc in data)
    assert any(doc["doc_id"].startswith("b-") for doc in data)
    assert all(doc["source_sha256"] for doc in data)
    assert all(isinstance(doc["chunk_index"], int) for doc in data)


def test_ingest_pdfs_writes_manifest_and_audit_log(tmp_path):
    """导入真实文件时写 manifest 与 JSONL 审计，便于追踪来源和失败恢复。"""
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    def fake_extractor(path: Path) -> str:
        assert path == pdf
        return "DR007 资金面分析 " * 60

    output = tmp_path / "out" / "reports.json"
    manifest = tmp_path / "out" / "manifest.json"
    audit_log = tmp_path / "out" / "ingest_audit.jsonl"

    count = ingest_pdfs(
        tmp_path,
        output,
        extractor=fake_extractor,
        manifest_path=manifest,
        audit_log_path=audit_log,
    )

    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    entry = manifest_data["files"][str(pdf.resolve())]
    assert count == entry["chunk_count"]
    assert entry["source_sha256"] == sha256_file(pdf)
    assert entry["status"] == "success"
    audit_events = [
        json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()
    ]
    assert audit_events[-1]["event"] == "ingest_success"
    assert audit_events[-1]["chunk_count"] == count


def test_ingest_pdfs_skip_unchanged_reuses_existing_records(tmp_path):
    """开启 skip-unchanged 时，未变化 PDF 应复用旧 reports.json 分块。"""
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    output = tmp_path / "out" / "reports.json"
    manifest = tmp_path / "out" / "manifest.json"
    audit_log = tmp_path / "out" / "ingest_audit.jsonl"
    calls = 0

    def fake_extractor(path: Path) -> str:
        nonlocal calls
        calls += 1
        return "DR007 资金面分析 " * 60

    first_count = ingest_pdfs(
        tmp_path,
        output,
        extractor=fake_extractor,
        manifest_path=manifest,
        audit_log_path=audit_log,
    )
    second_count = ingest_pdfs(
        tmp_path,
        output,
        extractor=fake_extractor,
        manifest_path=manifest,
        audit_log_path=audit_log,
        skip_unchanged=True,
    )

    assert first_count == second_count
    assert calls == 1
    audit_events = [
        json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()
    ]
    assert audit_events[-1]["event"] == "skip_unchanged"


def test_extract_pdf_text_on_real_pdf():
    """用仓库里的真实 PDF 验证抽取链路（无 pypdf 时跳过）。"""
    pytest.importorskip("pypdf")
    from src.ingest.pdf_ingest import extract_pdf_text

    pdf = Path("docs/魏谢根-Java开发-3年.pdf")
    if not pdf.exists():
        pytest.skip("无真实 PDF 样本")
    text = extract_pdf_text(pdf)
    assert isinstance(text, str)
    assert len(text) > 50
