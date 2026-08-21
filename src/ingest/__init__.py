"""研报数据 ingest：把真实 PDF 稿件导入为检索语料。"""

from src.ingest.pdf_ingest import (
    build_records,
    chunk_text,
    extract_pdf_text,
    ingest_pdfs,
)

__all__ = ["build_records", "chunk_text", "extract_pdf_text", "ingest_pdfs"]
