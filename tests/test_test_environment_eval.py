"""测试环境真实 ES 评测制品的元数据与归档格式。"""

import argparse
from datetime import datetime
from pathlib import Path

import pytest

from src.eval.backend_comparison import BackendComparisonReport, BackendComparisonRow
from src.eval.run_eval import (
    TEST_ENVIRONMENT_EVAL_DATASET,
    TEST_ENVIRONMENT_REPORTS,
    _require_real_es_eval_switch,
)
from src.eval.test_environment import (
    ArchivedTestEnvironmentRetrievalReport,
    build_test_environment_metadata,
    write_test_environment_artifacts,
)


def test_test_environment_artifact_records_reproducible_metadata(tmp_path: Path):
    """归档必须关联实际语料、评测集、配置和 Git 版本，而不是只留一张分数表。"""
    timestamp = datetime.fromisoformat("2026-08-03T10:00:00+08:00")
    metadata = build_test_environment_metadata(
        reports_path=TEST_ENVIRONMENT_REPORTS,
        dataset_path=TEST_ENVIRONMENT_EVAL_DATASET,
        backends=["es_bm25", "es_knn", "es_hybrid"],
        top_k=5,
        started_at=timestamp,
        completed_at=timestamp,
    )
    report = ArchivedTestEnvironmentRetrievalReport(
        metadata=metadata,
        results=BackendComparisonReport(
            k=5,
            num_cases=50,
            overall=[
                BackendComparisonRow(
                    backend="es_bm25",
                    recall_at_k=0.6,
                    precision_at_k=0.3,
                    mrr=0.5,
                    ndcg_at_k=0.55,
                    average_latency_ms=8.0,
                    p95_latency_ms=12.0,
                    total_latency_ms=400.0,
                )
            ],
            per_category={},
        ),
        limitations=["测试限制"],
    )

    json_path, markdown_path = write_test_environment_artifacts(
        report,
        tmp_path / "retrieval-eval.json",
    )

    assert metadata.corpus_version == "test-environment-corpus-v1"
    assert metadata.dataset_version == "test-environment-retrieval-v1"
    assert metadata.corpus_doc_count == 50
    assert metadata.dataset_case_count == 50
    assert len(metadata.corpus_sha256) == 64
    assert len(metadata.dataset_sha256) == 64
    assert metadata.duration_ms == 0.0
    assert isinstance(metadata.git_dirty, bool)
    assert json_path.exists()
    assert markdown_path.exists()
    assert "NDCG@5" in markdown_path.read_text(encoding="utf-8")


def test_real_es_test_environment_requires_explicit_switch(monkeypatch: pytest.MonkeyPatch):
    """没有显式环境变量时，命令必须在连接 ES 前失败。"""
    monkeypatch.delenv("RUN_TEST_ENVIRONMENT_EVAL", raising=False)
    with pytest.raises(SystemExit):
        _require_real_es_eval_switch(
            argparse.Namespace(test_environment=True),
            argparse.ArgumentParser(),
        )
