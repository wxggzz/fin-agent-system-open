"""测试消融评测运行器"""

import pytest

from src.eval.ablation import AblationReport, run_ablation
from src.services.embeddings import EmbeddingCache
from tests.semantic_hashing import SemanticHashingEmbedder


@pytest.mark.asyncio
async def test_run_ablation_with_offline_embedder(tmp_path):
    """离线 embedder 应能跑出三后端消融报告。"""
    report = await run_ablation(
        embedder=SemanticHashingEmbedder(),
        cache=EmbeddingCache(tmp_path / "embeddings.json"),
        k=5,
    )

    assert isinstance(report, AblationReport)
    assert report.num_cases >= 14
    assert {row.backend for row in report.overall} == {"bm25", "dense", "hybrid"}
    assert {row.backend for row in report.hard_subset} == {"bm25", "dense", "hybrid"}
    assert set(report.delta_hybrid_minus_bm25) == {
        "overall_recall_at_k",
        "overall_mrr",
        "hard_subset_recall_at_k",
        "hard_subset_mrr",
    }
    assert report.delta_hybrid_minus_bm25["hard_subset_recall_at_k"] > 0
    assert report.delta_hybrid_minus_bm25["overall_recall_at_k"] >= 0
