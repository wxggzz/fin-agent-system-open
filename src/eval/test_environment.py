"""测试环境真实检索评测的证据归档。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from src.config.settings import settings
from src.eval.backend_comparison import BackendComparisonReport
from src.eval.dataset import load_eval_dataset_metadata
from src.services.corpus import load_documents


class TestEnvironmentEvaluationMetadata(BaseModel):
    """一次真实 ES 评测运行不可缺失的可追溯元数据。"""

    schema_version: str = "test-environment-retrieval-eval-v1"
    corpus_version: str
    dataset_version: str
    corpus_sha256: str
    dataset_sha256: str
    corpus_path: str
    dataset_path: str
    corpus_doc_count: int
    dataset_case_count: int
    backends: list[str]
    backend_models: dict[str, str]
    embedding_provider: str
    embedding_model: str
    top_k: int
    started_at: datetime
    completed_at: datetime
    duration_ms: float
    git_commit: str
    git_dirty: bool
    es_url: str
    es_index: str


class ArchivedTestEnvironmentRetrievalReport(BaseModel):
    """写入制品库的真实 ES 检索评测报告。"""

    metadata: TestEnvironmentEvaluationMetadata
    results: BackendComparisonReport
    limitations: list[str]


def build_test_environment_metadata(
    *,
    reports_path: Path,
    dataset_path: Path,
    backends: list[str],
    top_k: int,
    started_at: datetime,
    completed_at: datetime,
) -> TestEnvironmentEvaluationMetadata:
    """从实际输入语料、配置与当前 Git 版本生成评测元数据。"""
    documents = load_documents(reports_path)
    corpus_manifest = json.loads(reports_path.read_text(encoding="utf-8"))
    if not isinstance(corpus_manifest, dict):
        corpus_manifest = {}
    dataset = load_eval_dataset_metadata(dataset_path)
    return TestEnvironmentEvaluationMetadata(
        corpus_version=str(corpus_manifest.get("corpus_version", "legacy-unversioned")),
        dataset_version=dataset.dataset_version,
        corpus_sha256=_effective_corpus_sha256(documents),
        dataset_sha256=dataset.dataset_sha256,
        corpus_path=_display_path(reports_path),
        dataset_path=_display_path(dataset_path),
        corpus_doc_count=len(documents),
        dataset_case_count=dataset.num_cases,
        backends=backends,
        backend_models=_backend_models(backends),
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        top_k=top_k,
        started_at=started_at,
        completed_at=completed_at,
        duration_ms=round((completed_at - started_at).total_seconds() * 1000, 2),
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
        es_url=settings.es_url,
        es_index=settings.es_index,
    )


def write_test_environment_artifacts(
    report: ArchivedTestEnvironmentRetrievalReport,
    output_path: Path,
) -> tuple[Path, Path]:
    """同时写入 JSON 原始结果与面向验收的 Markdown 摘要。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return output_path, markdown_path


def _effective_corpus_sha256(documents: list[dict[str, object]]) -> str:
    """对实际加载后的完整语料求哈希，覆盖清单引用的基础语料。"""
    serialized = json.dumps(
        documents,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(serialized.encode("utf-8")).hexdigest()


def _backend_models(backends: list[str]) -> dict[str, str]:
    """明确每种模式使用的 ES 能力与向量模型，避免“Hybrid”口径含糊。"""
    models = {
        "es_bm25": "Elasticsearch BM25 multi_match",
        "es_knn": f"Elasticsearch dense_vector kNN + {settings.embedding_model}",
        "es_hybrid": f"Elasticsearch BM25 + dense_vector kNN + {settings.embedding_model}",
        "es_hybrid_rerank": f"Elasticsearch Hybrid + {settings.reranker_model}",
    }
    return {backend: models.get(backend, "未声明") for backend in backends}


def _display_path(path: Path) -> str:
    """优先写入项目相对路径，使制品可在测试环境外复核。"""
    project_root = Path(__file__).resolve().parents[2]
    try:
        return str(path.resolve().relative_to(project_root))
    except ValueError:
        return str(path.resolve())


def _git_commit() -> str:
    """没有 Git 或工作区外运行时显式标记未知，而不是伪造版本。"""
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git_dirty() -> bool:
    """标注运行是否基于未提交代码，避免仅凭 commit 造成错误复现感。"""
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        capture_output=True,
        check=False,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else True


def _render_markdown(report: ArchivedTestEnvironmentRetrievalReport) -> str:
    """渲染可直接附在测试环境验收记录中的结果摘要。"""
    metadata = report.metadata
    lines = [
        "# 测试环境检索评测归档",
        "",
        "## 范围与输入",
        "",
        f"- 运行时间：{metadata.started_at.isoformat()} 至 {metadata.completed_at.isoformat()}",
        f"- 运行耗时：{metadata.duration_ms:.2f} ms",
        (
            f"- Git commit：`{metadata.git_commit}`"
            f"（工作区{'dirty' if metadata.git_dirty else 'clean'}）"
        ),
        f"- 语料：{metadata.corpus_doc_count} 篇脱敏/合成测试文本，`{metadata.corpus_path}`",
        f"- 语料版本 / SHA256：`{metadata.corpus_version}` / `{metadata.corpus_sha256}`",
        f"- 评测集：{metadata.dataset_case_count} 条测试查询，`{metadata.dataset_path}`",
        f"- 评测集版本 / SHA256：`{metadata.dataset_version}` / `{metadata.dataset_sha256}`",
        f"- ES 索引：`{metadata.es_index}`；top_k：{metadata.top_k}",
        f"- embedding：`{metadata.embedding_provider}` / `{metadata.embedding_model}`",
        "",
        "## 真实 ES 结果",
        "",
        "| 后端 | Recall@5 | Precision@5 | MRR | NDCG@5 | 平均延迟(ms) | P95 延迟(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.results.overall:
        lines.append(
            f"| {row.backend} | {_fmt(row.recall_at_k)} | {_fmt(row.precision_at_k)} | "
            f"{_fmt(row.mrr)} | {_fmt_optional(row.ndcg_at_k)} | "
            f"{row.average_latency_ms:.2f} | {row.p95_latency_ms:.2f} |"
        )

    lines.extend(["", "## 后端与模型", ""])
    for backend, model in metadata.backend_models.items():
        lines.append(f"- `{backend}`：{model}")

    lines.extend(["", "## 局限性", ""])
    lines.extend(f"- {limitation}" for limitation in report.limitations)
    lines.append("")
    return "\n".join(lines)


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _fmt_optional(value: float | None) -> str:
    return _fmt(value) if value is not None else "N/A"
