"""测试环境依赖故障演练观测器。

本脚本不擅自停止 Docker 服务，也不修改模型凭据。操作者先在隔离测试环境切入故障，
再运行本脚本记录 ready 探针与一次业务请求的真实表现，避免把 mock 当故障演练证据。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings  # noqa: E402

DRILLS = {
    "es_unavailable": {
        "dependency": "elasticsearch",
        "operation": "停止测试环境 Elasticsearch 服务",
        "expected_business": "检索工具错误必须显式暴露，不能伪装为有证据的结论。",
    },
    "redis_unavailable": {
        "dependency": "redis",
        "operation": "停止测试环境 Redis 服务",
        "expected_business": (
            "同步 /analyze 按限流 fail-open 策略继续或明确失败；/jobs 不承诺可用。"
        ),
    },
    "worker_stopped": {
        "dependency": "worker",
        "operation": "停止 arq worker 并等待心跳 TTL 过期",
        "expected_business": "已入队任务可能滞留；不能把队列可连误报为有消费者。",
    },
    "llm_failure": {
        "dependency": "llm",
        "operation": "在隔离 API 副本配置无效模型凭据或不可达模型网关",
        "expected_business": "记录 fallback、熔断或结构化失败；不得把上游错误伪装为正常报告。",
    },
}


class FaultDrillMetadata(BaseModel):
    """故障演练的可复现环境信息。"""

    schema_version: str = "fault-drill-v1"
    environment: str
    base_url: str
    drill: str
    operation: str
    query_fingerprint: str
    retriever_backend: str
    es_mode: str
    llm_model: str
    planner_model: str
    analysis_model: str
    started_at: datetime
    git_commit: str
    git_dirty: bool


class FaultDrillReport(BaseModel):
    """单项故障切入后的探针和业务观测。"""

    metadata: FaultDrillMetadata
    expected_dependency: str
    expected_business_boundary: str
    ready_status_code: int
    ready_payload: dict[str, Any] = Field(default_factory=dict)
    business_status_code: int
    business_summary: dict[str, Any] = Field(default_factory=dict)
    jobs_status_code: int | None = None
    jobs_summary: dict[str, Any] = Field(default_factory=dict)
    observed_failure: bool
    verdict: str
    limitations: list[str] = Field(default_factory=list)


async def main_async() -> None:
    """观察已切入的故障状态并写入 JSON/Markdown 制品。"""
    parser = argparse.ArgumentParser(description="金融 Agent 测试环境故障演练观测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="隔离测试 API 地址")
    parser.add_argument("--environment", default="test", help="环境标识")
    parser.add_argument("--drill", choices=sorted(DRILLS), required=True, help="当前已切入的故障")
    parser.add_argument("--query", default="近期DR007走势并结合政策如何", help="固定业务校验问题")
    parser.add_argument("--api-key", default="", help="可选 API Key")
    parser.add_argument(
        "--trust-env-proxy",
        action="store_true",
        help="显式继承 HTTP(S)_PROXY；本地测试 API 默认绕过环境代理",
    )
    parser.add_argument("--allow-llm", action="store_true", help="确认业务校验可调用模型")
    parser.add_argument("--output", type=Path, required=True, help="JSON 制品路径")
    args = parser.parse_args()

    if not args.allow_llm:
        parser.error("故障演练的业务请求可能调用模型，必须显式传 --allow-llm")

    definition = DRILLS[args.drill]
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    async with httpx.AsyncClient(
        base_url=args.base_url.rstrip("/"),
        headers=headers,
        timeout=httpx.Timeout(180.0),
        trust_env=args.trust_env_proxy,
    ) as client:
        ready_status_code, ready_payload = await _get_json(client, "/health/ready")
        business_status_code, business_payload = await _post_json(
            client,
            "/analyze",
            {"query": args.query, "transport": "direct"},
        )
        jobs_status_code: int | None = None
        jobs_payload: dict[str, Any] = {}
        if args.drill in {"redis_unavailable", "worker_stopped"}:
            jobs_status_code, jobs_payload = await _post_json(
                client,
                "/jobs",
                {"query": args.query, "transport": "direct"},
            )

    expected_dependency = str(definition["dependency"])
    failed_checks = ready_payload.get("failed_checks", [])
    observed_failure = _observed_failure(
        args.drill,
        ready_status_code,
        failed_checks,
        business_status_code,
        business_payload,
    )
    verdict = "passed" if observed_failure else "not_observed"
    report = FaultDrillReport(
        metadata=FaultDrillMetadata(
            environment=args.environment,
            base_url=args.base_url.rstrip("/"),
            drill=args.drill,
            operation=str(definition["operation"]),
            query_fingerprint=_fingerprint(args.query),
            retriever_backend=settings.retriever_backend,
            es_mode=settings.es_mode if settings.retriever_backend == "es" else "",
            llm_model=settings.llm_model,
            planner_model=settings.planner_model or settings.llm_model,
            analysis_model=settings.analysis_model or settings.llm_model,
            started_at=_now_shanghai(),
            git_commit=_git_commit(),
            git_dirty=_git_dirty(),
        ),
        expected_dependency=expected_dependency,
        expected_business_boundary=str(definition["expected_business"]),
        ready_status_code=ready_status_code,
        ready_payload=_safe_ready_payload(ready_payload),
        business_status_code=business_status_code,
        business_summary=_business_summary(business_payload),
        jobs_status_code=jobs_status_code,
        jobs_summary=_jobs_summary(jobs_payload),
        observed_failure=observed_failure,
        verdict=verdict,
        limitations=[
            "本制品仅证明当前观察到的状态；切入和恢复操作由隔离测试环境操作者显式执行。",
            (
                "LLM 凭据存在性可被 ready 探针检查，但无付费主动探测时，错误凭据和上游运行时"
                "故障需由业务请求或熔断指标发现。"
            ),
        ],
    )
    _write_artifacts(report, args.output)
    print(report.model_dump_json(ensure_ascii=False, indent=2))
    print(f"故障演练制品已写入: {args.output}")


async def _get_json(client: httpx.AsyncClient, path: str) -> tuple[int, dict[str, Any]]:
    try:
        response = await client.get(path)
        return response.status_code, _json_object(response)
    except httpx.HTTPError as error:
        return 0, {"error_type": type(error).__name__}


async def _post_json(
    client: httpx.AsyncClient,
    path: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    try:
        response = await client.post(path, json=payload)
        return response.status_code, _json_object(response)
    except httpx.HTTPError as error:
        return 0, {"error_type": type(error).__name__}


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {"non_json_response": True}
    return payload if isinstance(payload, dict) else {"non_object_response": True}


def _safe_ready_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """探针本身不含密钥；仍只保留对演练有用的稳定字段。"""
    return {
        "status": payload.get("status", ""),
        "failed_checks": payload.get("failed_checks", []),
        "checks": payload.get("checks", {}),
    }


def _business_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """不归档整段研报或用户问题，只保留故障/降级判定所需摘要。"""
    usage = payload.get("llm_usage", {})
    return {
        "has_error": bool(payload.get("error")),
        "tool_error_count": len(payload.get("tool_errors", []) or []),
        "retrieved_doc_count": payload.get("retrieved_doc_count"),
        "data_categories": payload.get("data_categories", []),
        "llm_usage": {
            "calls": usage.get("calls", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "fallback_count": usage.get("fallback_count", 0),
            "circuit_rejection_count": usage.get("circuit_rejection_count", 0),
        }
        if isinstance(usage, dict)
        else {},
    }


def _jobs_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """只记录队列状态，不归档 job_id 等可关联业务请求的字段。"""
    return {
        "status": payload.get("status", ""),
        "has_error": bool(payload.get("error")),
    }


def _observed_failure(
    drill: str,
    ready_status_code: int,
    failed_checks: list[Any],
    business_status_code: int,
    business_payload: dict[str, Any],
) -> bool:
    """LLM 无付费主动探针时按业务错误/降级判定，其余依赖按 ready 失败判定。"""
    expected_dependency = str(DRILLS[drill]["dependency"])
    if drill != "llm_failure":
        return ready_status_code == 503 and expected_dependency in failed_checks
    usage = business_payload.get("llm_usage", {})
    return (
        business_status_code >= 500
        or bool(business_payload.get("error"))
        or (isinstance(usage, dict) and int(usage.get("fallback_count", 0)) > 0)
        or (isinstance(usage, dict) and int(usage.get("circuit_rejection_count", 0)) > 0)
    )


def _write_artifacts(report: FaultDrillReport, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = output.with_suffix(".md")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")


def _render_markdown(report: FaultDrillReport) -> str:
    return "\n".join(
        [
            f"# 故障演练：{report.metadata.drill}",
            "",
            "## 环境",
            "",
            f"- 环境：`{report.metadata.environment}`；API：`{report.metadata.base_url}`",
            f"- 操作：{report.metadata.operation}",
            (
                f"- 模型：planner=`{report.metadata.planner_model}`，"
                f"analysis=`{report.metadata.analysis_model}`"
            ),
            f"- 检索：`{report.metadata.retriever_backend}` {report.metadata.es_mode}",
            (
                f"- Git：`{report.metadata.git_commit}`"
                f"（工作区{'dirty' if report.metadata.git_dirty else 'clean'}）"
            ),
            "",
            "## 观测",
            "",
            f"- 预期失败依赖：`{report.expected_dependency}`",
            (
                f"- ready：HTTP {report.ready_status_code}；"
                f"failed_checks={report.ready_payload.get('failed_checks', [])}"
            ),
            (
                f"- 业务请求：HTTP {report.business_status_code}；"
                f"摘要={json.dumps(report.business_summary, ensure_ascii=False)}"
            ),
            (
                f"- /jobs：HTTP {report.jobs_status_code}；"
                f"摘要={json.dumps(report.jobs_summary, ensure_ascii=False)}"
                if report.jobs_status_code is not None
                else "- /jobs：本演练不适用"
            ),
            f"- 预期业务边界：{report.expected_business_boundary}",
            f"- 结论：**{report.verdict}**",
            "",
            "## 局限性",
            "",
            *[f"- {item}" for item in report.limitations],
            "",
        ]
    )


def _fingerprint(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git_dirty() -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else True


if __name__ == "__main__":
    asyncio.run(main_async())
