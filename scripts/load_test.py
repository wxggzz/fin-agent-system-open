"""测试环境 Agent 性能、成本与可靠性压测入口。

默认只压存活探针。`quick_answer` 与 `full_rag` 走 SSE，因此能同时采集端到端、首 Token、
节点耗时和请求级 LLM 用量；必须显式传 `--allow-llm` 才会调用模型。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings  # noqa: E402
from src.eval.load_test import (  # noqa: E402
    LoadObservation,
    LoadTestMetadata,
    summarize_load_test,
)

WORKLOAD_DATASET_VERSION = "load-test-workloads-v1"
_METRIC_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{.*\})?\s+(?P<value>\S+)$")
SCENARIOS: dict[str, dict[str, Any]] = {
    "live": {"path": "/health/live", "method": "GET", "query": "", "required": set()},
    "ready": {"path": "/health/ready", "method": "GET", "query": "", "required": set()},
    "quick_answer": {
        "path": "/analyze/stream",
        "method": "SSE",
        "query": "DR007是什么",
        "required": {"planner", "quick_answer"},
        "forbidden": {"retrieval", "data", "analysis"},
    },
    "full_rag": {
        "path": "/analyze/stream",
        "method": "SSE",
        "query": "近期DR007走势并结合政策如何",
        "required": {"planner", "retrieval", "data", "analysis"},
        "forbidden": {"quick_answer"},
    },
}


async def main_async() -> None:
    """解析参数、预热、采集 Prometheus 增量并运行并发请求。"""
    parser = argparse.ArgumentParser(description="金融 Agent 测试环境压测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="API 地址")
    parser.add_argument("--environment", default="test", help="环境标识，例如 test/staging")
    parser.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
        default="live",
        help="压测场景；quick_answer/full_rag 会真实调用模型",
    )
    parser.add_argument(
        "--endpoint",
        choices=["live", "ready", "analyze"],
        default=None,
        help="兼容旧参数：analyze 等同 full_rag，其余同名场景",
    )
    parser.add_argument("--requests", type=int, default=100, help="总请求数")
    parser.add_argument("--concurrency", type=int, default=10, help="并发数")
    parser.add_argument(
        "--request-deadline-seconds",
        type=float,
        default=180.0,
        help="单请求端到端截止时间；超过后记为超时失败，避免 SSE 无限等待",
    )
    parser.add_argument("--warmup-requests", type=int, default=None, help="预热请求数")
    parser.add_argument("--query", default="", help="覆盖场景内置测试问题（会写入哈希，不写明文）")
    parser.add_argument("--api-key", default=os.getenv("TEST_API_KEY", ""), help="可选 API Key")
    parser.add_argument(
        "--trust-env-proxy",
        action="store_true",
        help="显式继承 HTTP(S)_PROXY 环境变量；本地 127.0.0.1 压测默认关闭",
    )
    parser.add_argument("--allow-llm", action="store_true", help="确认允许 Agent 场景产生模型成本")
    parser.add_argument("--output", type=Path, default=None, help="JSON 报告路径")
    args = parser.parse_args()

    if args.requests <= 0 or args.concurrency <= 0 or args.request_deadline_seconds <= 0:
        parser.error("--requests、--concurrency 与 --request-deadline-seconds 必须大于 0")
    if args.warmup_requests is not None and args.warmup_requests < 0:
        parser.error("--warmup-requests 不能小于 0")

    scenario_name = _resolve_scenario(args.scenario, args.endpoint)
    scenario = dict(SCENARIOS[scenario_name])
    query = args.query or str(scenario["query"])
    is_llm_scenario = scenario["method"] == "SSE"
    if is_llm_scenario and not args.allow_llm:
        parser.error("压测 Agent 场景必须显式传 --allow-llm，避免意外产生模型成本")
    warmup_requests = (
        args.warmup_requests if args.warmup_requests is not None else (1 if is_llm_scenario else 0)
    )
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    base_url = args.base_url.rstrip("/")
    timeout = httpx.Timeout(180.0 if is_llm_scenario else 15.0)

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=timeout,
        headers=headers,
        trust_env=args.trust_env_proxy,
    ) as client:
        if warmup_requests:
            await _warmup(client, scenario, query, warmup_requests)
        metrics_before = await _fetch_metric_counters(client)
        started_at = _now_shanghai()
        started = time.perf_counter()
        semaphore = asyncio.Semaphore(args.concurrency)
        observations = await asyncio.gather(
            *[
                _run_one(
                    client,
                    semaphore,
                    scenario,
                    query,
                    args.request_deadline_seconds,
                )
                for _ in range(args.requests)
            ]
        )
        elapsed_seconds = time.perf_counter() - started
        completed_at = _now_shanghai()
        metrics_after = await _fetch_metric_counters(client)

    metadata = LoadTestMetadata(
        environment=args.environment,
        base_url=base_url,
        scenario=scenario_name,
        concurrency=args.concurrency,
        request_deadline_seconds=args.request_deadline_seconds,
        warmup_requests=warmup_requests,
        warmup_strategy=("串行预热，不纳入统计" if warmup_requests else "未预热"),
        workload_dataset_version=WORKLOAD_DATASET_VERSION,
        query_fingerprint=_fingerprint(query),
        retriever_backend=settings.retriever_backend,
        es_mode=settings.es_mode if settings.retriever_backend == "es" else "",
        planner_model=settings.planner_model or settings.llm_model,
        analysis_model=settings.analysis_model or settings.llm_model,
        llm_model=settings.llm_model,
        started_at=started_at,
        completed_at=completed_at,
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
    )
    report = summarize_load_test(
        scenario["path"],
        args.requests,
        elapsed_seconds,
        observations,
        metadata=metadata,
        fallback_count=_metric_delta(
            metrics_before, metrics_after, "fin_agent_llm_fallbacks_total"
        ),
        circuit_open_count=_metric_delta(
            metrics_before, metrics_after, "fin_agent_llm_circuit_opens_total"
        ),
        circuit_rejection_count=_metric_delta(
            metrics_before, metrics_after, "fin_agent_llm_circuit_rejections_total"
        ),
    )
    payload = report.model_dump_json(ensure_ascii=False, indent=2)
    print(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"压测报告已写入: {args.output}")


def _resolve_scenario(scenario: str, legacy_endpoint: str | None) -> str:
    """兼容旧的 endpoint 参数，避免既有测试环境命令失效。"""
    if legacy_endpoint is None:
        return scenario
    return "full_rag" if legacy_endpoint == "analyze" else legacy_endpoint


async def _warmup(
    client: httpx.AsyncClient,
    scenario: dict[str, Any],
    query: str,
    count: int,
) -> None:
    """串行预热连接、图编译缓存和模型连接；失败不进入正式统计。"""
    for _ in range(count):
        await _request_once(client, scenario, query)


async def _run_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    scenario: dict[str, Any],
    query: str,
    request_deadline_seconds: float = 180.0,
) -> LoadObservation:
    """发起单次请求；网络和 SSE 异常都转成失败样本，整轮仍可归档。"""
    async with semaphore:
        started = time.perf_counter()
        try:
            return await asyncio.wait_for(
                _request_once(client, scenario, query, started=started),
                timeout=request_deadline_seconds,
            )
        except TimeoutError:
            return LoadObservation(
                status_code=0,
                latency_ms=(time.perf_counter() - started) * 1000,
                error_type="RequestDeadlineExceeded",
            )


async def _request_once(
    client: httpx.AsyncClient,
    scenario: dict[str, Any],
    query: str,
    *,
    started: float | None = None,
) -> LoadObservation:
    """按 HTTP 或 SSE 协议执行一个场景并采集请求级信号。"""
    started = started if started is not None else time.perf_counter()
    try:
        if scenario["method"] == "SSE":
            return await _request_sse(client, scenario, query, started)
        response = await client.get(str(scenario["path"]))
        return LoadObservation(
            status_code=response.status_code,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    except httpx.HTTPError as error:
        return LoadObservation(
            status_code=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            error_type=type(error).__name__,
        )
    except Exception as error:
        return LoadObservation(
            status_code=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            error_type=type(error).__name__,
        )


async def _request_sse(
    client: httpx.AsyncClient,
    scenario: dict[str, Any],
    query: str,
    started: float,
) -> LoadObservation:
    """消费 SSE：done 为端到端完成，首个 token 为首 Token 时延。"""
    first_token_latency_ms: float | None = None
    node_durations_ms: dict[str, float] = {}
    route_nodes: list[str] = []
    usage: dict[str, Any] = {}
    error_type = ""
    status_code = 0
    event_name = "message"
    async with client.stream(
        "POST",
        str(scenario["path"]),
        json={"query": query, "transport": "direct"},
    ) as response:
        status_code = response.status_code
        if status_code >= 400:
            return LoadObservation(
                status_code=status_code,
                latency_ms=(time.perf_counter() - started) * 1000,
                error_type="HTTPError",
            )
        async for line in response.aiter_lines():
            if not line:
                event_name = "message"
                continue
            if line.startswith("event:"):
                event_name = line.partition(":")[2].strip()
                continue
            if not line.startswith("data:"):
                continue
            try:
                data = json.loads(line.partition(":")[2].strip())
            except json.JSONDecodeError:
                error_type = "InvalidSSEPayload"
                continue
            if event_name == "token" and first_token_latency_ms is None:
                first_token_latency_ms = (time.perf_counter() - started) * 1000
            elif event_name == "timing":
                node_name = str(data.get("node", ""))
                if node_name:
                    node_durations_ms[node_name] = float(data.get("ms", 0.0))
                    route_nodes.append(node_name)
            elif event_name == "node":
                node_name = str(data.get("node", ""))
                if node_name and node_name not in route_nodes:
                    route_nodes.append(node_name)
            elif event_name == "done":
                usage = data.get("llm_usage", {}) if isinstance(data, dict) else {}
            elif event_name == "error":
                error_type = "SSEError"

    # SSE 的 HTTP 首包通常已是 200；若后续收到 error 事件，必须按业务失败统计。
    if error_type:
        status_code = 0
    route_match = _route_matches(scenario, route_nodes)
    return LoadObservation(
        status_code=status_code,
        latency_ms=(time.perf_counter() - started) * 1000,
        first_token_latency_ms=first_token_latency_ms,
        node_durations_ms=node_durations_ms,
        route_nodes=route_nodes,
        route_matches_expected=route_match,
        llm_calls=int(usage.get("calls", 0)),
        usage_observed_calls=int(usage.get("usage_observed_calls", 0)),
        usage_missing_calls=int(usage.get("usage_missing_calls", 0)),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        total_tokens=int(usage.get("total_tokens", 0)),
        estimated_cost=float(usage.get("estimated_cost", 0.0)),
        fallback_count=int(usage.get("fallback_count", 0)),
        circuit_rejection_count=int(usage.get("circuit_rejection_count", 0)),
        error_type=error_type,
    )


def _route_matches(scenario: dict[str, Any], route_nodes: list[str]) -> bool | None:
    """只对 Agent 场景验证真实路径，防止标称 RAG 实际被 quick_answer 分流。"""
    required = set(scenario.get("required", set()))
    if not required:
        return None
    actual = set(route_nodes)
    return required.issubset(actual) and not actual.intersection(scenario.get("forbidden", set()))


async def _fetch_metric_counters(client: httpx.AsyncClient) -> dict[str, float]:
    """读取同一 API 进程的 Prometheus counter 快照；不可用时保留空快照。"""
    try:
        response = await client.get("/metrics")
        if response.status_code >= 400:
            return {}
    except httpx.HTTPError:
        return {}
    values: dict[str, float] = {}
    for line in response.text.splitlines():
        match = _METRIC_LINE.match(line)
        if match is None:
            continue
        name = match.group("name")
        if name not in {
            "fin_agent_llm_fallbacks_total",
            "fin_agent_llm_circuit_opens_total",
            "fin_agent_llm_circuit_rejections_total",
        }:
            continue
        try:
            values[name] = values.get(name, 0.0) + float(match.group("value"))
        except ValueError:
            continue
    return values


def _metric_delta(before: dict[str, float], after: dict[str, float], name: str) -> int:
    """从共享进程指标快照计算本轮增量，负数保护为零。"""
    return max(0, round(after.get(name, 0.0) - before.get(name, 0.0)))


def _fingerprint(value: str) -> str:
    """归档固定测试问题的稳定哈希，不把问题明文写入制品。"""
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
