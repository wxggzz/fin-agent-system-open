"""测试环境压测的统计模型，不包含网络调用，便于离线单测。"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

from pydantic import BaseModel, Field


class LoadObservation(BaseModel):
    """单次 HTTP 请求的可审计观测结果。"""

    status_code: int
    latency_ms: float
    first_token_latency_ms: float | None = None
    node_durations_ms: dict[str, float] = Field(default_factory=dict)
    route_nodes: list[str] = Field(default_factory=list)
    route_matches_expected: bool | None = None
    llm_calls: int = 0
    usage_observed_calls: int = 0
    usage_missing_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    fallback_count: int = 0
    circuit_rejection_count: int = 0
    error_type: str = ""


class NodeTimingSummary(BaseModel):
    """一个图节点在整轮压测中的时延分布。"""

    count: int
    average_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


class LoadTestMetadata(BaseModel):
    """一次压测必须归档的环境与可复现配置。"""

    schema_version: str = "load-test-v2"
    environment: str = "unknown"
    base_url: str = ""
    scenario: str = "unknown"
    concurrency: int = 0
    request_deadline_seconds: float = 0.0
    warmup_requests: int = 0
    warmup_strategy: str = "未预热"
    workload_dataset_version: str = "load-test-workloads-v1"
    query_fingerprint: str = ""
    retriever_backend: str = ""
    es_mode: str = ""
    planner_model: str = ""
    analysis_model: str = ""
    llm_model: str = ""
    started_at: datetime | None = None
    completed_at: datetime | None = None
    git_commit: str = "unknown"
    git_dirty: bool = True


class LoadTestReport(BaseModel):
    """压测汇总结果：客户端端到端、首 Token、节点和模型成本分别统计。"""

    endpoint: str
    requested: int
    completed: int
    failed: int
    error_rate: float
    throughput_rps: float
    attempted_rps: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    first_token_sample_count: int
    p50_first_token_latency_ms: float | None = None
    p95_first_token_latency_ms: float | None = None
    p99_first_token_latency_ms: float | None = None
    status_counts: dict[str, int]
    error_type_counts: dict[str, int] = Field(default_factory=dict)
    route_match_count: int = 0
    route_mismatch_count: int = 0
    route_unevaluable_count: int = 0
    node_timings: dict[str, NodeTimingSummary] = Field(default_factory=dict)
    llm_calls: int
    usage_observed_calls: int = 0
    usage_missing_calls: int = 0
    token_metrics_complete: bool = True
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int
    average_tokens_per_completed_request: float | None = 0.0
    estimated_cost: float | None
    average_cost_per_completed_request: float | None = 0.0
    fallback_count: int = 0
    circuit_open_count: int = 0
    circuit_rejection_count: int = 0
    metadata: LoadTestMetadata = Field(default_factory=LoadTestMetadata)


def summarize_load_test(
    endpoint: str,
    requested: int,
    elapsed_seconds: float,
    observations: list[LoadObservation],
    *,
    metadata: LoadTestMetadata | None = None,
    circuit_open_count: int = 0,
    fallback_count: int | None = None,
    circuit_rejection_count: int | None = None,
) -> LoadTestReport:
    """归并并发观测，严格分离 API、Token、节点与可靠性指标。"""
    status_counts = Counter(str(item.status_code) for item in observations)
    completed = sum(1 for item in observations if 200 <= item.status_code < 400)
    failed = requested - completed
    latencies = sorted(item.latency_ms for item in observations)
    first_token_latencies = sorted(
        item.first_token_latency_ms
        for item in observations
        if item.first_token_latency_ms is not None
    )
    error_type_counts = Counter(
        item.error_type for item in observations if item.error_type
    )
    route_match_count = sum(item.route_matches_expected is True for item in observations)
    route_mismatch_count = sum(item.route_matches_expected is False for item in observations)
    total_tokens = sum(item.total_tokens for item in observations)
    estimated_cost = sum(item.estimated_cost for item in observations)
    usage_observed_calls = sum(item.usage_observed_calls for item in observations)
    usage_missing_calls = sum(item.usage_missing_calls for item in observations)
    token_metrics_complete = usage_missing_calls == 0
    safe_elapsed = max(elapsed_seconds, 0.001)
    return LoadTestReport(
        endpoint=endpoint,
        requested=requested,
        completed=completed,
        failed=failed,
        error_rate=round(failed / requested if requested else 0.0, 6),
        throughput_rps=round(completed / safe_elapsed, 3),
        attempted_rps=round(requested / safe_elapsed, 3),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        p99_latency_ms=_percentile(latencies, 0.99),
        first_token_sample_count=len(first_token_latencies),
        p50_first_token_latency_ms=_percentile_or_none(first_token_latencies, 0.50),
        p95_first_token_latency_ms=_percentile_or_none(first_token_latencies, 0.95),
        p99_first_token_latency_ms=_percentile_or_none(first_token_latencies, 0.99),
        status_counts=dict(sorted(status_counts.items())),
        error_type_counts=dict(sorted(error_type_counts.items())),
        route_match_count=route_match_count,
        route_mismatch_count=route_mismatch_count,
        route_unevaluable_count=requested - route_match_count - route_mismatch_count,
        node_timings=_summarize_node_timings(observations),
        llm_calls=sum(item.llm_calls for item in observations),
        usage_observed_calls=usage_observed_calls,
        usage_missing_calls=usage_missing_calls,
        token_metrics_complete=token_metrics_complete,
        prompt_tokens=sum(item.prompt_tokens for item in observations),
        completion_tokens=sum(item.completion_tokens for item in observations),
        total_tokens=total_tokens,
        average_tokens_per_completed_request=(
            round(total_tokens / completed, 3) if completed and token_metrics_complete else None
        ),
        estimated_cost=round(estimated_cost, 6) if token_metrics_complete else None,
        average_cost_per_completed_request=(
            round(estimated_cost / completed, 8) if completed and token_metrics_complete else None
        ),
        fallback_count=(
            fallback_count
            if fallback_count is not None
            else sum(item.fallback_count for item in observations)
        ),
        circuit_open_count=circuit_open_count,
        circuit_rejection_count=(
            circuit_rejection_count
            if circuit_rejection_count is not None
            else sum(item.circuit_rejection_count for item in observations)
        ),
        metadata=metadata or LoadTestMetadata(),
    )


def _summarize_node_timings(
    observations: list[LoadObservation],
) -> dict[str, NodeTimingSummary]:
    """按节点聚合来自 SSE timing 事件的真实节点耗时。"""
    timings: dict[str, list[float]] = defaultdict(list)
    for observation in observations:
        for node_name, duration_ms in observation.node_durations_ms.items():
            timings[node_name].append(duration_ms)
    return {
        node_name: NodeTimingSummary(
            count=len(values),
            average_ms=round(sum(values) / len(values), 2),
            p50_ms=_percentile(sorted(values), 0.50),
            p95_ms=_percentile(sorted(values), 0.95),
            p99_ms=_percentile(sorted(values), 0.99),
        )
        for node_name, values in sorted(timings.items())
    }


def _percentile_or_none(values: list[float], percentile: float) -> float | None:
    return _percentile(values, percentile) if values else None


def _percentile(values: list[float], percentile: float) -> float:
    """采用 nearest-rank，避免引入数值计算依赖。"""
    if not values:
        return 0.0
    index = max(0, min(len(values) - 1, int(-(-len(values) * percentile // 1)) - 1))
    return round(values[index], 2)
