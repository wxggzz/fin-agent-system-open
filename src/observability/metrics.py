"""轻量生产指标采集与 Prometheus 文本导出。

不引入额外依赖，先把生产最需要的 HTTP / 节点耗时 / 错误计数暴露出来；
后续接 OpenTelemetry Collector 时，可把这些指标名作为语义映射基础。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from threading import Lock

Labels = tuple[tuple[str, str], ...]

DEFAULT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)

_lock = Lock()
_counters: dict[tuple[str, Labels], float] = defaultdict(float)
_histograms: dict[tuple[str, Labels], "_HistogramState"] = {}


@dataclass
class _HistogramState:
    """直方图聚合状态；不保留原始样本，避免长期运行内存增长。"""

    buckets: tuple[float, ...]
    bucket_counts: dict[float, int]
    count: int = 0
    total: float = 0.0

    def observe(self, value: float) -> None:
        """记录一个样本。"""
        self.count += 1
        self.total += value
        for bucket in self.buckets:
            if value <= bucket:
                self.bucket_counts[bucket] += 1

    def copy(self) -> "_HistogramState":
        """复制快照，避免渲染时持有锁。"""
        return _HistogramState(
            buckets=self.buckets,
            bucket_counts=dict(self.bucket_counts),
            count=self.count,
            total=self.total,
        )


def inc_counter(name: str, labels: dict[str, object] | None = None, amount: float = 1.0) -> None:
    """增加一个 counter 指标。"""
    key = (name, _labels(labels))
    with _lock:
        _counters[key] += amount


def observe_histogram(
    name: str,
    value: float,
    labels: dict[str, object] | None = None,
    buckets: Iterable[float] = DEFAULT_BUCKETS,
) -> None:
    """记录一个 histogram 样本。"""
    key = (name, _labels(labels))
    resolved_buckets = tuple(float(bucket) for bucket in buckets)
    with _lock:
        state = _histograms.get(key)
        if state is None:
            state = _HistogramState(
                buckets=resolved_buckets,
                bucket_counts={bucket: 0 for bucket in resolved_buckets},
            )
            _histograms[key] = state
        state.observe(float(value))


def record_node_timing(node: str, duration_ms: float, status: str = "ok") -> None:
    """记录 LangGraph 节点运行次数与耗时。"""
    labels = {"node": node, "status": status}
    inc_counter("fin_agent_node_runs_total", labels)
    observe_histogram("fin_agent_node_duration_seconds", duration_ms / 1000.0, labels)


def record_http_request(
    method: str,
    path: str,
    status_code: int,
    duration_seconds: float,
) -> None:
    """记录 HTTP 请求次数与耗时。"""
    labels = {
        "method": method.upper(),
        "path": _normalize_path(path),
        "status": str(status_code),
    }
    inc_counter("fin_agent_http_requests_total", labels)
    observe_histogram("fin_agent_http_request_duration_seconds", duration_seconds, labels)


def record_llm_call(
    model: str,
    status: str,
    duration_seconds: float,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> None:
    """记录 LLM 调用次数、耗时与 token 用量。"""
    labels = {"model": model, "status": status}
    inc_counter("fin_agent_llm_calls_total", labels)
    observe_histogram("fin_agent_llm_duration_seconds", duration_seconds, labels)
    if prompt_tokens:
        inc_counter("fin_agent_llm_prompt_tokens_total", labels, prompt_tokens)
    if completion_tokens:
        inc_counter("fin_agent_llm_completion_tokens_total", labels, completion_tokens)


def record_llm_fallback(from_model: str, to_model: str) -> None:
    """记录一次主模型失败后切换备用模型，模型名是低基数配置值。"""
    inc_counter(
        "fin_agent_llm_fallbacks_total",
        {"from_model": from_model, "to_model": to_model},
    )


def record_llm_circuit_open() -> None:
    """记录熔断器从关闭切到打开的次数，而非累计失败请求数。"""
    inc_counter("fin_agent_llm_circuit_opens_total")


def record_llm_circuit_rejection() -> None:
    """记录请求因熔断已打开而被快速拒绝的次数。"""
    inc_counter("fin_agent_llm_circuit_rejections_total")


def record_runtime_cache_event(cache: str, layer: str, outcome: str) -> None:
    """记录运行时缓存事件，标签仅允许低基数的缓存类型、层级和结果。"""
    inc_counter(
        "fin_agent_runtime_cache_requests_total",
        {"cache": cache, "layer": layer, "outcome": outcome},
    )


def record_session_event(outcome: str) -> None:
    """记录匿名会话创建或复用，不记录 Cookie、session_id、IP 等高基数标识。"""
    inc_counter("fin_agent_anonymous_sessions_total", {"outcome": outcome})


def render_prometheus() -> str:
    """导出 Prometheus 文本格式。"""
    with _lock:
        counters = dict(_counters)
        histograms = {key: state.copy() for key, state in _histograms.items()}

    lines: list[str] = []
    for (name, labels), value in sorted(counters.items()):
        lines.append(f"{name}{_format_labels(labels)} {_format_number(value)}")

    for (name, labels), state in sorted(histograms.items()):
        for bucket in state.buckets:
            count = state.bucket_counts[bucket]
            bucket_labels = (*labels, ("le", _format_number(bucket)))
            lines.append(f"{name}_bucket{_format_labels(bucket_labels)} {count}")
        inf_labels = (*labels, ("le", "+Inf"))
        lines.append(f"{name}_bucket{_format_labels(inf_labels)} {state.count}")
        lines.append(f"{name}_count{_format_labels(labels)} {state.count}")
        lines.append(f"{name}_sum{_format_labels(labels)} {_format_number(state.total)}")

    return "\n".join(lines) + ("\n" if lines else "")


def reset_metrics() -> None:
    """测试用：清空全部指标。"""
    with _lock:
        _counters.clear()
        _histograms.clear()


def _labels(labels: dict[str, object] | None) -> Labels:
    if not labels:
        return ()
    return tuple(sorted((str(key), str(value)) for key, value in labels.items()))


def _format_labels(labels: Labels) -> str:
    if not labels:
        return ""
    joined = ",".join(f'{key}="{_escape_label(value)}"' for key, value in labels)
    return f"{{{joined}}}"


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_number(value: float) -> str:
    if value == float("inf"):
        return "+Inf"
    return f"{value:g}"


def _normalize_path(path: str) -> str:
    """规整路径标签，避免高基数字段进入指标系统。"""
    if path.startswith("/resume"):
        return "/resume"
    if path.startswith("/analyze/stream"):
        return "/analyze/stream"
    if path.startswith("/analyze"):
        return "/analyze"
    if path.startswith("/a2a"):
        return "/a2a"
    return path
