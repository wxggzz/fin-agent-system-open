"""LLM 实例工厂 — 统一创建带重试、超时、fallback 与指标的 ChatOpenAI 兼容客户端。"""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI

from src.config.settings import settings
from src.observability.metrics import (
    record_llm_call,
    record_llm_circuit_open,
    record_llm_circuit_rejection,
    record_llm_fallback,
)

_usage_context: ContextVar["LLMUsageTracker | None"] = ContextVar(
    "llm_usage_context",
    default=None,
)


class LLMCircuitOpen(RuntimeError):
    """LLM 上游连续失败过多，熔断打开，快速失败而不再打串上游（触发降级）。"""


class _LLMCircuitBreaker:
    """极简熔断器：连续失败达阈值即打开；冷却后半开放行一次探测，成功才闭合。

    阈值<=0 视为关闭（永不打开），保持默认行为不变。计数只在事件循环线程内、
    无 await 处读写，对并发协程天然原子，无需额外锁。
    """

    def __init__(self) -> None:
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    def raise_if_open(self) -> None:
        threshold = settings.llm_circuit_fail_threshold
        if threshold <= 0 or self._opened_at is None:
            return
        elapsed = time.monotonic() - self._opened_at
        if elapsed < settings.llm_circuit_reset_seconds:
            _record_circuit_rejection()
            record_llm_circuit_rejection()
            raise LLMCircuitOpen(
                f"LLM 熔断打开中（连续失败≥{threshold}），冷却剩余 "
                f"{settings.llm_circuit_reset_seconds - elapsed:.0f}s"
            )
        # 冷却结束→半开：放行本次探测；不清零，成功才在 record_success 真正闭合
        self._opened_at = None

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        threshold = settings.llm_circuit_fail_threshold
        self._consecutive_failures += 1
        if (
            threshold > 0
            and self._consecutive_failures >= threshold
            and self._opened_at is None
        ):
            self._opened_at = time.monotonic()
            record_llm_circuit_open()

    def reset(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None


_llm_circuit = _LLMCircuitBreaker()

# 并发信号量按 (事件循环, 上限) 惰性构建：事件循环或配置变化即重建，避免跨 loop 复用报错。
_semaphore_state: dict[str, Any] = {"loop": None, "sem": None, "limit": None}


def _llm_semaphore() -> "asyncio.Semaphore | None":
    """按当前事件循环与配置返回并发信号量；max_concurrency<=0 时返回 None（不限）。"""
    limit = settings.llm_max_concurrency
    if limit <= 0:
        return None
    loop = asyncio.get_running_loop()
    if (
        _semaphore_state["sem"] is None
        or _semaphore_state["loop"] is not loop
        or _semaphore_state["limit"] != limit
    ):
        _semaphore_state.update(loop=loop, sem=asyncio.Semaphore(limit), limit=limit)
    return _semaphore_state["sem"]


@asynccontextmanager
async def _llm_concurrency_guard() -> AsyncIterator[None]:
    """限制在途 LLM 调用数的背压闸；未配置上限时为透明 no-op。"""
    semaphore = _llm_semaphore()
    if semaphore is None:
        yield
        return
    async with semaphore:
        yield


def reset_llm_runtime() -> None:
    """复位熔断状态与并发信号量（测试隔离用）。"""
    _llm_circuit.reset()
    _semaphore_state.update(loop=None, sem=None, limit=None)


@lru_cache(maxsize=16)
def _build_chat_llm(temperature: float, max_tokens: int, model: str) -> ChatOpenAI:
    """按 (temperature, max_tokens, model) 缓存 ChatOpenAI 实例。

    每个图节点过去都现场 new 一个 ChatOpenAI（连带新建底层 httpx.AsyncClient），
    高频/并发时是可观的重复开销。按参数 memoize 后整个进程只保留 3~4 个客户端
    （planner=turbo/1024、analysis=plus/4096 等组合），并发安全复用。
    """
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


@lru_cache(maxsize=16)
def _build_reliable_llm(
    temperature: float,
    max_tokens: int,
    primary_model: str,
    fallback_models: tuple[str, ...],
) -> "ReliableChatLLM":
    clients = [
        _build_chat_llm(temperature, max_tokens, model)
        for model in (primary_model, *fallback_models)
    ]
    return ReliableChatLLM(clients, (primary_model, *fallback_models), max_tokens=max_tokens)


def get_llm(
    temperature: float = 0.0,
    max_tokens: int = 2048,
    model: str | None = None,
) -> "ReliableChatLLM":
    """
    创建（或复用）LLM 实例。DeepSeek / Qwen 都兼容 OpenAI 接口，
    通过 base_url 切换即可。

    上下文缓存：节点侧把静态 system prompt 作为 messages 的第一条、字节稳定的
    最前缀（见 nodes.py 的 *_SYSTEM_PROMPT 常量），动态内容（query/检索文档/数据）
    一律拼在其后。这样 DashScope 对 qwen-plus/max/turbo 的隐式上下文缓存会自动命中
    这段长 prompt 前缀，按缓存价计费并降低 TTFT —— 无需额外参数，结构稳定即生效。
    """
    primary_model = model or settings.llm_model
    fallback_models = _fallback_models(primary_model)
    return _build_reliable_llm(temperature, max_tokens, primary_model, fallback_models)


class ReliableChatLLM:
    """给 ChatOpenAI 增加轻量 fallback 与指标记录，保持 LangChain 常用接口。"""

    def __init__(self, clients: list[Any], models: tuple[str, ...], *, max_tokens: int = 0):
        self.clients = clients
        self.models = models
        self.max_tokens = max_tokens

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "ReliableRunnable":
        """结构化输出也走相同 fallback 策略。"""
        runnables = [client.with_structured_output(schema, **kwargs) for client in self.clients]
        return ReliableRunnable(runnables, self.models, max_tokens=self.max_tokens)

    async def ainvoke(self, messages: list[Any]) -> Any:
        """普通非流式调用，主模型失败后按 fallback_models 顺序重试。"""
        return await ReliableRunnable(
            self.clients,
            self.models,
            max_tokens=self.max_tokens,
        ).ainvoke(messages)

    async def astream(self, messages: list[Any]) -> AsyncIterator[Any]:
        """流式调用；若首 token 前失败则切备用模型，已输出 token 后失败则向上抛。

        受并发信号量与熔断保护：熔断打开时快速抛 LLMCircuitOpen；整个流期间占用一个
        并发名额（背压）。
        """
        _llm_circuit.raise_if_open()
        last_error: Exception | None = None
        async with _llm_concurrency_guard():
            for index, (client, model) in enumerate(zip(self.clients, self.models, strict=True)):
                _ensure_budget_available(self.max_tokens)
                start = time.perf_counter()
                yielded = False
                usage: dict[str, int | bool] = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "usage_observed": False,
                }
                try:
                    async for chunk in client.astream(messages):
                        yielded = True
                        usage = _merge_usage(usage, _extract_usage(chunk))
                        yield chunk
                    _record_usage(model, usage)
                    record_llm_call(
                        model,
                        "ok",
                        time.perf_counter() - start,
                        prompt_tokens=usage["prompt_tokens"],
                        completion_tokens=usage["completion_tokens"],
                    )
                    _llm_circuit.record_success()
                    return
                except Exception as error:
                    record_llm_call(model, "error", time.perf_counter() - start)
                    _llm_circuit.record_failure()
                    last_error = error
                    if yielded:
                        raise
                    if index + 1 < len(self.models):
                        next_model = self.models[index + 1]
                        _record_fallback(model, next_model)
                        record_llm_fallback(model, next_model)
        if last_error is not None:
            raise last_error


class ReliableRunnable:
    """给 LangChain Runnable 增加 fallback 与指标记录。"""

    def __init__(self, runnables: list[Any], models: tuple[str, ...], *, max_tokens: int = 0):
        self.runnables = runnables
        self.models = models
        self.max_tokens = max_tokens

    async def ainvoke(self, messages: list[Any]) -> Any:
        _llm_circuit.raise_if_open()
        last_error: Exception | None = None
        async with _llm_concurrency_guard():
            for index, (runnable, model) in enumerate(
                zip(self.runnables, self.models, strict=True)
            ):
                _ensure_budget_available(self.max_tokens)
                start = time.perf_counter()
                try:
                    response = await runnable.ainvoke(messages)
                    usage = _extract_usage(response)
                    _record_usage(model, usage)
                    record_llm_call(
                        model,
                        "ok",
                        time.perf_counter() - start,
                        prompt_tokens=usage["prompt_tokens"],
                        completion_tokens=usage["completion_tokens"],
                    )
                    _llm_circuit.record_success()
                    return response
                except Exception as error:
                    record_llm_call(model, "error", time.perf_counter() - start)
                    _llm_circuit.record_failure()
                    last_error = error
                    if index + 1 < len(self.models):
                        next_model = self.models[index + 1]
                        _record_fallback(model, next_model)
                        record_llm_fallback(model, next_model)
        if last_error is not None:
            raise last_error
        raise RuntimeError("未配置可用 LLM")


class LLMBudgetExceeded(RuntimeError):
    """单请求 token 预算不足。"""


class LLMUsageTracker:
    """请求级 LLM 用量与成本估算。"""

    def __init__(
        self,
        *,
        token_budget: int = 0,
        prompt_price_per_1k: float = 0.0,
        completion_price_per_1k: float = 0.0,
    ):
        self.token_budget = token_budget
        self.prompt_price_per_1k = prompt_price_per_1k
        self.completion_price_per_1k = completion_price_per_1k
        self.calls = 0
        self.usage_observed_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.models: dict[str, int] = {}
        self.fallback_count = 0
        self.circuit_rejection_count = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost(self) -> float:
        return (
            self.prompt_tokens / 1000 * self.prompt_price_per_1k
            + self.completion_tokens / 1000 * self.completion_price_per_1k
        )

    def assert_can_call(self, reserved_completion_tokens: int) -> None:
        """按已用 token + 本次最大输出 token 做保护性预算判断。"""
        if self.token_budget <= 0:
            return
        projected = self.total_tokens + max(reserved_completion_tokens, 0)
        if projected > self.token_budget:
            raise LLMBudgetExceeded(
                "LLM token 预算不足："
                f"已用 {self.total_tokens}，本次最多还需 {reserved_completion_tokens}，"
                f"预算 {self.token_budget}"
            )

    def record(self, model: str, usage: dict[str, int | bool]) -> None:
        self.calls += 1
        self.prompt_tokens += int(usage["prompt_tokens"])
        self.completion_tokens += int(usage["completion_tokens"])
        if bool(usage.get("usage_observed", False)):
            self.usage_observed_calls += 1
        self.models[model] = self.models.get(model, 0) + 1

    def record_fallback(self) -> None:
        """记录当前请求内一次真正发生的模型切换。"""
        self.fallback_count += 1

    def record_circuit_rejection(self) -> None:
        """记录当前请求因熔断已开而未触发上游调用的次数。"""
        self.circuit_rejection_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "usage_observed": self.usage_observed_calls > 0,
            "usage_observed_calls": self.usage_observed_calls,
            "usage_missing_calls": self.calls - self.usage_observed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "token_budget": self.token_budget,
            "estimated_cost": round(self.estimated_cost, 6),
            "models": dict(self.models),
            "fallback_count": self.fallback_count,
            "circuit_rejection_count": self.circuit_rejection_count,
        }


@contextmanager
def llm_budget_scope(
    *,
    token_budget: int | None = None,
    prompt_price_per_1k: float | None = None,
    completion_price_per_1k: float | None = None,
):
    """开启一次请求级 LLM 用量追踪；用于 API/A2A 入口。"""
    tracker = LLMUsageTracker(
        token_budget=settings.llm_request_token_budget if token_budget is None else token_budget,
        prompt_price_per_1k=(
            settings.llm_prompt_price_per_1k
            if prompt_price_per_1k is None
            else prompt_price_per_1k
        ),
        completion_price_per_1k=(
            settings.llm_completion_price_per_1k
            if completion_price_per_1k is None
            else completion_price_per_1k
        ),
    )
    token = _usage_context.set(tracker)
    try:
        yield tracker
    finally:
        _usage_context.reset(token)


def current_llm_usage() -> dict[str, Any]:
    """返回当前请求的 LLM 用量快照；未开启 scope 时返回空指标。"""
    tracker = _usage_context.get()
    if tracker is None:
        return LLMUsageTracker().snapshot()
    return tracker.snapshot()


def _ensure_budget_available(reserved_completion_tokens: int) -> None:
    tracker = _usage_context.get()
    if tracker is not None:
        tracker.assert_can_call(reserved_completion_tokens)


def _record_usage(model: str, usage: dict[str, int | bool]) -> None:
    tracker = _usage_context.get()
    if tracker is not None:
        tracker.record(model, usage)


def _record_fallback(_from_model: str, _to_model: str) -> None:
    """把 fallback 计入请求级账本；模型映射由全局 metrics 单独保存。"""
    tracker = _usage_context.get()
    if tracker is not None:
        tracker.record_fallback()


def _record_circuit_rejection() -> None:
    """把熔断快速失败计入请求级账本。"""
    tracker = _usage_context.get()
    if tracker is not None:
        tracker.record_circuit_rejection()


def _fallback_models(primary_model: str) -> tuple[str, ...]:
    """解析备用模型列表，自动去重且跳过主模型自身。"""
    seen = {primary_model}
    models: list[str] = []
    for item in settings.llm_fallback_models.split(","):
        candidate = item.strip()
        if candidate and candidate not in seen:
            models.append(candidate)
            seen.add(candidate)
    return tuple(models)


def _extract_usage(response: Any) -> dict[str, int | bool]:
    """尽量从 LangChain 响应里提取 token 用量，并显式区分零值与缺失。"""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return {
            "prompt_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            "completion_tokens": int(
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            ),
            "usage_observed": any(
                key in usage
                for key in ("input_tokens", "prompt_tokens", "output_tokens", "completion_tokens")
            ),
        }

    metadata = getattr(response, "response_metadata", None)
    token_usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
    if isinstance(token_usage, dict):
        return {
            "prompt_tokens": int(token_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(token_usage.get("completion_tokens") or 0),
            "usage_observed": any(
                key in token_usage for key in ("prompt_tokens", "completion_tokens")
            ),
        }
    return {"prompt_tokens": 0, "completion_tokens": 0, "usage_observed": False}


def _merge_usage(
    current: dict[str, int | bool], incoming: dict[str, int | bool]
) -> dict[str, int | bool]:
    """流式响应通常只在末 chunk 给总用量，取每项最大值避免累计重复。"""
    return {
        "prompt_tokens": max(int(current["prompt_tokens"]), int(incoming["prompt_tokens"])),
        "completion_tokens": max(
            int(current["completion_tokens"]), int(incoming["completion_tokens"])
        ),
        "usage_observed": bool(current.get("usage_observed"))
        or bool(incoming.get("usage_observed")),
    }
