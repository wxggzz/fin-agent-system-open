"""测试 LLM 可靠性封装：fallback 与指标记录。"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage

from src.config.llm import (
    LLMBudgetExceeded,
    LLMCircuitOpen,
    ReliableChatLLM,
    _fallback_models,
    current_llm_usage,
    llm_budget_scope,
    reset_llm_runtime,
)
from src.config.settings import settings
from src.observability.metrics import render_prometheus, reset_metrics


@pytest.mark.asyncio
async def test_reliable_llm_falls_back_and_records_metrics():
    """主模型失败后应调用备用模型，并记录 LLM 指标。"""
    reset_metrics()
    llm = ReliableChatLLM([_FailingClient(), _OkClient()], ("qwen-plus", "qwen-turbo"))

    response = await llm.ainvoke([])

    assert response.content == "ok"
    metrics = render_prometheus()
    assert 'fin_agent_llm_calls_total{model="qwen-plus",status="error"} 1' in metrics
    assert 'fin_agent_llm_calls_total{model="qwen-turbo",status="ok"} 1' in metrics
    assert 'fin_agent_llm_prompt_tokens_total{model="qwen-turbo",status="ok"} 7' in metrics
    assert 'fin_agent_llm_completion_tokens_total{model="qwen-turbo",status="ok"} 3' in metrics
    assert (
        'fin_agent_llm_fallbacks_total{from_model="qwen-plus",to_model="qwen-turbo"} 1'
        in metrics
    )


@pytest.mark.asyncio
async def test_llm_budget_scope_records_usage_and_cost():
    """请求级预算 scope 应累计 token 与估算成本。"""
    llm = ReliableChatLLM([_OkClient()], ("qwen-plus",), max_tokens=3)

    with llm_budget_scope(
        token_budget=20,
        prompt_price_per_1k=0.01,
        completion_price_per_1k=0.02,
    ):
        await llm.ainvoke([])
        usage = current_llm_usage()

    assert usage["calls"] == 1
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert usage["total_tokens"] == 10
    assert usage["estimated_cost"] == 0.00013
    assert usage["models"] == {"qwen-plus": 1}
    assert usage["fallback_count"] == 0


@pytest.mark.asyncio
async def test_llm_budget_scope_records_fallback_count():
    """请求级账本要能解释该请求是否依赖备用模型完成。"""
    llm = ReliableChatLLM([_FailingClient(), _OkClient()], ("qwen-plus", "qwen-turbo"))

    with llm_budget_scope():
        await llm.ainvoke([])
        usage = current_llm_usage()

    assert usage["fallback_count"] == 1
    assert usage["models"] == {"qwen-turbo": 1}


@pytest.mark.asyncio
async def test_llm_budget_scope_marks_missing_provider_usage() -> None:
    """上游未返回 usage 时，账本要保留缺失事实，不能把它伪装成零 Token。"""
    llm = ReliableChatLLM([_NoUsageClient()], ("qwen-plus",), max_tokens=3)

    with llm_budget_scope():
        await llm.ainvoke([])
        usage = current_llm_usage()

    assert usage["calls"] == 1
    assert usage["usage_observed"] is False
    assert usage["usage_observed_calls"] == 0
    assert usage["usage_missing_calls"] == 1


@pytest.mark.asyncio
async def test_streaming_llm_records_final_chunk_usage_in_budget_scope():
    """流式调用也必须进入请求级 token/cost 账本，供 Agent 预算评测使用。"""
    llm = ReliableChatLLM([_StreamingOkClient()], ("qwen-plus",), max_tokens=3)

    with llm_budget_scope(
        token_budget=20,
        prompt_price_per_1k=0.01,
        completion_price_per_1k=0.02,
    ):
        chunks = [chunk async for chunk in llm.astream([])]
        usage = current_llm_usage()

    assert len(chunks) == 2
    assert usage["calls"] == 1
    assert usage["total_tokens"] == 10
    assert usage["estimated_cost"] == 0.00013


@pytest.mark.asyncio
async def test_llm_budget_scope_blocks_when_reserved_tokens_exceed_budget():
    """预算不足时应在调用模型前阻断。"""
    llm = ReliableChatLLM([_OkClient()], ("qwen-plus",), max_tokens=10)

    with llm_budget_scope(token_budget=5):
        with pytest.raises(LLMBudgetExceeded):
            await llm.ainvoke([])


def test_fallback_models_deduplicates_primary(monkeypatch):
    """备用模型列表应跳过主模型自身并保持顺序。"""
    monkeypatch.setattr(settings, "llm_fallback_models", "qwen-plus,qwen-turbo,qwen-plus")

    assert _fallback_models("qwen-plus") == ("qwen-turbo",)


@pytest.mark.asyncio
async def test_llm_semaphore_bounds_concurrency(monkeypatch):
    """并发信号量把同时在途的 LLM 调用数限制在配置上限内。"""
    monkeypatch.setattr(settings, "llm_max_concurrency", 2)
    reset_llm_runtime()
    tracker = {"active": 0, "peak": 0}
    llm = ReliableChatLLM([_SlowClient(tracker)], ("qwen-plus",))

    await asyncio.gather(*(llm.ainvoke([]) for _ in range(6)))

    assert tracker["peak"] == 2  # 上限 2：峰值并发不超过 2
    reset_llm_runtime()


@pytest.mark.asyncio
async def test_llm_circuit_opens_after_threshold_then_half_open(monkeypatch):
    """连续失败达阈值→熔断快速失败；冷却后半开，成功探测即闭合。"""
    reset_metrics()
    monkeypatch.setattr(settings, "llm_circuit_fail_threshold", 2)
    monkeypatch.setattr(settings, "llm_circuit_reset_seconds", 0.05)
    reset_llm_runtime()

    failing = ReliableChatLLM([_FailingClient()], ("qwen-plus",))
    for _ in range(2):  # 前两次真正打上游并失败
        with pytest.raises(RuntimeError):
            await failing.ainvoke([])

    with pytest.raises(LLMCircuitOpen):  # 熔断打开：快速失败，不再打上游
        await failing.ainvoke([])

    metrics = render_prometheus()
    assert "fin_agent_llm_circuit_opens_total 1" in metrics
    assert "fin_agent_llm_circuit_rejections_total 1" in metrics

    await asyncio.sleep(0.06)  # 冷却结束→半开
    ok = ReliableChatLLM([_OkClient()], ("qwen-plus",))
    response = await ok.ainvoke([])  # 探测成功→闭合
    assert response.content == "ok"
    reset_llm_runtime()


class _FailingClient:
    async def ainvoke(self, _messages):
        raise RuntimeError("模型暂时不可用")


class _OkClient:
    async def ainvoke(self, _messages):
        return AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        )


class _NoUsageClient:
    """模拟部分兼容 API 未返回 token usage 的成功响应。"""

    async def ainvoke(self, _messages):
        return AIMessage(content="ok")


class _SlowClient:
    """记录并发峰值的慢客户端：用于验证信号量把在途调用数压到上限内。"""

    def __init__(self, tracker: dict[str, int]):
        self.tracker = tracker

    async def ainvoke(self, _messages):
        self.tracker["active"] += 1
        self.tracker["peak"] = max(self.tracker["peak"], self.tracker["active"])
        await asyncio.sleep(0.02)
        self.tracker["active"] -= 1
        return AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )


class _StreamingOkClient:
    """末 chunk 才给 usage_metadata，模拟 OpenAI 兼容流式协议。"""

    async def astream(self, _messages):
        yield AIMessage(content="一")
        yield AIMessage(
            content="二",
            usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        )
