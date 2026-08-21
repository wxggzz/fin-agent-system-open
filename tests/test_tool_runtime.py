"""轻量 Agent Runtime Harness：统一工具执行、不可变事件账本与运行时约束。"""

from __future__ import annotations

import asyncio
import json

import pytest

from src.agents.tool_router import DirectToolRouter
from src.graph.nodes import (
    data_node,
    get_execution_timeline,
    reset_runtime_dependencies,
    set_tool_router,
)
from src.graph.plan_compiler import compile_plan
from src.models.schemas import PlannerProposal, PlannerSubTask
from src.runtime.event_ledger import InMemoryEventStore, SQLiteEventStore
from src.runtime.tool_runtime import (
    StaticToolRegistry,
    ToolDefinition,
    ToolRuntime,
    default_tool_registry,
)
from src.security.policy_engine import get_tool_input_schema
from src.services.market_data import InMemoryMarketDataStore


class _Router:
    """返回固定 JSON 的最小 Direct/MCP 等价传输替身。"""

    def __init__(self, result: dict | None = None, *, delay_seconds: float = 0.0) -> None:
        self.result = result or {"rate_type": "DR007", "latest_value": 1.8}
        self.delay_seconds = delay_seconds
        self.calls = 0

    async def call_tool(self, _tool_name: str, _arguments: dict) -> str:
        self.calls += 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        return json.dumps(self.result, ensure_ascii=False)


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


@pytest.mark.asyncio
async def test_runtime_runs_authorized_financial_tool_and_appends_timeline():
    """正常工具调用必须留下 created → started → succeeded 的完整追加式时间线。"""
    store = InMemoryEventStore()
    runtime = ToolRuntime(_Router(), event_store=store)

    result = await runtime.execute(
        execution_id="exec-normal",
        tool_name="query_interest_rate",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["data"],
    )

    events = await store.list_events("exec-normal")
    assert result.ok is True
    assert [event.event_type for event in events] == [
        "execution_created",
        "tool_started",
        "tool_succeeded",
    ]
    assert [event.sequence for event in events] == [1, 2, 3]


@pytest.mark.asyncio
async def test_runtime_rejects_unregistered_tool_fail_closed():
    store = InMemoryEventStore()
    runtime = ToolRuntime(_Router(), event_store=store)

    result = await runtime.execute(
        execution_id="exec-unknown",
        tool_name="delete_everything",
        arguments={},
        allowed_capabilities=["data"],
    )

    assert result.status == "rejected"
    assert result.error_code == "TOOL_NOT_REGISTERED"
    assert [event.event_type for event in await store.list_events("exec-unknown")] == [
        "execution_created",
        "invariant_violated",
        "tool_rejected",
    ]


@pytest.mark.asyncio
async def test_runtime_rejects_plan_capability_escalation():
    runtime = ToolRuntime(_Router())

    result = await runtime.execute(
        execution_id="exec-capability",
        tool_name="query_interest_rate",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["retrieval"],
    )

    assert result.status == "rejected"
    assert result.error_code == "CAPABILITY_DENIED"


@pytest.mark.asyncio
async def test_runtime_stops_when_context_firewall_rejects_input():
    router = _Router()
    runtime = ToolRuntime(router)

    result = await runtime.execute(
        execution_id="exec-firewall",
        tool_name="query_interest_rate",
        arguments={"rate_type": "sk-abcdefghijklmnopqrstuvwxyz123456"},
        allowed_capabilities=["data"],
    )

    assert result.status == "rejected"
    assert result.error_code == "FIREWALL_REJECTED"
    assert router.calls == 0


@pytest.mark.asyncio
async def test_runtime_timeout_has_only_failure_terminal_event():
    store = InMemoryEventStore()
    definition = _definition("query_interest_rate", timeout_seconds=0.01)
    runtime = ToolRuntime(
        _Router(delay_seconds=0.1),
        registry=StaticToolRegistry([definition]),
        event_store=store,
    )

    result = await runtime.execute(
        execution_id="exec-timeout",
        tool_name="query_interest_rate",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["data"],
    )

    events = await store.list_events("exec-timeout")
    assert result.error_code == "TOOL_TIMEOUT"
    assert [event.event_type for event in events] == [
        "execution_created",
        "tool_started",
        "tool_failed",
    ]
    assert "tool_succeeded" not in [event.event_type for event in events]


@pytest.mark.asyncio
async def test_runtime_rejects_duplicate_terminal_for_same_call_id():
    store = InMemoryEventStore()
    runtime = ToolRuntime(_Router(), event_store=store)

    first = await runtime.execute(
        execution_id="exec-duplicate",
        tool_name="query_interest_rate",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["data"],
        call_id="call-1",
    )
    second = await runtime.execute(
        execution_id="exec-duplicate",
        tool_name="query_interest_rate",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["data"],
        call_id="call-1",
    )

    terminals = [
        event
        for event in await store.list_events("exec-duplicate")
        if event.event_type in {"tool_succeeded", "tool_failed"}
    ]
    assert first.ok is True
    assert second.error_code == "DUPLICATE_TERMINAL"
    assert len(terminals) == 1


@pytest.mark.asyncio
async def test_runtime_rejects_automatic_retry_of_non_idempotent_tool():
    definition = _definition("write_test", timeout_seconds=1.0, idempotent=False)
    runtime = ToolRuntime(_Router(), registry=StaticToolRegistry([definition]))

    result = await runtime.execute(
        execution_id="exec-write",
        tool_name="write_test",
        arguments={"rate_type": "DR007"},
        allowed_capabilities=["data"],
        retry=True,
    )

    assert result.status == "rejected"
    assert result.error_code == "NON_IDEMPOTENT_RETRY_DENIED"


@pytest.mark.asyncio
async def test_sqlite_event_store_persists_ordered_append_only_timeline(tmp_path):
    database = str(tmp_path / "runtime-events.db")
    store = SQLiteEventStore(database)
    await store.ensure_execution_created("exec-sqlite")
    await store.append("exec-sqlite", "tool_started", tool_name="query_interest_rate")
    await store.append("exec-sqlite", "tool_failed", tool_name="query_interest_rate")

    recovered = SQLiteEventStore(database)
    events = await recovered.list_events("exec-sqlite")

    assert [event.sequence for event in events] == [1, 2, 3]
    assert [event.event_type for event in events] == [
        "execution_created",
        "tool_started",
        "tool_failed",
    ]


@pytest.mark.asyncio
async def test_data_node_uses_runtime_and_records_financial_execution_timeline():
    """端到端接入：编译计划授权 data，data_node 经 Runtime 调金融数据工具并可查询账本。"""
    plan = compile_plan(
        PlannerProposal(
            intent="查询 DR007",
            complexity="moderate",
            sub_tasks=[
                PlannerSubTask(
                    agent="data",
                    task_description="查询 DR007 利率",
                    params={"rate_types": ["DR007"]},
                )
            ],
        ),
        "DR007 当前利率",
    )
    set_tool_router(DirectToolRouter(market_data=InMemoryMarketDataStore()))
    state = {
        "query": "DR007 当前利率",
        "trace_id": "exec-data-node",
        "plan": plan,
        "data_results": {},
        "tool_errors": [],
        "tool_calls": [],
    }

    output = await data_node(state)  # type: ignore[arg-type]
    events = await get_execution_timeline("exec-data-node")

    assert output["data_results"]["interest_rates"]["DR007"]["rate_type"] == "DR007"
    assert [event.event_type for event in events] == [
        "execution_created",
        "tool_started",
        "tool_succeeded",
    ]
    assert output["tool_calls"][0]["runtime_status"] == "succeeded"


def _definition(
    name: str,
    *,
    timeout_seconds: float,
    idempotent: bool = True,
) -> ToolDefinition:
    schema = get_tool_input_schema("query_interest_rate")
    assert schema is not None
    return ToolDefinition(
        name=name,
        capability="data",
        read_only=idempotent,
        idempotent=idempotent,
        timeout_seconds=timeout_seconds,
        input_schema=schema,
        output_schema=default_tool_registry().get("query_interest_rate").output_schema,  # type: ignore[union-attr]
    )
