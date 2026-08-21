"""统一 Tool Runtime。

Router 只负责把调用发送给 Direct 服务层或 MCP 传输；本模块在调用前后执行输入/能力/防火墙、
超时、输出约束和事件账本，从而把可执行工具收敛为可验证的运行时状态机。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, RootModel, ValidationError

from src.agents.tool_router import ToolRouter
from src.runtime.event_ledger import EventStore, InMemoryEventStore
from src.security.context_firewall import firewall
from src.security.policy_engine import PolicyViolation, get_tool_input_schema


class JsonObjectOutput(RootModel[dict[str, Any]]):
    """当前金融工具的统一最小输出契约：JSON 对象。"""


@dataclass(frozen=True)
class ToolDefinition:
    """受注册表管理的工具元数据，Planner 不能自行声明或覆盖。"""

    name: str
    capability: str
    read_only: bool
    idempotent: bool
    timeout_seconds: float
    input_schema: type[BaseModel]
    output_schema: type[RootModel[dict[str, Any]]]


@dataclass(frozen=True)
class ToolExecutionResult:
    """无论成功、拒绝或失败都返回统一结构，避免节点解析传输层异常。"""

    execution_id: str
    call_id: str
    tool_name: str
    status: str
    data: dict[str, Any] | None
    error_code: str = ""
    error_message: str = ""
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "succeeded"

    def to_legacy_payload(self) -> dict[str, Any]:
        """过渡期兼容现有节点的 JSON 工具结果；运行时字段保留在 metadata 中。"""
        if self.ok:
            return self.data or {}
        return {
            "error": {
                "tool_name": self.tool_name,
                "error_type": self.error_code or "ToolRuntimeError",
                "message": self.error_message or "工具调用失败",
                "recoverable": self.error_code not in {"CAPABILITY_DENIED", "FIREWALL_REJECTED"},
            }
        }


class ToolRegistry(Protocol):
    """工具定义注册表。"""

    def get(self, tool_name: str) -> ToolDefinition | None:
        """返回工具元数据；None 表示未注册。"""


class StaticToolRegistry:
    """本项目固定只读金融工具集，新增工具必须显式注册。"""

    def __init__(self, definitions: Iterable[ToolDefinition]) -> None:
        self._definitions = {definition.name: definition for definition in definitions}

    def get(self, tool_name: str) -> ToolDefinition | None:
        return self._definitions.get(tool_name)


def default_tool_registry() -> StaticToolRegistry:
    """构造当前金融 Agent 的工具元数据；能力与 ExecutionPlan.capabilities 对齐。"""
    tools = {
        "search_reports": ("retrieval", 8.0),
        "search_by_entity": ("retrieval", 8.0),
        "get_document": ("retrieval", 8.0),
        "query_interest_rate": ("data", 8.0),
        "query_bond_yield": ("data", 8.0),
        "query_macro_data": ("data", 8.0),
        "query_fx_central_parity": ("data", 8.0),
        "query_shibor": ("data", 8.0),
        "query_fixing_repo_rate": ("data", 8.0),
    }
    definitions: list[ToolDefinition] = []
    for name, (capability, timeout_seconds) in tools.items():
        schema = get_tool_input_schema(name)
        if schema is None:  # pragma: no cover - 静态注册表与策略表不一致时开发期立即暴露
            raise RuntimeError(f"工具 {name} 缺少输入 Schema")
        definitions.append(
            ToolDefinition(
                name=name,
                capability=capability,
                read_only=True,
                idempotent=True,
                timeout_seconds=timeout_seconds,
                input_schema=schema,
                output_schema=JsonObjectOutput,
            )
        )
    return StaticToolRegistry(definitions)


class ToolRuntime:
    """单次 LangGraph 节点使用的工具执行器，所有终态均由它唯一写入。"""

    def __init__(
        self,
        router: ToolRouter,
        *,
        registry: ToolRegistry | None = None,
        event_store: EventStore | None = None,
        max_output_bytes: int = 262_144,
    ) -> None:
        self.router = router
        self.registry = registry or default_tool_registry()
        self.event_store = event_store or InMemoryEventStore()
        self.max_output_bytes = max_output_bytes
        self._created_executions: set[str] = set()
        self._terminal_calls: set[str] = set()
        self._lock = asyncio.Lock()

    async def execute(
        self,
        *,
        execution_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        allowed_capabilities: Iterable[str],
        retry: bool = False,
        call_id: str | None = None,
    ) -> ToolExecutionResult:
        """按不可绕过顺序执行一次工具调用，并在每个拒绝/终态追加账本事件。"""
        call_id = call_id or uuid4().hex
        started_at = time.perf_counter()
        await self._ensure_execution_created(execution_id)

        if await self._is_terminal(call_id):
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "DUPLICATE_TERMINAL",
                "同一次工具调用已经写入终态，拒绝重复执行",
                started_at,
                terminal=False,
            )

        definition = self.registry.get(tool_name)
        if definition is None:
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "TOOL_NOT_REGISTERED",
                "工具未注册，禁止执行",
                started_at,
            )

        if retry and not definition.idempotent:
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "NON_IDEMPOTENT_RETRY_DENIED",
                "非幂等工具禁止自动重试",
                started_at,
            )

        if definition.capability not in set(allowed_capabilities):
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "CAPABILITY_DENIED",
                "当前 ExecutionPlan 未授权该工具能力",
                started_at,
            )

        try:
            normalized = definition.input_schema.model_validate(arguments).model_dump()
        except ValidationError:
            return await self._reject(
                execution_id,
                call_id,
                tool_name,
                "TOOL_INPUT_INVALID",
                "工具输入不符合 Schema",
                started_at,
            )

        try:
            guarded_arguments = firewall.tool_input(tool_name, normalized).value
        except (PolicyViolation, ValueError):
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "FIREWALL_REJECTED",
                "Context Firewall 拒绝该工具输入",
                started_at,
            )

        await self.event_store.append(
            execution_id,
            "tool_started",
            tool_name=tool_name,
            metadata={"call_id": call_id, "capability": definition.capability},
        )
        raw_result = await self._call_with_timeout(definition, guarded_arguments)
        if isinstance(raw_result, _RuntimeFailure):
            return await self._fail(
                execution_id,
                call_id,
                tool_name,
                raw_result.code,
                raw_result.message,
                started_at,
            )

        try:
            parsed = _parse_tool_output(raw_result)
            if "error" in parsed:
                error = parsed["error"] if isinstance(parsed["error"], dict) else {}
                return await self._fail(
                    execution_id,
                    call_id,
                    tool_name,
                    "TOOL_EXECUTION_FAILED",
                    str(error.get("message", "下游工具返回错误")),
                    started_at,
                )
            guarded_output = firewall.tool_output(tool_name, parsed).value
            data = definition.output_schema.model_validate(guarded_output).root
            if _encoded_size(data) > self.max_output_bytes:
                return await self._fail(
                    execution_id,
                    call_id,
                    tool_name,
                    "OUTPUT_TOO_LARGE",
                    "工具输出超过运行时大小上限",
                    started_at,
                )
        except (ValueError, ValidationError, TypeError, json.JSONDecodeError):
            return await self._fail(
                execution_id,
                call_id,
                tool_name,
                "OUTPUT_INVALID",
                "工具输出不符合 JSON 输出契约",
                started_at,
            )

        duration_ms = _duration_ms(started_at)
        if not await self._mark_terminal(call_id):
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "DUPLICATE_TERMINAL",
                "工具调用终态已被记录",
                started_at,
                terminal=False,
            )
        await self.event_store.append(
            execution_id,
            "tool_succeeded",
            tool_name=tool_name,
            metadata={"call_id": call_id, "duration_ms": duration_ms},
        )
        return ToolExecutionResult(
            execution_id=execution_id,
            call_id=call_id,
            tool_name=tool_name,
            status="succeeded",
            data=data,
            duration_ms=duration_ms,
        )

    async def _call_with_timeout(
        self,
        definition: ToolDefinition,
        arguments: dict[str, Any],
    ) -> str | _RuntimeFailure:
        task = asyncio.create_task(self.router.call_tool(definition.name, arguments))
        done, _pending = await asyncio.wait({task}, timeout=definition.timeout_seconds)
        if not done:
            task.cancel()
            task.add_done_callback(_consume_cancelled_task)
            return _RuntimeFailure("TOOL_TIMEOUT", "工具调用超时")
        try:
            return task.result()
        except Exception:
            return _RuntimeFailure("TOOL_EXECUTION_FAILED", "工具执行异常")

    async def _ensure_execution_created(self, execution_id: str) -> None:
        async with self._lock:
            if execution_id in self._created_executions:
                return
            await self.event_store.ensure_execution_created(execution_id)
            self._created_executions.add(execution_id)

    async def _is_terminal(self, call_id: str) -> bool:
        async with self._lock:
            return call_id in self._terminal_calls

    async def _mark_terminal(self, call_id: str) -> bool:
        async with self._lock:
            if call_id in self._terminal_calls:
                return False
            self._terminal_calls.add(call_id)
            return True

    async def _reject_invariant(
        self,
        execution_id: str,
        call_id: str,
        tool_name: str,
        code: str,
        message: str,
        started_at: float,
        *,
        terminal: bool = True,
    ) -> ToolExecutionResult:
        await self.event_store.append(
            execution_id,
            "invariant_violated",
            tool_name=tool_name,
            metadata={"call_id": call_id, "code": code},
        )
        return await self._reject(
            execution_id, call_id, tool_name, code, message, started_at, terminal=terminal
        )

    async def _reject(
        self,
        execution_id: str,
        call_id: str,
        tool_name: str,
        code: str,
        message: str,
        started_at: float,
        *,
        terminal: bool = True,
    ) -> ToolExecutionResult:
        if terminal:
            await self._mark_terminal(call_id)
        duration_ms = _duration_ms(started_at)
        await self.event_store.append(
            execution_id,
            "tool_rejected",
            tool_name=tool_name,
            metadata={"call_id": call_id, "code": code, "duration_ms": duration_ms},
        )
        return ToolExecutionResult(
            execution_id=execution_id,
            call_id=call_id,
            tool_name=tool_name,
            status="rejected",
            data=None,
            error_code=code,
            error_message=message,
            duration_ms=duration_ms,
        )

    async def _fail(
        self,
        execution_id: str,
        call_id: str,
        tool_name: str,
        code: str,
        message: str,
        started_at: float,
    ) -> ToolExecutionResult:
        if not await self._mark_terminal(call_id):
            return await self._reject_invariant(
                execution_id,
                call_id,
                tool_name,
                "DUPLICATE_TERMINAL",
                "工具调用终态已被记录",
                started_at,
                terminal=False,
            )
        duration_ms = _duration_ms(started_at)
        await self.event_store.append(
            execution_id,
            "tool_failed",
            tool_name=tool_name,
            metadata={"call_id": call_id, "code": code, "duration_ms": duration_ms},
        )
        return ToolExecutionResult(
            execution_id=execution_id,
            call_id=call_id,
            tool_name=tool_name,
            status="failed",
            data=None,
            error_code=code,
            error_message=message,
            duration_ms=duration_ms,
        )


@dataclass(frozen=True)
class _RuntimeFailure:
    code: str
    message: str


def _parse_tool_output(raw_result: str) -> dict[str, Any]:
    parsed = json.loads(raw_result)
    if not isinstance(parsed, dict):
        raise ValueError("工具输出必须是 JSON 对象")
    return parsed


def _encoded_size(value: dict[str, Any]) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _duration_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 2)


def _consume_cancelled_task(task: asyncio.Task[str]) -> None:
    """消费已取消后台任务的异常；无论其是否忽略取消，都不允许再写成功终态。"""
    try:
        task.result()
    except (asyncio.CancelledError, Exception):
        pass
