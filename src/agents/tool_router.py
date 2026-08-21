"""工具路由器 — 隔离 LangGraph 节点与具体工具传输"""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from src.config.settings import settings
from src.services.chinamoney import ChinaMoneyLiveDataStore
from src.services.market_data import InMemoryMarketDataStore, MarketDataStore
from src.services.retrieval import Retriever, build_retriever


class ToolRouter(Protocol):
    """节点依赖的最小工具调用接口。"""

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """调用工具并返回 JSON 字符串。"""


class DirectToolRouter:
    """直接调用服务层的路由器，用于本地调试和测试。"""

    def __init__(
        self,
        retriever: Retriever | None = None,
        market_data: MarketDataStore | None = None,
        chinamoney_data: ChinaMoneyLiveDataStore | None = None,
    ):
        self.retriever = retriever or build_retriever()
        self.market_data = market_data or InMemoryMarketDataStore()
        # 公共演示默认不访问外部数据源；联调环境必须显式开启并自行确认数据授权。
        self.chinamoney_data = chinamoney_data
        if self.chinamoney_data is None and settings.market_data_backend == "chinamoney":
            self.chinamoney_data = ChinaMoneyLiveDataStore()

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """仅负责 Direct 服务调用与 JSON 序列化；安全、超时和账本归 Tool Runtime。"""
        if tool_name == "search_reports":
            output = await self.retriever.search(
                query=arguments.get("query", ""),
                filters={
                    "doc_type": arguments.get("doc_type"),
                    "date_from": arguments.get("date_from"),
                    "date_to": arguments.get("date_to"),
                },
                top_k=int(arguments.get("top_k", 5)),
            )
            return _tool_json(output.model_dump())
        if tool_name == "search_by_entity":
            output = await self.retriever.search_by_entity(
                entity_name=arguments.get("entity_name", ""),
                entity_type=arguments.get("entity_type", "auto"),
                limit=int(arguments.get("limit", 10)),
            )
            return _tool_json(output.model_dump())
        if tool_name == "get_document":
            output = await self.retriever.get_document(
                doc_id=arguments.get("doc_id", ""),
                include_full_text=bool(arguments.get("include_full_text", False)),
            )
            return _tool_json(output)
        if tool_name == "query_interest_rate":
            output = await self.market_data.query_interest_rate(
                rate_type=arguments.get("rate_type", ""),
                start_date=arguments.get("start_date"),
                end_date=arguments.get("end_date"),
                frequency=arguments.get("frequency", "daily"),
            )
            return _tool_json(output.model_dump())
        if tool_name == "query_bond_yield":
            output = await self.market_data.query_bond_yield(
                bond_type=arguments.get("bond_type", ""),
                start_date=arguments.get("start_date"),
                end_date=arguments.get("end_date"),
            )
            return _tool_json(output)
        if tool_name == "query_macro_data":
            output = await self.market_data.query_macro_data(
                indicator=arguments.get("indicator", ""),
                periods=int(arguments.get("periods", 12)),
            )
            return _tool_json(output)
        if tool_name == "query_fx_central_parity":
            output = await self._live_market_data().query_fx_central_parity(
                currency_pair=arguments.get("currency_pair", "USD/CNY"),
            )
            return _tool_json(output.model_dump())
        if tool_name == "query_shibor":
            output = await self._live_market_data().query_shibor(term=arguments.get("term"))
            return _tool_json(output.model_dump())
        if tool_name == "query_fixing_repo_rate":
            output = await self._live_market_data().query_fixing_repo_rate(
                product_code=arguments.get("product_code"),
            )
            return _tool_json(output.model_dump())
        raise ValueError(f"未知工具: {tool_name}")

    def _live_market_data(self) -> ChinaMoneyLiveDataStore:
        """返回经显式配置或测试注入启用的外部市场数据服务。"""
        if self.chinamoney_data is None:
            raise ValueError(
                "外部市场数据 Provider 未启用，请使用授权环境显式配置 MARKET_DATA_BACKEND"
            )
        return self.chinamoney_data


@dataclass(frozen=True)
class StdioMCPServerConfig:
    """stdio MCP Server 启动配置。"""

    name: str
    module: str
    command: str = sys.executable
    cwd: Path | None = None

    @property
    def args(self) -> list[str]:
        return ["-m", self.module]


class MCPToolRouter:
    """基于 MCP stdio 传输的工具路由器。"""

    def __init__(
        self,
        server_configs: list[StdioMCPServerConfig] | None = None,
        timeout_seconds: float = 30.0,
    ):
        # 兼容旧调用方保留参数；实际超时已统一移至 Tool Runtime，不在 Router 分支各自执行。
        self.server_configs = server_configs or default_mcp_server_configs()
        self.timeout_seconds = timeout_seconds
        self.exit_stack: AsyncExitStack | None = None
        self.sessions: dict[str, ClientSession] = {}
        self.tool_registry: dict[str, str] = {}

    async def __aenter__(self) -> "MCPToolRouter":
        await self.connect_all()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.disconnect_all()

    async def connect_all(self) -> None:
        """连接所有 stdio MCP Server 并构建工具注册表。"""
        if self.exit_stack is not None:
            return

        self.exit_stack = AsyncExitStack()
        for config in self.server_configs:
            params = StdioServerParameters(
                command=config.command,
                args=config.args,
                cwd=config.cwd,
            )
            read_stream, write_stream = await self.exit_stack.enter_async_context(
                stdio_client(params)
            )
            session = await self.exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self.sessions[config.name] = session

            tools_response = await session.list_tools()
            for tool in tools_response.tools:
                self.tool_registry[tool.name] = config.name

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """仅按工具名路由到 MCP Server；所有运行时约束由上层 Tool Runtime 统一执行。"""
        if self.exit_stack is None:
            await self.connect_all()

        server_name = self.tool_registry.get(tool_name)
        if not server_name:
            raise ValueError(f"未知工具: {tool_name}")

        session = self.sessions[server_name]
        result = await session.call_tool(tool_name, arguments)
        if not result.content:
            return ""
        return result.content[0].text

    async def disconnect_all(self) -> None:
        """关闭所有 MCP 会话和子进程。"""
        if self.exit_stack is None:
            return
        await self.exit_stack.aclose()
        self.exit_stack = None
        self.sessions.clear()
        self.tool_registry.clear()


def default_mcp_server_configs() -> list[StdioMCPServerConfig]:
    """默认 stdio MCP Server 配置。"""
    project_root = Path(__file__).resolve().parents[2]
    return [
        StdioMCPServerConfig(
            name="search",
            module="src.mcp_servers.search_server",
            cwd=project_root,
        ),
        StdioMCPServerConfig(
            name="data",
            module="src.mcp_servers.data_server",
            cwd=project_root,
        ),
    ]


def _tool_json(payload: Any) -> str:
    """Direct 传输层只完成 JSON 序列化，不承担安全、超时或错误包装。"""
    return json.dumps(payload, ensure_ascii=False)
