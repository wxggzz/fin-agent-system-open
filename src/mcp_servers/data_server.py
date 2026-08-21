"""金融数据 MCP Server — 服务层的薄包装"""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from src.config.settings import settings
from src.mcp_servers.common.errors import tool_error_json
from src.security.context_firewall import firewall
from src.services.chinamoney import ChinaMoneyLiveDataStore
from src.services.market_data import InMemoryMarketDataStore

mcp = FastMCP(
    "finance-data-server",
    instructions="金融市场数据查询服务，提供样例利率、债券收益率和宏观指标。",
)
market_data = InMemoryMarketDataStore()
chinamoney_data: ChinaMoneyLiveDataStore | None = None


def _secure_result(tool_name: str, payload: object) -> str:
    """MCP Server 被外部调用时也执行输出扫描，而不只依赖 Router。"""
    return json.dumps(firewall.tool_output(tool_name, payload).value, ensure_ascii=False)


def _live_market_data() -> ChinaMoneyLiveDataStore:
    """仅在显式配置的授权环境启用外部市场数据 Provider。"""
    global chinamoney_data
    if chinamoney_data is None and settings.market_data_backend == "chinamoney":
        chinamoney_data = ChinaMoneyLiveDataStore()
    if chinamoney_data is None:
        raise ValueError("外部市场数据 Provider 未启用，请使用授权环境显式配置 MARKET_DATA_BACKEND")
    return chinamoney_data


@mcp.tool()
async def query_interest_rate(
    rate_type: str,
    start_date: str | None = None,
    end_date: str | None = None,
    frequency: str = "daily",
) -> str:
    """查询银行间市场利率时间序列。"""
    try:
        arguments = firewall.tool_input(
            "query_interest_rate",
            {
                "rate_type": rate_type,
                "start_date": start_date,
                "end_date": end_date,
                "frequency": frequency,
            },
        ).value
        output = await market_data.query_interest_rate(
            rate_type=arguments["rate_type"],
            start_date=arguments["start_date"],
            end_date=arguments["end_date"],
            frequency=arguments["frequency"],
        )
        return _secure_result("query_interest_rate", output.model_dump())
    except Exception as error:
        return tool_error_json("query_interest_rate", error)


@mcp.tool()
async def query_bond_yield(
    bond_type: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """查询债券收益率时间序列。"""
    try:
        arguments = firewall.tool_input(
            "query_bond_yield",
            {"bond_type": bond_type, "start_date": start_date, "end_date": end_date},
        ).value
        output = await market_data.query_bond_yield(
            bond_type=arguments["bond_type"],
            start_date=arguments["start_date"],
            end_date=arguments["end_date"],
        )
        return _secure_result("query_bond_yield", output)
    except Exception as error:
        return tool_error_json("query_bond_yield", error)


@mcp.tool()
async def query_macro_data(indicator: str, periods: int = 12) -> str:
    """查询宏观经济指标。"""
    try:
        arguments = firewall.tool_input(
            "query_macro_data", {"indicator": indicator, "periods": periods}
        ).value
        output = await market_data.query_macro_data(**arguments)
        return _secure_result("query_macro_data", output)
    except Exception as error:
        return tool_error_json("query_macro_data", error)


@mcp.tool()
async def query_fx_central_parity(currency_pair: str = "USD/CNY") -> str:
    """查询人民币汇率中间价。"""
    try:
        arguments = firewall.tool_input(
            "query_fx_central_parity", {"currency_pair": currency_pair}
        ).value
        output = await _live_market_data().query_fx_central_parity(**arguments)
        return _secure_result("query_fx_central_parity", output.model_dump())
    except Exception as error:
        return tool_error_json("query_fx_central_parity", error)


@mcp.tool()
async def query_shibor(term: str | None = None) -> str:
    """查询 Shibor。"""
    try:
        arguments = firewall.tool_input("query_shibor", {"term": term}).value
        output = await _live_market_data().query_shibor(**arguments)
        return _secure_result("query_shibor", output.model_dump())
    except Exception as error:
        return tool_error_json("query_shibor", error)


@mcp.tool()
async def query_fixing_repo_rate(product_code: str | None = None) -> str:
    """查询回购定盘利率。"""
    try:
        arguments = firewall.tool_input(
            "query_fixing_repo_rate", {"product_code": product_code}
        ).value
        output = await _live_market_data().query_fixing_repo_rate(**arguments)
        return _secure_result("query_fixing_repo_rate", output.model_dump())
    except Exception as error:
        return tool_error_json("query_fixing_repo_rate", error)


if __name__ == "__main__":
    mcp.run(transport="stdio")
