"""测试 MCP 工具契约"""

import json

import pytest

from src.agents.tool_router import MCPToolRouter
from src.mcp_servers import data_server
from src.mcp_servers.data_server import (
    query_bond_yield,
    query_fixing_repo_rate,
    query_fx_central_parity,
    query_interest_rate,
    query_macro_data,
    query_shibor,
)
from src.mcp_servers.search_server import get_document, search_by_entity, search_reports
from src.models.schemas import InterestRateOutput, RetrievalOutput, ToolErrorRecord
from src.services.chinamoney.client import ChinaMoneyClient
from src.services.chinamoney.schemas import LiveMarketDataOutput
from src.services.chinamoney.store import ChinaMoneyLiveDataStore


@pytest.mark.asyncio
async def test_search_reports_contract_success():
    """search_reports 合法输入应返回检索输出 schema。"""
    raw = await search_reports("DR007 资金面", top_k=3)
    output = RetrievalOutput.model_validate_json(raw)

    assert output.total_results == 3
    assert output.results[0].doc_id


@pytest.mark.asyncio
async def test_search_reports_contract_error():
    """search_reports 非法输入应返回结构化错误。"""
    raw = await search_reports("", top_k=0)
    payload = json.loads(raw)
    error = ToolErrorRecord.model_validate(payload["error"])

    assert error.tool_name == "search_reports"
    assert error.recoverable is True


@pytest.mark.asyncio
async def test_search_by_entity_and_get_document_contract():
    """实体检索和单文档读取应返回稳定 JSON。"""
    raw = await search_by_entity("DR007", limit=2)
    output = RetrievalOutput.model_validate_json(raw)

    assert output.results
    doc_raw = await get_document(output.results[0].doc_id, include_full_text=False)
    doc = json.loads(doc_raw)
    assert "content" not in doc
    assert doc["doc_id"] == output.results[0].doc_id


@pytest.mark.asyncio
async def test_data_tools_contract_success():
    """数据工具合法输入应返回可解析 JSON。"""
    rate_raw = await query_interest_rate("DR007", "2026-05-01", "2026-05-29")
    rate_output = InterestRateOutput.model_validate_json(rate_raw)
    assert rate_output.latest_value == 1.80

    bond_raw = await query_bond_yield("CGB_10Y", "2026-05-01", "2026-05-29")
    bond_output = json.loads(bond_raw)
    assert bond_output["bond_type"] == "CGB_10Y"

    macro_raw = await query_macro_data("PMI", periods=2)
    macro_output = json.loads(macro_raw)
    assert len(macro_output["data"]) == 2


@pytest.mark.asyncio
async def test_external_market_data_tools_contract_success(monkeypatch, tmp_path):
    """经注入的外部数据 Provider 工具应返回统一输出 schema。"""
    fixture_map = {
        "ccpr": "tests/fixtures/chinamoney/fx_ccpr.json",
        "shibor": "tests/fixtures/chinamoney/shibor.json",
        "prr-md": "tests/fixtures/chinamoney/fixing_repo_rate.json",
    }

    async def fetcher(url: str) -> dict:
        for marker, path in fixture_map.items():
            if marker in url:
                with open(path, encoding="utf-8") as file:
                    return json.load(file)
        raise RuntimeError(url)

    monkeypatch.setattr(
        data_server,
        "chinamoney_data",
        ChinaMoneyLiveDataStore(ChinaMoneyClient(fetcher=fetcher, snapshot_dir=tmp_path)),
    )

    fx_raw = await query_fx_central_parity("USD/CNY")
    fx_output = LiveMarketDataOutput.model_validate_json(fx_raw)
    assert fx_output.provenance.source_id == "fx_ccpr"

    shibor_raw = await query_shibor("1W")
    shibor_output = LiveMarketDataOutput.model_validate_json(shibor_raw)
    assert shibor_output.values[0]["term"] == "1W"

    repo_raw = await query_fixing_repo_rate("DR007")
    repo_output = LiveMarketDataOutput.model_validate_json(repo_raw)
    assert repo_output.values[0]["product_code"] == "DR007"


@pytest.mark.asyncio
async def test_data_tool_contract_error():
    """数据工具非法输入应返回结构化错误。"""
    raw = await query_interest_rate("UNKNOWN", "2026-05-01", "2026-05-29")
    payload = json.loads(raw)
    error = ToolErrorRecord.model_validate(payload["error"])

    assert error.tool_name == "query_interest_rate"


@pytest.mark.asyncio
async def test_mcp_stdio_router_contract():
    """MCPToolRouter 应能通过 stdio 拉起服务并调用工具。"""
    async with MCPToolRouter(timeout_seconds=10) as router:
        raw = await router.call_tool("search_reports", {"query": "DR007 资金面", "top_k": 2})

    output = RetrievalOutput.model_validate_json(raw)
    assert output.total_results == 2
