"""测试 Phase 2 服务层"""

import pytest

from src.models.schemas import InterestRateOutput, RetrievalOutput
from src.services.market_data import InMemoryMarketDataStore
from src.services.retrieval import InMemoryRetriever


@pytest.mark.asyncio
async def test_retriever_returns_different_rankings_for_different_queries():
    """不同查询应返回不同排序，避免固定 stub。"""
    retriever = InMemoryRetriever()

    dr007_output = await retriever.search("DR007 资金面 走势", top_k=3)
    policy_output = await retriever.search("LPR MLF 货币政策", top_k=3)

    assert isinstance(dr007_output, RetrievalOutput)
    assert dr007_output.results
    assert policy_output.results
    assert dr007_output.results[0].doc_id != policy_output.results[0].doc_id


@pytest.mark.asyncio
async def test_retriever_ranking_is_deterministic():
    """同一查询多次检索结果应稳定。"""
    retriever = InMemoryRetriever()

    first = await retriever.search("DR007 资金面 走势", top_k=5)
    second = await retriever.search("DR007 资金面 走势", top_k=5)

    assert [item.doc_id for item in first.results] == [item.doc_id for item in second.results]


@pytest.mark.asyncio
async def test_market_data_interest_rate_summary():
    """利率查询应返回区间统计和趋势。"""
    store = InMemoryMarketDataStore()

    output = await store.query_interest_rate(
        rate_type="DR007",
        start_date="2026-05-01",
        end_date="2026-05-29",
    )

    assert isinstance(output, InterestRateOutput)
    assert output.latest_value == 1.80
    assert output.period_high == 1.91
    assert output.period_low == 1.72
    assert output.trend == "下行"
    assert output.data[0].change is None
    assert output.data[1].change is not None
