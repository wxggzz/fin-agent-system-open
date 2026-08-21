"""中国货币网金融数据 Store。"""

from __future__ import annotations

from src.services.chinamoney.client import ChinaMoneyClient
from src.services.chinamoney.schemas import LiveMarketDataOutput


class ChinaMoneyLiveDataStore:
    """面向 Agent 工具层的中国货币网金融数据服务。"""

    def __init__(self, client: ChinaMoneyClient | None = None) -> None:
        self.client = client or ChinaMoneyClient()

    async def query_fx_central_parity(
        self,
        currency_pair: str = "USD/CNY",
    ) -> LiveMarketDataOutput:
        """查询人民币汇率中间价。"""
        return await self.client.query("fx_ccpr", selector=currency_pair)

    async def query_shibor(self, term: str | None = None) -> LiveMarketDataOutput:
        """查询 Shibor。"""
        return await self.client.query("shibor", selector=term)

    async def query_fixing_repo_rate(
        self,
        product_code: str | None = None,
    ) -> LiveMarketDataOutput:
        """查询回购定盘利率。"""
        return await self.client.query("fixing_repo_rate", selector=product_code)
