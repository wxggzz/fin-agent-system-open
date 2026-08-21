"""测试中国货币网 Store。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services.chinamoney.client import ChinaMoneyClient
from src.services.chinamoney.store import ChinaMoneyLiveDataStore

FIXTURE_DIR = Path("tests/fixtures/chinamoney")


def _fixtures() -> dict[str, dict]:
    return {
        "ccpr": json.loads((FIXTURE_DIR / "fx_ccpr.json").read_text(encoding="utf-8")),
        "shibor": json.loads((FIXTURE_DIR / "shibor.json").read_text(encoding="utf-8")),
        "prr-md": json.loads(
            (FIXTURE_DIR / "fixing_repo_rate.json").read_text(encoding="utf-8")
        ),
    }


@pytest.fixture
def store(tmp_path) -> ChinaMoneyLiveDataStore:
    fixtures = _fixtures()

    async def fetcher(url: str) -> dict:
        for marker, payload in fixtures.items():
            if marker in url:
                return payload
        raise RuntimeError(url)

    return ChinaMoneyLiveDataStore(
        ChinaMoneyClient(fetcher=fetcher, snapshot_dir=tmp_path)
    )


@pytest.mark.asyncio
async def test_store_query_fx_central_parity(store):
    """Store 应支持中间价查询。"""
    output = await store.query_fx_central_parity("USD/CNY")

    assert output.values[0]["currency_pair"] == "USD/CNY"
    assert output.provenance.source_id == "fx_ccpr"


@pytest.mark.asyncio
async def test_store_query_shibor(store):
    """Store 应支持 Shibor 查询。"""
    output = await store.query_shibor("1W")

    assert output.values[0]["term"] == "1W"
    assert output.provenance.source_id == "shibor"


@pytest.mark.asyncio
async def test_store_query_fixing_repo_rate(store):
    """Store 应支持回购定盘利率查询。"""
    output = await store.query_fixing_repo_rate("DR007")

    assert output.values[0]["product_code"] == "DR007"
    assert output.provenance.source_id == "fixing_repo_rate"
