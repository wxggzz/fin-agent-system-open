"""测试中国货币网客户端缓存与快照降级。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services.chinamoney.client import ChinaMoneyClient

FIXTURE_DIR = Path("tests/fixtures/chinamoney")


def _fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_client_cache_hit_does_not_fetch(tmp_path):
    """缓存命中时不得触发网络 fetcher。"""
    calls = 0

    async def fetcher(url: str) -> dict:
        nonlocal calls
        calls += 1
        return _fixture("shibor.json")

    client = ChinaMoneyClient(fetcher=fetcher, snapshot_dir=tmp_path)
    first = await client.query("shibor", selector="1W")
    second = await client.query("shibor", selector="1W")

    assert calls == 1
    assert first.values == second.values
    assert second.provenance.from_cache is True


@pytest.mark.asyncio
async def test_client_falls_back_to_snapshot(tmp_path):
    """实时链路失败时应回退到本地最近成功快照。"""

    async def ok_fetcher(url: str) -> dict:
        return _fixture("fixing_repo_rate.json")

    client = ChinaMoneyClient(fetcher=ok_fetcher, snapshot_dir=tmp_path)
    first = await client.query("fixing_repo_rate", selector="DR007")
    assert first.values[0]["product_code"] == "DR007"

    async def boom_fetcher(url: str) -> dict:
        raise RuntimeError("网络断开")

    fallback_client = ChinaMoneyClient(fetcher=boom_fetcher, snapshot_dir=tmp_path)
    output = await fallback_client.query("fixing_repo_rate", selector="DR007")

    assert output.provenance.from_cache is True
    assert output.values[0]["product_code"] == "DR007"
    assert any("实时链路失败" in warning for warning in output.warnings)

