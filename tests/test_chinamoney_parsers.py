"""测试中国货币网数据解析器。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services.chinamoney.client import snapshot_hash_for_payload
from src.services.chinamoney.parsers import parse_chinamoney_payload
from src.services.chinamoney.schemas import ChinaMoneyError
from src.services.chinamoney.sources import get_source

FIXTURE_DIR = Path("tests/fixtures/chinamoney")


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def test_parse_fx_central_parity_fixture():
    """人民币中间价 fixture 应能解析出 USD/CNY。"""
    payload = _load_fixture("fx_ccpr.json")
    output = parse_chinamoney_payload(
        payload,
        get_source("fx_ccpr"),
        fetched_at="2026-07-04T00:00:00+00:00",
        from_cache=False,
        snapshot_hash=snapshot_hash_for_payload(payload),
        selector="USD/CNY",
    )

    assert output.category == "fx_central_parity"
    assert output.values[0]["currency_pair"] == "USD/CNY"
    assert output.values[0]["price"] > 0
    assert output.provenance.data_time == "2026-01-15 09:15"


def test_parse_shibor_fixture():
    """Shibor fixture 应能按期限过滤。"""
    payload = _load_fixture("shibor.json")
    output = parse_chinamoney_payload(
        payload,
        get_source("shibor"),
        fetched_at="2026-07-04T00:00:00+00:00",
        from_cache=False,
        snapshot_hash=snapshot_hash_for_payload(payload),
        selector="1W",
    )

    assert output.category == "shibor"
    assert output.values == [{"term": "1W", "rate": 1.202, "change_bp": 0.2}]


def test_parse_fixing_repo_rate_fixture():
    """回购定盘利率 fixture 应能按产品代码过滤。"""
    payload = _load_fixture("fixing_repo_rate.json")
    output = parse_chinamoney_payload(
        payload,
        get_source("fixing_repo_rate"),
        fetched_at="2026-07-04T00:00:00+00:00",
        from_cache=False,
        snapshot_hash=snapshot_hash_for_payload(payload),
        selector="DR007",
    )

    assert output.category == "fixing_repo_rate"
    assert output.values[0]["product_code"] == "DR007"
    assert output.values[0]["latest_rate"] == 1.22


def test_parser_reports_schema_error_for_missing_field():
    """关键字段缺失时不能静默返回空结果。"""
    payload = _load_fixture("fx_ccpr.json")
    payload["records"][0].pop("price")

    with pytest.raises(ChinaMoneyError) as exc:
        parse_chinamoney_payload(
            payload,
            get_source("fx_ccpr"),
            fetched_at="2026-07-04T00:00:00+00:00",
            from_cache=False,
            snapshot_hash=snapshot_hash_for_payload(payload),
            selector="USD/CNY",
        )

    assert exc.value.error_type == "domain_validation_error"


def test_parser_reports_domain_error_for_bad_number():
    """异常数值应触发业务校验错误。"""
    payload = _load_fixture("shibor.json")
    payload["records"][0]["shibor"] = "999"

    with pytest.raises(ChinaMoneyError) as exc:
        parse_chinamoney_payload(
            payload,
            get_source("shibor"),
            fetched_at="2026-07-04T00:00:00+00:00",
            from_cache=False,
            snapshot_hash=snapshot_hash_for_payload(payload),
            selector="O/N",
        )

    assert exc.value.error_type == "domain_validation_error"
