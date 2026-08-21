"""中国货币网 V1 数据源注册表。"""

from __future__ import annotations

from types import MappingProxyType

from src.services.chinamoney.schemas import ChinaMoneyError, SourceDefinition

PARSER_VERSION = "chinamoney-v1.0"

_SOURCES = {
    "fx_ccpr": SourceDefinition(
        source_id="fx_ccpr",
        source_name="中国货币网人民币汇率中间价",
        url="https://www.chinamoney.org.cn/r/cms/www/chinamoney/data/fx/ccpr.json",
        category="fx_central_parity",
        expected_update_time="工作日约 09:15",
        parser="parse_fx_central_parity",
        cache_ttl_seconds=1800,
        stale_after_hours=96,
    ),
    "shibor": SourceDefinition(
        source_id="shibor",
        source_name="中国货币网 Shibor",
        url="https://www.chinamoney.org.cn/r/cms/www/chinamoney/data/shibor/shibor.json",
        category="shibor",
        expected_update_time="工作日约 11:00",
        parser="parse_shibor",
        cache_ttl_seconds=1800,
        stale_after_hours=96,
    ),
    "fixing_repo_rate": SourceDefinition(
        source_id="fixing_repo_rate",
        source_name="中国货币网回购定盘利率",
        url="https://www.chinamoney.org.cn/r/cms/www/chinamoney/data/currency/prr-md.json",
        category="fixing_repo_rate",
        expected_update_time="工作日盘后/定盘后，以源数据为准",
        parser="parse_fixing_repo_rate",
        cache_ttl_seconds=1800,
        stale_after_hours=96,
    ),
}

SOURCE_REGISTRY = MappingProxyType(_SOURCES)


def get_source(source_id: str) -> SourceDefinition:
    """按 source_id 读取数据源定义。"""
    try:
        return SOURCE_REGISTRY[source_id]
    except KeyError as error:
        raise ChinaMoneyError("unknown_source", f"未知中国货币网数据源: {source_id}") from error
