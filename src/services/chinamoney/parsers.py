"""中国货币网 V1 数据解析与业务校验。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from src.services.chinamoney.schemas import (
    ChinaMoneyError,
    LiveMarketDataOutput,
    MarketDataProvenance,
    SourceDefinition,
)
from src.services.chinamoney.sources import PARSER_VERSION

ParserFunc = Callable[
    [dict[str, Any], SourceDefinition, str, bool, str, str | None],
    LiveMarketDataOutput,
]


def parse_chinamoney_payload(
    payload: dict[str, Any],
    source: SourceDefinition,
    *,
    fetched_at: str,
    from_cache: bool,
    snapshot_hash: str,
    selector: str | None = None,
) -> LiveMarketDataOutput:
    """按 source 定义分发到具体 parser。"""
    parsers: dict[str, ParserFunc] = {
        "parse_fx_central_parity": parse_fx_central_parity,
        "parse_shibor": parse_shibor,
        "parse_fixing_repo_rate": parse_fixing_repo_rate,
    }
    parser = parsers.get(source.parser)
    if parser is None:
        raise ChinaMoneyError("schema_error", f"未注册解析器: {source.parser}")
    return parser(payload, source, fetched_at, from_cache, snapshot_hash, selector)


def parse_fx_central_parity(
    payload: dict[str, Any],
    source: SourceDefinition,
    fetched_at: str,
    from_cache: bool,
    snapshot_hash: str,
    selector: str | None = None,
) -> LiveMarketDataOutput:
    """解析人民币汇率中间价。"""
    data, records = _base_payload(payload)
    data_time = _required_text(data, "lastDate")
    target = _normalize_pair(selector) if selector else ""
    values: list[dict[str, Any]] = []

    for record in records:
        pair = _required_text(record, "vrtEName")
        if target and _normalize_pair(pair) != target:
            continue
        values.append(
            {
                "currency_pair": pair,
                "pair_name": record.get("vrtName", ""),
                "price": _float_in_range(record.get("price"), "price", 0, 1000),
                "bp": _optional_float(record.get("bp")),
            }
        )

    if not values:
        raise ChinaMoneyError("empty_data", f"未找到中间价币种对: {selector or '全部'}")
    return _output(source, "fx_central_parity", selector or "ALL", values, data_time, fetched_at,
                   from_cache, snapshot_hash)


def parse_shibor(
    payload: dict[str, Any],
    source: SourceDefinition,
    fetched_at: str,
    from_cache: bool,
    snapshot_hash: str,
    selector: str | None = None,
) -> LiveMarketDataOutput:
    """解析 Shibor。"""
    data, records = _base_payload(payload)
    data_time = _required_text(data, "showDateCN")
    term_set = {_normalize_term(str(record.get("termCode", ""))) for record in records}
    required_terms = {"O/N", "1W", "2W", "1M", "3M", "6M", "9M", "1Y"}
    if not required_terms.issubset(term_set):
        missing = ", ".join(sorted(required_terms - term_set))
        raise ChinaMoneyError("domain_validation_error", f"Shibor 期限不完整: {missing}")

    target = _normalize_term(selector) if selector else ""
    values: list[dict[str, Any]] = []
    for record in records:
        term = _normalize_term(str(record.get("termCode", "")))
        if target and term != target:
            continue
        values.append(
            {
                "term": term,
                "rate": _float_in_range(record.get("shibor"), "shibor", 0, 30),
                "change_bp": _optional_float(record.get("shibIdUpDown")),
            }
        )

    if not values:
        raise ChinaMoneyError("empty_data", f"未找到 Shibor 期限: {selector or '全部'}")
    return _output(source, "shibor", selector or "ALL", values, data_time, fetched_at,
                   from_cache, snapshot_hash)


def parse_fixing_repo_rate(
    payload: dict[str, Any],
    source: SourceDefinition,
    fetched_at: str,
    from_cache: bool,
    snapshot_hash: str,
    selector: str | None = None,
) -> LiveMarketDataOutput:
    """解析回购定盘利率。"""
    data, records = _base_payload(payload)
    data_time = _required_text(data, "showDateCN")
    target = selector.upper() if selector else ""
    values: list[dict[str, Any]] = []

    for record in records:
        product_code = _required_text(record, "productCode").upper()
        if target and product_code != target:
            continue
        values.append(
            {
                "product_code": product_code,
                "latest_rate": _float_in_range(record.get("latestRate"), "latestRate", 0, 30),
                "weighted_rate": _optional_float(record.get("weightedRate")),
                "average_period": record.get("avgPrd", ""),
            }
        )

    if not values:
        raise ChinaMoneyError("empty_data", f"未找到回购定盘利率产品: {selector or '全部'}")
    return _output(source, "fixing_repo_rate", selector or "ALL", values, data_time, fetched_at,
                   from_cache, snapshot_hash)


def _base_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """校验源 JSON 的最小结构。"""
    if not isinstance(payload, dict):
        raise ChinaMoneyError("schema_error", "源数据不是 JSON 对象")
    data = payload.get("data")
    records = payload.get("records")
    if not isinstance(data, dict):
        raise ChinaMoneyError("schema_error", "源数据缺少 data 对象")
    if not isinstance(records, list) or not records:
        raise ChinaMoneyError("empty_data", "源数据 records 为空")
    if not all(isinstance(record, dict) for record in records):
        raise ChinaMoneyError("schema_error", "源数据 records 必须是对象列表")
    return data, records


def _output(
    source: SourceDefinition,
    category: str,
    query: str,
    values: list[dict[str, Any]],
    data_time: str,
    fetched_at: str,
    from_cache: bool,
    snapshot_hash: str,
) -> LiveMarketDataOutput:
    """构造统一输出并附加新鲜度提示。"""
    is_stale = _is_stale(data_time, fetched_at, source.stale_after_hours)
    warnings = ["数据超过新鲜度窗口"] if is_stale else []
    return LiveMarketDataOutput(
        category=category,  # type: ignore[arg-type]
        query=query,
        values=values,
        provenance=MarketDataProvenance(
            source_id=source.source_id,
            source_name=source.source_name,
            source_url=source.url,
            data_time=data_time,
            fetched_at=fetched_at,
            is_stale=is_stale,
            from_cache=from_cache,
            snapshot_hash=snapshot_hash,
            parser_version=PARSER_VERSION,
        ),
        warnings=warnings,
    )


def _required_text(record: dict[str, Any], field: str) -> str:
    value = str(record.get(field, "")).strip()
    if not value or value == "---":
        raise ChinaMoneyError("schema_error", f"字段 {field} 为空")
    return value


def _float_in_range(value: Any, field: str, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ChinaMoneyError("domain_validation_error", f"字段 {field} 不是合法数字") from error
    if not low <= number < high:
        raise ChinaMoneyError("domain_validation_error", f"字段 {field} 超出合理范围")
    return number


def _optional_float(value: Any) -> float | None:
    if value in {None, "", "---"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_pair(value: str | None) -> str:
    return (value or "").upper().replace("/", "").replace("-", "").replace("_", "").strip()


def _normalize_term(value: str | None) -> str:
    text = (value or "").upper().strip()
    if text in {"ON", "O/N", "隔夜"}:
        return "O/N"
    return text


def _is_stale(data_time: str, fetched_at: str, stale_after_hours: int) -> bool:
    data_dt = _parse_datetime(data_time)
    fetched_dt = _parse_datetime(fetched_at)
    if data_dt is None or fetched_dt is None:
        return True
    return (fetched_dt - data_dt).total_seconds() > stale_after_hours * 3600


def _parse_datetime(value: str) -> datetime | None:
    text = value.strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
