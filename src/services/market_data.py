"""内存版金融市场数据服务"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

from src.models.schemas import InterestRateOutput, InterestRatePoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKET_DATA_PATH = PROJECT_ROOT / "data" / "market" / "market_data.json"


class MarketDataStore(Protocol):
    """市场数据服务接口，后续数据库实现需要保持同形。"""

    async def query_interest_rate(
        self,
        rate_type: str,
        start_date: str | None = None,
        end_date: str | None = None,
        frequency: str = "daily",
    ) -> InterestRateOutput:
        """查询银行间市场利率。"""

    async def query_bond_yield(
        self,
        bond_type: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """查询债券收益率。"""

    async def query_macro_data(self, indicator: str, periods: int = 12) -> dict[str, Any]:
        """查询宏观指标。"""


class InMemoryMarketDataStore:
    """基于 JSON 样例数据的市场数据实现。"""

    def __init__(self, data_path: Path | None = None):
        self.data_path = data_path or DEFAULT_MARKET_DATA_PATH
        self.data = self._load_data(self.data_path)

    async def query_interest_rate(
        self,
        rate_type: str,
        start_date: str | None = None,
        end_date: str | None = None,
        frequency: str = "daily",
    ) -> InterestRateOutput:
        """查询银行间利率并计算基础统计。"""
        normalized = rate_type.upper()
        if frequency not in {"daily", "weekly", "monthly"}:
            raise ValueError("frequency 必须是 daily、weekly 或 monthly")

        rows = self.data["interest_rates"].get(normalized)
        if rows is None:
            raise ValueError(f"未知利率类型: {rate_type}")

        selected = _filter_by_date(rows, start_date, end_date)
        if frequency != "daily":
            selected = _resample(selected, frequency)

        points = _with_change(selected, value_key="rate_value")
        values = [point.rate_value for point in points]
        trend = _judge_trend(values)
        period = _format_period(points, start_date, end_date)

        return InterestRateOutput(
            rate_type=normalized,
            period=period,
            latest_value=values[-1] if values else None,
            period_high=max(values) if values else None,
            period_low=min(values) if values else None,
            trend=trend,
            data=points,
        )

    async def query_bond_yield(
        self,
        bond_type: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """查询债券收益率时间序列。"""
        normalized = bond_type.upper()
        rows = self.data["bond_yields"].get(normalized)
        if rows is None:
            raise ValueError(f"未知债券类型: {bond_type}")

        selected = _filter_by_date(rows, start_date, end_date)
        return {
            "bond_type": normalized,
            "period": _format_raw_period(selected, start_date, end_date),
            "data": selected,
        }

    async def query_macro_data(self, indicator: str, periods: int = 12) -> dict[str, Any]:
        """查询最近若干期宏观指标。"""
        normalized = indicator.upper()
        if periods < 1 or periods > 60:
            raise ValueError("periods 必须在 1 到 60 之间")

        rows = self.data["macro_indicators"].get(normalized)
        if rows is None:
            raise ValueError(f"未知宏观指标: {indicator}")

        return {
            "indicator": normalized,
            "data": rows[:periods],
        }

    @staticmethod
    def _load_data(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)


def _filter_by_date(
    rows: list[dict[str, Any]],
    start_date: str | None,
    end_date: str | None,
) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if (not start_date or row["trade_date"] >= start_date)
        and (not end_date or row["trade_date"] <= end_date)
    ]
    return sorted(selected, key=lambda row: row["trade_date"])


def _resample(rows: list[dict[str, Any]], frequency: str) -> list[dict[str, Any]]:
    """样例阶段用简单分组均值模拟周频和月频。"""
    if frequency == "weekly":
        chunk_size = 5
    else:
        chunk_size = max(len(rows), 1)

    sampled: list[dict[str, Any]] = []
    for index in range(0, len(rows), chunk_size):
        chunk = rows[index : index + chunk_size]
        if not chunk:
            continue
        sampled.append(
            {
                "trade_date": chunk[-1]["trade_date"],
                "rate_value": round(mean(row["rate_value"] for row in chunk), 4),
            }
        )
    return sampled


def _with_change(rows: list[dict[str, Any]], value_key: str) -> list[InterestRatePoint]:
    points: list[InterestRatePoint] = []
    previous: float | None = None
    for row in rows:
        value = float(row[value_key])
        change = round(value - previous, 4) if previous is not None else None
        points.append(
            InterestRatePoint(
                trade_date=row["trade_date"],
                rate_value=value,
                change=change,
            )
        )
        previous = value
    return points


def _judge_trend(values: list[float]) -> str:
    if len(values) < 2:
        return "数据不足"

    change = values[-1] - values[0]
    amplitude = max(values) - min(values)
    if abs(change) < 0.03 and amplitude < 0.12:
        return "平稳"
    if change <= -0.08:
        return "下行"
    if change >= 0.08:
        return "上行"
    return "震荡"


def _format_period(
    points: list[InterestRatePoint],
    start_date: str | None,
    end_date: str | None,
) -> str:
    if points:
        return f"{points[0].trade_date} ~ {points[-1].trade_date}"
    return f"{start_date or '无起始日期'} ~ {end_date or '无截止日期'}"


def _format_raw_period(
    rows: list[dict[str, Any]],
    start_date: str | None,
    end_date: str | None,
) -> str:
    if rows:
        return f"{rows[0]['trade_date']} ~ {rows[-1]['trade_date']}"
    return f"{start_date or '无起始日期'} ~ {end_date or '无截止日期'}"
