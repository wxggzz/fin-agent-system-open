"""工具调用的能力边界、参数白名单和配额校验。"""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class PolicyViolation(ValueError):
    """调用越过工具策略边界时抛出。"""


class _ToolArguments(BaseModel):
    """工具参数的共同约束：未知字段一律拒绝。"""

    model_config = ConfigDict(extra="forbid")


class _SearchReportsArguments(_ToolArguments):
    query: str
    doc_type: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class _SearchByEntityArguments(_ToolArguments):
    entity_name: str
    entity_type: str = "auto"
    limit: int = Field(default=10, ge=1, le=20)


class _DocumentArguments(_ToolArguments):
    doc_id: str
    include_full_text: bool = False


class _InterestRateArguments(_ToolArguments):
    rate_type: str
    start_date: str | None = None
    end_date: str | None = None
    frequency: str = "daily"


class _BondYieldArguments(_ToolArguments):
    bond_type: str
    start_date: str | None = None
    end_date: str | None = None


class _MacroArguments(_ToolArguments):
    indicator: str
    periods: int = Field(default=12, ge=1, le=60)


class _FxArguments(_ToolArguments):
    currency_pair: str = "USD/CNY"


class _ShiborArguments(_ToolArguments):
    term: str | None = None


class _FixingRepoArguments(_ToolArguments):
    product_code: str | None = None


_TOOL_SCHEMAS: dict[str, type[_ToolArguments]] = {
    "search_reports": _SearchReportsArguments,
    "search_by_entity": _SearchByEntityArguments,
    "get_document": _DocumentArguments,
    "query_interest_rate": _InterestRateArguments,
    "query_bond_yield": _BondYieldArguments,
    "query_macro_data": _MacroArguments,
    "query_fx_central_parity": _FxArguments,
    "query_shibor": _ShiborArguments,
    "query_fixing_repo_rate": _FixingRepoArguments,
}


_TOOL_FIELDS: dict[str, frozenset[str]] = {
    "search_reports": frozenset({"query", "doc_type", "date_from", "date_to", "top_k"}),
    "search_by_entity": frozenset({"entity_name", "entity_type", "limit"}),
    "get_document": frozenset({"doc_id", "include_full_text"}),
    "query_interest_rate": frozenset({"rate_type", "start_date", "end_date", "frequency"}),
    "query_bond_yield": frozenset({"bond_type", "start_date", "end_date"}),
    "query_macro_data": frozenset({"indicator", "periods"}),
    "query_fx_central_parity": frozenset({"currency_pair"}),
    "query_shibor": frozenset({"term"}),
    "query_fixing_repo_rate": frozenset({"product_code"}),
}


def validate_tool_call(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """验证工具名、字段白名单、查询规模和日期范围，拒绝任意命令/SQL 型参数。"""
    allowed = _TOOL_FIELDS.get(tool_name)
    if allowed is None:
        raise PolicyViolation(f"不允许调用工具：{tool_name}")
    unknown = set(arguments) - allowed
    if unknown:
        raise PolicyViolation(f"工具参数不在白名单：{','.join(sorted(unknown))}")
    schema = _TOOL_SCHEMAS[tool_name]
    try:
        normalized = schema.model_validate(arguments).model_dump()
    except ValidationError as error:
        raise PolicyViolation("工具参数不符合 Pydantic Schema") from error
    _validate_text_fields(normalized)
    for size_field in ("top_k", "limit", "periods"):
        if size_field in normalized:
            value = normalized[size_field]
            upper = 60 if size_field == "periods" else 20
            if not isinstance(value, int) or not 1 <= value <= upper:
                raise PolicyViolation(f"{size_field} 必须是 1 到 {upper} 的整数")
    _validate_date_range(normalized)
    if "frequency" in normalized and normalized["frequency"] not in {"daily", "weekly", "monthly"}:
        raise PolicyViolation("frequency 仅支持 daily、weekly、monthly")
    return normalized


def get_tool_input_schema(tool_name: str) -> type[BaseModel] | None:
    """返回已注册工具的输入 Schema，供统一 Tool Runtime 声明和预校验使用。"""
    return _TOOL_SCHEMAS.get(tool_name)


def _validate_text_fields(arguments: dict[str, Any]) -> None:
    for key in (
        "query",
        "entity_name",
        "doc_id",
        "rate_type",
        "bond_type",
        "indicator",
        "currency_pair",
        "term",
        "product_code",
        "doc_type",
        "entity_type",
    ):
        if key not in arguments:
            continue
        value = arguments[key]
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise PolicyViolation(f"{key} 必须是长度不超过 500 的非空字符串")


def _validate_date_range(arguments: dict[str, Any]) -> None:
    start = _parse_date(arguments.get("start_date"))
    end = _parse_date(arguments.get("end_date"))
    if start and end:
        if start > end:
            raise PolicyViolation("start_date 不能晚于 end_date")
        if (end - start).days > 3660:
            raise PolicyViolation("查询时间范围不能超过 10 年")


def _parse_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise PolicyViolation("日期必须使用 YYYY-MM-DD 格式")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise PolicyViolation("日期必须使用 YYYY-MM-DD 格式") from error
