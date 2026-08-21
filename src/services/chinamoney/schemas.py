"""中国货币网金融数据产品化 schema。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChinaMoneyError(Exception):
    """中国货币网数据链路的结构化异常。"""

    def __init__(self, error_type: str, message: str, recoverable: bool = True):
        super().__init__(message)
        self.error_type = error_type
        self.recoverable = recoverable


class SourceDefinition(BaseModel):
    """单个中国货币网数据源定义。"""

    source_id: str
    source_name: str
    url: str
    category: Literal["fx_central_parity", "shibor", "fixing_repo_rate"]
    expected_update_time: str
    parser: str
    cache_ttl_seconds: int = 1800
    stale_after_hours: int = 96


class MarketDataProvenance(BaseModel):
    """市场数据来源与快照信息。"""

    source_id: str
    source_name: str
    source_url: str
    data_time: str
    fetched_at: str
    is_stale: bool
    from_cache: bool
    snapshot_hash: str
    parser_version: str


class LiveMarketDataOutput(BaseModel):
    """中国货币网实时/准实时市场数据输出。"""

    category: Literal["fx_central_parity", "shibor", "fixing_repo_rate"]
    query: str
    values: list[dict[str, Any]]
    provenance: MarketDataProvenance
    warnings: list[str] = Field(default_factory=list)
