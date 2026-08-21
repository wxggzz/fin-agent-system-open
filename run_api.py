"""FastAPI 服务启动入口。"""

from __future__ import annotations

import os
import sys

import uvicorn

from src.config.settings import settings

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _warn_if_exposed_without_auth(host: str) -> None:
    """绑定到非回环地址却未开启强制鉴权时给出醒目告警（不阻断，兼容受信内网部署）。"""
    if host not in _LOOPBACK_HOSTS and not settings.require_auth:
        print(
            f"警告：正在监听 {host}（对外可达）但 REQUIRE_AUTH 未开启：分析端点可能对公网开放。"
            "建议设置 REQUIRE_AUTH=true 且配置 API_KEYS。",
            file=sys.stderr,
        )


def main() -> None:
    """启动 API 服务。

    host/port 可用环境变量覆盖（容器内 API_HOST=0.0.0.0）。
    """
    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    _warn_if_exposed_without_auth(host)
    uvicorn.run(
        "src.api.app:create_api",
        factory=True,
        host=host,
        port=port,
    )


if __name__ == "__main__":
    main()
