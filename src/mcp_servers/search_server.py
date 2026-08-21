"""金融检索 MCP Server — 服务层的薄包装"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.mcp_servers.common.errors import tool_error_json
from src.security.context_firewall import firewall
from src.services.retrieval import build_retriever

mcp = FastMCP(
    "finance-search-server",
    instructions="金融文档检索服务，提供样例研报库的可配置检索能力。",
)
retriever = build_retriever()


def _secure_result(tool_name: str, payload: Any) -> str:
    """MCP Server 被外部调用时也执行输出扫描，而不只依赖 Router。"""
    return json.dumps(firewall.tool_output(tool_name, payload).value, ensure_ascii=False)


@mcp.tool()
async def search_reports(
    query: str,
    top_k: int = 5,
    doc_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> str:
    """搜索金融研报、政策文件和知识片段。"""
    try:
        arguments = firewall.tool_input(
            "search_reports",
            {
                "query": query,
                "top_k": top_k,
                "doc_type": doc_type,
                "date_from": date_from,
                "date_to": date_to,
            },
        ).value
        output = await retriever.search(
            query=arguments["query"],
            filters={
                "doc_type": arguments["doc_type"],
                "date_from": arguments["date_from"],
                "date_to": arguments["date_to"],
            },
            top_k=arguments["top_k"],
        )
        return _secure_result("search_reports", output.model_dump())
    except Exception as error:
        return tool_error_json("search_reports", error)


@mcp.tool()
async def search_by_entity(
    entity_name: str,
    entity_type: str = "auto",
    limit: int = 10,
) -> str:
    """按金融实体精确检索样例文档。"""
    try:
        arguments = firewall.tool_input(
            "search_by_entity",
            {"entity_name": entity_name, "entity_type": entity_type, "limit": limit},
        ).value
        output = await retriever.search_by_entity(
            entity_name=arguments["entity_name"],
            entity_type=arguments["entity_type"],
            limit=arguments["limit"],
        )
        return _secure_result("search_by_entity", output.model_dump())
    except Exception as error:
        return tool_error_json("search_by_entity", error)


@mcp.tool()
async def get_document(doc_id: str, include_full_text: bool = False) -> str:
    """按文档 ID 获取单篇文档。"""
    try:
        arguments = firewall.tool_input(
            "get_document",
            {"doc_id": doc_id, "include_full_text": include_full_text},
        ).value
        output: dict[str, Any] = await retriever.get_document(
            doc_id=arguments["doc_id"],
            include_full_text=arguments["include_full_text"],
        )
        return _secure_result("get_document", output)
    except Exception as error:
        return tool_error_json("get_document", error)


if __name__ == "__main__":
    mcp.run(transport="stdio")
