"""LangGraph 节点输出的 HTTP 序列化工具。"""

from __future__ import annotations

import json
from typing import Any


def summarize_analysis(analysis_json: str) -> dict[str, Any] | None:
    """把 analysis 节点的 AnalysisOutput JSON 压成前端报告卡需要的结构化字段。

    解析失败或为空时返回 None，前端回落到纯文本 report 渲染。
    """
    if not analysis_json:
        return None
    try:
        data = json.loads(analysis_json)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    return {
        "title": data.get("title", ""),
        "executive_summary": data.get("executive_summary", ""),
        "confidence": data.get("confidence", ""),
        "key_data_points": [
            {
                "metric": p.get("metric", ""),
                "value": p.get("value", ""),
                "source": p.get("source", ""),
            }
            for p in data.get("key_data_points", [])
            if isinstance(p, dict)
        ],
        "driving_factors": [
            {
                "factor": f.get("factor", ""),
                "direction": f.get("direction", ""),
                "description": f.get("description", ""),
                "evidence": f.get("evidence", ""),
            }
            for f in data.get("driving_factors", [])
            if isinstance(f, dict)
        ],
        "risks": [
            {
                "risk": r.get("risk", ""),
                "probability": r.get("probability", ""),
                "impact": r.get("impact", ""),
            }
            for r in data.get("risks", [])
            if isinstance(r, dict)
        ],
        "data_limitations": [str(x) for x in data.get("data_limitations", [])],
    }


def normalize_market(payload: Any) -> dict[str, Any]:
    """把中国货币网质押式回购成交行情 JSON 规整成行情条所需的紧凑结构。

    源字段：productCode（品种）/ latestRate（成交利率）/ weightedRate（加权）/
    bp（涨跌 bp，无数据时为 "---"）/ bpPositive（方向）/ date。
    """
    records = payload.get("records", []) if isinstance(payload, dict) else []
    items: list[dict[str, Any]] = []
    date = ""
    for record in records:
        if not isinstance(record, dict) or not record.get("productCode"):
            continue
        date = record.get("date", date) or date
        raw_bp = record.get("bp", "")
        bp = "" if raw_bp in ("---", None, "") else str(raw_bp)
        items.append(
            {
                "name": str(record.get("productCode", "")),
                "rate": str(record.get("latestRate", "")),
                "weighted": str(record.get("weightedRate", "")),
                "bp": bp,
                "dir": "up" if record.get("bpPositive") else "down",
            }
        )
    return {"date": date, "items": items}


def summarize_node_output(node_name: str, node_output: dict[str, Any]) -> dict[str, Any]:
    """把单个节点输出转成 JSON-safe 摘要。

    这个函数复用 CLI 的展示口径：Planner 展示意图、复杂度和子任务；
    Retrieval 展示文档数；Data 展示数据类别；Analysis 展示最终报告。
    """
    summary: dict[str, Any] = {"node": node_name}

    if node_name == "planner" and node_output.get("plan"):
        plan_payload = _model_to_dict(node_output["plan"])
        sub_tasks = [
            {
                "agent": task.get("agent", ""),
                "task_description": task.get("task_description", ""),
            }
            for task in plan_payload.get("sub_tasks", [])
        ]
        summary.update(
            {
                "intent": plan_payload.get("intent", ""),
                "complexity": plan_payload.get("complexity", ""),
                "sub_tasks": sub_tasks,
                "sub_task_count": len(sub_tasks),
                "plan": plan_payload,
            }
        )

    if node_name in ("retrieval", "refine_retrieval"):
        docs = node_output.get("retrieved_docs", [])
        summary["retrieved_doc_count"] = len(docs)
        summary["docs"] = _compact_docs(docs)
        if node_output.get("evidence_pack"):
            summary["evidence_pack"] = _compact_evidence_pack(node_output["evidence_pack"])

    if node_name == "data":
        data_results = node_output.get("data_results", {})
        summary["data_categories"] = list(data_results.keys()) if data_results else []

    if node_output.get("tool_errors"):
        summary["tool_errors"] = node_output["tool_errors"]

    if node_name in ("analysis", "quick_answer") and node_output.get("report"):
        summary["report"] = node_output["report"]

    return summary


def _compact_docs(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """检索来源的紧凑视图，供 Web 证据面板按 [Doc-N] 顺序展示。"""
    return [
        {
            "doc_id": doc.get("doc_id", ""),
            "title": doc.get("title", ""),
            "source": doc.get("source", ""),
            "publish_date": doc.get("publish_date", ""),
            "key_excerpt": doc.get("key_excerpt", ""),
            "relevance_score": doc.get("relevance_score"),
        }
        for doc in docs
    ]


def _compact_evidence_pack(pack: dict[str, Any]) -> dict[str, Any]:
    """Evidence Pack 的前端紧凑视图。"""
    return {
        "coverage": pack.get("coverage", ""),
        "gaps": [str(gap) for gap in pack.get("gaps", [])],
        "items": [
            {
                "evidence_id": item.get("evidence_id", ""),
                "doc_id": item.get("doc_id", ""),
                "title": item.get("title", ""),
                "source": item.get("source", ""),
                "publish_date": item.get("publish_date", ""),
                "excerpt": item.get("excerpt", ""),
                "support_type": item.get("support_type", ""),
                "matched_variant": item.get("matched_variant", ""),
            }
            for item in pack.get("items", [])
            if isinstance(item, dict)
        ],
    }


def _model_to_dict(value: Any) -> dict[str, Any]:
    """兼容 Pydantic 对象和普通 dict。"""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}
