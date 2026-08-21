"""测试 A2A 协议接入：Agent Card 与 JSON-RPC message/send。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.a2a import build_agent_card, extract_text
from src.api.app import create_api
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory
from tests.test_graph_phase2 import FakeLLM


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


def _planner_payload() -> dict:
    """概念题：走 quick_answer，不调工具，离线可跑。"""
    return {
        "intent": "解释概念",
        "complexity": "simple",
        "sub_tasks": [
            {"agent": "analysis", "task_description": "直接解释", "params": {}}
        ],
        "time_context": "2026-05",
        "key_entities": [],
    }


def test_agent_card_builder_shape():
    card = build_agent_card("http://example.test/")
    assert card["url"] == "http://example.test/a2a"
    assert card["preferredTransport"] == "JSONRPC"
    assert card["skills"]


def test_extract_text_joins_text_parts():
    message = {"parts": [{"kind": "text", "text": "你好"}, {"kind": "text", "text": "世界"}]}
    assert extract_text(message) == "你好\n世界"
    assert extract_text({"parts": []}) == ""


def test_agent_card_is_served():
    client = TestClient(create_api())
    response = client.get("/.well-known/agent-card.json")
    assert response.status_code == 200
    card = response.json()
    assert card["name"]
    assert card["url"].endswith("/a2a")
    assert any(skill["id"] == "financial-market-analysis" for skill in card["skills"])


def test_a2a_message_send_returns_completed_task():
    set_llm_factory(lambda **_: FakeLLM(_planner_payload()))
    client = TestClient(create_api())

    response = client.post(
        "/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": "m1",
                    "parts": [{"kind": "text", "text": "DR007是什么"}],
                }
            },
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "1"
    result = body["result"]
    assert result["kind"] == "task"
    assert result["status"]["state"] == "completed"
    assert result["artifacts"][0]["parts"][0]["text"]


def test_a2a_unknown_method_returns_error():
    client = TestClient(create_api())
    response = client.post(
        "/a2a",
        json={"jsonrpc": "2.0", "id": "2", "method": "tasks/cancel", "params": {}},
    )
    body = response.json()
    assert body["error"]["code"] == -32601


def test_a2a_missing_text_returns_error():
    client = TestClient(create_api())
    response = client.post(
        "/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "3",
            "method": "message/send",
            "params": {"message": {"role": "user", "parts": []}},
        },
    )
    body = response.json()
    assert body["error"]["code"] == -32602


def test_a2a_rejects_overlong_context_id():
    """外部 A2A contextId 同样会进入 Postgres thread_id，需在协议边界校验。"""
    client = TestClient(create_api())
    response = client.post(
        "/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "4",
            "method": "message/send",
            "params": {
                "contextId": "x" * 256,
                "message": {"role": "user", "parts": [{"kind": "text", "text": "DR007是什么"}]},
            },
        },
    )

    assert response.json()["error"]["code"] == -32602
