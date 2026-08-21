"""测试 arq 异步任务队列：worker 任务体、入队/幂等、状态映射、/jobs 端点。

全部离线：用 fake pool / fake Job 替身，不需要真实 Redis 或 worker 进程。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

# arq JobStatus 在 fetch_job 里用于判定；直接复用真枚举
from arq.jobs import JobStatus  # noqa: E402
from fastapi.testclient import TestClient

from src.api import jobs
from src.api.app import create_api
from src.api.jobs import enqueue_analysis, fetch_job, job_id_for, run_analysis_job
from src.graph.builder import create_app as create_graph_app
from src.graph.nodes import reset_runtime_dependencies, set_llm_factory
from tests.test_graph_phase2 import FakeLLM


@pytest.fixture(autouse=True)
def reset_dependencies():
    reset_runtime_dependencies()
    yield
    reset_runtime_dependencies()


# --- worker 任务体 ------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_analysis_job_completes_with_report():
    """worker 跑完整图，返回 completed + 序列化结果。"""
    set_llm_factory(lambda **_: FakeLLM(_planner_payload()))
    ctx = {"graph_app": create_graph_app(), "job_id": "job-1"}

    result = await run_analysis_job(ctx, {"query": "DR007是什么"})

    assert result["ok"] is True
    assert result["status"] == "completed"
    assert result["result"]["query"] == "DR007是什么"
    assert "report" in result["result"]


@pytest.mark.asyncio
async def test_run_analysis_job_reports_failure_structurally():
    """图执行抛错时 worker 不裸抛，返回 failed 结构而非崩溃。"""

    class _Boom:
        async def astream(self, *_a, **_k):
            raise RuntimeError("graph boom")
            yield  # pragma: no cover  —— 使其成为异步生成器

    result = await run_analysis_job({"graph_app": _Boom(), "job_id": "j"}, {"query": "x"})

    assert result["ok"] is False
    assert result["status"] == "failed"
    assert result["error"]["code"] == "INTERNAL_ERROR"
    assert "graph boom" not in str(result["error"])


# --- 入队 / 幂等 --------------------------------------------------------------


def test_job_id_for_is_deterministic_for_same_key():
    """同一 Idempotency-Key 派生同一 job_id；无 key 时随机。"""
    assert job_id_for("k1") == job_id_for("k1")
    assert job_id_for("k1") != job_id_for("k2")
    assert job_id_for("k1").startswith("idem-")
    assert job_id_for(None) != job_id_for(None)


@pytest.mark.asyncio
async def test_enqueue_deduplicates_on_same_idempotency_key():
    """相同 key 只真正入队一次，第二次返回同 job_id 且标记 deduplicated。"""
    pool = _FakePool()

    first = await enqueue_analysis(pool, {"query": "x"}, idempotency_key="k1")
    second = await enqueue_analysis(pool, {"query": "x"}, idempotency_key="k1")

    assert first["job_id"] == second["job_id"]
    assert first["deduplicated"] is False
    assert second["deduplicated"] is True
    assert len(pool.enqueued) == 1  # 只入队一次，不重复烧 token


@pytest.mark.asyncio
async def test_enqueue_distinct_keys_enqueue_separately():
    pool = _FakePool()
    a = await enqueue_analysis(pool, {"query": "x"}, idempotency_key="a")
    b = await enqueue_analysis(pool, {"query": "x"}, idempotency_key="b")
    assert a["job_id"] != b["job_id"]
    assert len(pool.enqueued) == 2


# --- 状态查询 -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_job_maps_completed_and_merges_result(monkeypatch):
    payload = {"ok": True, "status": "completed", "result": {"report": "r", "query": "q"}}
    monkeypatch.setattr(
        jobs, "Job", lambda *a, **k: _FakeJob(JobStatus.complete, success=True, result=payload)
    )

    out = await fetch_job(_FakePool(), "job-1")

    assert out["status"] == "completed"
    assert out["result"]["report"] == "r"


@pytest.mark.asyncio
async def test_fetch_job_in_progress_has_no_result(monkeypatch):
    monkeypatch.setattr(jobs, "Job", lambda *a, **k: _FakeJob(JobStatus.in_progress))
    out = await fetch_job(_FakePool(), "job-1")
    assert out["status"] == "in_progress"
    assert "result" not in out


# --- 端点 --------------------------------------------------------------------


def test_jobs_endpoints_return_503_without_redis():
    """未配置 REDIS_URL(无 arq pool)时，/jobs 端点返回 503。"""
    client = TestClient(create_api())  # 不进入 lifespan → arq_pool 保持 None
    assert client.post("/jobs", json={"query": "x"}).status_code == 503
    assert client.get("/jobs/abc").status_code == 503


def test_submit_job_enqueues_and_returns_job_id():
    client = TestClient(create_api())
    client.app.state.arq_pool = _FakePool()

    resp = client.post("/jobs", json={"query": "DR007是什么"})

    assert resp.status_code == 202
    body = resp.json()
    assert body["job_id"] and body["status"] == "queued"


def test_submit_job_honors_idempotency_key_header():
    client = TestClient(create_api())
    client.app.state.arq_pool = _FakePool()

    first = client.post("/jobs", json={"query": "x"}, headers={"Idempotency-Key": "k1"})
    second = client.post("/jobs", json={"query": "x"}, headers={"Idempotency-Key": "k1"})

    assert first.json()["job_id"] == second.json()["job_id"]
    assert second.json()["deduplicated"] is True


# --- 实时事件流 --------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter_job_events_relays_worker_events_until_terminal():
    """按 worker 发布顺序转发 node/token 事件，遇 done 即停。"""
    published = [
        {"event": "node", "data": {"node": "planner"}},
        {"event": "token", "data": {"delta": "你好"}},
        {"event": "done", "data": {"report": "r"}},
    ]
    pool = _FakeStreamPool(published)

    out = [e async for e in jobs.iter_job_events(pool, "job-1", block_seconds=1, max_seconds=5)]

    assert [e["event"] for e in out] == ["node", "token", "done"]


@pytest.mark.asyncio
async def test_iter_job_events_falls_back_to_status_when_buffer_empty(monkeypatch):
    """缓冲为空（连接晚于任务/事件已过期）时，查最终状态补一个终态事件。"""
    payload = {"ok": True, "status": "completed", "result": {"report": "r"}}
    monkeypatch.setattr(
        jobs, "Job", lambda *a, **k: _FakeJob(JobStatus.complete, success=True, result=payload)
    )
    pool = _FakeStreamPool([])  # 无实时事件

    out = [e async for e in jobs.iter_job_events(pool, "job-1", block_seconds=0, max_seconds=2)]

    assert out[-1]["event"] == "done"
    assert out[-1]["data"]["status"] == "completed"


def _planner_payload() -> dict:
    """概念题：走 quick_answer，不调工具，测试更轻。"""
    return {
        "intent": "解释概念",
        "complexity": "simple",
        "sub_tasks": [
            {"agent": "analysis", "task_description": "直接解释", "params": {}}
        ],
        "time_context": "2026-05",
        "key_entities": [],
    }


class _FakePool:
    """最小 arq pool 替身：按 _job_id 去重，模拟 enqueue_job 的 Optional[Job] 语义。"""

    def __init__(self):
        self.seen: set[str] = set()
        self.enqueued: list[str] = []

    async def enqueue_job(self, function, *args, _job_id=None, **kwargs):
        if _job_id in self.seen:
            return None  # 已存在 → 去重命中
        self.seen.add(_job_id)
        self.enqueued.append(_job_id)
        return SimpleNamespace(job_id=_job_id)


class _FakeStreamPool:
    """最小 pool 替身：blpop 从预置事件列表逐条弹出，空时返回 None（模拟阻塞超时）。"""

    def __init__(self, events: list[dict]):
        self._queue = [json.dumps(e) for e in events]

    async def blpop(self, keys, timeout=0):
        if self._queue:
            return (keys[0], self._queue.pop(0))
        return None


class _FakeJob:
    """最小 arq Job 替身：只实现 status/result_info。"""

    def __init__(self, status, *, success=True, result=None):
        self._status = status
        self._success = success
        self._result = result

    async def status(self):
        return self._status

    async def result_info(self):
        if self._result is None:
            return None
        return SimpleNamespace(success=self._success, result=self._result)
