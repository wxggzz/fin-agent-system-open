"""FastAPI 服务工厂。"""

from __future__ import annotations

import json
import re
import ssl
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import redis.asyncio as redis
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sse_starlette import EventSourceResponse

from src.api import jobs
from src.api.a2a import build_agent_card, handle_a2a_rpc
from src.api.execution import (
    build_checkpointer,
    build_response as _build_response,
    get_execution_snapshot,
    initial_state as _initial_state,
    merge_node_output as _merge_node_output,
    persist_execution_snapshot,
    reset_execution_snapshot_store,
    stream_graph_events,
    tool_router_scope as _tool_router_scope,
)
from src.api.readiness import build_readiness_report
from src.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    EvalReleaseCompareRequest,
    EvalReleaseReviewRequest,
    ResumeRequest,
)
from src.api.security import (
    FixedWindowRateLimiter,
    RedisFixedWindowRateLimiter,
    enforce_rate_limit,
    has_configured_keys,
    verify_api_key,
)
from src.api.serialization import normalize_market
from src.api.sessions import (
    InMemorySessionStore,
    ResolvedSession,
    SessionNotFoundError,
    build_session_store,
    resolve_anonymous_session,
    set_visitor_cookie,
    validate_session_id,
)
from src.config.llm import current_llm_usage, llm_budget_scope
from src.config.settings import settings
from src.eval.release_gate import (
    append_release_review,
    create_release_record,
    load_release_view,
    write_release_record,
)
from src.graph.builder import create_app as create_graph_app
from src.graph.nodes import get_execution_timeline, reset_default_tool_router, set_tool_router
from src.observability.metrics import record_http_request, render_prometheus
from src.observability.tracing import (
    configure_langsmith,
    configure_logging,
    get_logger,
    run_config,
)
from src.security.audit import SecurityAuditContext, hash_sensitive, security_audit_scope
from src.security.classifications import InstructionTrust
from src.security.context_firewall import firewall
from src.security.safe_error import safe_error_payload, safe_error_summary
from src.services.runtime_cache import configure_runtime_cache_redis

WEB_CHAT_PATH = Path(__file__).resolve().parents[2] / "web" / "chat.html"
WEB_OPS_PATH = Path(__file__).resolve().parents[2] / "web" / "ops.html"
_JOB_STREAM_BLOCK_SECONDS = 1    # /jobs/{id}/stream 阻塞读取事件的单次超时（秒）
_JOB_STREAM_MAX_SECONDS = 600.0  # SSE 跟随任务的最长时长，超时下发 error 收尾
_JOB_UNAVAILABLE = {"error": {"message": "异步任务不可用：未配置 REDIS_URL"}}
CHINAMONEY_PRR_URL = "https://www.chinamoney.org.cn/r/cms/www/chinamoney/data/currency/prr-md.json"
CHINAMONEY_ORR_URL = "https://www.chinamoney.org.cn/r/cms/www/chinamoney/data/currency/orr-md.json"


def _chinamoney_ssl_context() -> ssl.SSLContext:
    """中国货币网服务端启用了旧版 TLS 重协商，OpenSSL 3 默认禁用；放开它才能握手成功。"""
    context = ssl.create_default_context()
    context.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
    return context


_CHINAMONEY_SSL = _chinamoney_ssl_context()
_MARKET_TTL_SECONDS = 15.0
_market_cache: dict[str, tuple[float, Any]] = {}


async def _fetch_chinamoney_json(url: str, redis_client: Any | None = None) -> Any:
    """带 TTL 缓存地拉取中国货币网 JSON（避免每个前端请求都直打源站）。

    单机默认用进程内缓存；配置 Redis 后，各 API 副本共享短 TTL 缓存。
    """
    redis_key = _market_cache_key(url)
    if redis_client is not None:
        try:
            cached_bytes = await redis_client.get(redis_key)
            if cached_bytes:
                cached_text = (
                    cached_bytes.decode("utf-8")
                    if isinstance(cached_bytes, bytes)
                    else cached_bytes
                )
                return json.loads(cached_text)
        except Exception as error:
            get_logger().warning(
                "Redis 行情缓存读取失败，回退进程内缓存",
                extra={"error": safe_error_summary(error)},
            )

    now = time.monotonic()
    cached = _market_cache.get(url)
    if cached and now - cached[0] < _MARKET_TTL_SECONDS:
        return cached[1]
    full_url = f"{url}?t={int(time.time() * 1000)}"
    async with httpx.AsyncClient(timeout=8.0, verify=_CHINAMONEY_SSL) as client:
        response = await client.get(
            full_url,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.chinamoney.org.cn/"},
        )
        response.raise_for_status()
        data = response.json()
    _market_cache[url] = (now, data)
    if redis_client is not None:
        try:
            await redis_client.set(
                redis_key,
                json.dumps(data, ensure_ascii=False),
                ex=int(_MARKET_TTL_SECONDS),
            )
        except Exception as error:
            get_logger().warning(
                "Redis 行情缓存写入失败",
                extra={"error": safe_error_summary(error)},
            )
    return data


def _market_cache_key(url: str) -> str:
    digest = sha256(url.encode("utf-8")).hexdigest()[:24]
    return f"{settings.redis_key_prefix}:market:{digest}"


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动时按配置编译带记忆的图并管理 checkpointer 生命周期。

    优先级：Postgres → SQLite → 进程内 MemorySaver。Redis 用于多副本共享限流与短 TTL 缓存。
    """
    async with AsyncExitStack() as stack:
        redis_client = await _setup_redis(app)
        configure_runtime_cache_redis(redis_client)
        reset_default_tool_router()
        reset_execution_snapshot_store()
        checkpointer = await build_checkpointer(stack)
        app.state.session_store = await build_session_store(stack)
        app.state.graph_app = create_graph_app(checkpointer=checkpointer)
        app.state.arq_pool = await jobs.create_arq_pool()
        if app.state.arq_pool is not None:
            get_logger().info("异步任务队列已启用：/jobs 可用（arq）")
        try:
            yield
        finally:
            if app.state.arq_pool is not None:
                await app.state.arq_pool.aclose()
            if redis_client is not None:
                await redis_client.aclose()
            configure_runtime_cache_redis(None)
            reset_default_tool_router()
            reset_execution_snapshot_store()


async def _setup_redis(app: FastAPI) -> Any | None:
    """按配置创建 Redis 客户端，并在需要时替换为共享限流器。"""
    if not settings.redis_url:
        app.state.redis_client = None
        return None

    redis_client = redis.from_url(settings.redis_url, encoding="utf-8", decode_responses=False)
    app.state.redis_client = redis_client
    if settings.rate_limit_per_minute > 0:
        app.state.rate_limiter = RedisFixedWindowRateLimiter(
            redis_client,
            settings.rate_limit_per_minute,
            key_prefix=settings.redis_key_prefix,
            fail_open=settings.rate_limit_fail_open,
        )
    get_logger().info("Redis 已启用：共享限流与短 TTL 缓存可用")
    return redis_client


def _ensure_graph_app(app: FastAPI):
    """获取共享图实例；未经 lifespan(如 TestClient 未进入上下文)时懒初始化内存版兜底。"""
    if getattr(app.state, "graph_app", None) is None:
        app.state.graph_app = create_graph_app(checkpointer=MemorySaver())
    return app.state.graph_app


def _check_production_readiness() -> None:
    """启动期生产就绪自检。

    require_auth=True 时把安全配置从 opt-in 提升为强制：缺 API Key 直接拒绝启动
    （fail-fast，避免"忘了配鉴权就对外裸奔"）。对多副本部署下会出错、但当前静默放行
    的配置组合给出告警——这些问题单副本自测时不暴露，只在扩容后才炸。
    """
    logger = get_logger()

    if settings.require_auth and not has_configured_keys():
        raise RuntimeError(
            "REQUIRE_AUTH 已开启，但未配置 API_KEYS；拒绝以无鉴权方式启动。"
            "请设置 API_KEYS，或在受信内网显式关闭 REQUIRE_AUTH。"
        )

    if settings.require_auth and settings.rate_limit_per_minute <= 0:
        logger.warning(
            "REQUIRE_AUTH 已开启但未设置 RATE_LIMIT_PER_MINUTE：分析端点未做限流，"
            "单个客户端可无限调用（每次调用都产生 LLM 费用）"
        )

    if settings.rate_limit_per_minute > 0 and not settings.redis_url:
        logger.warning(
            "已配置 RATE_LIMIT_PER_MINUTE 但未配置 REDIS_URL：限流为进程内计数，"
            "多副本部署时不共享（实际上限≈单副本上限×副本数）"
        )

    if settings.require_auth and not (
        settings.checkpoint_postgres_url or settings.checkpoint_db
    ):
        logger.warning(
            "REQUIRE_AUTH 已开启但未配置持久化 checkpointer：对话记忆使用进程内 "
            "MemorySaver，重启即丢失、且多副本间同一会话读不到彼此历史"
        )


def create_api() -> FastAPI:
    """创建 HTTP API 应用。"""
    configure_logging()
    configure_langsmith()
    _check_production_readiness()
    api = FastAPI(title="金融研报多Agent分析系统 API", version="0.4.0", lifespan=_lifespan)
    api.state.redis_client = None
    api.state.arq_pool = None
    api.state.rate_limiter = FixedWindowRateLimiter(settings.rate_limit_per_minute)
    # TestClient 未进入 lifespan 时仍能安全地走服务端会话解析；仅用于当前进程。
    api.state.session_store = InMemorySessionStore()
    protected = [Depends(verify_api_key), Depends(enforce_rate_limit)]

    @api.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        """记录 HTTP 请求指标，供 /metrics 暴露给 Prometheus/OpenTelemetry Collector。"""
        start = time.perf_counter()
        status_code = 500
        context = SecurityAuditContext(
            request_id=uuid4().hex,
            path=request.url.path,
            client_id=hash_sensitive(request.client.host if request.client else "anonymous"),
            api_key_hash=hash_sensitive(request.headers.get(settings.api_key_header, "")),
        )
        try:
            with security_audit_scope(context):
                response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration = time.perf_counter() - start
            record_http_request(request.method, request.url.path, status_code, duration)

    @api.get("/", response_class=HTMLResponse)
    @api.get("/chat", response_class=HTMLResponse)
    async def chat() -> HTMLResponse:
        """返回问答式 Agent 工作台（同源，前端 fetch 流式消费 /analyze/stream）。

        `/` 与 `/chat` 同一页：左=会话导航，中=问答，右=节点时间线 + 证据来源。
        """
        return HTMLResponse(WEB_CHAT_PATH.read_text(encoding="utf-8"))

    @api.get("/ops", response_class=HTMLResponse)
    async def ops_console() -> HTMLResponse:
        """返回 EvalOps 与执行回放控制台；敏感制品仍通过受保护 API 获取。"""
        return HTMLResponse(WEB_OPS_PATH.read_text(encoding="utf-8"))

    @api.get("/ops/executions/{execution_id}", dependencies=protected)
    async def execution_console(execution_id: str) -> dict[str, Any]:
        """按 execution_id 返回脱敏快照与追加式工具事件，供内部排障回放。"""
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", execution_id):
            raise HTTPException(status_code=422, detail="execution_id 格式无效")
        snapshot = await get_execution_snapshot(execution_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="未找到执行快照或快照已过期")
        events = await get_execution_timeline(execution_id)
        return {
            "snapshot": snapshot.model_dump(mode="json"),
            "events": [
                {
                    "event_id": event.event_id,
                    "sequence": event.sequence,
                    "event_type": event.event_type,
                    "tool_name": event.tool_name,
                    "timestamp": event.timestamp,
                    "metadata": event.metadata,
                }
                for event in events
            ],
        }

    @api.post("/ops/eval/releases/compare", dependencies=protected)
    async def compare_eval_release(request: EvalReleaseCompareRequest) -> dict[str, Any]:
        """从制品根目录内两份 Agent Eval 报告创建不可覆盖的发布记录。"""
        try:
            root = _evalops_root()
            record = create_release_record(
                release_id=request.release_id,
                baseline_report_path=_resolve_evalops_report(root, request.baseline_report),
                candidate_report_path=_resolve_evalops_report(root, request.candidate_report),
            )
            write_release_record(record, root / "releases")
            return load_release_view(root / "releases", request.release_id).model_dump(mode="json")
        except FileExistsError:
            raise HTTPException(
                status_code=409, detail="release_id 已存在，发布记录不可覆盖"
            ) from None
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

    @api.get("/ops/eval/releases/{release_id}", dependencies=protected)
    async def get_eval_release(release_id: str) -> dict[str, Any]:
        """读取已有发布记录及人工复核事件。"""
        try:
            view = load_release_view(_evalops_root() / "releases", release_id)
            return view.model_dump(mode="json")
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from None

    @api.post("/ops/eval/releases/{release_id}/review", dependencies=protected)
    async def review_eval_release(
        release_id: str, request: EvalReleaseReviewRequest
    ) -> dict[str, Any]:
        """对待复核记录追加人工审批；关键阻断或证据不足不可被覆盖。"""
        try:
            return append_release_review(
                root=_evalops_root() / "releases",
                release_id=release_id,
                action=request.action,
                reviewer_id=request.reviewer_id,
                note=request.note,
            ).model_dump(mode="json")
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from None
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None

    @api.get("/market")
    async def market(request: Request) -> dict[str, Any]:
        """质押式 + 买断式回购成交行情（代理中国货币网，TTL 缓存 + 时间戳防缓存 + 避开跨域）。"""
        if settings.market_data_backend != "chinamoney":
            raise HTTPException(
                status_code=404,
                detail="外部市场数据 Provider 未启用；公开演示仅提供内存样例数据。",
            )
        sources = ((CHINAMONEY_PRR_URL, "质押式回购"), (CHINAMONEY_ORR_URL, "买断式回购"))
        groups: list[dict[str, Any]] = []
        for url, label in sources:
            try:
                group = normalize_market(
                    await _fetch_chinamoney_json(url, request.app.state.redis_client)
                )
                group["label"] = label
            except Exception as error:  # 单源失败不影响另一源，也不影响问答
                group = {
                    "label": label,
                    "date": "",
                    "items": [],
                    "error": safe_error_payload(error)["message"],
                }
            groups.append(group)
        return {"ok": any(g["items"] for g in groups), "groups": groups}

    @api.get("/health")
    async def health() -> dict[str, str]:
        """兼容旧健康检查；等价于进程存活探针。"""
        return {"status": "ok"}

    @api.get("/health/live")
    async def health_live() -> dict[str, str]:
        """存活探针：仅确认 API 进程能够响应，不检查下游依赖。"""
        return {"status": "ok"}

    @api.get("/health/ready")
    async def health_ready(request: Request) -> JSONResponse:
        """就绪探针：检查已启用的 LLM、ES、Redis、Postgres 与 worker。"""
        report = await build_readiness_report(request.app)
        status_code = 200 if report["status"] == "ready" else 503
        return JSONResponse(status_code=status_code, content=report)

    @api.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> PlainTextResponse:
        """Prometheus 文本指标；生产暴露时建议在网关层加访问控制。"""
        return PlainTextResponse(render_prometheus(), media_type="text/plain; version=0.0.4")

    @api.get("/.well-known/agent-card.json")
    async def agent_card(request: Request) -> dict[str, Any]:
        """A2A Agent Card：供其它 Agent 发现本系统的能力与技能。"""
        return build_agent_card(str(request.base_url))

    @api.post("/a2a", dependencies=protected)
    async def a2a_endpoint(request: Request) -> Any:
        """A2A JSON-RPC 入口（message/send → 跑分析图 → 返回 Task）。

        与 /analyze 同级保护：该入口同样会执行完整图（产生 LLM 费用），
        Agent Card 发现端点保持公开，执行端点跟随 opt-in 鉴权/限流。
        """
        payload = await request.json()

        async def run_analysis(query: str, context_id: str) -> str:
            config = run_config(
                context_id,
                run_name="fin-agent-a2a",
                tags=["a2a"],
                metadata={"query": query, "context_id": context_id},
            )
            graph_app = _ensure_graph_app(api)
            with llm_budget_scope():
                async with _tool_router_scope("direct"):
                    result = await graph_app.ainvoke(_initial_state(query), config=config)
            return result.get("report", "")

        return JSONResponse(await handle_a2a_rpc(payload, run_analysis))

    @api.post("/analyze", response_model=AnalyzeResponse, dependencies=protected)
    async def analyze(http_request: Request, response: Response, request: AnalyzeRequest) -> Any:
        """执行完整图并返回最终分析结果。

        图执行异常时不裸抛 500，统一记录日志并返回结构化错误，与 SSE 端对齐。
        """
        try:
            session = await _resolve_session(http_request, request)
        except SessionNotFoundError:
            return _session_not_found_response()
        set_visitor_cookie(response, session.visitor)
        graph_app = _ensure_graph_app(api)
        try:
            with llm_budget_scope():
                if request.require_approval:
                    result = await _ainvoke_graph(
                        graph_app, request, session.record.thread_id, session.record.session_id
                    )
                    pending = _pending_interrupt(result, session.record.session_id)
                    if pending is not None:
                        set_visitor_cookie(pending, session.visitor)
                        return pending
                    result["llm_usage"] = current_llm_usage()
                    await persist_execution_snapshot(result, [])
                    return _build_response(
                        request.query, result, session_id=session.record.session_id
                    )
                final_state = _initial_state(request.query)
                node_names: list[str] = []
                async for _node_name, node_output in _iter_graph_outputs(
                    graph_app, request, session.record.thread_id, session.record.session_id
                ):
                    node_names.append(_node_name)
                    _merge_node_output(final_state, node_output)
                final_state["llm_usage"] = current_llm_usage()
                await persist_execution_snapshot(final_state, node_names)
                return _build_response(
                    request.query, final_state, session_id=session.record.session_id
                )
        except Exception as error:
            get_logger().error(
                "一次性分析失败",
                extra={"error": safe_error_summary(error)},
            )
            error_response = JSONResponse(
                status_code=500, content={"error": safe_error_payload(error)}
            )
            set_visitor_cookie(error_response, session.visitor)
            return error_response

    @api.post("/resume", dependencies=protected)
    async def resume(http_request: Request, response: Response, request: ResumeRequest) -> Any:
        """提交人工审批决定，恢复暂停的图执行（HITL）。"""
        try:
            session = await resolve_anonymous_session(
                http_request,
                http_request.app.state.session_store,
                requested_session_id=validate_session_id(request.session_id),
                create_new=False,
            )
        except SessionNotFoundError:
            return _session_not_found_response()
        set_visitor_cookie(response, session.visitor)
        graph_app = _ensure_graph_app(api)
        config = run_config(
            session.record.thread_id,
            run_name="fin-agent-resume",
            tags=["api", "resume"],
            metadata={"session_id": session.record.session_id},
        )
        try:
            with llm_budget_scope():
                async with _tool_router_scope("direct"):
                    result = await graph_app.ainvoke(
                        Command(resume=request.decision),
                        config=config,
                    )
                result["llm_usage"] = current_llm_usage()
            pending = _pending_interrupt(result, session.record.session_id)
            if pending is not None:
                set_visitor_cookie(pending, session.visitor)
                return pending
            await persist_execution_snapshot(result, [])
            return _build_response(
                result.get("query", ""), result, session_id=session.record.session_id
            )
        except Exception as error:
            get_logger().error(
                "恢复执行失败",
                extra={"error": safe_error_summary(error)},
            )
            error_response = JSONResponse(
                status_code=500, content={"error": safe_error_payload(error)}
            )
            set_visitor_cookie(error_response, session.visitor)
            return error_response

    @api.post("/analyze/stream", dependencies=protected)
    async def analyze_stream(http_request: Request, request: AnalyzeRequest) -> Any:
        """逐节点流式返回图执行进度。"""
        try:
            session = await _resolve_session(http_request, request)
        except SessionNotFoundError:
            return _session_not_found_response()
        graph_app = _ensure_graph_app(api)

        async def event_generator() -> AsyncIterator[dict[str, str]]:
            try:
                async for event in stream_graph_events(
                    graph_app,
                    request.query,
                    session_id=session.record.thread_id,
                    transport=request.transport,
                    require_approval=request.require_approval,
                    run_name="fin-agent-analyze",
                    tags=["api", request.transport],
                ):
                    if event["event"] == "done":
                        event["data"]["session_id"] = session.record.session_id
                    yield _sse_event(event["event"], event["data"])
            except Exception as error:
                set_tool_router(None)
                yield _sse_event("error", safe_error_payload(error))

        stream_response = EventSourceResponse(event_generator())
        set_visitor_cookie(stream_response, session.visitor)
        return stream_response

    @api.post("/jobs", dependencies=protected)
    async def submit_job(request: AnalyzeRequest, http_request: Request) -> Any:
        """提交一次分析到后台队列，立即返回 job_id（不占用同步连接跑数十秒）。

        带 `Idempotency-Key` 头时对同一 key 幂等：客户端重试不会重复入队、重复烧 token。
        未配置 REDIS_URL（无队列）时返回 503。
        """
        pool = getattr(http_request.app.state, "arq_pool", None)
        if pool is None:
            return JSONResponse(status_code=503, content=_JOB_UNAVAILABLE)
        try:
            session = await _resolve_session(http_request, request)
        except SessionNotFoundError:
            return _session_not_found_response()
        payload = {
            "query": firewall.model_text(
                request.query, trust=InstructionTrust.UNTRUSTED_USER
            ).value,
            "session_id": session.record.session_id,
            "thread_id": session.record.thread_id,
            "transport": request.transport,
            "require_approval": request.require_approval,
        }
        raw_idempotency_key = http_request.headers.get("Idempotency-Key")
        scoped_idempotency_key = (
            f"{session.visitor_hash}:{raw_idempotency_key}" if raw_idempotency_key else None
        )
        result = await jobs.enqueue_analysis(pool, payload, idempotency_key=scoped_idempotency_key)
        result["session_id"] = session.record.session_id
        job_response = JSONResponse(status_code=202, content=result)
        set_visitor_cookie(job_response, session.visitor)
        return job_response

    @api.get("/jobs/{job_id}", dependencies=protected)
    async def get_job(job_id: str, http_request: Request) -> Any:
        """查询任务状态与结果（轮询）。"""
        pool = getattr(http_request.app.state, "arq_pool", None)
        if pool is None:
            return JSONResponse(status_code=503, content=_JOB_UNAVAILABLE)
        return JSONResponse(await jobs.fetch_job(pool, job_id))

    @api.get("/jobs/{job_id}/stream", dependencies=protected)
    async def stream_job(job_id: str, http_request: Request) -> Any:
        """SSE 跟随任务：转发 worker 发布的逐 token / node / timing / done 事件。

        与同步 `/analyze/stream` 同一套事件语义（worker 经 Redis 列表回传）；连接晚于任务
        且事件缓冲已过期时，回退查最终状态补一个终态事件。
        """
        pool = getattr(http_request.app.state, "arq_pool", None)
        if pool is None:
            return JSONResponse(status_code=503, content=_JOB_UNAVAILABLE)

        async def event_generator() -> AsyncIterator[dict[str, str]]:
            async for event in jobs.iter_job_events(
                pool,
                job_id,
                block_seconds=_JOB_STREAM_BLOCK_SECONDS,
                max_seconds=_JOB_STREAM_MAX_SECONDS,
            ):
                yield _sse_event(event.get("event", "message"), event.get("data", {}))

        return EventSourceResponse(event_generator())

    return api


async def _ainvoke_graph(
    graph_app: Any,
    request: AnalyzeRequest,
    thread_id: str,
    session_id: str,
) -> dict[str, Any]:
    """一次性执行图（HITL 路径用，便于检测 __interrupt__）。"""
    config = run_config(
        thread_id,
        run_name="fin-agent-analyze",
        tags=["api", request.transport],
        metadata={"query": request.query, "session_id": session_id},
    )
    async with _tool_router_scope(request.transport):
        return await graph_app.ainvoke(
            _initial_state(request.query, request.require_approval),
            config=config,
        )


def _pending_interrupt(result: dict[str, Any], session_id: str) -> JSONResponse | None:
    """若图在等待人工审批，返回 awaiting_approval 响应；否则 None。"""
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        return None
    return JSONResponse(
        status_code=200,
        content={
            "status": "awaiting_approval",
            "session_id": session_id,
            "interrupt": interrupts[0].value,
        },
    )


async def _iter_graph_outputs(
    graph_app: Any,
    request: AnalyzeRequest,
    thread_id: str,
    session_id: str,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """按节点产出 LangGraph 执行结果（带 thread_id 以支持跨轮记忆）。"""
    config = run_config(
        thread_id,
        run_name="fin-agent-analyze",
        tags=["api", request.transport],
        metadata={"query": request.query, "session_id": session_id},
    )
    async with _tool_router_scope(request.transport):
        async for event in graph_app.astream(_initial_state(request.query), config=config):
            for node_name, node_output in event.items():
                yield node_name, node_output


def _sse_event(event: str, data: dict[str, Any]) -> dict[str, str]:
    """构造 SSE 事件。"""
    return {
        "event": event,
        "data": json.dumps(firewall.user_output(data).value, ensure_ascii=False),
    }


async def _resolve_session(http_request: Request, request: AnalyzeRequest) -> ResolvedSession:
    """解析浏览器匿名访客，并把公开会话 ID 映射为内部图 thread_id。"""
    return await resolve_anonymous_session(
        http_request,
        http_request.app.state.session_store,
        requested_session_id=validate_session_id(request.session_id),
        create_new=request.new_session,
    )


def _session_not_found_response() -> JSONResponse:
    """统一拒绝无效/跨访客会话，避免通过状态码或信息探测会话是否存在。"""
    return JSONResponse(
        status_code=404,
        content={"error": {"code": "SESSION_NOT_FOUND", "message": "会话不存在或已失效。"}},
    )


def _evalops_root() -> Path:
    """返回 EvalOps 制品根目录；API 只允许读取该目录内的报告。"""
    root = Path(settings.evalops_artifact_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_evalops_report(root: Path, reference: str) -> Path:
    """解析制品根目录内相对 JSON 路径，拒绝路径穿越和任意文件读取。"""
    candidate = (root / reference).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("评测报告必须位于 EvalOps 制品根目录内") from error
    if candidate.suffix != ".json":
        raise ValueError("评测报告必须是 JSON 文件")
    if not candidate.is_file():
        raise FileNotFoundError(f"未找到评测报告：{reference}")
    return candidate
