"""应用配置 — 从 .env 文件加载"""

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """项目全局配置，自动读取 .env 文件"""

    # LLM
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    # 按节点分级模型（留空回落 llm_model）：planner 是短结构化任务可用快模型
    # （如 qwen-turbo），analysis 要报告质量用平衡模型（如 qwen-plus）。
    planner_model: str = ""
    analysis_model: str = ""
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_fallback_models: str = ""  # 逗号分隔；主模型失败时按顺序尝试
    llm_request_token_budget: int = 0  # 单请求 token 预算；0=不限制
    llm_prompt_price_per_1k: float = 0.0  # 估算价，仅用于成本报表
    llm_completion_price_per_1k: float = 0.0
    # 并发背压与熔断：限制进程内在途 LLM 调用数；上游连续失败达阈值即快速失败
    llm_max_concurrency: int = 8            # 同时在途的 LLM 调用上限；<=0=不限
    llm_circuit_fail_threshold: int = 0     # 连续失败达该数即打开熔断；0=关闭熔断
    llm_circuit_reset_seconds: float = 30.0  # 熔断打开后的冷却时长，之后半开放行一次探测

    # Embedding
    embedding_provider: Literal["dashscope", "bge-m3", "hashing"] = "dashscope"
    embedding_model: str = "text-embedding-v3"
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    bge_m3_model: str = "BAAI/bge-m3"  # 自托管 BGE-M3（provider=bge-m3 时用）

    # Reranker
    reranker_model: str = "gte-rerank-v2"
    reranker_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )

    # Retrieval
    retriever_backend: Literal["bm25", "dense", "hybrid", "rerank", "es", "milvus"] = "bm25"
    reports_path: str = ""  # 检索语料路径；留空用样例，填路径用 PDF 导入的语料
    # 有界补召回：诊断信号可用于观测，但只有候选不足或关键证据类型缺失才允许触发。
    refine_min_document_count: int = Field(default=2, ge=1, le=20)
    refine_min_average_relevance: float = Field(default=0.55, ge=0, le=1)
    refine_min_source_diversity: int = Field(default=2, ge=1, le=20)
    refine_max_queries: int = Field(default=2, ge=1, le=5)
    refine_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    refine_min_added_docs: int = Field(default=1, ge=1, le=20)
    # off 不进入门控；shadow 只记录决策不发检索请求；execute 才执行补召回。
    refine_mode: Literal["off", "shadow", "execute"] = "shadow"

    # Market data
    market_data_backend: Literal["memory", "chinamoney"] = "memory"
    chinamoney_timeout_seconds: float = 5.0
    chinamoney_max_retries: int = 2
    chinamoney_snapshot_dir: str = "data/cache/chinamoney"
    chinamoney_live_test: bool = False

    # Elasticsearch 检索后端（backend="es" 时用）
    es_url: str = "http://localhost:9200"
    es_index: str = "fin-reports"
    es_mode: Literal["bm25", "knn", "hybrid"] = "bm25"  # 词法 / 向量 / 混合

    # Milvus 向量检索后端（backend="milvus" 时用；本地文件=Milvus Lite，或服务 URI）
    milvus_uri: str = "data/milvus_lite.db"
    milvus_collection: str = "fin_reports"

    # 可观测性
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # 上下文防火墙：生产环境必须提供独立 HMAC 密钥，避免稳定标识可被离线撞库。
    app_environment: Literal["development", "test", "production"] = "development"
    security_hmac_key: str = "development-only-security-hmac-key"
    security_max_untrusted_chars: int = Field(default=6000, ge=256, le=50000)
    langsmith_content_mode: Literal["off", "metadata", "full"] = "metadata"

    # 对话记忆 — 默认进程内；填 checkpoint_db 用 SQLite；填 checkpoint_postgres_url 用 Postgres
    checkpoint_db: str = ""
    checkpoint_postgres_url: str = ""
    checkpoint_postgres_pool_min_size: int = Field(default=1, ge=1)
    checkpoint_postgres_pool_max_size: int = Field(default=8, ge=1)
    checkpoint_postgres_connect_timeout_seconds: float = Field(default=15.0, gt=0)

    # 匿名访客会话：Cookie 只存签名访客标识，会话表映射到内部 LangGraph thread_id。
    anonymous_cookie_name: str = "fin_agent_visitor"
    anonymous_cookie_secret: str = ""
    anonymous_cookie_max_age_seconds: int = Field(default=2592000, ge=3600, le=31536000)
    anonymous_cookie_secure: bool = False
    anonymous_session_ttl_seconds: int = Field(default=2592000, ge=3600, le=31536000)

    # Redis — 多副本共享限流 / 短 TTL 缓存；留空则使用进程内实现
    redis_url: str = ""
    redis_key_prefix: str = "fin-agent-system"
    # 运行时语义缓存：离线评测仍使用 data/cache JSON 快照，线上查询向量/重排分数走 L1 + Redis。
    runtime_cache_backend: Literal["auto", "memory", "redis"] = "auto"
    runtime_cache_key_version: str = "v1"
    runtime_cache_l1_ttl_seconds: float = Field(default=60.0, gt=0, le=3600)
    runtime_cache_l1_max_entries: int = Field(default=2048, ge=32, le=100000)
    embedding_cache_ttl_seconds: int = Field(default=86400, ge=60, le=2592000)
    rerank_cache_ttl_seconds: int = Field(default=21600, ge=60, le=2592000)
    retrieval_cache_ttl_seconds: int = Field(default=300, ge=10, le=86400)
    retrieval_cache_data_version: str = "v1"

    # Tool Runtime Harness：留空使用进程内追加式账本；填 SQLite 路径可在本地复跑执行时间线。
    tool_runtime_event_db: str = ""
    tool_runtime_max_output_bytes: int = Field(default=262144, ge=1024, le=10485760)

    # EvalOps 发布闸门：只允许 API 从该根目录读取已归档的 Agent Eval 报告，防止路径穿越。
    evalops_artifact_root: str = "artifacts/evalops"

    # 异步任务队列（arq，复用 REDIS_URL）：/jobs 把耗时整图分析提交到后台 worker
    job_result_ttl_seconds: int = 3600   # 任务结果在 Redis 保留时长（也是幂等去重窗口）
    job_worker_concurrency: int = 4      # 单 worker 进程内并发任务数
    worker_heartbeat_seconds: int = 10   # worker 写入 Redis 心跳的间隔
    require_worker_heartbeat: bool = False  # /health/ready 是否必须检测到 worker 心跳

    # 成本治理二期：按 Key 的日/月账本 + 预算 + 超预算降级（复用 REDIS_URL 做跨副本账本）
    cost_daily_token_budget: int = 0      # 每 Key 每日 token 上限；0=不限
    cost_monthly_token_budget: int = 0    # 每 Key 每月 token 上限；0=不限
    cost_daily_cost_budget: float = 0.0   # 每 Key 每日成本上限（货币，用 LLM_*_PRICE 估算）；0=不限
    cost_over_budget_action: Literal["off", "reject", "degrade"] = "off"
    cost_degrade_mode: Literal["quick_answer", "small_model"] = "quick_answer"
    cost_degrade_model: str = ""          # small_model 降级时使用的小模型（留空回落 llm_model）

    # LangSmith 链路追踪 — 开启后图执行上报到 LangSmith dashboard
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "fin-agent-system"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # API 安全（均为 opt-in，默认关闭=开放）
    # require_auth=True 时把鉴权从 opt-in 提升为强制：启动时缺 api_keys 直接拒绝启动，
    # 并对多副本下会出错的配置组合（限流不共享、记忆不持久）告警。生产建议开启。
    require_auth: bool = False
    api_keys: str = ""               # 逗号分隔的合法 API Key；留空=鉴权关闭
    api_key_header: str = "X-API-Key"
    rate_limit_per_minute: int = 0   # 每分钟每客户端请求上限；0=限流关闭
    rate_limit_fail_open: bool = True  # Redis 限流异常时是否放行，保证可用性优先

    @model_validator(mode="after")
    def validate_checkpoint_pool_size(self) -> "Settings":
        """避免连接池最小连接数大于最大连接数，启动前即暴露配置错误。"""
        if self.checkpoint_postgres_pool_min_size > self.checkpoint_postgres_pool_max_size:
            raise ValueError("CHECKPOINT_POSTGRES_POOL_MIN_SIZE 不能大于最大连接数")
        if self.runtime_cache_backend == "redis" and not self.redis_url:
            raise ValueError("RUNTIME_CACHE_BACKEND=redis 时必须配置 REDIS_URL")
        if self.app_environment == "production":
            if self.security_hmac_key == "development-only-security-hmac-key":
                raise ValueError("生产环境必须配置 SECURITY_HMAC_KEY")
            if not self.anonymous_cookie_secret:
                raise ValueError("生产环境必须配置 ANONYMOUS_COOKIE_SECRET")
            if self.langsmith_content_mode == "full":
                raise ValueError("生产环境禁止 LANGSMITH_CONTENT_MODE=full")
        return self

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
