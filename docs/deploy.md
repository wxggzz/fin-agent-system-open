# 部署：Docker + 容器化

把 API 服务容器化,一条命令起一个**可部署、对话记忆持久化**的服务。

## 前置

- 已装 Docker（含 `docker compose`）。
- 仓库根目录有 `.env`（至少包含 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，参考 `.env.example`）。

## 一键启动（推荐）

```bash
docker compose up --build
```

启动后浏览器打开 `http://127.0.0.1:8000/` 即是 Web 演示页;`http://127.0.0.1:8000/health` 健康检查。

探针分为两类：`/health/live` 只确认 API 进程存活；`/health/ready` 会检查当前已启用的
LLM 配置、ES、Redis、Postgres 和 worker 心跳，依赖失败时返回 HTTP `503`。测试环境的完整验收步骤见
[`test-environment-report.md`](test-environment-report.md)。

compose 已配置:

- 端口映射 `8000:8000`;
- 从 `.env` 注入 LLM 密钥;
- 容器内 `API_HOST=0.0.0.0`、`LOG_FORMAT=json`;
- **对话记忆持久化**:`CHECKPOINT_DB=/data/checkpoints.db`,挂到命名卷 `fin-checkpoints`,
  **容器重建/重启都不丢历史**。

停止并保留数据卷:`docker compose down`;连数据一起删:`docker compose down -v`。

## 可选：Postgres + Redis 生产状态层

单机演示默认使用 SQLite checkpoint + 进程内限流/缓存。多副本部署时要把状态放到共享基础设施：

- **Postgres checkpointer**：多个 API 副本共享 LangGraph 对话状态、HITL interrupt/resume 状态。每个
  API/worker 进程使用独立 `AsyncConnectionPool`，首次启动通过 PostgreSQL advisory lock 串行执行
  LangGraph schema migration，避免扩容时多副本抢建表。
- **Redis**：多个 API 副本共享限流计数；启用经授权的外部市场数据 Provider 后，短 TTL 行情缓存也可跨副本复用。

本地可用 compose 的 `prod` profile 起一套演示环境：

```bash
CHECKPOINT_POSTGRES_URL=postgresql://fin_agent:fin_agent@postgres:5432/fin_agent \
REDIS_URL=redis://redis:6379/0 \
docker compose --profile prod up --build
```

也可以写进 `.env`：

```bash
CHECKPOINT_POSTGRES_URL=postgresql://fin_agent:fin_agent@postgres:5432/fin_agent
REDIS_URL=redis://redis:6379/0
RATE_LIMIT_PER_MINUTE=60
```

配置优先级：

1. `CHECKPOINT_POSTGRES_URL` 非空：使用 Postgres（生产推荐）。
2. 否则 `CHECKPOINT_DB` 非空：使用 SQLite（单机/演示）。
3. 都为空：使用进程内 `MemorySaver`（重启丢历史）。

Redis 为空时，限流与行情缓存自动回落到进程内实现；设置 `REDIS_URL` 后自动启用共享实现。
`RATE_LIMIT_FAIL_OPEN=true` 表示 Redis 短暂不可用时放行请求，避免限流系统拖垮主服务。

连接池按**每个 API/worker 进程**计算：`副本数 × CHECKPOINT_POSTGRES_POOL_MAX_SIZE` 必须小于
Postgres 可用连接数，并为运维连接、迁移与其他业务预留余量。小型测试环境可从 `1/8` 起步，压测后再调整，
不要把连接池上限直接等同于 HTTP 并发或 LLM 并发。

## 可选：Prometheus + Grafana 可观测栈

```bash
docker compose --profile obs up --build
```

- Prometheus：`http://127.0.0.1:9090`，配置文件 `deploy/prometheus.yml`。
- 告警规则：`deploy/alert-rules.yml`，覆盖 5xx、analysis P95、planner error、LLM error/fallback。
- Grafana：`http://127.0.0.1:3000`，默认账号 `admin/admin`。
- Dashboard：登录 Grafana 后导入 `deploy/grafana-dashboard.json`，选择 Prometheus 数据源。

本地可以同时启用生产状态层与可观测栈：

```bash
CHECKPOINT_POSTGRES_URL=postgresql://fin_agent:fin_agent@postgres:5432/fin_agent \
REDIS_URL=redis://redis:6379/0 \
docker compose --profile prod --profile obs up --build
```

## 仅用 Dockerfile（不带 compose）

```bash
docker build -t fin-agent .
docker run --rm -p 8000:8000 --env-file .env \
  -v fin-checkpoints:/data \
  fin-agent
```

## 关键环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `API_HOST` | `127.0.0.1`（容器内 `0.0.0.0`） | 监听地址 |
| `API_PORT` | `8000` | 监听端口 |
| `CHECKPOINT_DB` | 空（进程内 MemorySaver） | 填路径即用 SQLite 持久化对话记忆 |
| `CHECKPOINT_POSTGRES_URL` | 空 | 填 Postgres DSN 即用 Postgres checkpointer；优先级高于 `CHECKPOINT_DB` |
| `CHECKPOINT_POSTGRES_POOL_MIN_SIZE` | `1` | 单个 API/worker 进程的 checkpoint 连接池最小连接数 |
| `CHECKPOINT_POSTGRES_POOL_MAX_SIZE` | `8` | 单个 API/worker 进程的 checkpoint 连接池最大连接数 |
| `CHECKPOINT_POSTGRES_CONNECT_TIMEOUT_SECONDS` | `15` | 启动时等待 Postgres 连接池就绪的最长秒数 |
| `REDIS_URL` | 空 | 填 Redis URL 即启用跨副本限流与短 TTL 行情缓存 |
| `REDIS_KEY_PREFIX` | `fin-agent-system` | Redis key 前缀，便于多环境隔离 |
| `WORKER_HEARTBEAT_SECONDS` | `10` | arq worker 写入 Redis 心跳的间隔 |
| `REQUIRE_WORKER_HEARTBEAT` | `false` | 设为 true 后，`/health/ready` 必须检测到 worker 才返回 200 |
| `MARKET_DATA_BACKEND` | `memory` | 市场数据后端；公开版默认 `memory`，外部 Provider 仅限部署方在完成授权与合规确认后显式启用 |
| `CHINAMONEY_TIMEOUT_SECONDS` | `5` | 可选外部市场数据 Provider 链路的单次请求超时 |
| `CHINAMONEY_MAX_RETRIES` | `2` | 可选外部市场数据 Provider 链路重试次数 |
| `CHINAMONEY_SNAPSHOT_DIR` | `data/cache/chinamoney` | 最近成功快照目录；公开仓库不包含该目录中的 Provider 原始响应 |
| `LLM_TIMEOUT_SECONDS` | `60` | 单次模型调用超时时间 |
| `LLM_MAX_RETRIES` | `2` | ChatOpenAI 客户端内部重试次数 |
| `LLM_FALLBACK_MODELS` | 空 | 逗号分隔备用模型；主模型失败后按顺序尝试，并写入 `/metrics` |
| `LLM_REQUEST_TOKEN_BUDGET` | `0` | 单请求 token 预算；0 表示不限制，超预算会阻断后续模型调用 |
| `LLM_PROMPT_PRICE_PER_1K` | `0` | prompt token 千 token 价格，用于估算成本 |
| `LLM_COMPLETION_PRICE_PER_1K` | `0` | completion token 千 token 价格，用于估算成本 |
| `LOG_FORMAT` | `text`（容器内 `json`） | 日志格式 |
| `LLM_API_KEY` 等 | — | 见 `.env.example` |

## 可选：Elasticsearch 生产检索后端

项目运行默认使用真实 ES 检索（`RETRIEVER_BACKEND=es`）。Python 代码里的无配置兜底仍保留
内存版 BM25，目的是让 CI、离线单测和临时脚本在没有 ES 服务时仍可运行。
`ElasticsearchRetriever` 同形于 `Retriever` Protocol，图/MCP/评测主流程零改动即可切换。

```bash
# 1) 起服务栈（默认包含 ES）
docker compose up --build

# 2) 把样例语料建索引到 ES
uv run python -m src.services.es_retriever

# 3) API/worker 默认已走 ES；如需临时离线回退，再显式设置 RETRIEVER_BACKEND=bm25
```

三种模式（`ES_MODE`）：`bm25`（`multi_match` 词法，默认）/ `knn`（query 向量化后做 ES kNN
向量检索）/ `hybrid`（同一次请求 BM25 + kNN 一起打，ES 合并打分）。`knn`/`hybrid` 建索引时会写入
`dense_vector` 字段（向量化复用项目 `Embedder`，可配 BGE-M3 自托管）；过滤同时作用于 BM25 与 kNN。

```bash
# kNN/混合：建索引时一并写向量（ES_MODE=knn 或 hybrid）
ES_MODE=hybrid uv run python -m src.services.es_retriever
# .env: RETRIEVER_BACKEND=es  ES_MODE=hybrid
```

`search_by_entity`/`get_document` 对应 term/get 查询；命中经 `document_to_result` 映射成与其它后端
一致的 `RetrievalResult`。`elasticsearch` 是可选依赖（`rag` extra），不装也不影响其它后端。
> ES 一个引擎即可做词法+向量+融合；Milvus（下）是专用向量库，二者互补。

## 可选：Milvus 向量检索后端

向量检索的生产后端，`MilvusRetriever` 同形 `Retriever` Protocol（与内存版 `DenseRetriever` 同接口）。
**Milvus Lite 嵌入式、无需 Docker**——直接用本地 `.db` 文件即可，向量化复用项目的 `Embedder`。

```bash
# 安装可选依赖（含 Milvus Lite）
uv pip install -e ".[rag]"

# 建索引（向量化用 .env 的 embedding 配置；命中缓存则离线）
uv run python -m src.services.milvus_retriever

# 让检索走 Milvus：.env 设 RETRIEVER_BACKEND=milvus
#   MILVUS_URI=data/milvus_lite.db   本地 Milvus Lite；或填 http://host:19530 连服务
```

`search` 把 query 向量化后做 Milvus COSINE 检索 + 标量过滤（doc_type/日期），命中经
`document_to_result` 映射为统一 `RetrievalResult`；`search_by_entity`/`get_document` 委托词法后端。
> 注：`milvus-lite` 依赖 `pkg_resources`，需 `setuptools<81`（已写进 `rag` extra）。

## 可选：自托管 embedding（BGE-M3）

默认 embedding 走 DashScope 云 API。要全自托管（不依赖云）：设 `EMBEDDING_PROVIDER=bge-m3`，
dense/hybrid/milvus 后端会改用本地 `BGEM3Embedder`（FlagEmbedding，首次下载约 2GB 模型，需 torch）。

```bash
uv pip install -e ".[rag]"          # 含 FlagEmbedding
# .env: EMBEDDING_PROVIDER=bge-m3
uv run python -m src.services.milvus_retriever   # 用 BGE-M3 向量建索引
```

`build_embedder(provider)` 工厂统一在 dashscope / bge-m3 / hashing 间切换，三者都同形 `Embedder`
Protocol，检索器/评测代码零改动。**ES BM25 + Milvus 向量 + BGE-M3 自托管 embedding** 三件凑齐即全自托管 RAG。

## 真实研报 ingest（PDF → 检索语料）

把真实 PDF 研报导入为与样例同构的检索语料（`reports.json` 格式），即可被任意后端消费——
抽文本(pypdf) → 滑窗分块（可调 `--chunk-size`/`--overlap`）→ 自动抽发布日期与领域实体（复用 `DOMAIN_TERMS`）。

```bash
uv pip install -e ".[rag]"        # 含 pypdf
uv run python -m src.ingest.pdf_ingest <pdf目录> \
  --output data/ingested/reports.json \
  --manifest data/ingested/manifest.json \
  --audit-log data/ingested/ingest_audit.jsonl \
  --skip-unchanged

# 一个环境变量让全系统切到导入语料（in-memory/dense/hybrid + ES/Milvus 建索引都认它）
export REPORTS_PATH=data/ingested/reports.json
uv run python run_api.py                          # 服务即用导入语料
uv run python -m src.services.milvus_retriever    # 或 ES：用导入语料建生产索引
```

导入过程会同时写两类生产化产物：

- `manifest.json`：按 PDF 记录 `source_path`、`source_sha256`、`chunk_count`、`status`、`error`、
  `updated_at`，用于判断文件是否变化和定位失败文件。
- `ingest_audit.jsonl`：逐次追加 `ingest_success` / `ingest_failed` / `skip_unchanged` 事件，
  方便接入日志系统或排查批处理历史。

每个分块会带 `source_sha256` 与 `chunk_index`，检索结果 metadata 也会透传这些字段，便于从答案证据
反查原始 PDF 与分块位置。`--skip-unchanged` 依赖旧 `reports.json` 与 manifest：未变化文件会复用旧分块，
避免重复抽取和重复建索引；如希望遇到坏 PDF 立即失败，可加 `--fail-fast`。

`REPORTS_PATH` 经 `corpus.default_reports_path()` 驱动所有检索器；留空则用样例语料。
> 评测 harness 仍固定用样例语料（标注集与样例 doc_id 绑定），不受 `REPORTS_PATH` 影响。

## 设计说明

- 镜像用 `python:3.11-slim` + `uv` 安装依赖;以 `/app` 为工作目录运行 `run_api.py`。
- `CHECKPOINT_POSTGRES_URL` 走 `AsyncPostgresSaver`;未设置时 `CHECKPOINT_DB` 走 `AsyncSqliteSaver`;
  两者都由 FastAPI **lifespan** 管理连接生命周期(启动建表、关闭释放);都未设置则回落进程内 `MemorySaver`。
- `REDIS_URL` 由 FastAPI **lifespan** 创建并关闭连接，供 API 限流与 `/market` 短 TTL 缓存共用。
- 镜像不烤入 `.env`(`.dockerignore` 已排除),密钥通过 `env_file`/`--env-file` 注入。
- 生产还应补网关 TLS、密钥管理、Prometheus/Grafana 告警、数据库备份与迁移策略。
