# 测试环境验收手册

## 目标与边界

本项目仍处于测试环境，本文不是“已上线证明”，而是一份可复跑、可留档的验收手册。它验证三件事：

1. API 进程、ES、Redis、Postgres、LLM 配置和异步 worker 的状态能被明确区分。
2. 在真实 ES 索引上可比较 BM25、kNN、Hybrid 和可选 Rerank，而不是拿内存 mock 宣称生产效果。
3. 在 10 / 30 / 50 并发下记录端到端延迟、错误率、吞吐与模型成本，并完成依赖故障演练。

验收产物应保存到本地 `artifacts/test-environment/<日期>/` 或团队制品库，**不提交** API Key、原始研报、用户问题和访问日志。

## 探针语义

| 端点 | 含义 | 预期用途 |
| --- | --- | --- |
| `GET /health` | 兼容旧接口，等同存活 | 旧版脚本 |
| `GET /health/live` | 只表示 API 进程能响应 | 容器存活探针 |
| `GET /health/ready` | 检查已启用的 LLM 配置、ES、Redis、Postgres、worker 心跳 | 流量切入/测试环境验收 |

`/health/ready` 不会为探针额外调用付费 LLM；它只确认 `LLM_API_KEY` 已配置。返回 `503` 时，响应中的 `failed_checks` 会列出失败依赖。未启用的 Redis、Postgres、worker 会显示 `skipped`，不会误报失败。

## 一次完整验收

### 1. 启动真实依赖和服务

测试环境建议让依赖跑在 Docker、API 和 worker 跑在宿主机，这样集成测试的 `localhost` 配置和服务配置一致：

```bash
docker compose --profile prod up -d elasticsearch redis postgres

export RETRIEVER_BACKEND=es
export ES_URL=http://127.0.0.1:9200
export ES_INDEX=fin-reports-test
export ES_MODE=hybrid
export REDIS_URL=redis://127.0.0.1:6379/0
export CHECKPOINT_POSTGRES_URL=postgresql://fin_agent:fin_agent@127.0.0.1:5432/fin_agent
export REQUIRE_WORKER_HEARTBEAT=true
export REPORTS_PATH=data/eval/test_environment_reports.json

# 第一次或语料变更后重建索引；hybrid 会按当前 embedding 配置写入向量。
uv run python -m src.services.es_retriever
uv run python run_api.py
# 另一终端：
uv run arq src.api.jobs.WorkerSettings
```

`REPORTS_PATH` 指向 50 篇脱敏样例清单；其中复用基础 24 篇样例，并新增 26 篇合成金融文本。它只用于测试环境，不能替代真实授权研报。

### 2. 探针与真实依赖集成测试

```bash
curl -s http://127.0.0.1:8000/health/live
curl -s http://127.0.0.1:8000/health/ready
RUN_INTEGRATION_TESTS=1 TEST_API_URL=http://127.0.0.1:8000 \
  uv run pytest -m integration -q
```

集成测试会检查 API 探针、ES 连通性和索引文档数、Redis，以及 Postgres 的
`checkpoint_migrations` schema（不把“数据库可连”误说成 checkpointer 已可用）。当
`REQUIRE_WORKER_HEARTBEAT=true` 时，`/health/ready` 还必须检测到 worker 的带 TTL 心跳，避免“队列可连但无人消费”的假就绪。

### 3. 检索质量和生成评测

```bash
# 无 Key 的纯离线管线验证：Hashing embedding 只证明可运行，不用于判断语义质量。
uv run python -m src.eval.run_eval --test-environment --ablation --offline \
  --output artifacts/test-environment/offline-ablation.json

# 真实 ES：需要索引向量与当前 EMBEDDING_PROVIDER / EMBEDDING_MODEL 一致。
RUN_TEST_ENVIRONMENT_EVAL=1 \
  uv run python -m src.eval.run_eval --test-environment --es-ablation

# 可选真实精排：会调用 rerank 服务并产生费用。
RUN_TEST_ENVIRONMENT_EVAL=1 \
  uv run python -m src.eval.run_eval --test-environment --es-ablation --es-rerank

# 12 条端到端生成问题（含 3 条无答案边界），需要真实 LLM-as-judge。
uv run python -m src.eval.run_eval --ragas \
  --output artifacts/test-environment/generation-eval.json

# 可信生成评测：20 条测试环境问题、逐 claim 语义支撑和人工复核模板。
RUN_TEST_ENVIRONMENT_GENERATION_EVAL=1 \
  uv run python -m src.eval.run_eval --generation-quality
```

当前测试环境检索集包含 50 条问题、5 类场景和至少 8 条 `lexical-hard` 语义难例。`relevant_doc_ids` 在加载时会与真实语料清单交叉校验。每条还提供 3/2/1 的 `relevance` 开发期初标，使 NDCG@5 能区分主证据、直接支撑和补充上下文；`relevant_doc_ids` 与 `relevance` 必须指向相同文档集合。无答案问题放在生成评测集，重点审查“明确数据缺口/拒绝编造”，不把它们混入要求命中文档的 recall 指标。

**结果解释规则：** 只有显式设置 `RUN_TEST_ENVIRONMENT_EVAL=1`、真实 ES + 与建库一致的向量模型的 `--es-ablation` 才能回答“Hybrid 是否比 ES BM25 更好”。每次运行会在 `artifacts/test-environment/<日期>/` 同时写入 JSON 和 Markdown，记录语料/数据集版本与 SHA256、后端/模型、top_k、运行时间/耗时、Git commit/工作区状态、Recall@5、MRR、Precision@5、NDCG@5、平均延迟与 P95 延迟。`artifacts/` 已忽略，须上传到测试环境制品库。`--offline` 使用纯哈希向量，只用于 CI/离线回归；如果它输给 BM25，记录为离线近似模型的局限，不能据此否定真实向量方案，更不能篡改结果。

可信生成的 `citation_validity` 只是引用编号结构有效率；它不等于幻觉率。只有 `claim_support_rate`、
人工确认标准答案上的 `answer_correctness`、无答案场景的 `abstention_quality`，再加上至少 20 条人工
复核的一致性和分歧案例，才能构成一次可解释的生成质量评测。当前人工复核未完成时，必须如实保留
`pending` 状态，不填写或宣传任何人工校准结论。

### 4. 并发压测

```bash
# 每轮先串行预热 1 次（不纳入统计）；固定问题只以 SHA256 写入制品。
# quick_answer 与 full_rag 分开压，不能把两类链路混成一个 P95。
ARTIFACT_DIR="artifacts/test-environment/$(date +%F)"

# 无模型成本的基础网络/探针压力。
for c in 10 30 50; do
  uv run python scripts/load_test.py --scenario live --requests 300 --concurrency "$c" \
    --output "${ARTIFACT_DIR}/load-test-live-c${c}.json"
done

# Agent 端到端基线：先单独跑 c=10 确认成本与路由，再完成 30/50。
# 每个场景请求数等于并发数，避免首轮测试环境压垮模型配额；需要更稳健分位数时增加 requests。
for c in 10 30 50; do
  uv run python scripts/load_test.py --scenario quick_answer --requests "$c" --concurrency "$c" \
    --request-deadline-seconds 180 --allow-llm \
    --output "${ARTIFACT_DIR}/load-test-quick-answer-c${c}.json"
  uv run python scripts/load_test.py --scenario full_rag --requests "$c" --concurrency "$c" \
    --request-deadline-seconds 180 --allow-llm \
    --output "${ARTIFACT_DIR}/load-test-full-rag-c${c}.json"
done

# 只读取现有 JSON，不触网、不调用模型，生成验收汇总。
uv run python scripts/build_test_environment_summary.py --artifact-dir "$ARTIFACT_DIR"
```

压测报告记录 API 端到端 `P50/P95/P99`、首 Token `P50/P95/P99`、SSE 节点耗时、HTTP 状态/错误类型分布、成功 QPS 与尝试 QPS、请求级 LLM Token/估算成本、fallback/熔断增量及路由匹配数。SSE 后续收到 `error` 即使 HTTP 首包是 200 也按失败统计；`--request-deadline-seconds` 会把超时显式记为失败，防止流式连接无限等待。若上游模型不返回 usage，Token/成本必须是 `N/A`，不能写成 0。每份制品还包含环境、模型、检索配置、并发、请求数、预热策略、测试问题指纹、数据集版本、Git commit/dirty 状态和执行时间。第一轮先**记录基线**，再根据真实容量设 SLO；不要在没有压测结果时编造“P95 小于某值”的生产承诺。

建议验收表：

| 场景 | 并发 | 请求数 | P50 | P95 | 错误率 | 吞吐 | Token / 成本 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `/health/live` | 10 | 300 | 待实测 | 待实测 | 待实测 | 待实测 | 0 | 待填写 |
| `/health/live` | 30 | 300 | 待实测 | 待实测 | 待实测 | 待实测 | 0 | 待填写 |
| `/health/live` | 50 | 300 | 待实测 | 待实测 | 待实测 | 待实测 | 0 | 待填写 |
| `quick_answer` | 10 / 30 / 50 | 同并发 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 路由不可混入 RAG |
| `full_rag` | 10 / 30 / 50 | 同并发 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 必须包含 retrieval/data/analysis |

## 故障演练

每项演练前后保存 `/health/ready` 响应、服务日志、Prometheus 指标和一次业务请求结果。先在隔离测试环境显式切入故障，再运行观测器；脚本不会自行停止依赖。恢复后重复集成测试。

```bash
ARTIFACT_DIR="artifacts/test-environment/$(date +%F)"

# ES 故障：执行 docker compose --profile prod stop elasticsearch 后运行。
uv run python scripts/fault_drill.py --drill es_unavailable --allow-llm \
  --output "$ARTIFACT_DIR/fault-drill-es.json"

# Redis / worker：分别停止 redis 或 worker；worker 要等待心跳 TTL 过期。
uv run python scripts/fault_drill.py --drill redis_unavailable --allow-llm \
  --output "$ARTIFACT_DIR/fault-drill-redis.json"
uv run python scripts/fault_drill.py --drill worker_stopped --allow-llm \
  --output "$ARTIFACT_DIR/fault-drill-worker.json"

# LLM：在隔离 API 副本配置无效凭据/不可达网关后运行；ready 不做付费主动探测，
# 因而主要观察业务错误、fallback 或熔断，而非要求 ready 必然 503。
uv run python scripts/fault_drill.py --drill llm_failure --allow-llm \
  --output "$ARTIFACT_DIR/fault-drill-llm.json"

uv run python scripts/build_test_environment_summary.py --artifact-dir "$ARTIFACT_DIR"
```

| 演练 | 操作 | 必须观察到的信号 | 业务边界 |
| --- | --- | --- | --- |
| ES 不可用 | `docker compose stop elasticsearch` | `ready=503`、`failed_checks` 含 `elasticsearch` | ES 路由的检索请求失败；不得把空结果伪装成有证据的结论 |
| Redis 不可用 | `docker compose stop redis` | `ready=503`、`failed_checks` 含 `redis` | `rate_limit_fail_open=true` 时同步分析可按策略继续；`/jobs` 不能承诺可用 |
| worker 停止 | 停止 `arq` 进程 | 心跳 TTL 到期后 `ready=503`、`failed_checks` 含 `worker` | 已入队任务可能滞留；流量切换前必须恢复消费者 |
| LLM 凭据缺失 | 测试副本移除 `LLM_API_KEY` 后重启 | `ready=503`、`failed_checks` 含 `llm` | 不进行模型调用；不把配置失败误报成服务就绪 |

## 当前验收状态

- 已纳入仓库：存活/就绪探针、worker TTL 心跳、真实依赖集成测试、显式授权的 ES 多后端对比和可归档制品、50 篇脱敏语料、50 条检索问题、12 条生成评测问题、分链路的性能/成本/可靠性压测与故障演练观测器。
- 本机离线验证：测试环境语料与标注加载通过；`--offline` 消融命令可运行。
- 2026-08-03 本机开发环境基线：已归档 `bm25` 后端下 quick_answer/full_rag 各 10/30/50
  并发结果及 LLM 无效凭据演练；制品位于本机 `artifacts/test-environment/2026-08-03/`，仅能说明当前
  开发环境的容量边界，不能替代 ES/Redis/worker 测试环境结论。
- 待测试环境执行：真实 ES/Redis/Postgres/worker 集成、真实 ES BM25/kNN/Hybrid/Rerank 数字、10/30/50 并发基线和四项故障演练。Docker 不可用或无授权测试环境时，不能把这些标为“已实测”。

面试表达可以很直接：**“我没有把 mock 通过说成上线验证；仓库里保留了可复跑的验收命令、证据格式和失败演练，真实环境结果会作为制品归档。”**
