# RAG 深化设计：Query Rewrite + Evidence Pack

本文记录当前 RAG 链路从“返回文档列表”升级到“构造可审计证据包”的实现口径。

## 为什么做

金融研究问题经常存在“用户说法”和“研报写法”不一致：

- 用户说“钱紧”，研报可能写“流动性边际收敛”。
- 用户问“债市走牛”，研报可能写“收益率中枢下行”。
- 用户要求“结合政策和资金面”，需要同时覆盖政策表述、市场观点和数据缺口。

因此本阶段不再只追求“多接一个向量库”，而是把 RAG 主链路升级为：

```text
用户问题
  -> Query Rewrite
  -> 多路检索
  -> RRF 融合去重
  -> Evidence Pack
  -> Analysis 带证据编号引用
```

## 运行时向量与精排缓存

缓存分成两条职责明确的路径，避免“为了线上性能”破坏离线评测可复现性：

| 场景 | 实现 | 存储 | 目的 |
| --- | --- | --- | --- |
| 离线消融 / `warm_cache` | `EmbeddingCache`、`RerankCache` | `data/cache/*.json` | 固化向量和分数快照，无 API Key 也能复跑评测 |
| API / worker 在线查询 | `CachedRetriever`、`RuntimeEmbeddingCache`、`RuntimeRerankCache` | L1 有界内存 + 可选 Redis L2 | 降低重复 ES 检索、embedding / rerank 的延迟和模型费用 |

线上缓存的 key 包含缓存命名空间、key version、模型或索引/语料版本 HMAC 和输入 HMAC，不写 query 或研报文本
明文。模型、embedding 维度、切分策略或序列化规则变化时，递增 `RUNTIME_CACHE_KEY_VERSION`；ES alias/索引或
语料切换时递增 `RETRIEVAL_CACHE_DATA_VERSION`，让新旧值自然隔离。

同一进程内的相同 key 并发 miss 使用 batch single-flight：第一个请求成为 leader，其他请求等待同一个结果，
从而避免热点查询把 embedding/rerank 上游放大为 N 次调用。这个合并只保证单进程；跨副本通过 Redis 共享已完成
结果，尚未引入 Redis 锁。因为锁会带来续租、死锁和故障恢复复杂度，是否增加必须以真实热点与压测数据为依据。

缓存失败采用 fail-open：Redis 读写异常只增加缓存错误指标，继续走 L1、ES 或模型调用，不把辅助组件故障升级成
检索不可用。默认 TTL 为检索结果 5 分钟、embedding 1 天、rerank 6 小时，可通过环境变量调整；Rerank 缓存按模型、
query 与候选文本隔离，前提是所接 reranker 的单对相关性分数不依赖候选列表顺序，接入新供应商时需用契约测试验证
该前提。

## 当前已实现

### 1. 确定性 Query Rewrite

实现位置：`src/services/rag/query_rewrite.py`

特点：

- 不依赖真实 LLM，默认离线可测。
- 原始问题必保留，作为召回基线。
- 支持实体查询，如 `DR007`、`Shibor`、`央行`、`资金面`。
- 支持金融同义表达扩展，如“钱紧”到“流动性边际收敛/资金面收敛”。
- 命中疑似提示词注入时只保留原句，并打风险标记。

### 2. Evidence Pack

实现位置：`src/services/rag/evidence.py`

每条证据包含：

- `evidence_id`：如 `E1`
- `doc_id/title/source/publish_date/doc_type`
- `excerpt`
- `matched_variant`
- `support_type`
- `risk_flags`

证据包会计算 `coverage` 和 `gaps`，让分析节点知道证据是否充分。

### 3. 多路召回与融合

实现位置：`src/services/rag/evidence_retriever.py`

流程：

1. 用 `DeterministicQueryRewriteService` 生成 query variants。
2. 每个 variant 调同一套 `search_reports` 能力。
3. 用 RRF 融合多路结果。
4. 按 `doc_id` 去重，构造 Evidence Pack。

这保持了 `Retriever` / MCP / LangGraph 图结构不变：底层无论是内存检索、ES、Milvus、Hybrid
还是 Rerank，都可以继续复用。

## 图集成方式

当前不新增 LangGraph 节点，只增强 `retrieval_node`：

- `retrieved_docs` 继续写入，兼容旧 UI、旧评测和 `[Doc-N]` 引用。
- 新增 `evidence_pack` 写入 `AgentState`。
- `analysis_node` 组装上下文时优先放入 Evidence Pack，并保留旧的“检索文档”段落。

### 4. 证据质量门控与定向补召回

实现位置：`src/services/rag/refinement.py`、`src/graph/builder.py`、`refine_retrieval_node`。

首轮检索后，系统不再只按“文档数少于 2 条”决定补召回，而是先综合诊断：

- 文档数量与平均相关性；
- 来源多样性；
- Planner 明确时间范围与文档发布日期是否匹配；
- 问题需要的 `policy` / `market_view` / `risk` / `background` 证据类型是否缺失；
- Evidence Pack 的 `coverage` 与可执行检索缺口。

这些诊断并不都等于一次额外检索。运行时只有“候选不足”（文档数量/低 coverage）或“问题要求的关键
证据类型缺失”能够通过准入；低相关性、来源单一、时效不匹配和普通 Gaps 只会留下观测记录。这样可避免
因为一个弱信号扩大外部检索流量。

通过准入后，系统不再逐个调用 `search_by_entity`，而是最多构造两条 `search_reports` 定向查询。
例如“近期 DR007 走势并结合政策”缺少政策证据时，会生成“DR007 央行 货币政策 政策解读 + 时间范围”。
补召回仍然最多一轮，Analysis 仍只运行一次；单轮还有全局超时、最大请求数、最小新增合格文档数三个
预算。没有新增合格候选会以 `marginal_gain_below_minimum` 停止，超时以结构化工具错误降级到 Analysis。
`REFINE_MODE` 支持 `off`、`shadow`、`execute`：测试环境先以 shadow 留痕，只有真实 ES 制品证明收益后
才允许 execute。

引用格式：

- 旧格式：`[Doc-1]`
- 新格式：`[E1]` 或 `[Evidence-1]`
- 数据引用：`数据:DR007`

## 质量校验

`src/eval/citation_audit.py` 已支持同时审计 `[Doc-N]` 与 `[E1]`：

- `[Doc-N]` 必须指向本次 `retrieved_docs` 中真实存在的位置。
- `[E1]` 必须指向本次 `evidence_pack.items` 中真实存在的位置。
- 无引用事实会被标记为 `has_uncited_facts=True`。

该层输出 `citation_coverage` 和 `citation_validity`，只回答“声明是否带来源标记、编号是否存在”。
它**不**回答“文档是否真的支持声明”，更不能被称为幻觉率。

### 可信生成评测

`src/eval/generation_quality.py` 在测试环境增加语义层：对 `key_data_points` 和
`driving_factors` 中的结构化事实声明，向 Judge 提供声明、引用标记、Evidence Pack 摘要、检索摘要和
数据上下文，按固定 rubric 判断是否被**直接**支持。它与引用结构审计分开输出：

- `claim_support_rate`：被证据直接支撑的结构化事实声明比例；
- `unsupported_claim_rate`：未被支撑的结构化事实声明比例；
- `answer_correctness`：仅对人工确认标准答案的用例统计；
- `abstention_quality`：无答案问题中，是否说明数据缺口且不编造。

每次 live 运行会导出 20 条人工复核队列。人工填写后，系统报告 Judge/人工一致性与逐条分歧；
在完成校准前，不把 Judge 分数包装成模型真实幻觉率。

新增测试覆盖：

- `tests/test_rag_query_rewrite.py`
- `tests/test_rag_evidence.py`
- `tests/test_rag_evidence_retriever.py`
- `tests/test_citation_audit.py`
- `tests/test_graph_phase2.py`

## 面试讲法

这部分可以这样讲：

> 我没有把 RAG 简化成“向量库搜索”。项目里先做了 Hybrid/Rerank 和离线评测，随后发现真正影响金融问答质量的是查询表达和证据组织。因此我新增了确定性 Query Rewrite 和 Evidence Pack：用户口语问题会改写成研报常见表达，多路召回后用 RRF 合并，再把结果变成可审计证据包。Analysis 不是直接看一堆文档，而是基于 `[E1]` 这类证据编号作答，并且 citation audit 会校验证据编号是否真实存在。这样能回答面试官两个问题：为什么比普通联网问答更可靠，以及如何用工程手段控制幻觉。

## 后续计划

1. LLM Query Rewrite：在确定性改写之后增加 function calling 版本，失败回退当前规则。
2. Chunk 级引用：PDF ingest 分块后让 `E1` 对应到具体 chunk。
3. 证据可视化：Web 右侧证据面板从 Doc 展示升级为 Evidence Pack 展示。

## 当前质量门禁

`src.eval.quality_gate` 已把 Evidence Pack 覆盖度纳入 CI 质量门禁：

- 证据数量至少 2 条。
- `support_type` 至少覆盖 2 类。
- `coverage` 不能为 `low`。

这让 RAG 深化不是“代码里有个对象”，而是变成可失败、可追责的工程质量标准。
