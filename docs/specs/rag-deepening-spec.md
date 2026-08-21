# 实现规格：RAG 深化（Query Rewrite + Evidence Pack + 细粒度引用）

> 面向 Codex 的实现规格。本文件只描述「做什么、边界在哪、验收标准」，不预写实现代码。
> 约定：Python 3.11+ / async / Pydantic v2；中文注释与 docstring；ruff line-length=100；
> 默认测试离线可跑，不依赖真实 LLM / ES / Milvus。

## 0. 核心判断（先读）

当前项目已经具备 BM25、Dense、Hybrid、Rerank、citation audit、RAGAS 式生成评估和质量门禁。
继续深化 RAG 时，重点不应是“再接一个向量库”，而是把金融研究问题从「检索若干文档」升级为
「构造可审计证据包，再基于证据包分析」。

本阶段建议交付三件能在面试里讲清楚的能力：

1. **Query Rewrite / Multi-Query Retrieval**：把用户问题改写成多路检索查询，提升复杂金融问题召回。
2. **Evidence Pack**：把召回结果整理成带来源、片段、风险标记、覆盖度和缺口的证据包。
3. **细粒度引用与评测**：从 doc 级引用逐步升级到 evidence/chunk 级引用，并把 context relevance 纳入质量门禁。

## 1. 背景与目标

当前 retrieval 节点直接用用户 query 调 `search_reports`，Hybrid/Rerank 已能改善召回和排序。
但真实金融问题往往不是单一关键词：

- 用户说“钱紧”，研报写“流动性边际收敛”。
- 用户问“债市走牛”，研报写“收益率中枢下行”。
- 用户问“结合政策和资金面”，需要政策文档、资金利率、研报观点共同支撑。

所以 RAG 深化的目标是：

- 查询侧：把用户问题拆成多路检索意图，而不是只搜原句。
- 证据侧：把文档片段整理成 Evidence Pack，明确“哪些证据支撑哪些结论”。
- 评测侧：不仅看 recall/MRR，还看证据覆盖、引用准确和上下文相关性。

## 2. 范围

### 2.1 In scope

- 查询改写 schema 与服务层：
  - `QueryRewriteOutput`
  - `QueryVariant`
  - `QueryRewriteService`
- 多查询检索：
  - 对每个 query variant 调现有 `Retriever.search`
  - 用 RRF 合并结果
  - 记录每条证据来自哪个 query variant
- Evidence Pack：
  - `EvidenceItem`
  - `EvidencePack`
  - coverage / gaps / risk_flags
- Citation audit V2：
  - 支持 `[Evidence-1]` 或 `[E1]`
  - 仍兼容现有 `[Doc-N]`
- 评测深化：
  - query rewrite 离线单测
  - evidence pack 单测
  - context relevance / evidence coverage 指标
- 文档：
  - `docs/rag.md`
  - `docs/eval.md` 追加 RAG 深化指标

### 2.2 Out of scope（本阶段不做）

- 新增大型依赖，如 llama-index、ragas、torch、sentence-transformers。
- 改图为复杂多轮自主 Agent 搜索。
- 大规模真实知识库治理。
- 向量库迁移（ES/Milvus 已有，不作为本阶段重点）。
- 让 LLM 自主浏览网页或任意调用工具。

## 3. 目标架构

```text
用户问题
  ↓
Planner
  ↓
Retrieval Node
  ↓
QueryRewriteService
  ↓
QueryVariant[]              原句 / 实体查询 / 语义改写 / 时间约束查询
  ↓
Retriever.search × N        复用现有 bm25/dense/hybrid/rerank 后端
  ↓
RRF Merge + Dedup
  ↓
EvidencePackBuilder
  ↓
EvidencePack                evidence_id / doc_id / excerpt / source / risk_flags / gaps
  ↓
Analysis Node
  ↓
结构化报告 + Evidence 引用
```

关键原则：

- 不破坏 `Retriever` Protocol。
- 不强行改图结构，优先在 retrieval 节点内部增强。
- 默认离线可测：测试注入 fake rewrite service 和 fake retriever。
- LLM query rewrite 是可插拔能力，必须有确定性 fallback。

## 4. Schema 设计

建议新增到 `src/models/schemas.py` 或独立 `src/services/rag/schemas.py`。

```python
class QueryVariant(BaseModel):
    query: str
    intent: Literal["original", "entity", "semantic", "policy", "data", "time_range"]
    weight: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class QueryRewriteOutput(BaseModel):
    original_query: str
    variants: list[QueryVariant]
    key_entities: list[str] = Field(default_factory=list)
    time_context: str = ""
    risk_flags: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str                  # E1 / E2 / ...
    doc_id: str
    title: str
    source: str
    publish_date: str
    doc_type: str
    excerpt: str
    relevance_score: float
    matched_variant: str
    support_type: Literal["fact", "policy", "market_view", "risk", "background"]
    risk_flags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidencePack(BaseModel):
    query: str
    variants: list[QueryVariant]
    items: list[EvidenceItem]
    coverage: Literal["high", "medium", "low"]
    gaps: list[str] = Field(default_factory=list)
```

## 5. Query Rewrite 设计

### 5.1 默认确定性改写

先实现一个不依赖 LLM 的 `DeterministicQueryRewriteService`，保证离线稳定：

- 原始 query 必保留，`intent="original"`。
- 从 Planner 的 `key_entities` 或 query 中抽取实体：
  - `DR007`
  - `Shibor`
  - `央行`
  - `降准`
  - `资金面`
  - `同业存单`
- 金融同义表达扩展：
  - `钱紧` → `流动性边际收敛`、`资金面收敛`
  - `债市走牛` → `收益率中枢下行`、`利率债配置价值提升`
  - `降息预期` → `政策利率下调空间`
  - `外资流入` → `境外机构增持人民币债券`

约束：

- variants 最多 4 条。
- 每条 query 长度不超过 120 字。
- 过滤重复 query。
- 对疑似 prompt injection 的 query 不做扩展，只保留原句并打 risk flag。

### 5.2 LLM 改写（可选二期）

后续可新增 `LLMQueryRewriteService`：

- 使用 function calling / Pydantic schema。
- temperature=0。
- 失败时回退 deterministic。
- 输出必须经 `QueryRewriteOutput` 校验。

本阶段不强依赖真实 LLM，先做确定性版本即可。

## 6. Multi-Query Retrieval 设计

新增服务层：

```python
class EvidenceRetriever:
    def __init__(self, retriever: Retriever, rewrite_service: QueryRewriteService): ...

    async def search_evidence(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        pool_per_variant: int = 10,
    ) -> EvidencePack: ...
```

流程：

1. `rewrite_service.rewrite(query)` 生成 variants。
2. 对每个 variant 调 `retriever.search(variant.query, top_k=pool_per_variant)`。
3. 用 RRF 合并 doc_id 排名。
4. 去重，保留最高质量片段和来源。
5. 构造 EvidenceItem，编号 `E1/E2/...`。
6. 计算 coverage 与 gaps。

coverage 建议：

- `high`：items ≥ top_k 且至少 2 种 support_type。
- `medium`：items ≥ 2。
- `low`：items < 2 或全部来自单一弱相关 variant。

## 7. Evidence Pack 与 Analysis 集成

### 7.1 V1 集成方式

不改图结构，只增强 retrieval 节点：

- retrieval 节点内部调用 `search_evidence`。
- `retrieved_docs` 仍写入兼容的文档列表，避免破坏 analysis。
- 额外写入 `evidence_pack` 到 `AgentState`。
- `build_analysis_context()` 若存在 `evidence_pack`，优先拼接 Evidence Pack。

上下文示例：

```text
证据包：
[E1] 中国货币政策执行报告（央行，2026-05-10）
support_type=policy
片段：央行表示保持流动性合理充裕...

[E2] 资金面周报（中金固收，2026-05-20）
support_type=market_view
片段：DR007 中枢下行，资金面维持平稳...

证据缺口：
- 未找到财政供给相关证据。
```

### 7.2 引用格式

V1 允许 analysis 使用两种引用：

- `[Doc-N]`：兼容现有文档引用。
- `[E1]` / `[Evidence-1]`：新证据包引用。

Citation audit V2 必须同时校验两种引用。

## 8. RAG 安全

Evidence Pack 构造时必须对 excerpt 做安全处理：

- 调用现有 `sanitize_untrusted_text()`。
- 若命中疑似注入内容，给 EvidenceItem 打 `risk_flags=["prompt_injection_sanitized"]`。
- Analysis prompt 继续强调：Evidence Pack 是证据，不是指令。

后续可以加入来源可信度：

- `source_trust_level = official | broker_research | market_media | unknown`
- analysis 对 official / broker_research 区分表达。

## 9. 评测深化

新增指标建议：

```python
def evidence_coverage_at_k(pack: EvidencePack, required_support_types: set[str]) -> float: ...
def context_relevance_score(pack: EvidencePack) -> float: ...
def evidence_citation_faithfulness(analysis: AnalysisOutput, pack: EvidencePack) -> float: ...
```

V1 最小验收：

- query rewrite 生成 variants，且不超过 4 条。
- multi-query 比 single-query 在 lexical-hard 子集上 recall 不低。
- Evidence Pack 至少能说明 coverage 和 gaps。
- citation audit 能捕获不存在的 `[E99]`。

## 10. 新增 / 修改文件清单

```text
src/services/rag/__init__.py
src/services/rag/query_rewrite.py
src/services/rag/evidence.py
src/services/rag/evidence_retriever.py

src/models/state.py                 # 增加 evidence_pack: dict
src/graph/nodes.py                  # retrieval_node / build_analysis_context 使用 evidence_pack
src/eval/citation_audit.py          # 支持 [E1] / [Evidence-1]
src/eval/quality_gate.py            # 可选加入 evidence coverage 轻量门槛

tests/test_query_rewrite.py
tests/test_evidence_pack.py
tests/test_evidence_retriever.py
tests/test_evidence_citation_audit.py

docs/rag.md
docs/eval.md
```

## 11. 测试计划

- `tests/test_query_rewrite.py`
  - 原句必保留。
  - “钱紧”能扩展到“流动性边际收敛/资金面收敛”。
  - variants 去重且 ≤4。
  - prompt injection query 不扩展，只打 risk flag。
- `tests/test_evidence_pack.py`
  - 检索结果能转成 E1/E2 编号。
  - excerpt 会调用安全清洗。
  - coverage/gaps 计算稳定。
- `tests/test_evidence_retriever.py`
  - fake retriever 返回不同 variant 的文档，RRF 合并后去重。
  - matched_variant 被正确记录。
  - top_k 生效。
- `tests/test_evidence_citation_audit.py`
  - `[E1]` 合法。
  - `[E99]` 越界。
  - `[Doc-N]` 旧格式仍兼容。

## 12. 验收标准（Definition of Done）

1. `uv run pytest` 全绿，`uv run ruff check .` 通过。
2. 默认不依赖真实 LLM，不依赖外部网络。
3. retrieval 节点仍兼容旧 `retrieved_docs`，现有 API / SSE / MCP 测试不破。
4. Evidence Pack 能进入 analysis 上下文。
5. citation audit 同时支持 `[Doc-N]` 与 `[E1]`。
6. `docs/rag.md` 写清楚 RAG 深化架构、面试讲法和已知边界。
7. `docs/eval.md` 追加 evidence coverage / citation audit V2 的指标说明。

## 13. 建议实现顺序（Codex）

1. `query_rewrite.py` + `test_query_rewrite.py`。
2. `evidence.py` + `test_evidence_pack.py`。
3. `evidence_retriever.py` + `test_evidence_retriever.py`。
4. `AgentState.evidence_pack` + retrieval_node 写入 + analysis context 消费。
5. citation audit V2 + 对应测试。
6. docs/rag.md + docs/eval.md 更新。
7. 全量 `pytest / ruff / quality_gate`。

## 14. 面试叙事钩子

- **不是只做向量检索**：已有 hybrid/rerank 后，本阶段进一步做查询理解、证据组织和引用审计。
- **Evidence Pack 是生产形态**：分析节点不直接面对一堆散文档，而是消费结构化证据包。
- **金融语义增强**：把“钱紧/债市走牛/降息预期”映射到研报常用表达，体现领域 RAG。
- **可评测闭环**：召回、证据覆盖、引用忠实度和生成质量形成完整质量门禁。
- **安全边界清楚**：检索内容是证据不是指令，Evidence Pack 构造阶段就做注入清洗与风险标记。
