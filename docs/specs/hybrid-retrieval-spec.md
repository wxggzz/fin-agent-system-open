# 实现规格：语料升级 + Hybrid 检索 + 消融评测

> 面向 Codex 的实现规格，颗粒度对齐 `docs/specs/eval-harness-spec.md`。只描述「做什么/边界/验收」，不预写实现。
> 约定：Python 3.11+ / async / Pydantic v2；中文注释与 docstring；ruff line-length=100；pytest-asyncio（auto）。
> **不引入重型依赖（禁止 torch / sentence-transformers / FlagEmbedding / ES / Milvus / numpy 可不引入）**。
> 向量用 DashScope embedding API（OpenAI 兼容，复用现有 Qwen key）；cosine 用纯 Python 实现。

## 0. 核心判断（先读）

当前 BM25 在 20 条一句话语料上已饱和（recall@5≈0.97 / MRR≈0.95）。**若直接加 hybrid 而不升级语料，消融表会是 BM25≈hybrid，等于做了招牌却无提升、反砸故事。** 因此本任务必须按 A→B→C 顺序整体交付：

- A. 语料升级，制造「BM25 检索不到、需语义召回」的难例。
- B. Dense 检索 + RRF 融合的 Hybrid，放在现有 `Retriever` 接口后。
- C. 消融评测，用现有 harness 产出 BM25 / dense / hybrid 对比表，**证明 hybrid 在难例上优于 BM25**。

## 1. 范围

**In scope**：语料扩充与同步更新评测集；`Embedder` 抽象 + DashScope 实现 + 离线确定性实现；embedding 缓存；`DenseRetriever`；RRF 融合；`HybridRetriever`；检索后端工厂 + 配置；消融脚本；全部测试；文档与结果表。

**Out of scope（不要做）**：Reranker（仍属 Phase 3）；ES/Milvus；改动 `Retriever` Protocol 的方法签名；改动 LangGraph 节点/图结构（节点仍通过 `ToolRouter` 调 `search_reports`，检索后端切换只在服务层/工厂内完成）。

## 2. 新增 / 修改文件清单

```
data/sample_reports/reports.json     # 修改：扩充语料（含 lexical-hard 文档）
data/eval/retrieval_eval.json        # 修改：同步 doc_id、新增 lexical-hard 用例
data/cache/embeddings.json           # 新增：embedding 快照（提交入库，保证离线可复现）

src/config/settings.py               # 修改：新增 embedding_model / embedding_base_url / retriever_backend
src/services/corpus.py               # 新增：共享语料加载 + 公共检索工具函数（重构去重）
src/services/embeddings.py           # 新增：Embedder Protocol + DashScopeEmbedder + HashingEmbedder + EmbeddingCache
src/services/fusion.py               # 新增：reciprocal_rank_fusion 纯函数
src/services/retrieval.py            # 修改：拆出公共件；新增 DenseRetriever、HybridRetriever、build_retriever 工厂
src/services/market_data.py          # 不变

src/eval/ablation.py                 # 新增：多后端消融运行器
src/eval/run_eval.py                 # 修改：新增 --ablation 子命令（或新增 run_ablation 入口）

docs/eval.md                         # 修改：追加消融结果与方法
docs/ablation_report.json            # 新增：消融结果 JSON

tests/test_fusion.py                 # 新增
tests/test_embeddings_cache.py       # 新增
tests/test_dense_retriever.py        # 新增
tests/test_hybrid_retriever.py       # 新增
tests/test_ablation.py               # 新增
```

## 3. Part A — 语料升级

### 3.1 目标与规模
- `reports.json` 扩到 **12–18 篇**多段落文档，每篇 content **300–800 字**（当前是一句话），保留现有字段：`doc_id / title / source / publish_date / doc_type / institution / entities / content`。
- 文档须真实金融研报/政策风格，metadata 完整。

### 3.2 关键：制造 lexical-hard 难例（hybrid 价值所在）
- 至少 **3–4 篇**文档，其核心内容与「用户自然提问的表述」**用词不同但语义相同**，使 BM25 关键词对不上、必须靠语义召回。示例映射（query 用左、文档写右）：
  - 「资金紧张 / 钱紧」↔ 文档「流动性边际收敛 / 资金面收敛」
  - 「降息预期」↔ 文档「政策利率仍有下调空间」
  - 「债市走牛 / 看多债券」↔ 文档「收益率中枢下行 / 利率债配置价值提升」
  - 「外资流入」↔ 文档「境外机构增持人民币债券」
- 这些难例文档不要包含 query 的字面关键词，否则失去意义。

### 3.3 doc_id 稳定性与评测集同步（强约束）
- **现有 doc_id 保持不变**，新增文档追加新 doc_id（避免破坏已有引用与缓存键）。
- 同步修改 `data/eval/retrieval_eval.json`：
  - 为 lexical-hard 文档**新增对应评测用例**，query 用自然口语表述（不含文档字面词），`relevant_doc_ids` 指向难例文档。
  - 给这些用例统一打一个可识别标记：在 `notes` 里写 `lexical-hard`（消融脚本据此抽取难例子集）。
  - 评测集总量增到 **≥14 条**，仍覆盖全部 5 类。
- `load_eval_cases` 的真实 doc_id 校验必须仍然通过（写错即报错）。

## 4. Part B — Dense 检索 + Hybrid

### 4.1 配置（`src/config/settings.py`）
新增字段（保持向后兼容，默认不改变现有运行行为）：
```python
embedding_model: str = "text-embedding-v3"          # DashScope embedding 模型
embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
retriever_backend: Literal["bm25", "dense", "hybrid"] = "bm25"   # 默认仍 BM25
```
embedding 复用 `llm_api_key`。

### 4.2 共享语料模块（`src/services/corpus.py`）——重构去重
- 把现 `retrieval.py` 中可复用的件移过来：`load_documents(path)`、`tokenize`、`_match_filters`、`_make_excerpt`、`_entity_bonus`、`_confidence`、`_date_sort_key`。
- **强约束：不得破坏现有 import。** `src/services/retrieval.py` 必须继续导出 `InMemoryRetriever`、`Retriever`、`tokenize`（`tool_router.py`、`search_server.py`、`tests` 都在用）。如做迁移，用 re-export 保持名称可用。
- `InMemoryRetriever`（BM25）行为保持不变，作为 lexical baseline。

### 4.3 Embedder 抽象（`src/services/embeddings.py`）
```python
class Embedder(Protocol):
    model_id: str
    async def embed(self, texts: list[str]) -> list[list[float]]: ...   # 返回 L2 归一化向量
```
- `DashScopeEmbedder`：用现有 openai 客户端（base_url=settings.embedding_base_url，api_key=settings.llm_api_key，model=settings.embedding_model）。**分批**请求（每批 ≤16），返回 **L2 归一化** 向量；`model_id = settings.embedding_model`。
- `HashingEmbedder(dim=256)`：**离线确定性** 实现，供单测与无 Key 环境。对每条文本用 `tokenize()` 切词，按 `hash(token) % dim` 累加 tf，L2 归一化；`model_id = "hashing-256"`。无网络、可复现。
- 二者都实现同一 `Embedder` Protocol，可注入。

### 4.4 Embedding 缓存（`EmbeddingCache`，同文件）——保证评测离线可复现
- 持久化到 `data/cache/embeddings.json`，结构 `{cache_key: [float, ...]}`。
- `cache_key = sha256(f"{model_id}\n{text}").hexdigest()`（含 model_id，换模型自动失效）。
- 接口：
```python
class EmbeddingCache:
    def __init__(self, path: Path | None = None): ...
    def get(self, model_id: str, text: str) -> list[float] | None: ...
    def put(self, model_id: str, text: str, vector: list[float]) -> None: ...
    async def embed_with_cache(self, embedder: Embedder, texts: list[str]) -> list[list[float]]: ...  # 命中读缓存，未命中调 embedder 再回填
    def save(self) -> None: ...
```
- **命中时不得发起网络请求**（单测须验证：全命中场景下传入会抛异常的假 embedder 也能返回结果）。
- 提供 `warm_cache`（脚本或函数）：用真实 `DashScopeEmbedder` 预计算「全部语料文档文本 + 全部评测 query」的向量，写入并提交 `data/cache/embeddings.json`，使后续 dense/hybrid 评测在**无 Key**下用缓存复现。

### 4.5 DenseRetriever（`src/services/retrieval.py`）
- `DenseRetriever(embedder: Embedder | None = None, cache: EmbeddingCache | None = None, reports_path=None)`，实现完整 `Retriever` Protocol。
- 初始化：加载语料；对每篇取 `title + content + entities` 文本，经 `embed_with_cache` 得到归一化向量并缓存于内存。
- `search`：embed query（经缓存）→ 与各文档做 **cosine**（向量已归一化，点积即 cosine）→ 应用 `_match_filters` → 排序 → top_k；`relevance_score = (cosine + 1) / 2` 截断到 [0,1]；复用 `_make_excerpt`、`_confidence` 生成 `RetrievalOutput`。
- `search_by_entity` / `get_document`：复用 corpus 的精确匹配逻辑（可委托一份共享实现，避免与 BM25 重复）。
- 排序稳定：cosine 并列时用 `_date_sort_key` + `doc_id` 兜底。

### 4.6 RRF 融合（`src/services/fusion.py`，纯函数）
```python
def reciprocal_rank_fusion(
    rankings: list[list[str]],          # 多个「按排名排列的 doc_id 列表」
    rrf_k: int = 60,
    weights: list[float] | None = None, # 默认全 1.0；长度须与 rankings 一致
) -> dict[str, float]:                  # doc_id -> 融合分（未归一化）
    """score(d) = Σ_i weight_i / (rrf_k + rank_i(d))，rank 为 1-based。"""
```
- 边界：`weights` 长度与 `rankings` 不一致抛 `ValueError`；同一 ranking 内重复 doc_id 取首次出现名次；空 rankings 返回空 dict。

### 4.7 HybridRetriever（`src/services/retrieval.py`）
- `HybridRetriever(lexical: Retriever, dense: Retriever, rrf_k=60, weights=(0.5, 0.5), pool=20)`，实现完整 `Retriever` Protocol。
- `search`：分别 `lexical.search(query, top_k=pool)` 与 `dense.search(query, top_k=pool)`（两者各自已应用 filters）；取两份 `results` 的 doc_id 排名列表 → `reciprocal_rank_fusion` → 取融合后 top_k。
- 结果对象：建立 `doc_id -> RetrievalResult` 映射（优先取含更长 `key_excerpt` 的那份），`relevance_score = 融合分 / 最大融合分`（归一化到 [0,1]）；`confidence` 用 `_confidence(len(results), top_k)`。
- `search_by_entity` / `get_document`：委托 `lexical`。

### 4.8 后端工厂（`src/services/retrieval.py`）
```python
def build_retriever(
    backend: str | None = None,          # 默认 settings.retriever_backend
    embedder: Embedder | None = None,    # 默认 DashScopeEmbedder（dense/hybrid 用）
) -> Retriever: ...
```
- `bm25` → `InMemoryRetriever`；`dense` → `DenseRetriever`；`hybrid` → `HybridRetriever(InMemoryRetriever(), DenseRetriever(...))`。
- `DirectToolRouter` 与 `search_server.py` 改为经 `build_retriever()` 获取检索器（默认仍 bm25，不改变现有 demo 行为）；保持模块级实例化方式不变。

## 5. Part C — 消融评测（`src/eval/ablation.py`）

### 5.1 运行器
```python
class AblationRow(BaseModel):
    backend: str
    recall_at_k: float
    precision_at_k: float
    mrr: float

class AblationReport(BaseModel):
    k: int
    num_cases: int
    overall: list[AblationRow]                       # 每个后端一行
    per_category: dict[str, list[AblationRow]]
    hard_subset: list[AblationRow]                    # notes 含 lexical-hard 的用例子集
    delta_hybrid_minus_bm25: dict[str, float]        # overall + hard_subset 的 recall/mrr 差值

async def run_ablation(
    backends: list[str] = ["bm25", "dense", "hybrid"],
    k: int = 5,
    embedder: Embedder | None = None,
) -> AblationReport: ...
```
- 复用 `src/eval/retrieval_eval.run_retrieval_eval`（**后端无感知是上一个 spec 留的钩子，本任务直接吃红利，不改它**），对每个 backend 各跑一遍同一评测集。
- `hard_subset`：筛 `notes` 含 `lexical-hard` 的用例单独聚合。
- 默认用缓存（`embed_with_cache`）→ 离线可跑；`--live` 时用真实 `DashScopeEmbedder` 重算。

### 5.2 CLI（扩展 `src/eval/run_eval.py`）
- `python -m src.eval.run_eval --ablation [--k 5]`：打印对比表（overall + per_category + hard_subset + delta），写 `docs/ablation_report.json`。离线、无需 Key（依赖已提交的 embedding 缓存快照）。

## 6. 测试要求（`uv run pytest` 全绿，`ruff` 通过）

- `tests/test_fusion.py`：RRF 已知数值（含权重、并列、重复 doc_id）；weights 长度不符抛错；空输入。
- `tests/test_embeddings_cache.py`：put/get 往返；key 随 model_id 变化；**全命中时传入「调用即抛异常的假 embedder」仍能返回**（证明命中不触网）；save/load 持久化。
- `tests/test_dense_retriever.py`：用 `HashingEmbedder`（离线）→ 返回 `RetrievalOutput`、不同 query 不同排序、同 query 确定性、`top_k` 与 filters 生效、`relevance_score ∈ [0,1]`、实现完整 Protocol。
- `tests/test_hybrid_retriever.py`：用**手工 StubEmbedder**（测试内定义，给目标文档构造最近向量）构造「BM25 命中不到、dense 命中」的小语料，断言 **hybrid 把该文档融进 top_k 而纯 BM25 漏掉**——离线验证融合机制（不依赖真实语义）。
- `tests/test_ablation.py`：用离线 embedder 跑三后端，断言报告结构完整、各后端有指标、`hard_subset` 非空、`delta_hybrid_minus_bm25` 字段存在。**不要写脆弱高阈值**；机制正确性已由上面覆盖。

## 7. 依赖与约束

- 不新增第三方依赖（DashScope 走已装的 openai 客户端；cosine 用 stdlib）。
- 不改 `Retriever` Protocol 方法签名、不改图/节点；检索后端切换只在服务层 + 工厂。
- 默认 `retriever_backend="bm25"`，不改变现有 demo/测试行为。
- 全中文注释/docstring；离线路径（dense/hybrid via 缓存、消融）无需 API Key；仅 `warm_cache` 与 `--live` 需 Key。
- embedding 缓存快照 `data/cache/embeddings.json` 提交入库，保证 CI/Windows 可离线复现。

## 8. 验收标准（Definition of Done）

1. `uv run pytest` 全绿（含 5 个新测试文件），`uv run ruff check .` 通过。
2. `uv run python -m src.eval.run_eval --ablation` 在**无 Key**环境下打印 bm25/dense/hybrid 对比表并生成 `docs/ablation_report.json`。
3. 语料 ≥12 篇且含 ≥3 篇 lexical-hard；评测集 ≥14 条、5 类齐全、含 `lexical-hard` 标记用例；所有 `relevant_doc_ids` 真实存在。
4. **消融结果证明 hybrid 的价值**：在 `hard_subset` 上 `hybrid.recall@k > bm25.recall@k`（且 overall 不低于 bm25）。把数字写进 `docs/eval.md`。若做不到，说明语料难例没造好，需回到 Part A。
5. `data/cache/embeddings.json` 已提交，删除 Key 后消融仍可复现。
6. 文档更新：`docs/eval.md` 追加消融表与方法；README 顶部口径校正为「BM25 + 向量(RRF) 混合检索；Rerank 仍属 Phase 3」（**不得宣称已含 rerank**）。

## 9. 面试叙事钩子（写进 docs/eval.md）

- 「为消融而设计」兑现：上一阶段的 harness 后端无感知，本阶段零改动直接产出 BM25 vs hybrid 对比。
- 「依赖倒置」兑现：dense 只是 `Retriever` 的又一实现，节点/图/工具契约全不变。
- 「可复现」：embedding 缓存快照让真实向量评测在无 Key/CI 下确定可复现——体现工程而非 demo 思维。
- 讲法：用 hard_subset 的 recall 提升数字说话（「关键词对不上的语义查询，召回率从 X 提到 Y」），而不是吹 overall 的高分。

## 10. 建议实现顺序（Codex）

1. Part A 语料 + 评测集同步（先把"难"造出来）。
2. `fusion.py` + `test_fusion.py`。
3. `embeddings.py`（Embedder + HashingEmbedder + EmbeddingCache）+ `test_embeddings_cache.py`。
4. `corpus.py` 重构去重（保持 re-export 不破坏 import）。
5. `DenseRetriever` + `HybridRetriever` + `build_retriever` + 两个 retriever 测试。
6. `warm_cache` 用真实 Key 预热并提交 `data/cache/embeddings.json`。
7. `ablation.py` + `run_eval --ablation` + `test_ablation.py`。
8. 更新 `docs/eval.md` / README，跑 pytest/ruff，对照第 8 节自检。
