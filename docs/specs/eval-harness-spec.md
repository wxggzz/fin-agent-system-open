# 实现规格：评测 Harness（检索指标 + 引用忠实度校验）

> 面向 Codex 的实现规格。本文件只描述「做什么、边界在哪、验收标准」，不预先写实现代码。
> 约定：Python 3.11+ / async / Pydantic v2；注释与 docstring 用中文；ruff line-length=100；
> pytest-asyncio（`asyncio_mode=auto` 已配置）。**不引入任何重型依赖（禁止 RAGAS / torch / ES / Milvus）**。

## 1. 背景与目标

当前 Phase 2 已有可运行的 Planner→[Retrieval|Data]→Analysis 闭环，但**没有任何量化评测**，无法回答面试必问的「你怎么知道检索/系统好不好」。

本任务新增一个**零基础设施、可离线运行**的评测 harness，交付两件能力：

1. **检索评测**：在标注数据集上计算 `recall@k / precision@k / MRR`，并支持按类别拆分。
2. **引用忠实度校验**：纯代码（不调用 LLM）校验 `AnalysisOutput` 里的每个 `[Doc-N]` 引用是否真实指向本次检索到的文档，输出 faithfulness 分数。

设计原则：评测运行器对检索后端无感知（依赖现有 `Retriever` Protocol），以便 Phase 3 接入 hybrid/ES 后能直接做 **BM25-only vs hybrid 消融对比**。

## 2. 范围

**In scope**
- 标注数据集 + 校验。
- 纯函数指标库。
- 检索评测运行器（默认 `InMemoryRetriever`，可注入其它后端）。
- 引用忠实度校验器（离线、无 LLM）。
- CLI 入口 + 一份结果文档 `docs/eval.md`。
- 上述全部的单元/集成测试。

**Out of scope（不要做）**
- RAGAS、faithfulness 的 LLM 评判、answer relevancy。
- 向量检索 / RRF / rerank（属 Phase 3，本任务只搭度量底座）。
- 修改 `services` / `nodes` / `graph` 的现有公开 API（只能新增，不破坏）。

## 3. 新增文件清单

```
data/eval/retrieval_eval.json        # 标注数据集
src/eval/__init__.py
src/eval/metrics.py                  # 纯函数指标
src/eval/dataset.py                  # 数据集加载 + 校验 + Pydantic 模型
src/eval/retrieval_eval.py           # 检索评测运行器
src/eval/citation_audit.py           # 引用忠实度校验（无 LLM）
src/eval/run_eval.py                 # CLI 入口（python -m src.eval.run_eval）
docs/eval.md                         # 评测方法 + 结果表（面试工件）
tests/test_eval_metrics.py
tests/test_eval_dataset.py
tests/test_retrieval_eval.py
tests/test_citation_audit.py
```

## 4. 标注数据集 `data/eval/retrieval_eval.json`

### 4.1 Schema（顶层为 list）

每条用例：

```json
{
  "query_id": "q01",
  "query": "DR007 最近的利率水平是多少？",
  "relevant_doc_ids": ["报告库中真实存在的 doc_id", "..."],
  "category": "factual_lookup",
  "notes": "可选，标注理由"
}
```

- `category` 取值固定为：`factual_lookup | trend_analysis | policy_impact | comparison | multi_hop`（对齐架构文档 ADR-006 的评测分类）。
- **`relevant_doc_ids` 必须是 `data/sample_reports/reports.json` 中真实存在的 `doc_id`**。Codex 需先读取真实语料再标注，不得编造 doc_id。

### 4.2 标注要求

- 至少 **10 条**用例，覆盖全部 5 个类别（建议分布：factual_lookup×3、trend_analysis×2、policy_impact×2、comparison×2、multi_hop×1）。
- 每条用例 `relevant_doc_ids` 至少 1 个、建议 1–3 个。
- query 用自然中文，贴近真实金融提问，且语料里**确实存在**对应答案文档（否则该用例失去意义）。

### 4.3 `src/eval/dataset.py`

- 定义 `EvalCase(BaseModel)`：字段同上；`category` 用 `Literal[...]`。
- 函数 `load_eval_cases(path: Path | None = None) -> list[EvalCase]`，默认路径 `data/eval/retrieval_eval.json`。
- **加载即校验**：传入语料中的全部 `doc_id` 集合，对每条用例校验 `relevant_doc_ids ⊆ 语料 doc_id`；发现未知 doc_id 时抛 `ValueError`，错误信息包含 `query_id` 与缺失的 doc_id。提供 `validate_cases(cases, known_doc_ids) -> None`。
- 提供 `load_corpus_doc_ids(reports_path: Path | None = None) -> set[str]`（直接读 reports.json 取 doc_id，不依赖 Retriever）。

## 5. 指标库 `src/eval/metrics.py`（纯函数，无 I/O）

全部函数输入为「按排名顺序排列的 retrieved doc_id 列表」+「relevant doc_id 集合」，返回 `float`，结果范围 `[0, 1]`，确定性。

```python
def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float: ...
def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float: ...
def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float: ...
def average_precision(retrieved_ids: list[str], relevant_ids: set[str], k: int | None = None) -> float: ...  # 可选(SHOULD)
```

**精确定义**
- `recall@k = |relevant ∩ retrieved[:k]| / |relevant|`。`relevant` 为空 → 抛 `ValueError`（标注集不允许空 relevant）。
- `precision@k = |relevant ∩ retrieved[:k]| / k`。`k <= 0` → 抛 `ValueError`；`k > len(retrieved)` 时分母仍用 `k`（标准定义；命中数按实际算）。
- `reciprocal_rank = 1 / (首个命中相关文档的 1-based 排名)`；无命中 → `0.0`。
- `average_precision`：retrieved 中每个命中位置的 precision@该位置 求均值（除以 `min(|relevant|, k)`）；用于后续 MAP，可选。
- 去重：若 retrieved 含重复 doc_id，按首次出现计、后续忽略（实现里先稳定去重再计算）。

## 6. 检索评测运行器 `src/eval/retrieval_eval.py`

### 6.1 输出模型（Pydantic）

```python
class CaseMetrics(BaseModel):
    query_id: str
    category: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    retrieved_doc_ids: list[str]   # 便于人工核查
    hit_doc_ids: list[str]

class RetrievalEvalReport(BaseModel):
    k: int
    num_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    per_category: dict[str, dict[str, float]]   # category -> {recall_at_k, precision_at_k, mrr}
    cases: list[CaseMetrics]
```

### 6.2 运行函数

```python
async def run_retrieval_eval(
    retriever: Retriever | None = None,   # 默认 InMemoryRetriever()
    cases: list[EvalCase] | None = None,  # 默认 load_eval_cases()
    k: int = 5,
) -> RetrievalEvalReport: ...
```

- 对每条用例：`await retriever.search(query, top_k=k)`，按 `results` 顺序取 `doc_id` 作为 `retrieved_doc_ids`，计算三项指标。
- 聚合 mean / MRR；`per_category` 按类别分组求均值。
- **后端无感知**：通过 `Retriever` 注入，Phase 3 传 hybrid 实现即可做消融，不改本文件。

## 7. 引用忠实度校验 `src/eval/citation_audit.py`（离线、无 LLM）

这是「可审计」叙事的硬证据：现有 `_validate_sources` 只校验「有没有来源标注」，本模块校验「标注是否真实」。

### 7.1 关键对齐约束（务必正确）

`src/graph/nodes.py::build_analysis_context` 把检索文档编号为 `[Doc-{index+1}]`，编号基于 `state["retrieved_docs"]` 的**顺序**。因此校验器必须接收**同一份、同顺序**的 `retrieved_docs`，`[Doc-N]` 合法当且仅当 `1 <= N <= len(retrieved_docs)`。

### 7.2 接口与输出

```python
class CitationAuditResult(BaseModel):
    total_doc_citations: int
    valid_doc_citations: int
    invalid_doc_citations: list[str]   # 形如 ["[Doc-9]"]
    data_citations: int                # "数据:" 类引用计数
    faithfulness_score: float          # valid_doc / total_doc，total 为 0 时记 1.0
    has_uncited_facts: bool            # 是否存在既无 [Doc-N] 也无 数据: 的事实条目

def audit_citations(analysis: AnalysisOutput, retrieved_docs: list[dict]) -> CitationAuditResult: ...
```

- 扫描范围：`analysis.key_data_points[*].source`、`analysis.driving_factors[*].evidence`。（`executive_summary`/`current_state` 可作为 SHOULD 扩展，先不强制。）
- 用正则 `\[Doc-(\d+)\]` 提取所有文档引用编号；越界（`N<1` 或 `N>len(retrieved_docs)`）记为 invalid。
- `数据:` 开头的来源记为 data citation：基础版按存在即计数；**SHOULD（更强）**：若提供 `data_results`，可重载一个变体校验 `数据:XXX` 的 `XXX` 是否出现在 `data_results` 的 `interest_rates/bond_yields/macro` 键中。
- `has_uncited_facts`：任一 `key_data_points.source` 或 `driving_factors.evidence` 既不含 `[Doc-` 也不含 `数据:` 则为 True（与现有 `_has_source_marker` 逻辑一致）。
- `faithfulness_score = valid_doc_citations / total_doc_citations`，`total=0` 时记 `1.0`。

## 8. CLI 入口 `src/eval/run_eval.py`

- `python -m src.eval.run_eval [--k 5]`：跑检索评测，**离线、无需 API Key**，向 stdout 打印汇总表（总体 + per_category），并把 `RetrievalEvalReport` 以 JSON 写入 `docs/eval_report.json`。
- `--live`（可选）：当 `RUN_LIVE_TESTS=1` 且有 `LLM_API_KEY` 时，对一条示例 query 跑真实图，拿到 `AnalysisOutput` 后调用 `audit_citations` 打印忠实度结果；否则跳过并提示。
- argparse 风格与现有 `main.py` 保持一致。

## 9. 测试要求（必须全部新增，且 `uv run pytest` 全绿）

- `tests/test_eval_metrics.py`：用教科书向量验证 recall/precision/RR/AP 的已知数值；覆盖边界（无命中→RR=0、k>len、relevant 为空抛错、k<=0 抛错、重复 doc_id 去重）。
- `tests/test_eval_dataset.py`：① 正常加载真实数据集成功且条数≥10、类别齐全；② 构造一条含不存在 doc_id 的用例，`validate_cases` 抛 `ValueError` 且信息含 query_id。
- `tests/test_retrieval_eval.py`：用 `InMemoryRetriever` + 真实标注集跑 `run_retrieval_eval`，断言：报告结构正确、所有指标 ∈ [0,1]、`num_cases == len(cases)`、`per_category` 含出现过的类别；并对**至少 2 条 factual_lookup** 断言其 gold 文档进入 top-k（`recall_at_k > 0`）。**不要写脆弱的高阈值断言**（如 MRR>0.9）。
- `tests/test_citation_audit.py`：构造一个 `AnalysisOutput`，含合法 `[Doc-1]`、越界 `[Doc-9]`（仅 3 篇 retrieved_docs）、一条 `数据:DR007`、一条无标注事实；断言 invalid 捕获 `[Doc-9]`、`faithfulness_score` 数值正确、`data_citations==1`、`has_uncited_facts is True`；并测 total=0 时 score=1.0。

## 10. 依赖与约束

- **不新增第三方依赖**（仅用标准库 + 已有 pydantic）。若 `average_precision` 实现复杂可标记为 SHOULD 暂缓。
- 不改动现有文件的公开行为；如需复用 `InMemoryRetriever`/`AnalysisOutput`，直接 import，不复制逻辑。
- 全部中文注释/docstring；`uv run ruff check .` 必须通过。
- 检索评测、指标、引用校验三者**离线可跑**（不依赖 API Key）；仅 `--live` 引用审计需要 Key 且必须可跳过。

## 11. 验收标准（Definition of Done）

1. `uv run pytest` 全绿（含新增 4 个测试文件），`uv run ruff check .` 通过。
2. `uv run python -m src.eval.run_eval` 在**无 API Key**环境下打印总体 + 分类指标表，并生成 `docs/eval_report.json`。
3. 标注集 ≥10 条、5 类齐全、所有 `relevant_doc_ids` 真实存在；故意写错 doc_id 会被校验拦截。
4. 引用审计能捕获伪造/越界的 `[Doc-N]`，并给出 faithfulness 分数。
5. 新增 `docs/eval.md`：说明评测方法、指标定义、当前 BM25 基线的结果表，并写明「Phase 3 如何扩展为 hybrid 消融与 RAGAS」。
6. `README.md` 开发进度区补一行：评测 harness（检索指标 + 引用忠实度）已就绪。

## 12. 面试叙事钩子（写进 docs/eval.md，供讲解）

- 「评测先行」：对齐架构 ADR-006，先有度量再优化。
- 「可审计」：引用忠实度是纯代码校验，不靠 LLM 自评，能证明每个结论可回溯到真实检索文档。
- 「为消融而设计」：运行器对 `Retriever` 后端无感知，Phase 3 接 hybrid 后同一套 harness 直接产出 BM25-only vs hybrid 的 recall/MRR 对比。

## 13. 建议实现顺序（Codex）

1. `metrics.py` + `test_eval_metrics.py`（纯函数，最稳）。
2. `dataset.py` + 标注 `retrieval_eval.json` + `test_eval_dataset.py`。
3. `retrieval_eval.py` + `test_retrieval_eval.py`。
4. `citation_audit.py` + `test_citation_audit.py`。
5. `run_eval.py` + `docs/eval.md` + `docs/eval_report.json` + README 一行。
6. 跑 `pytest` / `ruff`，对照第 11 节自检。
```
