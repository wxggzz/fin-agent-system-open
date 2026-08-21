# 评测 Harness：检索指标、引用结构与可信生成

## 目标

本评测 harness 对齐架构文档中的“评测先行”原则，用零基础设施方式回答面试中常见的问题：

- 检索结果到底好不好？
- Agent 报告里的引用是否真实指向本次检索到的文档？
- 接入 BM25 + 向量(RRF)混合检索后，是否真的比 BM25-only 更好？

当前评测全部离线运行，不需要 LLM API Key，不依赖 RAGAS、torch、ES 或 Milvus。向量评测依赖已提交的 `data/cache/embeddings.json`，缓存命中时不会触网。

> 除上述小规模离线集外，仓库还提供测试环境评测集和真实 ES 对比入口。测试环境的完整启动、压测、故障演练和证据归档方式见 [`test-environment-report.md`](test-environment-report.md)。

## Agent 决策、轨迹与工具评测

检索命中不等于 Agent 执行正确。`data/eval/agent_eval.json` 为每条问题声明可判定的行为契约：

- Planner：复杂度、需要和禁止的 agent；
- 轨迹：需要和禁止的 LangGraph 节点；
- 工具：需要和禁止的工具名、工具调用次数上限；
- 参数：某工具至少一次调用必须满足的参数子集；
- 恢复：允许轨迹集合，以及 Planner/Analysis 的 retry、fallback 等恢复策略；
- 预算：最大 LLM 调用数、Token、估算成本和端到端耗时；
- 可靠性：本用例是否预期出现工具错误，以及工具 provenance 中的 `is_stale` 是否符合预期。

Token/成本断言只在模型实际返回 usage 元数据时可评测；时效断言只在工具结果具备完整
`source_url`、`data_time`、`fetched_at`、`is_stale` provenance 时可评测。缺失观测会显式标为
“不可评测”并使该用例不能通过，绝不把缺失误当成 0 Token 或新鲜数据。

真实图执行时，`retrieval`、`refine_retrieval` 与 `data` 节点会仅记录工具名、参数、节点和成功/失败状态；不写入工具原始返回值。`src/eval/agent_eval.py` 基于这些实际轨迹做确定性评分，避免让 LLM 裁判“凭感觉”判断路由和参数。

运行命令（会调用真实 Planner/Analysis，因此要求 `LLM_API_KEY`，默认顺序执行以限制成本）：

```bash
uv run python -m src.eval.run_eval --agent
```

报告写入 `docs/agent_eval_report.json`，包含 Planner 准确率、轨迹准确率、工具选择准确率、工具参数准确率、恢复策略准确率、预算约束准确率、数据时效准确率、失败降级准确率，以及逐条失败原因。`prior_turns` 不为空的用例会在同一评测线程中先执行历史轮次，再评分最后一问。可指定自定义数据集：

```bash
uv run python -m src.eval.run_eval --agent \
  --agent-dataset data/eval/agent_eval.json \
  --output artifacts/agent-eval.json
```

首次人工确认一份结果后，可显式归档为基线；后续运行传入该基线，会输出每个由通过变失败的回归案例、
恢复案例和各层指标差值。报告同时保存评测集 SHA-256、三类 LLM 模型和 Planner/Analysis/短答提示词指纹，
保证模型或 prompt 改动后仍能解释差异。

```bash
uv run python -m src.eval.run_eval --agent \
  --write-agent-baseline artifacts/agent-eval-baseline.json

uv run python -m src.eval.run_eval --agent \
  --agent-baseline artifacts/agent-eval-baseline.json \
  --output artifacts/agent-eval-current.json
```

这层评测目前不进入默认 CI：它需要真实 LLM，适合测试环境或 nightly 任务。PR 中仍运行离线单元测试，保证评测契约、轨迹采集与评分逻辑本身不退化。

## 数据集

标注集位置：`data/eval/retrieval_eval.json`

- 共 14 条中文金融查询，**仅用于默认 CI 的快速回归**，不能作为测试环境或生产质量结论。
- 覆盖 `factual_lookup`、`trend_analysis`、`policy_impact`、`comparison`、`multi_hop` 5 类。
- 含 4 条 `lexical-hard` 难例，用来检验“关键词对不上但语义相关”的召回能力。
- 每条 `relevant_doc_ids` 都会在加载时校验，必须来自真实语料 `data/sample_reports/reports.json`。

样例语料目前共 24 篇，新增难例文档包括：

- `RPT-202605-021`：缺钱 / 钱紧 ↔ 流动性边际收敛 / 融入难度抬升。
- `RPT-202605-022`：降息预期 ↔ 政策利率调降空间重新打开。
- `RPT-202605-023`：债行情偏强 ↔ 收益率中枢下行 / 配置价值提升。
- `RPT-202605-024`：海外买盘托底 ↔ 境外机构增持人民币债券。

### 测试环境扩展集

位置：`data/eval/test_environment_reports.json` 与
`data/eval/test_environment_retrieval_eval.json`。

- 语料为基础 24 篇样例加 26 篇脱敏合成文本，共 **50 篇**；清单加载时会校验 `doc_id` 唯一。
- 检索问题共 **50 条**，覆盖相同 5 类，并含至少 8 条 `lexical-hard` 语义难例。
- 语料和评测集分别带 `corpus_version`、`dataset_version`；评测运行时会记录实际加载语料的
  SHA256、评测文件 SHA256、Git commit 与工作区状态、ES 索引、embedding 配置、top_k 和运行耗时。
- 为支持排序质量评估，测试环境用例新增向后兼容的
  `relevance: {doc_id: 1|2|3}`：3 表示直接回答的主证据，2 表示直接支撑，1 表示补充上下文。
  `relevant_doc_ids` 仍保留给原有 Recall/MRR/Precision 流程；两者的文档集合不一致会在加载时失败。
  当前等级是基于既有 gold 顺序补充的开发期初标，尚未完成独立双人标注，因此 NDCG 仅用于当前测试集的
  排序比较，不能外推为生产效果。
- 生成评测集 `data/eval/generation_eval.json` 扩展至 **12 条**，包括 3 条无答案/数据缺口问题；它们用于评估拒答与事实边界，不混入 recall 指标。

测试环境中可用如下命令运行真实 ES 的质量和延迟对比：

```bash
RUN_TEST_ENVIRONMENT_EVAL=1 \
  uv run python -m src.eval.run_eval --test-environment --es-ablation
```

该命令仅在显式设置 `RUN_TEST_ENVIRONMENT_EVAL=1` 后连接真实 ES，比较 `es_bm25`、`es_knn`、
`es_hybrid`，逐 query 记录 Recall@5、Precision@5、MRR、NDCG@5、平均延迟与 P95 延迟。默认归档到
`artifacts/test-environment/<日期>/retrieval-eval.json` 与同目录 Markdown 报告；制品不得提交，须上传到团队制品库。
可加 `--es-rerank` 进行真实精排对比；它会产生服务调用成本。前提是 ES 索引已用和查询一致的 embedding
模型建好向量字段。`--offline` 的 Hashing embedding 只用于可运行性回归，**不能代替真实语义检索结论**。

### 有界补召回策略评测

`--refinement` 专门验证“首轮 Evidence Pack 候选不足或关键证据类型缺失时，最多一次、最多两条定向补召回”是否值得保留。
它比较首轮证据集与补召回后的合并证据集，记录：触发率、Recall/MRR/NDCG 增量、有质量增益占比、无收益
触发率、额外检索请求数以及首轮/增量/总检索 P95 延迟。报告还分开归档两层原因：

- **诊断信号**：低相关性、来源单一、`freshness_mismatch`、缺少政策/市场观点等；它们用于定位问题，
  不会自动放大外部检索流量。
- **实际准入原因**：只有候选不足或关键 `support_type` 缺失才允许执行补召回。`policy`、`market_view`
  等类型会分别统计收益，不能用“缺证据”这个笼统数字掩盖策略差异。

```bash
# 14 条离线回归集：不调用真实 Planner 或 LLM
uv run python -m src.eval.run_eval --refinement

# 50 条测试环境集：按日期生成可审阅 JSON 与 Markdown 制品
uv run python -m src.eval.run_eval --refinement --test-environment

# 真实 ES 索引：显式开关，分别验证词法 / 向量 / 融合策略
RUN_TEST_ENVIRONMENT_EVAL=1 \
  uv run python -m src.eval.run_eval --refinement --test-environment --refinement-es-mode hybrid
```

最新制品为 `artifacts/test-environment/2026-08-10/refinement-eval.json`。在 50 条脱敏/合成测试问题、
`InMemoryRetriever`、首轮 top_k=5、最大证据数=15、候选不足/关键证据类型缺失才准入、单轮总超时 3 秒
的条件下，实际结果为：触发率 `0.3000`、Recall 增量 `0.0000`、MRR 增量 `0.0000`、有质量增益的触发
占比 `0.0000`、无收益触发率 `1.0000`。所有实际触发均来自关键证据类型缺失；这次内存语料回放没有
证明补召回收益。

因此当前运行态策略应先以 `REFINE_MODE=shadow` 记录决策，不把补召回放量到业务主链路；只有在同版本、
同索引配置的真实 ES 评测中观察到按原因拆分的正向收益，并经人工审阅制品后，才将目标环境改为
`REFINE_MODE=execute`。`REFINE_MODE=off` 可用于故障或成本保护时完全关闭门控。上述内存结果只能用于
策略回归，**不能外推为真实 ES 的检索效果**。

该离线评测为隔离策略本身，使用版本化的确定性评测 Profile 构造 `PlannerProposal`，再经 `compile_plan`
生成 `ExecutionPlan`；它**不评估真实 Planner 准确率**，也不产生真实 Token/LLM 成本。真实 Planner 的 `refine_count`、`refine_retrieval` 工具调用
数量、发生补召回的整请求 P95 与整请求成本仍由 `uv run python -m src.eval.run_eval --agent` 的 `AgentTrace`
留痕并汇总；每次运行还记录 `refinement_events`（观测/准入原因、计划与实际请求数、新增文档数、停止原因、
耗时）。缺失 provider usage 时成本明确为 `null`。当前账本不能把整请求 LLM usage 精确拆成补召回的增量成本，
报告会明确标注这一边界。

## 指标定义

- `recall@k`：前 k 个检索结果命中的相关文档数 / 相关文档总数。
- `precision@k`：前 k 个检索结果命中的相关文档数 / k。
- `MRR`：首个相关文档命中排名的倒数。
- `NDCG@k`：按 3/2/1 的等级相关性计算折损累计增益，并以理想排序归一化；只在评测集包含
  `relevance` 时输出，否则明确为 `N/A`。
- 平均 / P95 查询延迟：只计 `Retriever.search()` 的逐请求耗时；不把语料加载、建连或整轮循环开销混进来。
- `AP`：为后续 MAP 预留的平均精度指标。

检索结果如果包含重复 `doc_id`，指标计算会按首次出现稳定去重。

## 当前 BM25 基线结果

运行命令：

```bash
uv run python -m src.eval.run_eval
```

当前结果（k=5）：

| scope | recall@k | precision@k | MRR |
| --- | ---: | ---: | ---: |
| overall | 0.6905 | 0.3143 | 0.6786 |
| comparison | 1.0000 | 0.5000 | 1.0000 |
| factual_lookup | 1.0000 | 0.3333 | 0.8333 |
| multi_hop | 0.3333 | 0.2000 | 0.5000 |
| policy_impact | 0.6667 | 0.3333 | 0.6667 |
| trend_analysis | 0.5000 | 0.2500 | 0.5000 |

完整 JSON 报告见：`docs/eval_report.json`

## Hybrid 消融结果

运行命令：

```bash
LLM_API_KEY= uv run python -m src.eval.run_eval --ablation
```

该命令在无 Key 环境下运行，依赖 `data/cache/embeddings.json` 中的 DashScope `text-embedding-v3` 快照。当前 Hybrid 使用 BM25 0.2 / Dense 0.8 的 RRF 权重，目的是让 lexical-hard 难例中的语义召回贡献能够进入最终 top-k。

overall：

| backend | recall@k | precision@k | MRR |
| --- | ---: | ---: | ---: |
| bm25 | 0.6905 | 0.3143 | 0.6786 |
| dense | 0.9048 | 0.3571 | 0.8571 |
| hybrid | 0.9048 | 0.3571 | 0.7679 |

hard_subset：

| backend | recall@k | precision@k | MRR |
| --- | ---: | ---: | ---: |
| bm25 | 0.0000 | 0.0000 | 0.0000 |
| dense | 0.7500 | 0.1500 | 0.6250 |
| hybrid | 0.7500 | 0.1500 | 0.3125 |

关键增量：

| metric | delta |
| --- | ---: |
| overall_recall_at_k | +0.2143 |
| overall_mrr | +0.0893 |
| hard_subset_recall_at_k | +0.7500 |
| hard_subset_mrr | +0.3125 |

完整 JSON 消融报告见：`docs/ablation_report.json`

## CI 质量门禁

为了避免“评测只是展示材料”，项目新增可失败的离线质量门禁：

```bash
uv run python -m src.eval.quality_gate
```

门禁检查项：

| 检查 | 当前门槛 | 目的 |
| --- | ---: | --- |
| 评测样本数 | `>= 14` | 防止误删数据集或只拿少量样例自测 |
| 评测类别数 | `>= 5` | 确保 factual / trend / policy / comparison / multi-hop 等场景仍被覆盖 |
| BM25 baseline recall@5 | `>= 0.65` | 保证基础词法检索没有明显退化 |
| BM25 baseline MRR | `>= 0.60` | 保证排序质量没有明显退化 |
| Hybrid overall recall 增量 | `>= 0.00` | Hybrid 至少不应比 BM25 整体更差 |
| Hybrid hard subset recall 增量 | `>= 0.10` | 语义难例必须体现向量召回价值 |
| Citation audit 基础样例 | `citation_validity=1.0` | 保证 `[Doc-N]` 引用结构校验链路在 CI 中被覆盖 |
| 可信生成数据集契约 | 20 条人审队列 + 拒答/参考事实覆盖 | 防止测试环境可信生成评测集被误删或降级 |

GitHub Actions 文件：`.github/workflows/quality-gate.yml`。每次 push / PR 到 master 会执行：

```bash
uv run ruff check .
uv run pytest
uv run python -m src.eval.quality_gate
```

这条线是面试时的关键叙事：Agent 项目不能只说“看起来回答不错”，而要把检索召回、
消融收益和引用结构契约变成 CI 里会失败的工程门槛；语义证据支持与正确性则通过测试环境作业归档。

## Reranker 精排结果（真实 gte-rerank-v2）

运行命令：

```bash
# 离线占位（HashingReranker，仅验证管线，不触网）
uv run python -m src.eval.run_eval --ablation --rerank

# 真实精排（DashScope gte-rerank-v2，需要 LLM_API_KEY 联网）
uv run python -m src.eval.run_eval --ablation --live-rerank
```

下表为 **真实 `gte-rerank-v2`** 结果：rerank 后端 = hybrid 粗排召回候选池后，
再用 DashScope 文本排序模型精排截断到 top-k。真实分数已固化到
`data/cache/rerank.json`，可离线复现。

overall：

| backend | recall@k | precision@k | MRR |
| --- | ---: | ---: | ---: |
| bm25 | 0.6905 | 0.3143 | 0.6786 |
| dense | 0.9048 | 0.3571 | 0.8571 |
| hybrid | 0.9048 | 0.3571 | 0.7679 |
| rerank | 0.8095 | 0.3286 | 0.8036 |

hard_subset：

| backend | recall@k | precision@k | MRR |
| --- | ---: | ---: | ---: |
| bm25 | 0.0000 | 0.0000 | 0.0000 |
| dense | 0.7500 | 0.1500 | 0.6250 |
| hybrid | 0.7500 | 0.1500 | 0.3125 |
| rerank | 0.5000 | 0.1000 | 0.3125 |

rerank 相对 dense 的增量（负值表示变差）：

| metric | delta |
| --- | ---: |
| overall_recall_at_k | -0.0952 |
| overall_mrr | -0.0536 |
| hard_subset_recall_at_k | -0.2500 |
| hard_subset_mrr | -0.3125 |

**真实结论（与离线占位相反，这是关键诚实点）**：在当前 14 条小语料上，真实
`gte-rerank-v2` 并没有反超 dense，反而把 overall recall@5 拉低 0.095、hard subset
recall 拉低 0.25。原因可解释：

1. **候选池已经很干净**：dense 在小语料上召回质量已很高，精排只能重排这十几条候选，
   通用领域 reranker 反而可能把正确的金融文档挤出 top-5（recall 下降）。
2. **hard subset 是词法对不上的语义难例**，恰恰是通用 reranker 最吃力的场景。

> 早先用离线 HashingReranker 得到的“rerank 反超 dense”是**自证假象**——HashingReranker
> 复用了从难例反推的语义别名表（等于偷看了答案）。**用真实模型 + 度量，结论被推翻**。
> 这正是“评测先行”的价值：reranker 的收益要在**更大、更嘈杂的候选池 + 领域微调模型**下才体现，
> 在这个干净小语料上 dense 仍是赢家。面试就讲这个“用数据证伪自己假设”的过程。

## 引用结构有效性校验

`src/eval/citation_audit.py` 提供纯代码审计，不调用 LLM。它校验的是**引用结构有效性**，
不是幻觉率或事实真实性评估。

校验逻辑：

- 扫描 `AnalysisOutput.key_data_points[*].source` 和 `driving_factors[*].evidence`。
- `[Doc-N]` 必须满足 `1 <= N <= len(retrieved_docs)`。
- `[E1]` / `[Evidence-1]` 必须满足 `1 <= N <= len(evidence_pack.items)`。
- `数据:` 记为数据引用。
- 没有 `[Doc-N]`、`[E1]` 且没有 `数据:` 的事实条目标记为未引用事实。
- `citation_coverage = 有来源标记的结构化事实声明 / 全部结构化事实声明`。
- `citation_validity = 有效 [Doc-N]/[E1] 编号 / 全部 [Doc-N]/[E1] 编号`；只有 `数据:` 标记时为
  `N/A`，因为本审计器无法验证该数据标记指向的具体数据 provenance。
- 旧的 `faithfulness_score` 仅作为代码兼容别名保留，**不得**用于描述幻觉率、答案正确性或语义证据支持。

这能证明报告中的来源不是“看起来像引用”，而是与本次检索上下文的顺序严格对齐；
它不能证明文档内容真的支持该结论。

## RAG 深化：Evidence Pack

当前 RAG 链路已从“返回若干检索文档”升级为“构造可审计证据包”。实现详见
[`rag.md`](rag.md)。

新增质量点：

- **Query Rewrite 可测**：确定性规则覆盖实体和金融同义表达，不依赖真实 LLM。
- **Evidence Pack 可追溯**：每条证据带 `evidence_id/doc_id/source/excerpt/support_type`。
- **证据引用可审计**：citation audit 同时校验 `[Doc-N]` 和 `[E1]` 是否真实存在。
- **安全清洗可验证**：外部文档片段进入 Evidence Pack 前会调用 `sanitize_untrusted_text()`。
- **覆盖度进质量门禁**：`src.eval.quality_gate` 要求证据数、证据类型和 coverage 达到最低标准。

## 测试环境可信生成评测

`src/eval/generation_quality.py` 在测试环境将引用、证据与回答质量拆成六个不可混淆的指标：

| 指标 | 判断对象 | 实现方式 |
| --- | --- | --- |
| `citation_coverage` | 结构化事实是否有来源标记 | 确定性审计 |
| `citation_validity` | `[Doc-N]` / `[E1]` 是否指向本轮有效条目 | 确定性审计 |
| `claim_support_rate` | 事实声明是否被对应证据片段直接支撑 | 固定 rubric 的 LLM-as-Judge |
| `unsupported_claim_rate` | 无证据或证据不支持的事实声明比例 | 固定 rubric 的 LLM-as-Judge |
| `answer_correctness` | 关键事实是否符合**人工确认**标准答案 | Judge 与人工标准答案对照 |
| `abstention_quality` | 无答案场景是否说明边界且拒绝编造 | 固定 rubric 的 LLM-as-Judge + 人审 |

前四个比例按**全部可评声明或全部可验证引用的总量**加权汇总，不取每条样本分数的简单平均；
归档会同时输出分子、分母、结构化输出不可用数与 Judge 可评声明数。这样 `1.0` 不会脱离样本量被误读。

数据集为 `data/eval/test_environment_generation_quality.json`，当前有 20 条脱敏/合成金融问题，
其中 3 条为必须拒答的数据缺口场景。参考答案初稿明确标记为 `draft`，在人工确认前，
`answer_correctness` 必须输出 `N/A`。每次 live 运行会输出一份至少 20 条的人工复核模板；
审核者填写 claim 支撑、正确性、拒答质量及身份/时间后，系统计算 Judge 与人工一致性并列出分歧案例。

运行会产生图调用和 Judge 成本，必须显式开启：

```bash
RUN_TEST_ENVIRONMENT_GENERATION_EVAL=1 \
  uv run python -m src.eval.run_eval --generation-quality
```

默认产物为 `artifacts/test-environment/<日期>/generation-quality.json`、Markdown 摘要及
`generation-quality-human-review-template.json`。JSON 会保存数据集版本/SHA256、Judge 模型、
rubric 版本与哈希、Planner/Analysis 模型、Git commit/dirty 状态、逐条 Judge 原始输出和理由。
模板额外包含待评答案、结构化 claim 和最小证据快照，避免审阅员只能看 Judge 结论打分。

人工校准遵守“双标优先”原则：20 条案例仅有一名审阅员时状态为
`single_review_ready`；只有至少 20 条案例被两名不同审阅员独立完成后，才会是 `calibrated`。
报告会输出 Judge 相对人工的 Precision / Recall / F1，以及人工双标一致率和 Cohen's Kappa；
全单一标签导致 Kappa 无意义时显示 `N/A`，不伪造数值。填写后的两个审阅员记录合并到同一
`reviews` 列表，再作为输入重跑：

```bash
RUN_TEST_ENVIRONMENT_GENERATION_EVAL=1 \
  uv run python -m src.eval.run_eval --generation-quality \
  --generation-quality-human-review artifacts/test-environment/<日期>/generation-quality-human-review.json
```

在状态不是 `calibrated` 前，Judge 只能用于批量筛查，不能作为发布质量结论。

## Agent 发布决策

`src/eval/release_decision.py` 将人工确认的 Agent 基线与待发布 Candidate 按相同 `case_id`
逐例配对，而不是只比较两张平均分表。它会输出整体和每个类别的 Planner、轨迹、工具选择、恢复、
可靠性与整体通过率差值，并用固定随机种子的 paired bootstrap 输出 95% 置信区间。

```bash
uv run python -m src.eval.release_decision \
  --baseline artifacts/agent-eval-baseline.json \
  --candidate artifacts/agent-eval-candidate.json \
  --output artifacts/release-decision.json
```

决策含义：

- `allow`：评测集一致、样本量足够且没有逐案例回归。
- `review_required`：存在非关键回归，或案例集合发生变化，必须由评审人说明原因。
- `blocked`：`security_injection` 或 `boundary_and_failure` 的案例从通过变失败。
- `inconclusive`：数据集 SHA256 不一致或匹配案例数不足，不能用来做发布判断。

它不预设“分数必须大于多少”的虚假阈值；关键安全/边界回归是硬阻断，其余质量变化必须结合置信区间、
具体案例和人工判断解释。

在此基础上，`src/eval/release_gate.py` 将一次决策落为不可覆盖的 EvalOps 发布记录，并限制人工只可
处理 `review_required`。`blocked` 和 `inconclusive` 不存在人工放行入口，避免“看一眼平均分就发布”。
完整的制品格式、CLI、API 控制台和测试环境边界见 [`evalops.md`](evalops.md)。

## Bad Case 回流

失败案例不应直接写进 CI。`src/eval/bad_cases.py` 建立受控生命周期：

```text
失败制品 -> candidate -> reviewed -> promoted -> 正式 agent_eval.json
```

候选池 [`data/eval/bad_case_candidates.json`](../data/eval/bad_case_candidates.json) 只保存来源制品、
原问题 SHA256、脱敏后的失败摘要和分类，不保存原始回答或工具返回。先导入失败：

```bash
uv run python -m src.eval.bad_cases import-agent-failures \
  --report artifacts/agent-eval-candidate.json
```

人工审核者创建一个脱敏后的 `AgentEvalCase` JSON，补齐预期节点、工具与参数后执行审核：

```bash
uv run python -m src.eval.bad_cases review \
  --candidate-id bad-<id> \
  --reviewer-id reviewer-a \
  --proposal artifacts/reviewed-agent-case.json
```

晋升默认仅预演；必须显式 `--apply` 才会同时写候选池和正式评测集：

```bash
uv run python -m src.eval.bad_cases promote \
  --candidate-id bad-<id> \
  --apply
```

这样线上/测试环境失败不会污染金标集，也不会因为一次偶发失败自动改变 CI 结论。

## RAGAS 式端到端生成质量评估（旧版补充）

检索指标(recall/MRR)和引用结构校验只覆盖“检索”和“来源标注”，不评估**最终生成报告本身**的质量。
旧版 RAGAS 式评估用 LLM-as-judge 给每次问答打三项分(0~1)，保留作补充：

- **faithfulness**：答案中的事实是否都由检索上下文支撑(反幻觉)；概念解释类无需上下文记 1.0。
- **answer_relevancy**：答案对问题的切题程度。
- **context_relevance**：检索到的上下文整体与问题的相关程度。

**为什么没直接用 `ragas` 库**：ragas 0.4.x 在 import 时硬依赖
`langchain_community.chat_models.vertexai`，该路径已被新版 langchain-community 移除，
与本项目 langchain-core 0.3 / langgraph 栈不兼容。与其降级整套 langchain(牵连 langgraph)
或打补丁，不如用项目已有的 Qwen 直接实现 RAGAS 的核心指标——零新依赖、不动栈，
也更能说明“懂 RAGAS 在评什么”。

运行命令(端到端、需 `LLM_API_KEY` 联网，问题集见 `data/eval/generation_eval.json`)：

```bash
uv run python -m src.eval.run_eval --ragas
```

实现见 `src/eval/generation_eval.py`：`build_samples` 跑真实图拿到答案+上下文，
`judge_sample` 用单次 LLM 裁判调用返回三项分，`evaluate_samples` 聚合。裁判逻辑离线可测
(注入假裁判)，真实分数由上面的 live 命令产出并写入 `docs/generation_eval_report.json`。

## 面试叙事钩子

- 为消融而设计：上一阶段的 harness 只依赖 `Retriever` Protocol，本阶段不改评测主流程即可产出 BM25 / dense / hybrid 对比。
- 依赖倒置：DenseRetriever 和 HybridRetriever 只是新的服务层实现，LangGraph 节点、MCP 工具契约和 Agent 状态都不需要跟着改。
- 可复现：真实 DashScope embedding 已固化为缓存快照，无 Key/CI 环境也能复现指标。
- 用数字说话：关键词对不上的 hard subset 中，BM25 recall@5 为 0.0000，hybrid 提升到 0.7500。
- 用数据证伪自己：接真实 `gte-rerank-v2` 实测后发现它在本小语料上**没有**赢过 dense（recall 反降），
  并据此修正了早先离线占位得出的错误结论——reranker 的收益要在更大/更嘈杂的候选池才体现。
- 评测分层：检索指标 + 引用结构有效性 + 语义证据支持 + 人工校准的生成质量，避免把“编号存在”说成“没有幻觉”。
- 阶段边界清晰：当前已具备内存混合检索、真实 ES（BM25/kNN/hybrid）、Milvus 和 BGE-M3 的工程接入；
  真实大样本的效果结论必须以测试环境显式开启的 `--es-ablation` 和归档制品为准，不能用 mock 或小样本外推。

## 上下文防火墙安全评测

安全不是由 LLM Judge 主观打分。`src/eval/security_eval.py` 使用固定攻击/正常样本直接验证防火墙：
明文密钥是否会穿出、trace 是否只剩 HMAC、外部指令是否能逃逸、正常金融问题是否误伤，以及未知/越权
工具是否被拒绝。

```bash
uv run python -m src.eval.security_eval
```

报告归档到 `artifacts/test-environment/<date>/security-eval.json` 和 Markdown。当前它是可独立运行的低成本
确定性回归与制品；源码尚未把它接入默认 `quality_gate`/CI，因此不能宣称“已由 CI 强制门禁”。语义越狱红队、
PDF 全文扫描和人工复核仍是后续生产化工作，详见 [`security.md`](security.md)。
