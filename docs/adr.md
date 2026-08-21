# 架构决策记录

## ADR-001：Phase 2 先实现轻量检索基线，而不是直接接 ES/Milvus

状态：已采纳

背景：完整方案需要 BM25、向量检索、RRF、rerank 和评估体系。如果 Phase 2 直接引入 ES、Milvus、BGE-M3，会把主要风险变成基础设施安装和模型服务调试，反而遮住 Agent 编排、工具契约和测试设计这些面试核心能力。

决策：Phase 2 首版使用内存版 BM25 和样例金融语料，固定 `Retriever` 接口；后续追加 Dense 与 RRF Hybrid，仍保持同一个接口。Phase 3 在同一接口后替换为生产级 ES/Milvus、BGE-M3 和 rerank。

结果：当前系统可以快速跑通端到端工作流，并用测试证明不是固定 stub；同时保留未来切换重型检索后端的扩展点。

面试表达：这是有意设计的 baseline，不是最终检索质量。重点展示“先稳定契约，再替换实现”的工程路径。

## ADR-002：Planner 使用 function calling 结构化输出，业务工具仍确定性编排

状态：已采纳

背景：金融分析要求任务计划可校验、可追溯。早期实现曾用 Planner JSON 模式规避 Qwen tool calling 兼容性问题；随着当前 Qwen OpenAI-compatible function calling 路径可用，Planner 可以切到更贴近生产 Agent 框架的结构化输出方式。但业务工具调用仍不能交给模型自由发挥，否则图路由、失败降级和测试可复现性都会变差。

决策：Planner 使用 LangChain `with_structured_output(..., method="function_calling")` 返回
`PlannerProposal`。代码先做 Pydantic 校验与一次带错误信息重试，再由纯函数 `compile_plan` 将候选计划编译为
`ExecutionPlan`：参数类型化、别名归一、重复任务合并、策略校验、能力集合和执行模式编译均在此完成；
retrieval/data 节点只消费 `ExecutionPlan`，由代码确定性调用工具；analysis 输出 `AnalysisOutput` JSON，再渲染为 Markdown 报告。

结果：Planner 更贴近主流生产级 Agent 的 structured output 方式，同时系统仍保留可测试、可复现、可降级的执行路径。

面试表达：function calling 只产生候选计划，不产生可执行命令；真正的检索、数据等业务工具仍由
ExecutionPlan 和 LangGraph 节点确定性调用。这是把 Agent 应用做成生产系统时必须保留的控制面。

## ADR-003：MCP 层保持薄包装，业务逻辑留在服务层

状态：已采纳

背景：如果把检索和数据逻辑直接写在 MCP `@tool` 函数里，会导致业务逻辑难以单测，也无法被本地图执行路径复用。

决策：服务层定义 `Retriever` 和 `MarketDataStore`；MCP Server 只负责参数接收、调用服务层、返回 JSON 字符串；LangGraph 节点只依赖 `ToolRouter` 抽象。

结果：同一套工具能力可以通过 `DirectToolRouter` 快速测试，也可以通过 `MCPToolRouter` 以 stdio MCP 方式跨进程调用。

面试表达：MCP 不是为了简历堆术语，而是工具边界标准化。Direct 是开发快路径，MCP 是分布式和跨客户端复用路径。

## ADR-004：以 `ExecutionPlan` 作为唯一路由真值

状态：已采纳

背景：LLM 的候选任务、复杂度和自由参数都可能不完整、矛盾或不符合服务端约束。如果图路由直接读取
`PlannerProposal`，模型随机性会进入工具执行层，导致行为难以解释和测试。

决策：删除 `needs_retrieval`、`needs_data`、`needs_direct_analysis` 和未参与调度的 `priority`。Planner 只输出
`PlannerProposal`；`compile_plan` 产出带 `capabilities`、`execution_mode`、类型化任务参数、版本和编译留痕的
`ExecutionPlan`。图路由只读取 `execution_mode` 与 `capabilities`，不再读取 Proposal 的复杂度或任务列表。

结果：路由逻辑更简单，测试可直接覆盖空计划兜底、参数别名归一、重复任务合并、冲突拒绝、范围外能力拒绝和双路并行等关键场景。

面试表达：模型输出是 Proposal，不可信；代码把它编译为 ExecutionPlan 后才允许执行，避免把随机性传递到图执行层。

## ADR-005：分析输出必须结构化并带来源标注

状态：已采纳

背景：项目定位强调可追溯和可审计。如果 analysis 只是自由文本，即使检索和数据做得再好，最终输出仍可能丢失来源。

决策：analysis 节点要求 LLM 输出 `AnalysisOutput` JSON；关键数据点和驱动因素证据必须包含 `[Doc-N]` 或 `数据:`；校验失败时重试一次，再失败则生成低置信度保底报告。

结果：报告可读性仍由 Markdown 渲染保证，事实边界由 Pydantic 和来源校验保证。

面试表达：金融场景不能只追求“答得像”，必须知道每个判断来自哪里。
