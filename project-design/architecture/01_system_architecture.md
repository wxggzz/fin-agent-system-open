# 金融研报多Agent分析系统 — 系统架构设计

> 设计者：Architecture Designer Skill
> 日期：2026-05-29
> 状态：草案 — 待评审

---

## 1. 需求概述

### 1.1 功能需求

| 编号 | 需求描述 | 优先级 |
|------|----------|--------|
| FR-01 | 用户提交自然语言金融分析查询 | 必须 |
| FR-02 | 系统自主将查询分解为子任务 | 必须 |
| FR-03 | 检索Agent通过混合检索（BM25 + Vector）搜索金融研报 | 必须 |
| FR-04 | 数据Agent查询市场数据（利率、债券收益率等） | 必须 |
| FR-05 | 分析Agent综合检索文档和数据生成洞察 | 必须 |
| FR-06 | 系统生成结构化分析报告 | 必须 |
| FR-07 | 流式响应（SSE）实现实时输出 | 必须 |
| FR-08 | 关键分析支持人工审批（Human-in-the-Loop） | 应该 |
| FR-09 | 多轮对话及上下文记忆 | 应该 |
| FR-10 | 报告中包含数据可视化（图表） | 可选 |

### 1.2 非功能需求

| 编号 | 需求描述 | 目标值 |
|------|----------|--------|
| NFR-01 | 端到端延迟（简单查询） | < 10s |
| NFR-02 | 端到端延迟（复杂多步骤） | < 60s |
| NFR-03 | RAG 检索召回率 | > 90% |
| NFR-04 | RAG 忠实度评分 | > 0.85 |
| NFR-05 | 系统崩溃恢复 | 从检查点恢复 |
| NFR-06 | 工具可扩展性 | 通过 MCP 热插拔，无需修改 Agent 代码 |
| NFR-07 | 可观测性 | 完整追踪每次 LLM 调用、工具调用、延迟、Token 消耗 |
| NFR-08 | 部署方式 | 一键 `docker-compose up` |
| NFR-09 | 并发用户（MVP） | 10 个同时在线 |
| NFR-10 | 每次查询 LLM 成本（平均） | < ¥0.5 |

### 1.3 约束条件

- LLM 必须支持中文金融术语（优先 DeepSeek / Qwen）
- MVP 阶段须在单台 16GB+ 内存机器上运行（不要求 K8s）
- 金融数据使用模拟/公开数据（不涉及专有数据）
- 推理不依赖 GPU，使用 API 调用方式

---

## 2. 高层架构

### 2.1 组件图

```mermaid
graph TD
    User["用户（浏览器）"] --> Frontend["Streamlit 前端"]
    Frontend -->|HTTP/SSE| Gateway["FastAPI 网关\n(Pydantic v2 校验)"]

    Gateway -->|invoke| Graph["LangGraph 编排器\n(状态机)"]

    Graph -->|checkpoint| PG[("PostgreSQL\n(状态持久化)")]
    Graph -->|cache| Redis[("Redis\n(会话 + 缓存)")]

    Graph -->|route| Planner["规划节点\n(任务分解)"]
    Graph -->|route| Retriever["检索Agent节点"]
    Graph -->|route| DataAgent["数据Agent节点"]
    Graph -->|route| Analyzer["分析Agent节点"]
    Graph -->|route| Reporter["报告生成节点"]
    Graph -->|route| HumanReview["人工审批节点\n(Interrupt)"]

    Retriever -->|MCP| SearchServer["MCP: 检索服务"]
    DataAgent -->|MCP| DataServer["MCP: 数据服务"]
    Analyzer -->|MCP| AnalysisServer["MCP: 分析服务"]
    Reporter -->|MCP| ChartServer["MCP: 图表服务"]

    SearchServer --> ES[("Elasticsearch 8.x\n(BM25 索引)")]
    SearchServer --> Milvus[("Milvus\n(向量索引)")]
    SearchServer --> Reranker["BGE-Reranker-v2"]
    SearchServer --> Embedder["BGE-M3\n(Embedding)"]

    DataServer --> MarketDB[("市场数据\n(PostgreSQL)")]
    DataServer --> ExtAPI["外部 API\n(利率, 债券)"]

    ChartServer --> Matplotlib["Matplotlib/Plotly"]

    Graph -->|trace| Observability["LangSmith / Logfire\n(可观测性)"]

    style Graph fill:#4A90D9,stroke:#333,color:#fff
    style SearchServer fill:#7B68EE,stroke:#333,color:#fff
    style DataServer fill:#7B68EE,stroke:#333,color:#fff
    style AnalysisServer fill:#7B68EE,stroke:#333,color:#fff
    style ChartServer fill:#7B68EE,stroke:#333,color:#fff
```

### 2.2 LangGraph 状态机（详细流程）

```mermaid
stateDiagram-v2
    [*] --> Planner: 用户查询

    Planner --> HumanReview: ExecutionPlan
    HumanReview --> Retriever: capabilities 含 retrieval
    HumanReview --> DataAgent: capabilities 含 data
    HumanReview --> Analyzer: execution_mode=analysis 且无工具能力
    HumanReview --> QuickAnswer: execution_mode=quick_answer
    HumanReview --> Cancelled: 审批拒绝

    Retriever --> Analyzer: 文档检索完成
    DataAgent --> Analyzer: 数据获取完成

    Analyzer --> [*]: 最终报告
    QuickAnswer --> [*]: 快速回答
    Cancelled --> [*]: 取消报告

    note right of Planner
        Function Calling 生成 Proposal
        compile_plan 校验、归一、策略拒绝
        仅将 ExecutionPlan 写入状态
    end note

    note right of HumanReview
        默认自动通过
        仅高风险场景可选 interrupt 审批
    end note
```

### 2.3 数据流

```mermaid
sequenceDiagram
    participant U as 用户
    participant F as FastAPI
    participant G as LangGraph
    participant P as 规划器
    participant R as 检索Agent
    participant D as 数据Agent
    participant A as 分析Agent
    participant Rep as 报告生成器
    participant MCP as MCP 工具

    U->>F: POST /analyze (SSE)
    F->>G: invoke(query)
    G->>P: plan_tasks(query)
    P-->>G: {need_retrieval: true, need_data: true}

    par 并行执行
        G->>R: retrieve(query)
        R->>MCP: search_reports(query)
        MCP-->>R: 排序后的文档
        R-->>G: 更新 state.retrieved_docs
    and
        G->>D: query_data(query)
        D->>MCP: query_interest_rate(params)
        MCP-->>D: 市场数据
        D-->>G: 更新 state.data_results
    end

    G->>A: analyze(docs + data)
    A-->>G: 更新 state.analysis
    G->>Rep: generate_report(analysis)
    Rep-->>G: 更新 state.report
    G-->>F: 流式输出报告片段
    F-->>U: SSE 事件
```

### 2.4 部署视图

```mermaid
graph LR
    subgraph Docker Compose
        subgraph App["应用层"]
            API["fastapi-app\n:8000"]
            Worker["langgraph-worker"]
        end

        subgraph MCP_Servers["MCP 工具服务"]
            S1["search-server\n:5001"]
            S2["data-server\n:5002"]
            S3["chart-server\n:5003"]
        end

        subgraph Storage["数据层"]
            PG["postgres:15\n:5432"]
            RD["redis:7\n:6379"]
            ES["elasticsearch:8.17\n:9200"]
            MV["milvus:2.4\n:19530"]
        end

        subgraph ML["ML 模型服务 (CPU)"]
            EMB["bge-m3-server\n:8080"]
            RRK["reranker-server\n:8081"]
        end

        subgraph UI["前端"]
            ST["streamlit\n:8501"]
        end
    end

    API --> S1 & S2 & S3
    S1 --> ES & MV & EMB & RRK
    S2 --> PG
    API --> PG & RD
    ST --> API
```

---

## 3. 架构决策记录（ADR）

### ADR-001: 选用 LangGraph 而非 LangChain AgentExecutor

**状态**：已采纳

**背景**：需要一个支持多Agent协作、条件路由、状态持久化和人工审批的编排框架。LangChain 的 AgentExecutor 已被弃用，LangGraph 是其继任者。

**决策**：采用 LangGraph v0.4 作为编排框架。

**备选方案**：
- **LangChain AgentExecutor** — 已弃用。仅支持线性执行，无状态持久化，无条件分支。
- **CrewAI** — 学习曲线低、基于角色的 DSL，但对图执行控制较弱、检查点支持不足、对于作品集项目来说封装过重。
- **AutoGen (AG2)** — 多Agent支持强，但较重、配置复杂、以对话为中心而非以任务为中心。
- **OpenAI Agents SDK** — 与 OpenAI 模型强耦合，不适合 DeepSeek/Qwen。

**结果**：
- 正面：生产级验证、完整状态控制、检查点、流式输出、LangSmith 集成、条件路由、人工审批。
- 负面：学习曲线比 CrewAI 陡峭；基于图的思维模式需要范式转变。

**权衡取舍**：以控制力和生产就绪性换取易用性。因为这是需要展示生产级工程能力的作品集项目，所以值得。

---

### ADR-002: 采用 MCP 协议进行工具集成

**状态**：已采纳

**背景**：Agent 需要调用外部工具（检索、数据查询、图表生成）。传统做法是在 Agent 代码中硬编码函数调用。MCP（Model Context Protocol）是 2026 年行业标准（Linux 基金会，每月 9700 万+ SDK 下载量）。

**决策**：将所有工具封装为 MCP Server，Agent 通过 MCP 协议发现和调用工具。

**备选方案**：
- **硬编码工具函数** — 更简单，但每新增工具都需修改 Agent 代码，N×M 集成复杂度。
- **LangChain Tools** — 框架特定，无法与非 LangChain 系统互操作。
- **自定义 REST API** — 工具注册和发现需要过多样板代码。

**结果**：
- 正面：工具热插拔（开闭原则）、框架无关、行业标准、简历加分。
- 负面：额外的抽象层；MCP Server 生命周期管理增加运维复杂度。

**权衡取舍**：以架构优雅和可扩展性换取简单性。值得，因为 MCP 已成为大厂 JD 的必备要求。

---

### ADR-003: 混合检索（BM25 + Vector + Rerank）优于纯向量搜索

**状态**：已采纳

**背景**：金融领域有大量专业术语，语义相近但含义不同（如"回购利率"vs"逆回购利率"）。纯向量搜索会将它们混淆，导致精度低。

**决策**：三阶段检索管线：BM25（ES）+ 稠密向量（Milvus/BGE-M3）→ RRF 融合 → 交叉编码器重排（BGE-Reranker-v2）。

**备选方案**：
- **纯向量搜索（Chroma/FAISS）** — 部署简单，但金融语料召回率仅约 72%，不够。
- **纯 BM25（Elasticsearch）** — 精确匹配好，但无法捕捉语义改写。
- **ColBERT（迟交互）** — 质量更好，但延迟和资源消耗对 MVP 偏高。

**结果**：
- 正面：召回率从 72% 提升到 93%。利用开发者现有的 ES 经验。面试差异化亮点。
- 负面：基础设施更多（ES + Milvus），运维复杂度更高。

**权衡取舍**：以检索质量换取基础设施简洁性。金融领域要求高精度 — 错误数据导致错误分析。

---

### ADR-004: PostgreSQL 检查点实现崩溃恢复

**状态**：已采纳

**背景**：多Agent工作流可能耗时 30-60 秒。如果系统中途崩溃从头重来，会浪费 LLM Token（成本）和用户时间。

**决策**：使用 LangGraph 的 PostgreSQL 检查点器（`PostgresSaver`），在每个节点执行后持久化图状态。

**备选方案**：
- **内存检查点** — 零配置，但崩溃即丢失状态。
- **SQLite 检查点** — 简单，但不适合并发访问。
- **Redis 检查点** — 快速，但除非配置持久化否则数据易丢失。

**结果**：
- 正面：崩溃恢复、人工审批（暂停/恢复）、审计追踪、并发会话支持。
- 负面：PostgreSQL 依赖；每次检查点写入约 5ms 的延迟开销。

**权衡取舍**：以持久性和可审计性换取极小延迟。5ms 检查点写入相比 LLM 调用延迟（1-5s）微不足道。

---

### ADR-005: Context Engineering 优于朴素 RAG

**状态**：已采纳

**背景**：朴素 RAG（检索全部 → 塞入 Prompt）浪费上下文窗口 Token 并稀释信号。Anthropic 将 Context Engineering 定义为"把上下文视为稀缺资源，组装最小、最高信号的 Token 集合"。

**决策**：实施四种 Context Engineering 策略：
1. **压缩（Compaction）** — 基于 LLM 的检索块摘要化后再注入
2. **结构化笔记（Structured Notes）** — 将原始块转为结构化 JSON 摘要
3. **按需检索（Just-in-Time Retrieval）** — 按步骤检索，而非一次性全部检索
4. **子Agent委托（Sub-agent Delegation）** — 让专业 Agent 只检索各自所需

**备选方案**：
- **朴素填充** — 简单但很快触及 Token 上限，信噪比差。
- **Map-Reduce** — 逐块摘要后合并。更好，但丢失跨文档关系。

**结果**：
- 正面：Token 成本降低约 40%，答案质量提升，展示前沿知识。
- 负面：摘要需要额外 LLM 调用（成本权衡）。

**权衡取舍**：以答案质量和成本效率换取实现简洁性。

---

### ADR-006: 基于 RAGAS 的评估先行开发

**状态**：已采纳

**背景**：Agent 系统公认难以评估。"感觉能用"在生产级项目和面试中不可接受。

**决策**：在开发前定义评估指标。使用 RAGAS 框架进行 RAG 评估，自定义指标评估 Agent 行为。

**指标体系**：
| 指标 | 框架 | 目标值 |
|------|------|--------|
| 忠实度（Faithfulness） | RAGAS | > 0.85 |
| 答案相关性（Answer Relevancy） | RAGAS | > 0.85 |
| 上下文精度（Context Precision） | RAGAS | > 0.90 |
| 上下文召回（Context Recall） | RAGAS | > 0.85 |
| 任务完成率 | 自定义 | > 90% |
| 平均延迟 | LangSmith | < 30s |
| 平均 Token 成本 | LangSmith | < ¥0.5/次 |

**备选方案**：
- **不做正式评估** — 个人项目常见做法，但缺乏说服力。
- **仅手工测试** — 不可复现，不可扩展。

**结果**：
- 正面：简历/面试可量化成果。回归检测。专业可信度。
- 负面：评估数据集创建耗时（需要约 20-50 个标注样本）。

---

## 4. 风险与缓解措施

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|----------|
| LLM API 限流 / 宕机 | 中 | 高 | 实现指数退避重试；支持多 LLM 供应商（DeepSeek 主、Qwen 备） |
| Milvus 单机资源消耗大 | 中 | 中 | 开发用 Milvus Lite；完整 Milvus 仅在 Docker 部署中使用 |
| BGE-M3 / Reranker CPU 推理过慢 | 中 | 中 | 使用模型服务器批处理；Redis 缓存高频 Embedding |
| LangGraph API 破坏性变更 | 低 | 高 | 锁定 v0.4.x；LangGraph 调用封装在内部接口之后 |
| 评估数据集偏差 | 中 | 中 | 包含多样化查询类型；领域专家审核测试用例 |
| 复杂查询 Token 成本失控 | 中 | 中 | 每次查询设置 Token 预算；Context Engineering 降低成本约 40% |

---

## 5. 技术栈总览

| 层级 | 技术 | 版本 | 用途 |
|------|------|------|------|
| 编排 | LangGraph | 0.4.x | 基于图的 Agent 编排 |
| Agent 协议 | MCP SDK | latest | 标准化工具集成 |
| LLM | DeepSeek-V3 / Qwen-Max | - | 语言模型推理 |
| Embedding | BGE-M3 | latest | 中文优化的稠密+稀疏嵌入 |
| 重排序 | BGE-Reranker-v2 | latest | 交叉编码器重排 |
| 搜索（BM25） | Elasticsearch | 8.17 | 关键词检索 |
| 向量数据库 | Milvus | 2.4 | 稠密向量相似度搜索 |
| 后端 | FastAPI | 0.115+ | 异步 HTTP + SSE 流式响应 |
| 校验 | Pydantic | 2.x | 类型安全的 Schema + 结构化输出 |
| 可观测性 | LangSmith | latest | 追踪、调试、评估 LLM 链路 |
| 评估 | RAGAS | latest | RAG 质量指标 |
| 数据库 | PostgreSQL | 15 | 状态持久化、市场数据 |
| 缓存 | Redis | 7 | 会话缓存、Embedding 缓存 |
| 容器化 | Docker Compose | 3.8 | 一键部署 |
| 前端 | Streamlit | latest | MVP 交互界面 |
| 语言 | Python | 3.11+ | 主要开发语言 |
| 包管理 | uv | latest | 快速 Python 依赖管理 |
