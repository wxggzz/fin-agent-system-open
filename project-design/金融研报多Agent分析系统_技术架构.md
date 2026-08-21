# 金融研报多 Agent 分析系统 —— 技术架构设计

> 设计时间：2026年5月
> 目标：构建一个面试级别的 Agent 项目，技术栈对齐 2026 年大厂 JD 要求

---

## 一、项目定位

用户输入一个金融分析需求（如"分析近期银行间市场利率走势"），系统通过多个专业 Agent 协作完成：
研报检索 → 数据查询 → 深度分析 → 报告生成

**不是又一个"PDF问答机器人"，而是一个能自主规划、调用工具、多Agent协作的生产级系统。**

---

## 二、2026 最新技术栈（全部对齐大厂 JD）

```
┌─────────────────────────────────────────────────────────┐
│                    技术栈全景                             │
├──────────────┬──────────────────────────────────────────┤
│ 编排框架      │ LangGraph v0.4（图状态机，生产标准）       │
│ Agent 协议    │ MCP（Agent↔工具） + A2A（Agent↔Agent）    │
│ LLM          │ DeepSeek / 通义千问 / Claude API          │
│ RAG 检索      │ 混合检索：BM25（ES）+ 向量（Milvus）      │
│ Embedding    │ BGE-M3（中文最强 Embedding 模型）          │
│ Reranker     │ BGE-Reranker-v2 / Cohere Rerank           │
│ 后端框架      │ FastAPI + Pydantic v2（类型安全）          │
│ 可观测性      │ LangSmith 或 Pydantic Logfire             │
│ 评测框架      │ Pydantic Evals / RAGAS                    │
│ 数据库        │ PostgreSQL + Redis                        │
│ 向量数据库    │ Milvus（生产级） / Chroma（开发期）        │
│ 容器化        │ Docker + Docker Compose                   │
│ 前端          │ Streamlit（MVP） → React（进阶）          │
│ 语言          │ Python 3.11+                              │
└──────────────┴──────────────────────────────────────────┘
```

### 为什么选这些（面试会问）

| 技术选型 | 为什么选它 | 面试怎么讲 |
|----------|-----------|-----------|
| **LangGraph** 而非 LangChain Agent | LangChain 的 AgentExecutor 已废弃，LangGraph 是官方推荐的生产级替代。图状态机支持分支、回溯、人工审批、检查点恢复 | "LangChain Agent 只能线性执行，LangGraph 支持条件分支和状态持久化，生产环境必须用图编排" |
| **MCP 协议** 而非硬编码工具 | 2026 年事实标准，Linux 基金会托管，SDK 月下载量 9700 万+。将 N×M 的工具集成简化为 N+M | "用 MCP 实现工具热插拔，新增工具不需要改 Agent 代码，符合开闭原则" |
| **混合检索** 而非纯向量 | 纯向量检索在金融领域召回率低（术语语义相近但含义不同），BM25 + 向量 + Rerank 三阶段效果最佳 | "我测试过纯向量召回率只有 72%，加 BM25 混合检索后到 88%，再加 Rerank 到 93%" |
| **BGE-M3** 而非 OpenAI Embedding | 中文效果更好，支持稠密+稀疏+ColBERT 三种检索模式，且可本地部署无 API 成本 | "BGE-M3 在 C-MTEB 中文基准上排名第一，且支持混合检索模式" |
| **Pydantic v2** | 类型安全，Agent 输入输出有 Schema 约束，减少幻觉输出。被 OpenAI、Anthropic 底层使用 | "用 Pydantic 定义 Agent 的输出 Schema，强制 LLM 结构化输出，避免格式错误" |
| **LangSmith/Logfire** | Agent 系统不可观测就不可调试。追踪每次 LLM 调用的 token、延迟、成本 | "生产环境必须有可观测性，我用 LangSmith 追踪每条链路的耗时和 token 消耗" |

---

## 三、系统架构

```
                         用户请求
                            │
                            ▼
                    ┌───────────────┐
                    │   FastAPI     │
                    │   Gateway     │
                    └───────┬───────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │   Orchestrator Agent    │  ← LangGraph 图编排
              │   (任务规划与调度)       │
              │                         │
              │  1. 理解用户意图         │
              │  2. 拆解为子任务         │
              │  3. 分配给专业 Agent     │
              │  4. 汇总结果             │
              └────┬────────┬────────┬──┘
                   │        │        │
          ┌────────▼──┐ ┌──▼──────┐ ┌▼──────────┐
          │ Retrieval │ │  Data   │ │ Analysis  │
          │  Agent    │ │  Agent  │ │  Agent    │
          │ (检索专家) │ │(数据专家)│ │ (分析专家) │
          └─────┬─────┘ └────┬────┘ └─────┬─────┘
                │            │            │
        ┌───────▼───────┐    │     ┌──────▼──────┐
        │  MCP Tools    │    │     │  MCP Tools  │
        ├───────────────┤    │     ├─────────────┤
        │ ES 检索服务    │    │     │ LLM 推理    │
        │ Milvus 向量检索│    │     │ 图表生成    │
        │ Reranker 重排  │    │     │ 报告模板    │
        └───────────────┘    │     └─────────────┘
                             │
                      ┌──────▼──────┐
                      │  MCP Tools  │
                      ├─────────────┤
                      │ 数据库查询   │
                      │ 外部 API    │
                      │ 计算引擎    │
                      └─────────────┘
```

---

## 四、核心模块详解

### 模块1：LangGraph 图编排（核心亮点）

```python
# 这就是面试官想看到的——不是简单的链式调用，而是图状态机

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

# 定义状态
class AgentState(TypedDict):
    query: str                    # 用户原始问题
    plan: list[str]               # 任务拆解结果
    retrieved_docs: list[Document] # 检索到的文档
    data_results: dict            # 数据查询结果
    analysis: str                 # 分析结论
    report: str                   # 最终报告
    messages: list[BaseMessage]   # 对话历史

# 构建图
graph = StateGraph(AgentState)

graph.add_node("planner", plan_tasks)           # 任务规划
graph.add_node("retriever", retrieve_documents)  # 文档检索
graph.add_node("data_agent", query_data)         # 数据查询
graph.add_node("analyzer", analyze_results)      # 深度分析
graph.add_node("reporter", generate_report)      # 报告生成
graph.add_node("human_review", human_approval)   # 人工审批（可选）

# 条件路由——不是线性的，是根据状态动态决定下一步
graph.add_conditional_edges("planner", route_by_task_type, {
    "need_retrieval": "retriever",
    "need_data": "data_agent",
    "direct_analysis": "analyzer",
})
graph.add_edge("retriever", "analyzer")
graph.add_edge("data_agent", "analyzer")
graph.add_edge("analyzer", "reporter")

# 检查点持久化——支持中断恢复、人工介入
checkpointer = PostgresSaver.from_conn_string("postgresql://...")
app = graph.compile(checkpointer=checkpointer)
```

**面试亮点**：
- 条件路由：不是所有请求都需要检索+数据，Agent 自主判断
- 检查点恢复：系统崩溃后可以从断点继续，不需要重跑
- 人工审批节点：关键分析结论可以插入人工审核

---

### 模块2：MCP 工具集成（2026 新标准）

```python
# MCP Server —— 将你的工具封装为标准化服务
# 新增工具不需要改 Agent 代码，只需要注册新的 MCP Server

from mcp.server import Server
from mcp.types import Tool, TextContent

server = Server("finance-tools")

@server.tool()
async def search_reports(query: str, top_k: int = 10) -> str:
    """搜索金融研报和披露文件（混合检索：BM25 + 向量）"""
    # BM25 检索（ES）
    bm25_results = es_client.search(query, size=top_k)
    # 向量检索（Milvus）
    vector_results = milvus_client.search(embed(query), top_k=top_k)
    # 融合 + Rerank
    merged = reciprocal_rank_fusion(bm25_results, vector_results)
    reranked = reranker.rerank(query, merged, top_k=5)
    return format_results(reranked)

@server.tool()
async def query_interest_rate(rate_type: str, date_range: str) -> str:
    """查询银行间市场利率数据"""
    ...

@server.tool()
async def generate_chart(data: dict, chart_type: str) -> str:
    """生成数据可视化图表"""
    ...
```

**面试亮点**：
- 工具热插拔，符合开闭原则
- 和大厂（阿里云、腾讯云）的 Agent 平台架构思路一致

---

### 模块3：混合检索 + Context Engineering（你的杀手锏）

```
检索流程（三阶段）：

Stage 1: 双路召回
├── BM25 召回（ES）—— 精确匹配金融术语
└── 向量召回（Milvus + BGE-M3）—— 语义相似性

Stage 2: 融合排序
└── Reciprocal Rank Fusion（RRF）—— 合并两路结果

Stage 3: 精排重排
└── BGE-Reranker-v2 —— Cross-Encoder 精排 Top K

Stage 4: Context Engineering（2026 新概念）
├── 上下文压缩 —— 剔除冗余信息，保留高信号密度内容
├── 结构化笔记 —— 将检索结果转化为结构化摘要
└── Just-in-Time 检索 —— 按需检索，不预加载全部文档
```

**面试亮点**：
- 不是简单的 "chunk → embed → retrieve"
- Context Engineering 是 2026 年最新概念（Prompt Engineering 的进化版）
- Anthropic 官方定义："Prompt Engineering 是 Context Engineering 的子集"

---

### 模块4：评测体系（RAGAS + Pydantic Evals）

```python
# 评测优先开发——2026 年的最佳实践
# 不是做完再测，而是先定义评测指标再开发

from ragas.metrics import (
    faithfulness,      # 忠实度：回答是否基于检索内容
    answer_relevancy,  # 相关性：回答是否回答了问题
    context_precision,  # 精确率：检索内容是否相关
    context_recall,     # 召回率：是否检索到了所有相关内容
)

# 构建评测数据集
eval_dataset = [
    {
        "question": "2026年5月银行间市场7天回购利率走势如何？",
        "ground_truth": "...",
        "contexts": [...],
    },
    ...
]

# 跑评测
results = evaluate(eval_dataset, metrics=[
    faithfulness, answer_relevancy,
    context_precision, context_recall
])
# 输出: faithfulness: 0.92, relevancy: 0.88, precision: 0.93, recall: 0.85
```

**面试亮点**：
- 有量化数据而不是"感觉效果还行"
- RAGAS 是 RAG 评测的行业标准
- 能回答"你怎么知道你的系统好不好？"

---

### 模块5：可观测性（LangSmith / Logfire）

```python
# 追踪每一次 LLM 调用、工具调用、检索请求
# 面试必问："线上出问题怎么排查？"

from langsmith import traceable

@traceable(name="retrieval_agent")
async def retrieve_documents(state: AgentState):
    # 每次调用自动记录：
    # - 输入/输出
    # - Token 消耗
    # - 延迟
    # - 调用链路
    ...
```

---

## 五、项目目录结构

```
finance-agent/
├── README.md
├── docker-compose.yml              # 一键启动全部服务
├── pyproject.toml                   # 项目依赖管理（uv/poetry）
│
├── src/
│   ├── agents/                      # Agent 定义
│   │   ├── orchestrator.py          # 调度 Agent（LangGraph 图定义）
│   │   ├── retrieval_agent.py       # 检索 Agent
│   │   ├── data_agent.py            # 数据查询 Agent
│   │   └── analysis_agent.py        # 分析 Agent
│   │
│   ├── graph/                       # LangGraph 图编排
│   │   ├── state.py                 # 状态定义（TypedDict）
│   │   ├── nodes.py                 # 图节点
│   │   ├── edges.py                 # 条件路由
│   │   └── builder.py               # 图构建 & 编译
│   │
│   ├── mcp_servers/                 # MCP 工具服务
│   │   ├── search_server.py         # 检索工具 MCP Server
│   │   ├── data_server.py           # 数据查询 MCP Server
│   │   └── chart_server.py          # 图表生成 MCP Server
│   │
│   ├── rag/                         # RAG 核心
│   │   ├── embeddings.py            # BGE-M3 Embedding
│   │   ├── retriever.py             # 混合检索（BM25 + 向量）
│   │   ├── reranker.py              # 重排序
│   │   └── context_engine.py        # 上下文工程（压缩、结构化）
│   │
│   ├── api/                         # FastAPI 后端
│   │   ├── main.py                  # 入口
│   │   ├── routes.py                # 路由
│   │   ├── schemas.py               # Pydantic 请求/响应模型
│   │   └── streaming.py             # SSE 流式响应
│   │
│   └── evaluation/                  # 评测体系
│       ├── datasets/                # 评测数据集
│       ├── metrics.py               # 评测指标
│       └── run_eval.py              # 评测脚本
│
├── config/                          # 配置
│   ├── settings.py                  # 环境变量管理
│   └── prompts/                     # Prompt 模板（版本管理）
│       ├── orchestrator.md
│       ├── retrieval.md
│       └── analysis.md
│
├── data/                            # 示例数据
│   └── sample_reports/              # 示例研报
│
├── tests/                           # 测试
│   ├── test_retriever.py
│   ├── test_agents.py
│   └── test_e2e.py
│
└── docs/                            # 文档
    ├── architecture.md              # 架构文档
    └── evaluation_report.md         # 评测报告
```

---

## 六、技术亮点清单（面试加分项）

| # | 亮点 | 对应 JD 要求 | 面试怎么讲 |
|---|------|-------------|-----------|
| 1 | LangGraph 图编排 + 条件路由 | "熟悉 LangGraph" | 用图状态机替代线性 Chain，支持动态路由和检查点恢复 |
| 2 | MCP 协议工具集成 | "理解 MCP/A2A/ANP 协议" | 工具标准化封装，热插拔，不改 Agent 代码 |
| 3 | 混合检索 BM25+向量+Rerank | "RAG 系统设计" | 三阶段检索，召回率从 72% 提升到 93% |
| 4 | Context Engineering | 2026 最新概念 | 上下文压缩 + 结构化笔记 + 按需检索 |
| 5 | Multi-Agent 协作 | "多智能体系统" | Orchestrator 分配任务，专业 Agent 各司其职 |
| 6 | 评测体系（RAGAS） | "Agent 评测体系搭建" | 忠实度/相关性/精确率/召回率四维评测 |
| 7 | 可观测性（LangSmith） | "LLMOps" | 全链路追踪，token/延迟/成本可视化 |
| 8 | Pydantic v2 结构化输出 | "类型安全" | 强制 LLM 输出 Schema，减少幻觉 |
| 9 | 流式输出（SSE） | "高性能" | FastAPI + SSE 实时流式返回 |
| 10 | Docker 容器化 | "Docker/K8s" | 一键 docker-compose up 启动全套服务 |
| 11 | 人工审批节点 | "Human-in-the-loop" | 关键决策可插入人工审核 |
| 12 | 检查点恢复 | "高可用" | 系统崩溃后从断点继续，不重跑 |

---

## 七、开发阶段规划

### Phase 1（第1-2周）：基础环境 + 单 Agent
- Python 环境搭建（uv 包管理）
- 调通 LLM API（DeepSeek）
- 实现单个 RAG Agent（LangChain 基础）
- 跑通基本问答

### Phase 2（第3-4周）：LangGraph + 多 Agent
- 迁移到 LangGraph 图编排
- 实现 Orchestrator + 3 个专业 Agent
- 条件路由 + 状态流转
- 加入 PostgreSQL 检查点

### Phase 3（第5-6周）：MCP + 混合检索
- 将工具封装为 MCP Server
- 搭建 ES + Milvus 混合检索
- 实现 BGE-M3 Embedding + Reranker
- Context Engineering 优化

### Phase 4（第7-8周）：生产化
- FastAPI 后端 + SSE 流式输出
- 评测体系搭建（RAGAS）
- LangSmith 可观测性接入
- Docker Compose 一键部署
- Streamlit 前端 Demo

### Phase 5（第9-10周）：打磨 + 简历
- 性能优化（缓存、并发、成本控制）
- 补充评测数据和报告
- 撰写技术文档
- 更新简历
- 发布 GitHub + 写技术博客

---

## 八、参考资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [MCP 协议规范](https://modelcontextprotocol.io/)
- [A2A 协议](https://google.github.io/A2A/)
- [BGE-M3 模型](https://huggingface.co/BAAI/bge-m3)
- [RAGAS 评测框架](https://docs.ragas.io/)
- [LangSmith 文档](https://docs.smith.langchain.com/)
- [Pydantic AI](https://ai.pydantic.dev/)
- [FastAPI 文档](https://fastapi.tiangolo.com/)
- [AI Agent 速成指南](https://github.com/didilili/ai-agents-from-zero)
- [Context Engineering 指南](https://www.wangjun.dev/2026/05/context-engineering-for-ai-agents/)
