# MCP 服务器架构设计 — 金融多Agent系统

> 设计者：MCP Developer Skill
> 日期：2026-05-29
> 协议：Model Context Protocol (MCP) — JSON-RPC 2.0

---

## 1. MCP 架构总览

```mermaid
graph TD
    subgraph LangGraph["LangGraph 编排器"]
        Retriever["检索Agent"]
        DataAgent["数据Agent"]
        Analyzer["分析Agent"]
    end

    subgraph MCP_Layer["MCP 客户端层"]
        Client["MCP Client\n(共享会话管理器)"]
    end

    subgraph Servers["MCP 工具服务器（独立进程）"]
        S1["finance-search-server\n:5001\n工具: search_reports,\nsearch_by_entity, get_document"]
        S2["finance-data-server\n:5002\n工具: query_interest_rate,\nquery_bond_yield, query_macro_data"]
        S3["finance-chart-server\n:5003\n工具: generate_line_chart,\ngenerate_comparison_chart,\ngenerate_table"]
        S4["finance-analysis-server\n:5004\n工具: summarize_documents,\nextract_key_data, generate_report"]
    end

    Retriever -->|"tools/call"| Client
    DataAgent -->|"tools/call"| Client
    Analyzer -->|"tools/call"| Client

    Client -->|HTTP+SSE| S1
    Client -->|HTTP+SSE| S2
    Client -->|HTTP+SSE| S3
    Client -->|HTTP+SSE| S4

    S1 --> ES[("Elasticsearch")]
    S1 --> Milvus[("Milvus")]
    S2 --> PG[("PostgreSQL")]
    S2 --> ExtAPI["外部 API"]
    S3 --> Matplotlib["Matplotlib/Plotly"]
    S4 --> LLM["LLM API"]
```

### 设计决策

| 决策 | 理由 |
|------|------|
| **HTTP+SSE 传输**（非 stdio） | 服务器作为独立 Docker 容器运行；stdio 要求同进程执行 |
| **每个领域一个服务器** | 关注点分离；可独立扩缩容/重启；资源需求不同 |
| **共享 MCP 客户端** | 单一客户端管理所有服务器连接；Agent 按工具名称调用，无需知道工具在哪个服务器 |
| **Pydantic 校验** | 类型安全的输入输出；自动生成 JSON Schema；与项目整体 Pydantic v2 一致 |

---

## 2. 服务器实现

### 2.1 金融检索服务器

```python
# src/mcp_servers/search_server.py
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

mcp = FastMCP(
    "finance-search-server",
    description="金融文档混合检索服务（BM25 + 向量 + Rerank）",
)

# ===== 工具：search_reports =====
@mcp.tool()
async def search_reports(
    query: str = Field(..., description="自然语言搜索查询"),
    top_k: int = Field(5, ge=1, le=20, description="返回结果数量"),
    doc_type: str | None = Field(None, description="按类型过滤: research_report|disclosure|policy"),
    date_from: str | None = Field(None, description="起始日期过滤 (YYYY-MM-DD)"),
    date_to: str | None = Field(None, description="截止日期过滤 (YYYY-MM-DD)"),
) -> str:
    """
    搜索金融研报和披露文件，使用混合检索。
    管线：BM25 (ES) + 向量 (Milvus) → RRF 融合 → BGE-Reranker-v2。
    返回带来源标注的排序结果。
    """
    try:
        filters = build_filters(doc_type=doc_type, date_from=date_from, date_to=date_to)

        # 阶段1：双路径召回
        bm25_results = await es_search(query, filters, size=top_k * 4)
        vector_results = await milvus_search(query, filters, limit=top_k * 4)

        # 阶段2：RRF 融合
        fused = reciprocal_rank_fusion(
            [bm25_results, vector_results], k=60, weights=[0.4, 0.6]
        )

        # 阶段3：重排序
        reranked = await reranker.rerank(query, fused[:30], top_n=top_k)

        return format_search_results(reranked)
    except Exception as e:
        raise ToolError(f"检索失败: {str(e)}")


# ===== 工具：search_by_entity =====
@mcp.tool()
async def search_by_entity(
    entity_name: str = Field(..., description="金融实体名称（如 '国开行'、'DR007'）"),
    entity_type: str = Field("auto", description="实体类型: institution|rate|bond|index|auto"),
    limit: int = Field(10, ge=1, le=50),
) -> str:
    """
    按特定金融实体搜索相关文档。
    使用 ES 关键词匹配提取的实体元数据，确保精确度。
    """
    results = await es_client.search(
        index="financial_docs",
        body={
            "query": {
                "bool": {
                    "must": [{"term": {"entities": entity_name}}],
                    "filter": build_entity_type_filter(entity_type),
                }
            },
            "size": limit,
            "sort": [{"publish_date": "desc"}],
        }
    )
    return format_entity_results(results)


# ===== 工具：get_document =====
@mcp.tool()
async def get_document(
    doc_id: str = Field(..., description="文档 ID"),
    include_full_text: bool = Field(False, description="是否包含完整文档文本（数据量大）"),
) -> str:
    """按 ID 检索特定文档及其元数据。"""
    doc = await es_client.get(index="financial_docs", id=doc_id)
    if not doc:
        raise ToolError(f"文档 {doc_id} 未找到")

    if not include_full_text:
        doc["_source"].pop("content", None)  # 默认不返回大字段
    return json.dumps(doc["_source"], ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=5001)
```

### 2.2 金融数据服务器

```python
# src/mcp_servers/data_server.py
from mcp.server.fastmcp import FastMCP
from pydantic import Field
from datetime import date

mcp = FastMCP(
    "finance-data-server",
    description="金融市场数据查询服务",
)

@mcp.tool()
async def query_interest_rate(
    rate_type: str = Field(
        ...,
        description="利率类型: DR007|R001|R007|SHIBOR_ON|SHIBOR_1W|SHIBOR_3M"
    ),
    start_date: str = Field(..., description="起始日期 (YYYY-MM-DD)"),
    end_date: str = Field(
        default_factory=lambda: date.today().isoformat(),
        description="截止日期 (YYYY-MM-DD)，默认为今天"
    ),
    frequency: str = Field("daily", description="数据频率: daily|weekly|monthly"),
) -> str:
    """
    查询银行间市场利率数据。
    返回包含日期、利率值和变动幅度的时间序列数据。
    """
    rows = await db.fetch_all(
        """SELECT trade_date, rate_value,
                  rate_value - LAG(rate_value) OVER (ORDER BY trade_date) as change
           FROM interest_rates
           WHERE rate_type = :rate_type
             AND trade_date BETWEEN :start AND :end
           ORDER BY trade_date""",
        {"rate_type": rate_type, "start": start_date, "end": end_date}
    )

    result = {
        "rate_type": rate_type,
        "period": f"{start_date} ~ {end_date}",
        "data_points": len(rows),
        "latest_value": rows[-1]["rate_value"] if rows else None,
        "period_high": max(r["rate_value"] for r in rows) if rows else None,
        "period_low": min(r["rate_value"] for r in rows) if rows else None,
        "data": [dict(r) for r in rows],
    }
    return json.dumps(result, ensure_ascii=False, default=str)


@mcp.tool()
async def query_bond_yield(
    bond_type: str = Field(
        ...,
        description="债券类型: CGB_10Y|CGB_5Y|CGB_1Y|CDB_10Y|AAA_5Y"
    ),
    start_date: str = Field(..., description="起始日期 (YYYY-MM-DD)"),
    end_date: str = Field(
        default_factory=lambda: date.today().isoformat(),
        description="截止日期 (YYYY-MM-DD)"
    ),
) -> str:
    """查询债券收益率曲线数据。返回每日收益率数值。"""
    rows = await db.fetch_all(
        """SELECT trade_date, yield_value, spread_vs_cdb
           FROM bond_yields
           WHERE bond_type = :bond_type
             AND trade_date BETWEEN :start AND :end
           ORDER BY trade_date""",
        {"bond_type": bond_type, "start": start_date, "end": end_date}
    )
    return json.dumps({"bond_type": bond_type, "data": [dict(r) for r in rows]}, default=str)


@mcp.tool()
async def query_macro_data(
    indicator: str = Field(
        ...,
        description="宏观指标: CPI|PPI|GDP|M2|PMI|SOCIAL_FINANCING"
    ),
    periods: int = Field(12, ge=1, le=60, description="最近期数"),
) -> str:
    """查询宏观经济指标数据。返回最近若干期数据。"""
    rows = await db.fetch_all(
        """SELECT period, value, yoy_change, mom_change
           FROM macro_indicators
           WHERE indicator = :indicator
           ORDER BY period DESC LIMIT :periods""",
        {"indicator": indicator, "periods": periods}
    )
    return json.dumps({"indicator": indicator, "data": [dict(r) for r in rows]}, default=str)


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=5002)
```

### 2.3 金融图表服务器

```python
# src/mcp_servers/chart_server.py
from mcp.server.fastmcp import FastMCP
from pydantic import Field
import plotly.graph_objects as go
import base64, io

mcp = FastMCP(
    "finance-chart-server",
    description="金融数据可视化服务",
)

@mcp.tool()
async def generate_line_chart(
    title: str = Field(..., description="图表标题"),
    x_data: list[str] = Field(..., description="X轴数据（日期）"),
    y_data: list[float] = Field(..., description="Y轴数据（数值）"),
    y_label: str = Field("", description="Y轴标签"),
    highlight_points: list[int] | None = Field(None, description="需要高亮的数据点索引"),
) -> str:
    """生成时间序列折线图。返回 base64 编码的 PNG 图片。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_data, y=y_data, mode="lines+markers", name=y_label))

    if highlight_points:
        fig.add_trace(go.Scatter(
            x=[x_data[i] for i in highlight_points],
            y=[y_data[i] for i in highlight_points],
            mode="markers", marker=dict(size=12, color="red"), name="关键节点"
        ))

    fig.update_layout(title=title, xaxis_title="日期", yaxis_title=y_label)

    buf = io.BytesIO()
    fig.write_image(buf, format="png", width=800, height=400)
    b64 = base64.b64encode(buf.getvalue()).decode()

    return json.dumps({"image_base64": b64, "format": "png"})


@mcp.tool()
async def generate_comparison_chart(
    title: str = Field(..., description="图表标题"),
    x_data: list[str] = Field(..., description="共享X轴数据"),
    series: list[dict] = Field(
        ...,
        description="数据系列列表: [{'name': 'DR007', 'values': [1.8, 1.9, ...]}, ...]"
    ),
) -> str:
    """生成多系列对比图表，用于比较不同利率/收益率。"""
    fig = go.Figure()
    for s in series:
        fig.add_trace(go.Scatter(x=x_data, y=s["values"], mode="lines", name=s["name"]))
    fig.update_layout(title=title, xaxis_title="日期")

    buf = io.BytesIO()
    fig.write_image(buf, format="png", width=800, height=400)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return json.dumps({"image_base64": b64, "format": "png"})


@mcp.tool()
async def generate_table(
    title: str = Field(..., description="表格标题"),
    headers: list[str] = Field(..., description="列标题"),
    rows: list[list[str]] = Field(..., description="表格行数据（列表的列表）"),
) -> str:
    """生成格式化的 Markdown 表格。"""
    md = f"### {title}\n\n"
    md += "| " + " | ".join(headers) + " |\n"
    md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    for row in rows:
        md += "| " + " | ".join(str(cell) for cell in row) + " |\n"
    return md


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=5003)
```

### 2.4 金融分析服务器

```python
# src/mcp_servers/analysis_server.py
from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP(
    "finance-analysis-server",
    description="金融分析与报告生成服务",
)

@mcp.tool()
async def summarize_documents(
    documents: list[str] = Field(..., description="待摘要的文档文本列表"),
    focus: str = Field("general", description="分析聚焦方向: general|rates|policy|risk"),
    max_length: int = Field(500, description="摘要最大字符数"),
) -> str:
    """
    对多篇金融文档进行综合摘要。
    精确保留关键数据点（数字、日期、利率）。
    """
    prompt = f"""你是资深金融分析师。请对以下{len(documents)}篇文档进行综合摘要。

    要求：
    - 聚焦方向：{focus}
    - 保留所有具体数字、日期、利率等数据点
    - 标注每条信息的来源文档编号 [Doc-N]
    - 最大长度：{max_length}字
    - 使用结构化bullet points

    文档内容：
    """ + "\n\n".join(f"[Doc-{i+1}]:\n{doc}" for i, doc in enumerate(documents))

    response = await llm.ainvoke(prompt)
    return response.content


@mcp.tool()
async def extract_key_data(
    text: str = Field(..., description="待提取数据的金融文本"),
    extract_types: list[str] = Field(
        default=["rates", "dates", "entities", "amounts"],
        description="提取类型"
    ),
) -> str:
    """
    从金融文本中提取结构化数据点。
    返回分类整理的 JSON。
    """
    prompt = f"""从以下金融文本中提取结构化数据。

    提取类型：{', '.join(extract_types)}

    输出JSON格式：
    {{
        "rates": [{{"name": "DR007", "value": "1.83%", "date": "2026-05-28"}}],
        "dates": [{{"event": "MLF到期", "date": "2026-06-15"}}],
        "entities": [{{"name": "中国人民银行", "type": "institution"}}],
        "amounts": [{{"description": "逆回购操作", "amount": "2000亿元"}}]
    }}

    文本：
    {text}"""

    response = await llm.ainvoke(prompt, response_format={"type": "json_object"})
    return response.content


@mcp.tool()
async def generate_report(
    title: str = Field(..., description="报告标题"),
    summary: str = Field(..., description="分析摘要文本"),
    data_points: str = Field("", description="关键数据点 (JSON)"),
    charts: list[str] = Field(default=[], description="Base64 图表图片"),
    conclusion: str = Field("", description="结论与展望"),
) -> str:
    """
    从各组件组装生成格式化的金融分析报告。
    将摘要、数据、图表和结论整合为结构化 Markdown。
    """
    report = f"""# {title}

> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}
> 数据来源：银行间市场披露系统、公开研报

---

## 核心摘要

{summary}

## 关键数据

{format_data_points(data_points)}

## 分析结论

{conclusion}

---
*本报告由 AI Agent 系统自动生成，仅供参考，不构成投资建议。*
"""
    return report


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=5004)
```

---

## 3. MCP 客户端与 LangGraph 集成

```python
# src/agents/mcp_client.py
"""
共享 MCP 客户端 — 管理与所有 MCP 服务器的连接。
Agent 按工具名称调用；客户端路由到正确的服务器。
"""

from mcp.client import ClientSession
from mcp.client.sse import sse_client
from contextlib import asynccontextmanager

class MCPToolRouter:
    """
    启动时从所有 MCP 服务器发现工具。
    按工具名称路由工具调用到对应服务器。
    """

    def __init__(self, server_configs: list[dict]):
        self.server_configs = server_configs
        self.sessions: dict[str, ClientSession] = {}
        self.tool_registry: dict[str, str] = {}  # tool_name → server_name

    async def connect_all(self):
        """连接所有 MCP 服务器并构建工具注册表。"""
        for config in self.server_configs:
            name = config["name"]
            url = config["url"]

            transport = sse_client(url)
            read, write = await transport.__aenter__()
            session = ClientSession(read, write)
            await session.initialize()

            self.sessions[name] = session

            # 从该服务器发现工具
            tools_response = await session.list_tools()
            for tool in tools_response.tools:
                self.tool_registry[tool.name] = name

        print(f"已连接 {len(self.sessions)} 个 MCP 服务器，"
              f"共发现 {len(self.tool_registry)} 个工具")

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        """将工具调用路由到正确的服务器。"""
        server_name = self.tool_registry.get(tool_name)
        if not server_name:
            raise ValueError(f"未知工具: {tool_name}。"
                           f"可用工具: {list(self.tool_registry.keys())}")

        session = self.sessions[server_name]
        result = await session.call_tool(tool_name, arguments)
        return result.content[0].text

    def get_tool_schemas(self) -> list[dict]:
        """导出所有工具 Schema，供 LangGraph Agent 绑定使用。"""
        schemas = []
        for session in self.sessions.values():
            # 将 MCP 工具 Schema 转为 LangChain 兼容格式
            tools = session.list_tools_sync()
            for tool in tools.tools:
                schemas.append({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                })
        return schemas

    async def disconnect_all(self):
        """优雅关闭所有连接。"""
        for session in self.sessions.values():
            await session.close()


# 配置
MCP_SERVERS = [
    {"name": "search",   "url": "http://localhost:5001/sse"},
    {"name": "data",     "url": "http://localhost:5002/sse"},
    {"name": "chart",    "url": "http://localhost:5003/sse"},
    {"name": "analysis", "url": "http://localhost:5004/sse"},
]
```

### 与 LangGraph 节点的集成

```python
# src/graph/nodes.py
"""
LangGraph 节点通过共享路由器使用 MCP 工具。
Agent 不需要知道工具在哪个服务器 — 只需按名称调用。
"""

from src.agents.mcp_client import MCPToolRouter

router: MCPToolRouter = None  # 应用启动时初始化

async def retrieval_node(state: AgentState) -> AgentState:
    """检索Agent — 使用 MCP 检索工具。"""
    query = state["query"]

    # Agent 根据查询分析决定调用哪个工具
    results = await router.call_tool("search_reports", {
        "query": query,
        "top_k": 5,
        "date_from": state.get("date_filter"),
    })

    state["retrieved_docs"] = parse_search_results(results)
    return state


async def data_node(state: AgentState) -> AgentState:
    """数据Agent — 使用 MCP 数据工具。"""
    plan = state["plan"]

    data_results = {}
    for task in plan.get("data_tasks", []):
        result = await router.call_tool(task["tool"], task["params"])
        data_results[task["label"]] = json.loads(result)

    state["data_results"] = data_results
    return state
```

---

## 4. 错误处理与超时模式

```python
# src/mcp_servers/common/error_handling.py

from mcp.server.fastmcp import FastMCP
import asyncio

class ToolError(Exception):
    """工具遇到可恢复错误时抛出。"""
    pass

def with_timeout(timeout_seconds: int = 30):
    """装饰器：为 MCP 工具添加超时控制。"""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            try:
                return await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=timeout_seconds
                )
            except asyncio.TimeoutError:
                raise ToolError(
                    f"工具 '{func.__name__}' 在 {timeout_seconds} 秒后超时。"
                    f"请尝试缩小范围（如缩小日期范围、减少结果数量）。"
                )
            except ConnectionError as e:
                raise ToolError(
                    f"工具 '{func.__name__}' 连接失败: {str(e)}。"
                    f"服务可能暂时不可用。"
                )
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        return wrapper
    return decorator

# 使用示例：
@mcp.tool()
@with_timeout(timeout_seconds=15)
async def search_reports(query: str, top_k: int = 5) -> str:
    """带 15 秒超时的检索。"""
    ...
```

### MCP 客户端重试机制

```python
# src/agents/mcp_client.py（增强版 call_tool）

async def call_tool(self, tool_name: str, arguments: dict,
                     max_retries: int = 2) -> str:
    """调用工具，对暂时性故障进行重试。"""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            session = self.sessions[self.tool_registry[tool_name]]
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=30
            )
            return result.content[0].text

        except (asyncio.TimeoutError, ConnectionError) as e:
            last_error = e
            if attempt < max_retries:
                await asyncio.sleep(1 * (attempt + 1))  # 线性退避
                continue

        except Exception as e:
            # 非可重试错误 — 立即失败
            raise

    raise ToolError(f"工具 '{tool_name}' 在 {max_retries + 1} 次尝试后失败: {last_error}")
```

---

## 5. Docker Compose 配置（MCP 服务器部分）

```yaml
# docker-compose.yml（MCP 服务器部分）
services:
  search-server:
    build:
      context: .
      dockerfile: Dockerfile.mcp
    command: python -m src.mcp_servers.search_server
    ports:
      - "5001:5001"
    environment:
      - ES_HOST=elasticsearch:9200
      - MILVUS_HOST=milvus:19530
      - RERANKER_URL=http://reranker:8081
    depends_on:
      - elasticsearch
      - milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5001/health"]
      interval: 10s
      timeout: 5s
      retries: 3

  data-server:
    build:
      context: .
      dockerfile: Dockerfile.mcp
    command: python -m src.mcp_servers.data_server
    ports:
      - "5002:5002"
    environment:
      - DATABASE_URL=postgresql://user:pass@postgres:5432/finance
    depends_on:
      - postgres

  chart-server:
    build:
      context: .
      dockerfile: Dockerfile.mcp
    command: python -m src.mcp_servers.chart_server
    ports:
      - "5003:5003"

  analysis-server:
    build:
      context: .
      dockerfile: Dockerfile.mcp
    command: python -m src.mcp_servers.analysis_server
    ports:
      - "5004:5004"
    environment:
      - LLM_API_KEY=${LLM_API_KEY}
      - LLM_BASE_URL=${LLM_BASE_URL}
```

---

## 6. 工具注册表总览

| 服务器 | 工具 | 输入 | 输出 | 超时 |
|--------|------|------|------|------|
| search | `search_reports` | query, top_k, doc_type, date_from, date_to | 带分数的排序文档 | 15s |
| search | `search_by_entity` | entity_name, entity_type, limit | 实体匹配的文档 | 10s |
| search | `get_document` | doc_id, include_full_text | 单篇文档及元数据 | 5s |
| data | `query_interest_rate` | rate_type, start_date, end_date, frequency | 时间序列 JSON | 10s |
| data | `query_bond_yield` | bond_type, start_date, end_date | 收益率数据 JSON | 10s |
| data | `query_macro_data` | indicator, periods | 宏观指标 JSON | 10s |
| chart | `generate_line_chart` | title, x_data, y_data, y_label | Base64 PNG | 10s |
| chart | `generate_comparison_chart` | title, x_data, series | Base64 PNG | 10s |
| chart | `generate_table` | title, headers, rows | Markdown 表格 | 2s |
| analysis | `summarize_documents` | documents, focus, max_length | 结构化摘要 | 30s |
| analysis | `extract_key_data` | text, extract_types | 结构化 JSON | 15s |
| analysis | `generate_report` | title, summary, data_points, charts, conclusion | Markdown 报告 | 10s |
