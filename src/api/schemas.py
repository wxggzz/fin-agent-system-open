"""HTTP API 请求和响应模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """分析接口请求体。"""

    query: str = Field(min_length=1)
    transport: Literal["direct", "mcp"] = "direct"
    # 服务端签发的公开会话 ID；内部 LangGraph thread_id 不对客户端暴露。
    session_id: str | None = Field(
        default=None, min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$"
    )
    # 显式开始新会话；不传 session_id 时，默认复用当前匿名访客最近有效会话。
    new_session: bool = False
    # 为真则在执行计划前暂停等待人工审批（HITL），需配合 /resume
    require_approval: bool = False


class ResumeRequest(BaseModel):
    """HITL 审批恢复请求。"""

    session_id: str = Field(min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$")
    decision: str = "approve"


class EvalReleaseCompareRequest(BaseModel):
    """创建 EvalOps 发布记录；路径必须是制品根目录内的相对 JSON 路径。"""

    release_id: str = Field(min_length=3, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    baseline_report: str = Field(min_length=1, max_length=300)
    candidate_report: str = Field(min_length=1, max_length=300)


class EvalReleaseReviewRequest(BaseModel):
    """对 review_required 发布记录追加一次人工审批。"""

    action: Literal["approve", "reject"]
    reviewer_id: str = Field(min_length=2, max_length=100)
    note: str = Field(default="", max_length=1000)


class ResponseSubTask(BaseModel):
    """响应中暴露给前端的子任务摘要。"""

    agent: str
    task_description: str


class AnalyzeResponse(BaseModel):
    """分析接口一次性响应。"""

    query: str
    # 一次图执行的脱敏回放标识；仅用于受保护的 Execution Console 查询。
    execution_id: str = ""
    # 服务端签发的公开会话 ID，可用于同一匿名访客的后续追问或 HITL 恢复。
    session_id: str = ""
    intent: str = ""
    complexity: str = ""
    sub_tasks: list[ResponseSubTask] = Field(default_factory=list)
    retrieved_doc_count: int = 0
    data_categories: list[str] = Field(default_factory=list)
    tool_errors: list[dict] = Field(default_factory=list)
    llm_usage: dict = Field(default_factory=dict)
    report: str = ""
