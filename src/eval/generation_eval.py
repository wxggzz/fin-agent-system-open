"""RAGAS 式端到端生成质量评估（自实现 LLM-as-judge，不引 ragas 库）。

为什么不直接用 ragas：ragas 0.4.x 在 import 时硬依赖
`langchain_community.chat_models.vertexai`，该路径已被新版 langchain-community 移除，
与本项目的 langchain-core 0.3 / langgraph 栈不兼容。与其降级整套 langchain（牵连 langgraph）
或打补丁，不如直接用项目已有的 LLM 实现 RAGAS 的核心思想。

指标（均为 LLM-as-judge，0~1）：
- faithfulness：答案中的事实是否都由检索上下文支撑（反幻觉）。
- answer_relevancy：答案对问题的切题程度。
- context_relevance：检索到的上下文整体与问题的相关程度。

这属于 **live 评估**（需要 LLM_API_KEY + 联网），不进默认离线测试。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.config.llm import get_llm

JUDGE_SYSTEM_PROMPT = "你是严格的 RAG 质量评估员，只输出合法 JSON，不要任何解释性前后缀。"


class GenerationSample(BaseModel):
    """一条端到端问答样本。"""

    question: str
    answer: str
    contexts: list[str]


class SampleScore(BaseModel):
    """单条样本的三项生成质量分数。"""

    question: str
    faithfulness: float
    answer_relevancy: float
    context_relevance: float


class GenerationEvalReport(BaseModel):
    """端到端生成质量评估报告。"""

    num_samples: int
    faithfulness: float
    answer_relevancy: float
    context_relevance: float
    per_sample: list[SampleScore]


def _build_judge_prompt(sample: GenerationSample) -> str:
    context_text = (
        "\n".join(f"[Ctx-{i + 1}] {c}" for i, c in enumerate(sample.contexts))
        if sample.contexts
        else "（本次无检索上下文）"
    )
    return (
        "请评估下面这次问答的生成质量，给出三个 0~1 的分数：\n"
        "- faithfulness：答案中的事实陈述是否都由【上下文】支撑；"
        "若答案只是概念解释、无需上下文，记 1.0。\n"
        "- answer_relevancy：答案对【问题】的切题程度。\n"
        "- context_relevance：检索到的【上下文】整体与【问题】的相关程度；无上下文记 0.0。\n\n"
        f"问题：{sample.question}\n\n"
        f"上下文：\n{context_text}\n\n"
        f"答案：\n{sample.answer}\n\n"
        '只输出 JSON：{"faithfulness": x, "answer_relevancy": x, "context_relevance": x}'
    )


def _parse_scores(content: str) -> dict[str, float]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start : end + 1]
    return json.loads(text)


def _clamp(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.0


async def judge_sample(judge_llm: Any, sample: GenerationSample) -> SampleScore:
    """用 LLM 裁判给单条样本打三项分。"""
    messages = [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=_build_judge_prompt(sample)),
    ]
    response = await judge_llm.ainvoke(messages)
    scores = _parse_scores(response.content)
    return SampleScore(
        question=sample.question,
        faithfulness=_clamp(scores.get("faithfulness")),
        answer_relevancy=_clamp(scores.get("answer_relevancy")),
        context_relevance=_clamp(scores.get("context_relevance")),
    )


async def evaluate_samples(
    samples: list[GenerationSample],
    judge_llm: Any | None = None,
) -> GenerationEvalReport:
    """对已构造好的样本逐条评判并聚合，便于离线测试（注入假裁判）。"""
    judge = judge_llm or get_llm(temperature=0.0)
    per_sample = [await judge_sample(judge, sample) for sample in samples]
    count = len(per_sample) or 1
    return GenerationEvalReport(
        num_samples=len(per_sample),
        faithfulness=sum(s.faithfulness for s in per_sample) / count,
        answer_relevancy=sum(s.answer_relevancy for s in per_sample) / count,
        context_relevance=sum(s.context_relevance for s in per_sample) / count,
        per_sample=per_sample,
    )


async def build_samples(
    questions: list[str],
    graph_app: Any | None = None,
) -> list[GenerationSample]:
    """跑真实图为每个问题生成答案与上下文（live，需要 LLM_API_KEY）。"""
    from src.graph.builder import create_app

    app = graph_app or create_app()
    samples: list[GenerationSample] = []
    for question in questions:
        final_state = await app.ainvoke(_initial_state(question))
        contexts = [
            doc.get("key_excerpt", "")
            for doc in final_state.get("retrieved_docs", [])
            if doc.get("key_excerpt")
        ]
        samples.append(
            GenerationSample(
                question=question,
                answer=final_state.get("report", ""),
                contexts=contexts,
            )
        )
    return samples


async def run_generation_eval(
    questions: list[str],
    graph_app: Any | None = None,
    judge_llm: Any | None = None,
) -> GenerationEvalReport:
    """端到端：跑图生成答案 → LLM 裁判评分 → 聚合报告。"""
    samples = await build_samples(questions, graph_app=graph_app)
    return await evaluate_samples(samples, judge_llm=judge_llm)


def _initial_state(query: str) -> dict[str, Any]:
    return {
        "query": query,
        "trace_id": "",
        "messages": [],
        "plan": None,
        "retrieved_docs": [],
        "evidence_pack": {},
        "refine_count": 0,
        "data_results": {},
        "tool_errors": [],
        "tool_calls": [],
        "recovery_events": [],
        "analysis": "",
        "report": "",
    }
