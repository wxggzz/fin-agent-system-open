"""测试 RAGAS 式生成质量评估（离线，注入假裁判 LLM）。"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from src.eval.generation_eval import GenerationSample, evaluate_samples, judge_sample


class FakeJudge:
    """返回固定评分 JSON 的假裁判 LLM。"""

    def __init__(self, payload: dict, *, wrap_fence: bool = False):
        self.payload = payload
        self.wrap_fence = wrap_fence
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        body = json.dumps(self.payload, ensure_ascii=False)
        if self.wrap_fence:
            body = f"```json\n{body}\n```"
        return AIMessage(content=body)


def _sample(question: str = "问题", answer: str = "答案", contexts=None) -> GenerationSample:
    return GenerationSample(question=question, answer=answer, contexts=contexts or ["上下文1"])


@pytest.mark.asyncio
async def test_judge_sample_parses_and_clamps():
    """越界分数应被夹到 [0,1]。"""
    judge = FakeJudge({"faithfulness": 0.9, "answer_relevancy": 1.2, "context_relevance": -0.5})
    score = await judge_sample(judge, _sample())
    assert score.faithfulness == 0.9
    assert score.answer_relevancy == 1.0
    assert score.context_relevance == 0.0


@pytest.mark.asyncio
async def test_judge_sample_handles_fenced_json():
    """裁判输出带 ```json 围栏也能解析。"""
    judge = FakeJudge(
        {"faithfulness": 0.5, "answer_relevancy": 0.5, "context_relevance": 0.5},
        wrap_fence=True,
    )
    score = await judge_sample(judge, _sample())
    assert score.faithfulness == 0.5


@pytest.mark.asyncio
async def test_evaluate_samples_aggregates_mean():
    """多条样本聚合为均值，并逐条调用裁判。"""
    judge = FakeJudge({"faithfulness": 1.0, "answer_relevancy": 0.8, "context_relevance": 0.6})
    samples = [_sample(question="q1"), _sample(question="q2")]
    report = await evaluate_samples(samples, judge_llm=judge)

    assert report.num_samples == 2
    assert report.faithfulness == 1.0
    assert report.answer_relevancy == 0.8
    assert report.context_relevance == 0.6
    assert judge.calls == 2
    assert [s.question for s in report.per_sample] == ["q1", "q2"]


@pytest.mark.asyncio
async def test_evaluate_samples_empty_no_zero_division():
    """空样本不应除零。"""
    judge = FakeJudge({"faithfulness": 1.0, "answer_relevancy": 1.0, "context_relevance": 1.0})
    report = await evaluate_samples([], judge_llm=judge)
    assert report.num_samples == 0
    assert report.faithfulness == 0.0
