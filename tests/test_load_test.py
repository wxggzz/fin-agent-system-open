"""测试压测指标统计。"""

from src.eval.load_test import LoadObservation, summarize_load_test


def test_summarize_load_test_reports_percentiles_errors_and_cost():
    """P95、错误率和 Token 成本必须从同一轮观测可复算。"""
    report = summarize_load_test(
        "/analyze",
        requested=4,
        elapsed_seconds=2.0,
        observations=[
            LoadObservation(status_code=200, latency_ms=10, llm_calls=1, total_tokens=100),
            LoadObservation(status_code=200, latency_ms=20, llm_calls=1, total_tokens=200),
            LoadObservation(status_code=500, latency_ms=30),
            LoadObservation(status_code=200, latency_ms=40, estimated_cost=0.12),
        ],
    )

    assert report.completed == 3
    assert report.failed == 1
    assert report.error_rate == 0.25
    assert report.throughput_rps == 1.5
    assert report.attempted_rps == 2.0
    assert report.p50_latency_ms == 20
    assert report.p95_latency_ms == 40
    assert report.llm_calls == 2
    assert report.total_tokens == 300
    assert report.estimated_cost == 0.12
    assert report.average_tokens_per_completed_request == 100.0
    assert report.average_cost_per_completed_request == 0.04


def test_summarize_load_test_separates_first_token_node_and_route_metrics():
    """首 Token、节点耗时和路由命中必须有独立分母，不能混入端到端延迟。"""
    report = summarize_load_test(
        "/analyze/stream",
        requested=2,
        elapsed_seconds=1.0,
        observations=[
            LoadObservation(
                status_code=200,
                latency_ms=100,
                first_token_latency_ms=20,
                node_durations_ms={"planner": 10, "quick_answer": 70},
                route_nodes=["planner", "quick_answer"],
                route_matches_expected=True,
            ),
            LoadObservation(
                status_code=200,
                latency_ms=200,
                first_token_latency_ms=40,
                node_durations_ms={"planner": 20, "quick_answer": 140},
                route_nodes=["planner", "quick_answer"],
                route_matches_expected=False,
            ),
        ],
    )

    assert report.first_token_sample_count == 2
    assert report.p50_first_token_latency_ms == 20
    assert report.p95_first_token_latency_ms == 40
    assert report.node_timings["planner"].average_ms == 15
    assert report.node_timings["quick_answer"].p95_ms == 140
    assert report.route_match_count == 1
    assert report.route_mismatch_count == 1
