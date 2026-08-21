"""汇总同一测试环境目录的压测和故障演练制品为 Markdown 验收报告。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    """读取已归档 JSON，不重新调用 API 或模型。"""
    parser = argparse.ArgumentParser(description="生成测试环境性能与可靠性汇总报告")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="制品目录")
    parser.add_argument("--output", type=Path, default=None, help="Markdown 输出路径")
    args = parser.parse_args()

    artifact_dir = args.artifact_dir
    load_reports = [
        _load_json(path)
        for path in sorted(artifact_dir.glob("load-test-*.json"))
        if "-smoke" not in path.stem
    ]
    fault_reports = [_load_json(path) for path in sorted(artifact_dir.glob("fault-drill-*.json"))]
    output = args.output or artifact_dir / "test-environment-summary.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render(load_reports, fault_reports), encoding="utf-8")
    fault_output = artifact_dir / "fault-drills.md"
    fault_output.write_text(_render_fault_drills(fault_reports), encoding="utf-8")
    print(f"汇总报告已写入: {output}")
    print(f"故障演练汇总已写入: {fault_output}")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"_path": str(path), "_error": f"{type(error).__name__}: {error}"}
    if isinstance(payload, dict):
        return payload
    return {"_path": str(path), "_error": "JSON 顶层不是对象"}


def _render(load_reports: list[dict[str, Any]], fault_reports: list[dict[str, Any]]) -> str:
    lines = [
        "# 测试环境性能、成本与可靠性验收汇总",
        "",
        "本报告仅汇总同目录已归档制品，不把单次演示耗时当作性能结论。SLO 必须在多并发实测后提出。",
        "",
        "## 性能与成本基线",
        "",
        (
            "| 场景 | 并发 | 请求数 | P50 / P95 / P99 (ms) | 首 Token P50 (ms) | 错误率 | "
            "成功 QPS | Token/成功请求 | 成本/成功请求 | fallback / 熔断打开 | 路由匹配 |"
        ),
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    if not load_reports:
        lines.append("| 无制品 | - | - | - | - | - | - | - | - | - | - |")
    for report in load_reports:
        metadata = report.get("metadata", {})
        p50 = _number(report.get("p50_latency_ms"))
        p95 = _number(report.get("p95_latency_ms"))
        p99 = _number(report.get("p99_latency_ms"))
        lines.append(
            "| {scenario} | {concurrency} | {requested} | {p50} / {p95} / {p99} | "
            "{first_token} | {error_rate} | {qps} | {tokens} | {cost} | {fallback} / {circuit} | "
            "{matched}/{mismatched} |".format(
                scenario=metadata.get("scenario", "unknown"),
                concurrency=metadata.get("concurrency", "-"),
                requested=report.get("requested", "-"),
                p50=p50,
                p95=p95,
                p99=p99,
                first_token=_number(report.get("p50_first_token_latency_ms")),
                error_rate=_number(report.get("error_rate")),
                qps=_number(report.get("throughput_rps")),
                tokens=(
                    _number(report.get("average_tokens_per_completed_request"))
                    if report.get("token_metrics_complete", True)
                    else "N/A（上游未返回 usage）"
                ),
                cost=(
                    _number(report.get("average_cost_per_completed_request"))
                    if report.get("token_metrics_complete", True)
                    else "N/A（上游未返回 usage）"
                ),
                fallback=report.get("fallback_count", "-"),
                circuit=report.get("circuit_open_count", "-"),
                matched=report.get("route_match_count", "-"),
                mismatched=report.get("route_mismatch_count", "-"),
            )
        )

    lines.extend(
        [
            "",
            "## 故障演练",
            "",
            "| 演练 | ready | 业务 HTTP | 观测结果 |",
            "| --- | --- | ---: | --- |",
        ]
    )
    if not fault_reports:
        lines.append("| 无制品 | - | - | 未执行 |")
    for report in fault_reports:
        metadata = report.get("metadata", {})
        lines.append(
            "| {drill} | {ready} | {business} | {verdict} |".format(
                drill=metadata.get("drill", "unknown"),
                ready=report.get("ready_status_code", "-"),
                business=report.get("business_status_code", "-"),
                verdict=report.get("verdict", "unknown"),
            )
        )

    lines.extend(
        [
            "",
            "## 建议 SLO 的前提",
            "",
            "- 在 quick_answer 与 full_rag 各自完成 10/30/50 并发基线前，"
            "不填写任何延迟或错误率阈值。",
            "- 仅基于固定模型、固定问题、相同预热策略、相同数据集与同类 Git 版本横向比较。",
            "- 若发现 fallback、熔断或路由不匹配，先定位配置与容量边界，再讨论 SLO。",
            "",
        ]
    )
    return "\n".join(lines)


def _render_fault_drills(fault_reports: list[dict[str, Any]]) -> str:
    """生成独立的故障演练记录，避免把未执行事项写成通过。"""
    lines = [
        "# 测试环境故障演练记录",
        "",
        "本文件仅汇总实际执行并归档的演练。没有制品的依赖故障，不代表已验证。",
        "",
        "| 演练 | 环境 | ready | 业务 HTTP | 结果 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    if not fault_reports:
        lines.append("| 无制品 | - | - | - | 未执行 |")
    for report in fault_reports:
        metadata = report.get("metadata", {})
        lines.append(
            "| {drill} | {environment} | {ready} | {business} | {verdict} |".format(
                drill=metadata.get("drill", "unknown"),
                environment=metadata.get("environment", "unknown"),
                ready=report.get("ready_status_code", "-"),
                business=report.get("business_status_code", "-"),
                verdict=report.get("verdict", "unknown"),
            )
        )
    lines.extend(
        [
            "",
            "## 未执行边界",
            "",
            "- ES、Redis 与 Worker 演练需要对应依赖已在隔离测试环境中启用，"
            "并由操作者显式注入故障后再执行。",
            "- LLM 就绪探针仅验证凭据已配置；上游鉴权和运行时失败由业务请求、"
            "fallback 和熔断指标发现。",
            "",
        ]
    )
    return "\n".join(lines)


def _number(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
