# Agent EvalOps 发布闸门与 Execution Console

## 为什么要补这两层

离线评测的分数本身不是发布流程。一次模型、提示词、检索策略或工具实现变更后，需要回答两个不同的问题：

1. **是否可以进入下一阶段**：Candidate 相对已确认 Baseline 有没有安全、边界或行为回归？
2. **线上发生问题时如何定位**：某一次执行为什么这样路由，实际调用了哪些工具，失败发生在哪一层？

本项目用 EvalOps 发布闸门回答第一个问题，用 Execution Console 回答第二个问题。两者都只保存结构化、可审阅的最小事实，不保存模型思维链、用户原问题、完整报告或工具原始输出。

```text
版本化 Agent Eval Baseline / Candidate
  -> 配对逐案例比较 + Bootstrap 区间
  -> 不可覆盖 Release Record
  -> allowed / review_required / blocked / inconclusive
  -> 受限人工复核（仅 review_required）

一次 LangGraph 执行
  -> 脱敏 Execution Snapshot（计划、节点、证据摘要、成本）
  -> Tool Runtime Event Ledger（created -> started -> terminal）
  -> Execution Console 按 execution_id 回放
```

## EvalOps 发布闸门

实现位置：`src/eval/release_gate.py`，复用 `src/eval/release_decision.py` 的逐案例配对比较。

先运行真实 Agent 评测，分别归档已确认基线和待发布 Candidate。两份报告必须使用相同的评测集版本和
SHA256，且默认至少匹配 20 个案例；否则结论为 `inconclusive`，而不是用少量样例得出“可发布”。

```bash
# 先生成两份 Agent Eval 报告，真实调用 LLM，需要 LLM_API_KEY
uv run python -m src.eval.run_eval --agent \
  --output artifacts/evalops/baseline-agent-eval.json

uv run python -m src.eval.run_eval --agent \
  --output artifacts/evalops/candidate-agent-eval.json

# 创建一次不可覆盖的发布记录
uv run python -m src.eval.release_gate create \
  --release-id candidate-20260821 \
  --baseline artifacts/evalops/baseline-agent-eval.json \
  --candidate artifacts/evalops/candidate-agent-eval.json
```

制品写入 `artifacts/evalops/releases/<release_id>/`：

- `release.json`：不可变发布记录，包含报告路径、决策和策略版本；
- `decision.json` / `decision.md`：逐案例回归、关键回归、指标差值和配对 Bootstrap 置信区间；
- `reviews.jsonl`：只追加的人工复核事件。

发布状态的含义：

- `allowed`：评测集一致、样本充分且没有逐案例回归，可进入下一阶段流程。
- `review_required`：仅存在非关键回归或案例集合变化，评审人必须明确批准或拒绝。
- `blocked`：安全注入或边界/故障类案例发生回归，人工不能绕过。
- `inconclusive`：数据集不一致或样本量不足，不能形成发布结论。

只有 `review_required` 可以追加一次人工决策，历史决策不会被覆盖：

```bash
uv run python -m src.eval.release_gate review \
  --release-id candidate-20260821 \
  --reviewer weixiegen \
  --action approve \
  --note "已核对为非关键提示词表述变化，保留后续 Bad Case 跟踪"
```

这里的“批准”不是自动部署开关。本项目目前只完成测试环境的发布准入证据，尚未接 CI/CD、灰度发布、
变更审批系统或多角色 RBAC。

## Execution Console

实现位置：`src/runtime/execution_console.py`、`src/api/execution.py`、`web/ops.html`。

每次 API 图执行结束后，系统根据 `trace_id` 生成 `execution_id`，写入一次**不可覆盖的脱敏快照**。图异常时也会
写入 `failed` 终态，并用固定安全摘要代替异常正文：

- 编译后的路由、capability、时间上下文、实体和编译修复记录；
- 实际 LangGraph 节点顺序；
- 工具调用状态、耗时和安全白名单参数；
- Evidence Pack 的文档标识与来源元数据，不存证据原文；
- 数据类别、工具错误、恢复事件、LLM Token/估算成本和最多 300 字的报告摘要。

工具状态机事件仍由 `src/runtime/event_ledger.py` 保存：`execution_created`、`tool_started`、
`tool_succeeded`、`tool_failed`、`tool_rejected`、`invariant_violated`。快照回答“这次图如何执行”，
账本回答“这个工具调用是否按受控状态机发生”；OpenTelemetry/LangSmith 则负责跨服务 Trace/Span，
`src/security/audit.py` 负责安全策略命中。四者按 `execution_id` / `trace_id` 关联，职责不混淆。

本地演示可配置 SQLite，使快照和账本在进程重启后仍可查询：

```dotenv
TOOL_RUNTIME_EVENT_DB=data/runtime-events.db
EVALOPS_ARTIFACT_ROOT=artifacts/evalops
REQUIRE_AUTH=true
API_KEYS=replace-with-a-real-local-key
```

启动服务后访问 [http://127.0.0.1:8000/ops](http://127.0.0.1:8000/ops)。正常 API 响应和 SSE 的 `done`
事件都会返回 `execution_id`；将其粘贴到“执行回放”页即可查看脱敏计划、节点、证据摘要和追加式工具账本。
控制台数据接口需要 API Key；静态页面公开不代表执行记录公开。

也可以直接调用接口：

```bash
curl -s http://127.0.0.1:8000/ops/executions/<execution_id> \
  -H 'X-API-Key: replace-with-a-real-local-key'

curl -s -X POST http://127.0.0.1:8000/ops/eval/releases/compare \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: replace-with-a-real-local-key' \
  -d '{
    "release_id":"candidate-20260821",
    "baseline_report":"baseline-agent-eval.json",
    "candidate_report":"candidate-agent-eval.json"
  }'
```

为防止路径穿越，EvalOps API 只接受 `EVALOPS_ARTIFACT_ROOT` 下的相对 JSON 路径；为防止敏感数据扩散，
Execution Console 会丢弃 `query`、`text`、`content`、`prompt`、凭据字段、工具原始输出和证据原文。

## 面试与简历表达

简历可使用下面这句，前提是如实标注为测试环境能力：

> 构建 Agent EvalOps 发布闸门与 Execution Console：对 Baseline/Candidate 做逐案例配对回归和
> Bootstrap 区间比较，安全/边界回归 fail-closed；以不可覆盖发布制品和追加式工具账本关联脱敏执行快照，
> 支持按 execution_id 定位计划授权、工具失败与证据缺口。

30 秒说明：

> 我没有把评测分数当成发布结论。每次 Candidate 会和确认过的 Baseline 按相同 case_id 配对比较，数据集
> 不一致或样本不足直接不给结论，安全和边界回归硬阻断，只有非关键回归才允许人工留下不可覆盖的审批记录。
> 上线排障时，我用 execution_id 把编译计划、节点、脱敏证据摘要和 Tool Runtime 的追加式状态机账本串起来，
> 可以定位一次工具调用为什么被授权、为什么失败，而不保存原始问题和工具输出。

## 测试环境边界

- 发布记录当前写本地文件系统，执行快照/账本写内存或 SQLite；多副本生产环境应改为带保留策略、备份、
  加密和访问控制的 Postgres/对象存储，并向审计平台投递事件。
- `/ops` 的数据 API 复用现有 API Key 鉴权，尚未提供租户隔离、角色权限、按执行记录的所有者校验或审计检索授权。
- 门禁当前比较 Agent 轨迹报告；下一阶段应将已校准的生成质量、真实 ES 检索和压测/故障演练制品合入同一
  release policy，并接入 CI/CD 的灰度、回滚和审批流。
