# 贡献指南

感谢你对金融 Agent 工程实践的贡献。

## 开发环境

```bash
uv venv
uv pip install -e ".[dev]"
uv run ruff check .
uv run pytest
uv run python -m src.eval.quality_gate
```

需要 ES、Milvus、BGE-M3 或 PDF ingest 时，再安装 `uv pip install -e ".[rag]"`。公开贡献不得提交 API Key、
客户数据、未授权研报、原始外部行情快照、个人信息或测试环境制品。

## 提交要求

- 保持变更小而聚焦，补充对应单元测试；
- 文档、注释和 commit message 使用中文；代码标识符可使用英文；
- 新增工具必须声明输入/输出 Schema、capability、超时与幂等性，并接入 Tool Runtime；
- 修改检索、模型或路由策略时，说明评测集、指标、配置和已知边界；不要为“让指标变好”而改写结果；
- 不要在 Issue、日志、测试或截图中贴出密钥、完整用户问题或敏感文档内容。

## Pull Request

PR 描述应包含：问题背景、实现取舍、测试命令与结果、评测或兼容性影响、未覆盖边界。安全问题请遵循
[`SECURITY.md`](SECURITY.md)，不要提交公开 PR。
