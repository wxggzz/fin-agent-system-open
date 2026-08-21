# 金融研报多Agent分析系统 — API 服务镜像
FROM python:3.11-slim

# 从官方镜像引入 uv（依赖安装器）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 先拷依赖清单，利用 Docker 层缓存（依赖不变则不重装）
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system -e .

# 拷运行所需的源码、前端与样例数据
COPY web ./web
COPY data ./data
COPY run_api.py main.py ./

# 持久化对话记忆的目录（compose 挂数据卷到这里）
RUN mkdir -p /data

ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    CHECKPOINT_DB=/data/checkpoints.db \
    LOG_FORMAT=json

EXPOSE 8000

# 以 /app 为工作目录运行，src 包随脚本目录上 sys.path
CMD ["python", "run_api.py"]
