FROM python:3.12-slim

# 从官方镜像拷贝 uv 二进制，避免在 slim 里用 curl 安装
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# torch 需要 OpenMP；RapidOCR/OpenCV 需要 GL、XCB、GLib 等系统库
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 libxcb1 libxext6 libsm6 libxrender1 \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/models

WORKDIR /app

# 1) 先只拷贝依赖清单并安装：代码改动时可复用这一层缓存
#    uv 缓存用 BuildKit cache mount，不写进镜像层（依赖已锁定为 CPU 版 torch）
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2) 再拷贝运行所需代码（data/ 与 .env 不进镜像，运行期挂载/注入）
COPY app.py auth.py citations.py config.py proclock.py constants.py conversation.py entries.py images.py ingest.py ingest_gate.py llm.py log.py mailer.py metrics.py ocr.py rag.py rewrite.py store.py totp.py watcher.py build_index.py ./
COPY static ./static
COPY scripts ./scripts

# 3) 非 root 用户运行；/app/data 留给索引文件挂载，/models 缓存 HF 模型
RUN useradd -m appuser \
    && mkdir -p /models /app/data \
    && chown -R appuser /app/data /models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)" || exit 1

# --no-sync：不在启动时重新解析/安装依赖，直接用构建期装好的 .venv
# WEB_CONCURRENCY 可设为 >1 启用多 worker（索引 epoch / 指标 / 监听租约 / 图片缓存均已支持跨进程）
CMD ["sh", "-c", "exec uv run --no-sync uvicorn app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY:-1}"]
