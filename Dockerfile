# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    PLATFORM_HOST=0.0.0.0 \
    PLATFORM_PORT=8787 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

# OpenCV / PyTorch CPU 运行所需最小系统库（Debian slim 镜像）
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先拷贝依赖清单以充分利用 Docker 构建缓存
COPY requirements-docker.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements-docker.txt

# 拷贝应用代码、前端静态资源、配置与核心汇总报告
COPY pytest.ini ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY web ./web
COPY reports ./reports

# 使用非 root 用户运行并准备可写状态目录（SQLite 任务队列）
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/.platform /tmp/Ultralytics \
    && chown -R appuser:appuser /app /tmp/Ultralytics

USER appuser

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/health', timeout=3)"

CMD ["python", "scripts/serve_platform.py", "--host", "0.0.0.0", "--port", "8787"]
