# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv_bin

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS builder

COPY --from=uv_bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src ./src
RUN uv sync --frozen

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS runtime

RUN groupadd --system vocalai \
    && useradd --system --gid vocalai --create-home vocalai

WORKDIR /app

COPY --from=builder --chown=vocalai:vocalai /app/.venv /app/.venv
COPY --chown=vocalai:vocalai pyproject.toml uv.lock README.md ./
COPY --chown=vocalai:vocalai src ./src
COPY --chown=vocalai:vocalai tests ./tests
COPY --chown=vocalai:vocalai policies ./policies
COPY --chown=vocalai:vocalai data ./data
COPY --chown=vocalai:vocalai benchmarks ./benchmarks

RUN mkdir -p /app/reports && chown -R vocalai:vocalai /app/reports

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER vocalai

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["vocalai", "serve", "--host", "0.0.0.0", "--port", "8000"]
