FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md LICENSE ./
COPY core ./core
COPY api ./api
COPY worker ./worker
COPY mcp_servers ./mcp_servers
COPY cli ./cli
COPY evals ./evals

RUN pip install --upgrade pip && pip install ".[dev]"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY pyproject.toml README.md LICENSE alembic.ini ./
COPY migrations ./migrations
COPY core ./core
COPY api ./api
COPY worker ./worker
COPY mcp_servers ./mcp_servers
COPY cli ./cli
COPY evals ./evals
COPY scripts ./scripts
COPY tests ./tests

RUN sed -i 's/\r$//' /app/scripts/start_combined.sh \
    && chmod 755 /app/scripts/start_combined.sh \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8001 8002

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
