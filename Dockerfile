FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE alembic.ini ./
COPY core ./core
COPY api ./api
COPY worker ./worker
COPY mcp_servers ./mcp_servers
COPY cli ./cli
COPY evals ./evals
COPY migrations ./migrations
COPY tests ./tests

RUN pip install --upgrade pip && pip install -e ".[dev]"

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8001 8002

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
