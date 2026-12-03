"""FastAPI application entrypoint, lifespan pool management, and health check."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from arq import create_pool
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from api.routes.dashboard import router as dashboard_router
from api.routes.runs import router as runs_router
from api.routes.webhooks import router as webhooks_router
from core.config import get_settings
from core.database import dispose_engines, get_app_engine
from core.models import Base

logger = logging.getLogger(__name__)


class InMemoryArqPool:
    """In-process arq queue adapter enabled when ``REDIS_URL=memory://`` for local dev."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()

    async def ping(self) -> bool:
        return True

    async def enqueue_job(
        self, function: str, *args: Any, _job_id: str | None = None, **kwargs: Any
    ) -> Any:
        if function != "process_webhook_event":
            raise ValueError(f"Unsupported in-memory job function: {function}")
        from arq import Retry

        from worker.tasks import process_webhook_event

        settings = get_settings()

        async def _runner() -> None:
            for attempt in range(1, settings.worker_max_tries + 1):
                try:
                    await process_webhook_event(
                        {"job_try": attempt, "max_tries": settings.worker_max_tries},
                        str(args[0]),
                        str(args[1]),
                    )
                    return
                except Retry:
                    await asyncio.sleep(min(settings.worker_base_backoff_seconds, 2.0))

        task = asyncio.create_task(_runner())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return type("InMemoryJob", (), {"job_id": _job_id or str(uuid4())})()

    async def aclose(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage DB and arq Redis connection pools across app startup/shutdown."""
    settings = get_settings()
    if settings.database_url.startswith("sqlite"):
        engine = get_app_engine()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    owns_pool = getattr(app.state, "arq_pool", None) is None
    if owns_pool:
        if settings.redis_url.startswith("memory://"):
            logger.info("Using InMemoryArqPool because REDIS_URL=memory://")
            app.state.arq_pool = InMemoryArqPool()
        else:
            app.state.arq_pool = await create_pool(settings.arq_redis_settings())
    try:
        yield
    finally:
        if owns_pool and getattr(app.state, "arq_pool", None) is not None:
            await app.state.arq_pool.aclose()
            app.state.arq_pool = None
        await dispose_engines()


app = FastAPI(
    title="B2B Customer Escalation & Issue-Sync Engine",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(dashboard_router)
app.include_router(webhooks_router)
app.include_router(runs_router)


@app.get("/healthz")
async def healthz() -> JSONResponse:
    """Verify PostgreSQL and Redis readiness."""
    checks: dict[str, str] = {"database": "error", "redis": "error"}
    http_status = status.HTTP_200_OK

    try:
        engine = get_app_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["database"] = f"error: {exc}"
        http_status = status.HTTP_503_SERVICE_UNAVAILABLE

    try:
        pool = getattr(app.state, "arq_pool", None)
        if pool is not None:
            await pool.ping()
            checks["redis"] = "ok"
        else:
            checks["redis"] = "not_initialized"
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
    except Exception as exc:  # noqa: BLE001
        checks["redis"] = f"error: {exc}"
        http_status = status.HTTP_503_SERVICE_UNAVAILABLE

    overall = "ok" if http_status == status.HTTP_200_OK else "degraded"
    return JSONResponse({"status": overall, "checks": checks}, status_code=http_status)
