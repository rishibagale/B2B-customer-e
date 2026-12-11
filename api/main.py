"""FastAPI application entrypoint, queue initialization, and health check."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from arq import Retry, create_pool
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from api.routes.dashboard import router as dashboard_router
from api.routes.runs import router as runs_router
from api.routes.webhooks import router as webhooks_router
from core.config import get_settings
from core.database import dispose_engines, get_app_engine
from core.models import Base
from core.telemetry import configure_telemetry
from worker.tasks import process_webhook_event

logger = logging.getLogger(__name__)


class InMemoryArqPool:
    """In-process arq queue adapter active when ``REDIS_URL=memory://``."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()
        self._counters: dict[str, tuple[int, float | None]] = {}

    async def ping(self) -> bool:
        return True

    async def incr(self, key: str) -> int:
        now = time.monotonic()
        current, expires_at = self._counters.get(key, (0, None))
        if expires_at is not None and now >= expires_at:
            current = 0
            expires_at = None
        new_val = current + 1
        self._counters[key] = (new_val, expires_at)
        return new_val

    async def expire(self, key: str, seconds: int) -> bool:
        if key not in self._counters:
            return False
        current, _ = self._counters[key]
        self._counters[key] = (current, time.monotonic() + float(seconds))
        return True

    async def enqueue_job(
        self, function: str, *args: Any, _job_id: str | None = None
    ) -> Any:
        if function != "process_webhook_event":
            raise ValueError(f"Unsupported in-memory job function: {function}")
        settings = get_settings()

        async def _runner() -> None:
            for attempt in range(1, settings.worker_max_tries + 1):
                try:
                    await process_webhook_event(
                        {"job_try": attempt, "max_tries": settings.worker_max_tries},
                        str(args[0]),
                        str(args[1]),
                    )
                except Retry:
                    await asyncio.sleep(min(settings.retry_delay_for(attempt), 2.0))
                except Exception:
                    logger.exception("InMemoryArqPool task crashed for event=%s", args[0])
                    return
                else:
                    return

        task = asyncio.create_task(_runner())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return type("InMemoryJob", (), {"job_id": _job_id or str(uuid4())})()

    async def aclose(self) -> None:
        if not self._tasks:
            return
        pending = list(self._tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=5.0)
        except TimeoutError:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize DB, telemetry, and Redis/queue resources for application lifetime."""
    settings = get_settings()
    configure_telemetry()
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Slack-Signature",
        "X-Slack-Request-Timestamp",
        "X-Webhook-Signature",
        "X-Webhook-Timestamp",
    ],
    expose_headers=["Retry-After"],
)
app.include_router(dashboard_router)
app.include_router(webhooks_router)
app.include_router(runs_router)


@app.get("/healthz")
async def healthz() -> JSONResponse:
    """Report database and queue connectivity."""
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
