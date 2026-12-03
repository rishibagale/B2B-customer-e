"""FastAPI application entrypoint, lifespan pool management, and health check."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq import create_pool
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from api.routes.dashboard import router as dashboard_router
from api.routes.runs import router as runs_router
from api.routes.webhooks import router as webhooks_router
from core.config import get_settings
from core.database import dispose_engines, get_app_engine


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage DB and arq Redis connection pools across app startup/shutdown."""
    settings = get_settings()
    owns_pool = getattr(app.state, "arq_pool", None) is None
    if owns_pool:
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
