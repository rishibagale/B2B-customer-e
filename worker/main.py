"""arq WorkerSettings entrypoint with startup/shutdown lifecycle and retry limits."""

from typing import Any, ClassVar

import httpx
from sqlalchemy import text

from core.config import get_settings
from core.database import dispose_engines, get_app_engine
from worker.tasks import process_webhook_event

settings = get_settings()


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize shared worker resources and verify DB connectivity."""
    ctx["http_client"] = httpx.AsyncClient(timeout=settings.llm_timeout_seconds)
    engine = get_app_engine()
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def shutdown(ctx: dict[str, Any]) -> None:
    """Close worker HTTP and DB pools cleanly."""
    http_client: httpx.AsyncClient | None = ctx.get("http_client")
    if http_client is not None:
        await http_client.aclose()
    await dispose_engines()


class WorkerSettings:
    """Configuration class consumed by ``arq worker.main.WorkerSettings``."""

    functions: ClassVar[list[Any]] = [process_webhook_event]
    redis_settings = settings.arq_redis_settings()
    max_tries = settings.worker_max_tries
    retry_jobs = True
    on_startup = startup
    on_shutdown = shutdown
