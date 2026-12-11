"""arq WorkerSettings entrypoint with startup/shutdown lifecycle and outbox watchdog."""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

import httpx
from arq import cron
from sqlalchemy import select, text

from core.config import get_settings
from core.database import admin_session, dispose_engines, get_app_engine, tenant_session
from core.models import AgentRun, EventStatus, Organization, RunStatus, WebhookEvent
from worker.tasks import process_webhook_event

settings = get_settings()
logger = logging.getLogger(__name__)


async def sweep_stuck_runs(
    ctx: dict[str, Any],
    *,
    stale_seconds: int = 120,
) -> dict[str, int]:
    """Recover queued events missed by Redis enqueue and flag orphaned processing runs."""
    now = datetime.now(UTC)
    queued_cutoff = now - timedelta(seconds=stale_seconds)
    processing_cutoff = now - timedelta(seconds=stale_seconds * 3)
    redis_pool = ctx.get("redis")

    async with admin_session() as session:
        org_ids = list((await session.execute(select(Organization.id))).scalars().all())

    requeued = 0
    failed_orphans = 0
    for org_id in org_ids:
        to_enqueue: list[str] = []
        async with tenant_session(org_id) as session:
            stale_events = (
                await session.execute(
                    select(WebhookEvent)
                    .where(
                        WebhookEvent.org_id == org_id,
                        WebhookEvent.status == EventStatus.QUEUED,
                        WebhookEvent.received_at < queued_cutoff,
                    )
                    .limit(25)
                )
            ).scalars().all()
            for evt in stale_events:
                to_enqueue.append(str(evt.id))

            orphan_runs = (
                await session.execute(
                    select(AgentRun)
                    .where(
                        AgentRun.org_id == org_id,
                        AgentRun.status == RunStatus.PROCESSING,
                        AgentRun.created_at < processing_cutoff,
                    )
                    .limit(25)
                )
            ).scalars().all()
            for run in orphan_runs:
                run.status = RunStatus.FAILED
                run.last_error = "Watchdog marked orphaned processing run failed for replay"
                run.completed_at = now
                failed_orphans += 1

        if redis_pool is not None:
            for evt_id in to_enqueue:
                await redis_pool.enqueue_job(
                    "process_webhook_event",
                    evt_id,
                    str(org_id),
                    _job_id=f"watchdog:{org_id}:{evt_id}",
                )
                requeued += 1

    if requeued or failed_orphans:
        logger.warning(
            "Watchdog sweep requeued=%s failed_orphans=%s",
            requeued,
            failed_orphans,
        )
    return {"requeued": requeued, "failed_orphans": failed_orphans}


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
    cron_jobs: ClassVar[list[Any]] = [cron(sweep_stuck_runs, second=0, run_at_startup=False)]
    redis_settings = settings.arq_redis_settings()
    max_tries = settings.worker_max_tries
    retry_jobs = True
    on_startup = startup
    on_shutdown = shutdown
