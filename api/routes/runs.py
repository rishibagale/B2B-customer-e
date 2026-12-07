"""Tenant-isolated AgentRuns query and DLQ replay endpoints."""

import math
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import desc, select

from api.deps import ArqPoolDep, TenantDep
from core.database import tenant_session
from core.models import AgentRun, WebhookEvent
from core.schemas import AgentRunRead, ReplayResponse, RunsListResponse

router = APIRouter(prefix="/api/runs", tags=["runs"])


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 2)
    interpolated = sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)
    return round(interpolated, 2)


def _build_agent_run_read(
    run: AgentRun,
    provider: str | None,
    provider_event_id: str | None,
) -> AgentRunRead:
    """Serialize an ORM AgentRun plus joined event provider metadata."""
    return AgentRunRead(
        id=run.id,
        org_id=run.org_id,
        webhook_event_id=run.webhook_event_id,
        provider=provider,
        provider_event_id=provider_event_id,
        status=run.status,
        model_used=run.model_used,
        action_taken=run.action_taken,
        decision_json=run.decision_json,
        mcp_tool_calls=list(run.mcp_tool_calls or []),
        fallback_used=bool(run.fallback_used),
        prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens,
        total_cost_usd=float(run.total_cost_usd),
        latency_ms=float(run.latency_ms),
        attempt_count=run.attempt_count,
        last_error=run.last_error,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


async def fetch_tenant_runs_summary(
    *,
    org_id: UUID,
    status_filter: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> RunsListResponse:
    """Query AgentRuns and latency/cost aggregates strictly inside ``tenant_session``."""
    async with tenant_session(org_id) as session:
        all_metrics_rows = (
            await session.execute(
                select(AgentRun.status, AgentRun.latency_ms, AgentRun.total_cost_usd).where(
                    AgentRun.org_id == org_id
                )
            )
        ).all()

        stmt = (
            select(AgentRun, WebhookEvent.provider, WebhookEvent.provider_event_id)
            .join(WebhookEvent, WebhookEvent.id == AgentRun.webhook_event_id)
            .where(AgentRun.org_id == org_id)
            .order_by(desc(AgentRun.created_at))
            .offset(offset)
            .limit(limit)
        )
        if status_filter:
            stmt = stmt.where(AgentRun.status == status_filter)

        joined_rows = (await session.execute(stmt)).all()

    latencies = sorted(float(r[1]) for r in all_metrics_rows if r[1] is not None and float(r[1]) > 0)
    dlq_count = sum(1 for r in all_metrics_rows if r[0] == "dlq")
    total_cost = round(sum(float(r[2] or 0.0) for r in all_metrics_rows), 6)

    runs = [
        _build_agent_run_read(run, provider, provider_event_id)
        for run, provider, provider_event_id in joined_rows
    ]

    return RunsListResponse(
        runs=runs,
        total_runs=len(all_metrics_rows),
        dlq_count=dlq_count,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        total_cost_usd=total_cost,
    )


@router.get("", response_model=RunsListResponse)
async def list_runs(
    tenant: TenantDep,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RunsListResponse:
    """List tenant-scoped AgentRun records and latency/cost telemetry."""
    return await fetch_tenant_runs_summary(
        org_id=tenant.org_id,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}", response_model=AgentRunRead)
async def get_run(
    run_id: UUID,
    tenant: TenantDep,
) -> AgentRunRead:
    """Fetch a single tenant-scoped AgentRun record, returning 404 across tenants."""
    async with tenant_session(tenant.org_id) as session:
        row = (
            await session.execute(
                select(AgentRun, WebhookEvent.provider, WebhookEvent.provider_event_id)
                .join(WebhookEvent, WebhookEvent.id == AgentRun.webhook_event_id)
                .where(
                    AgentRun.id == run_id,
                    AgentRun.org_id == tenant.org_id,
                )
            )
        ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )
    run, provider, provider_event_id = row
    return _build_agent_run_read(run, provider, provider_event_id)


@router.post(
    "/{run_id}/replay",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ReplayResponse,
)
async def replay_run(
    run_id: UUID,
    tenant: TenantDep,
    arq_pool: ArqPoolDep,
) -> ReplayResponse:
    """Replay a DLQ or fallback-triaged run strictly within the authenticated tenant."""
    async with tenant_session(tenant.org_id) as session:
        run_row = (
            await session.execute(
                select(AgentRun).where(
                    AgentRun.id == run_id,
                    AgentRun.org_id == tenant.org_id,
                )
            )
        ).scalar_one_or_none()
        if run_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Run not found",
            )
        if run_row.status not in ("dlq", "fallback_triaged", "failed"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Only dlq/fallback_triaged runs can be replayed (current status={run_row.status})",
            )

        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == run_row.webhook_event_id,
                    WebhookEvent.org_id == tenant.org_id,
                )
            )
        ).scalar_one()
        run_row.status = "queued"
        run_row.last_error = None
        event_row.status = "queued"
        event_row.last_error = None
        webhook_event_id = event_row.id

    await arq_pool.enqueue_job(
        "process_webhook_event",
        str(webhook_event_id),
        str(tenant.org_id),
        _job_id=f"replay:{tenant.org_id}:{webhook_event_id}:{uuid4().hex[:8]}",
    )

    return ReplayResponse(
        status="queued",
        run_id=run_id,
        event_id=webhook_event_id,
    )
