"""Tenant-scoped AgentRun queries and replay endpoints."""

import html
import math
from collections import defaultdict
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, select

from api.deps import ArqPoolDep, TenantDep
from core.database import tenant_session
from core.models import AgentRun, OutboundAction, RunStatus, WebhookEvent
from core.schemas import AgentRunRead, OutboundActionRead, ReplayResponse, RunsListResponse
from core.security import sanitize_error_message
from worker.tasks import prepare_run_for_replay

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


def _serialize_outbound_action(action: OutboundAction) -> OutboundActionRead:
    return OutboundActionRead(
        id=action.id,
        event_id=action.event_id,
        action_type=action.action_type,
        target_ref=action.target_ref,
        status=action.status,
        idempotency_key=action.idempotency_key,
        response_payload=action.response_payload,
        created_at=action.created_at,
    )


def _build_agent_run_read(
    run: AgentRun,
    provider: str | None,
    provider_event_id: str | None,
    event_payload: dict[str, object] | None = None,
    outbound_actions: list[OutboundActionRead] | None = None,
) -> AgentRunRead:
    """Serialize an ORM AgentRun plus joined event provider metadata."""
    return AgentRunRead(
        id=run.id,
        org_id=run.org_id,
        webhook_event_id=run.webhook_event_id,
        provider=provider,
        provider_event_id=provider_event_id,
        event_payload=event_payload,
        status=run.status,
        model_used=run.model_used,
        action_taken=run.action_taken,
        decision_json=run.decision_json,
        mcp_tool_calls=list(run.mcp_tool_calls or []),
        outbound_actions=outbound_actions or [],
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
                select(
                    AgentRun.status,
                    AgentRun.latency_ms,
                    AgentRun.total_cost_usd,
                    AgentRun.fallback_used,
                ).where(AgentRun.org_id == org_id)
            )
        ).all()

        stmt = (
            select(
                AgentRun,
                WebhookEvent.provider,
                WebhookEvent.provider_event_id,
                WebhookEvent.payload,
            )
            .join(WebhookEvent, WebhookEvent.id == AgentRun.webhook_event_id)
            .where(AgentRun.org_id == org_id)
            .order_by(desc(AgentRun.created_at))
            .offset(offset)
            .limit(limit)
        )
        if status_filter:
            stmt = stmt.where(AgentRun.status == status_filter)

        joined_rows = (await session.execute(stmt)).all()
        outbound_rows = (
            await session.execute(
                select(OutboundAction)
                .where(OutboundAction.org_id == org_id)
                .order_by(desc(OutboundAction.created_at))
                .limit(100)
            )
        ).scalars().all()

    total_runs = len(all_metrics_rows)
    latencies = sorted(float(r[1]) for r in all_metrics_rows if r[1] is not None and float(r[1]) > 0)
    succeeded_count = sum(1 for r in all_metrics_rows if r[0] == RunStatus.SUCCEEDED)
    fallback_count = sum(
        1 for r in all_metrics_rows if r[0] == RunStatus.FALLBACK_TRIAGED or bool(r[3])
    )
    dlq_count = sum(1 for r in all_metrics_rows if r[0] == RunStatus.DLQ)
    total_cost = round(sum(float(r[2] or 0.0) for r in all_metrics_rows), 6)

    serialized_actions = [_serialize_outbound_action(row) for row in outbound_rows]
    actions_by_event: dict[UUID, list[OutboundActionRead]] = defaultdict(list)
    for act in serialized_actions:
        actions_by_event[act.event_id].append(act)

    runs = [
        _build_agent_run_read(
            run,
            provider,
            provider_event_id,
            event_payload,
            actions_by_event.get(run.webhook_event_id, []),
        )
        for run, provider, provider_event_id, event_payload in joined_rows
    ]

    return RunsListResponse(
        runs=runs,
        total_runs=total_runs,
        success_rate_pct=round((succeeded_count / total_runs) * 100.0, 1) if total_runs else 0.0,
        fallback_count=fallback_count,
        dlq_count=dlq_count,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        avg_cost_usd=round(total_cost / total_runs, 6) if total_runs else 0.0,
        total_cost_usd=total_cost,
        recent_outbound_actions=serialized_actions[:15],
    )


@router.get("")
async def list_runs(
    tenant: TenantDep,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RunsListResponse:
    """List tenant-scoped triage runs and latency/cost aggregates."""
    return await fetch_tenant_runs_summary(
        org_id=tenant.org_id,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}")
async def get_run(
    run_id: UUID,
    tenant: TenantDep,
) -> AgentRunRead:
    """Return a single triage run owned by the authenticated tenant."""
    async with tenant_session(tenant.org_id) as session:
        row = (
            await session.execute(
                select(
                    AgentRun,
                    WebhookEvent.provider,
                    WebhookEvent.provider_event_id,
                    WebhookEvent.payload,
                )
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
    run, provider, provider_event_id, event_payload = row
    async with tenant_session(tenant.org_id) as session:
        run_actions = (
            await session.execute(
                select(OutboundAction)
                .where(
                    OutboundAction.org_id == tenant.org_id,
                    OutboundAction.event_id == run.webhook_event_id,
                )
                .order_by(desc(OutboundAction.created_at))
            )
        ).scalars().all()
    return _build_agent_run_read(
        run,
        provider,
        provider_event_id,
        event_payload,
        [_serialize_outbound_action(row) for row in run_actions],
    )


@router.post(
    "/{run_id}/replay",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=None,
)
async def replay_run(
    run_id: UUID,
    request: Request,
    tenant: TenantDep,
    arq_pool: ArqPoolDep,
) -> ReplayResponse | HTMLResponse:
    """Re-enqueue a failed, dlq, or fallback-triaged run into arq."""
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

        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == run_row.webhook_event_id,
                    WebhookEvent.org_id == tenant.org_id,
                )
            )
        ).scalar_one()
        prev_run_status = run_row.status
        prev_event_status = event_row.status
        try:
            webhook_event_id = prepare_run_for_replay(run_row, event_row)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    try:
        await arq_pool.enqueue_job(
            "process_webhook_event",
            str(webhook_event_id),
            str(tenant.org_id),
            _job_id=f"replay:{tenant.org_id}:{webhook_event_id}:{uuid4().hex[:8]}",
        )
    except Exception as exc:
        err_msg = sanitize_error_message(f"Replay enqueue failed: {exc}")
        async with tenant_session(tenant.org_id) as session:
            rb_run = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == tenant.org_id)
                )
            ).scalar_one()
            rb_evt = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == webhook_event_id,
                        WebhookEvent.org_id == tenant.org_id,
                    )
                )
            ).scalar_one()
            rb_run.status = prev_run_status
            rb_run.last_error = err_msg
            rb_evt.status = prev_event_status
            rb_evt.last_error = err_msg
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to enqueue replay job; run status restored.",
        ) from exc

    if request.headers.get("HX-Request") == "true":
        safe_msg = html.escape(
            f"Requeued run {run_id} (event {webhook_event_id}). Polling for completion..."
        )
        return HTMLResponse(content=safe_msg, status_code=status.HTTP_202_ACCEPTED)

    return ReplayResponse(
        status="queued",
        run_id=run_id,
        event_id=webhook_event_id,
    )
