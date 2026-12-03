"""HTMX + Tailwind Ops Dashboard routes."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select

from api.deps import TenantDep
from api.routes.runs import fetch_tenant_runs_summary
from core.database import tenant_session
from core.models import OutboundAction

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["dashboard"])


@router.get("/", response_class=HTMLResponse)
async def ops_dashboard(request: Request) -> HTMLResponse:
    """Render the full HTMX + Tailwind Ops UI."""
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "title": "Escalation & Issue-Sync Ops Console",
            "is_partial": False,
        },
    )


@router.get("/dashboard/partials/runs", response_class=HTMLResponse)
async def dashboard_runs_partial(
    request: Request,
    tenant: TenantDep,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
) -> HTMLResponse:
    """Render HTMX partial fragment inside dashboard.html with tenant telemetry & DLQ controls."""
    summary = await fetch_tenant_runs_summary(
        org_id=tenant.org_id,
        status_filter=status_filter or None,
        limit=50,
    )
    async with tenant_session(tenant.org_id) as session:
        outbound_rows = (
            await session.execute(
                select(OutboundAction)
                .where(OutboundAction.org_id == tenant.org_id)
                .order_by(desc(OutboundAction.created_at))
                .limit(15)
            )
        ).scalars().all()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "is_partial": True,
            "tenant_slug": tenant.org_slug,
            "summary": summary,
            "outbound_actions": outbound_rows,
            "status_filter": status_filter or "",
        },
    )
