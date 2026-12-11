"""HTMX Operations Dashboard routes and rate-limited demo webhook simulator."""

import json
import time
from collections.abc import Awaitable
from pathlib import Path
from typing import Annotated, Any, Protocol, runtime_checkable
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select

from api.deps import ArqPoolDep, TenantDep
from api.routes.runs import fetch_tenant_runs_summary
from core.config import get_settings
from core.database import admin_session
from core.demo_scenarios import DEMO_ALLOWED_SLUGS, build_scenario_payload
from core.models import ApiKey, Organization
from core.schemas import SimulateWebhookRequest, SimulateWebhookResponse
from core.security import (
    compute_email_hmac_signature,
    compute_slack_signature,
    generate_api_key,
    hash_api_key,
)

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["dashboard"])

_DEMO_RATE_WINDOW_SECONDS = 60
_INCR_WITH_TTL_LUA = """
local current = redis.call('INCR', KEYS[1])
if current == 1 or redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
return current
"""


@runtime_checkable
class _LuaEvalPool(Protocol):
    def eval(self, script: str, numkeys: int, *keys_and_args: str) -> Awaitable[Any]: ...


async def _atomic_rate_limit_incr(arq_pool: Any, rate_key: str, window_seconds: int) -> int:
    """Increment rate-limit counter atomically with TTL recovery for real Redis and mocks."""
    if isinstance(arq_pool, _LuaEvalPool):
        return int(await arq_pool.eval(_INCR_WITH_TTL_LUA, 1, rate_key, str(window_seconds)))
    current = int(await arq_pool.incr(rate_key))
    if current == 1:
        await arq_pool.expire(rate_key, window_seconds)
    return current


def _resolve_client_ip(request: Request) -> str:
    """Resolve client IP from the first X-Forwarded-For hop when behind a reverse proxy."""
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        first_hop = forwarded_for.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    return request.client.host if request.client else "unknown"


async def _ensure_demo_api_key(request: Request, tenant_slug: str) -> str:
    """Resolve or mint an active ``dashboard-demo`` API key for allowlisted demo tenants."""
    cache: dict[str, str] = getattr(request.app.state, "demo_api_keys", None) or {}
    request.app.state.demo_api_keys = cache
    cached_key = cache.get(tenant_slug)

    async with admin_session() as session:
        org = (
            await session.execute(
                select(Organization).where(Organization.slug == tenant_slug)
            )
        ).scalar_one_or_none()
        if org is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Demo tenant '{tenant_slug}' not seeded. Run `python -m cli.main seed-demo` first.",
            )

        if cached_key:
            active_cached = (
                await session.execute(
                    select(ApiKey.id).where(
                        ApiKey.org_id == org.id,
                        ApiKey.key_hash == hash_api_key(cached_key),
                        ApiKey.is_active.is_(True),
                    )
                )
            ).scalar_one_or_none()
            if active_cached is not None:
                return cached_key

        plaintext, prefix, key_hash = generate_api_key()
        session.add(
            ApiKey(
                org_id=org.id,
                name="dashboard-demo",
                key_prefix=prefix,
                key_hash=key_hash,
                is_active=True,
            )
        )

    cache[tenant_slug] = plaintext
    return plaintext


@router.get("/", response_class=HTMLResponse)
async def ops_dashboard(request: Request) -> HTMLResponse:
    """Render the single-page HTMX Operations Dashboard shell."""
    settings = get_settings()
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "is_partial": False,
            "public_demo_mode": bool(settings.dry_run and settings.public_demo_mode),
            "demo_rate_limit": settings.demo_rate_limit_per_minute,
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
    actions_by_event = {run.webhook_event_id: run.outbound_actions for run in summary.runs}

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "is_partial": True,
            "tenant_slug": tenant.org_slug,
            "status_filter": status_filter or "",
            "summary": summary,
            "outbound_actions": summary.recent_outbound_actions,
            "actions_by_event": actions_by_event,
        },
    )


@router.post(
    "/dashboard/simulate",
    status_code=status.HTTP_202_ACCEPTED,
)
async def simulate_demo_webhook(
    request: Request,
    body: SimulateWebhookRequest,
    arq_pool: ArqPoolDep,
) -> SimulateWebhookResponse:
    """Fire a real HMAC-signed webhook into ingress for allowlisted demo tenants only."""
    settings = get_settings()
    if not (settings.dry_run and settings.public_demo_mode):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public webhook simulator is disabled when DRY_RUN or PUBLIC_DEMO_MODE is false.",
        )

    if body.tenant_slug not in DEMO_ALLOWED_SLUGS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Simulator only supports seeded demo tenants (acme-cloud, globex-systems).",
        )

    client_ip = _resolve_client_ip(request)
    rate_key = f"demo:rl:{client_ip}"
    current_count = await _atomic_rate_limit_incr(
        arq_pool, rate_key, _DEMO_RATE_WINDOW_SECONDS
    )
    if current_count > settings.demo_rate_limit_per_minute:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Simulator rate limit exceeded ({settings.demo_rate_limit_per_minute}/min). "
                "Wait a minute before firing another demo event."
            ),
            headers={"Retry-After": str(_DEMO_RATE_WINDOW_SECONDS)},
        )

    plaintext_key = await _ensure_demo_api_key(request, body.tenant_slug)
    ts = str(int(time.time()))
    ext_id = f"demo-{body.scenario}-{uuid4().hex[:8]}"
    payload, route_path = build_scenario_payload(
        provider=body.provider,
        scenario=body.scenario,
        ts=ts,
        event_id=ext_id,
        tenant_slug=body.tenant_slug,
    )
    raw_body = json.dumps(payload).encode("utf-8")

    if body.provider == "slack":
        sig = compute_slack_signature(settings.slack_signing_secret, ts, raw_body)
        sig_headers = {
            "X-Slack-Signature": sig,
            "X-Slack-Request-Timestamp": ts,
        }
    else:
        sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)
        sig_headers = {
            "X-Webhook-Signature": sig,
            "X-Webhook-Timestamp": ts,
        }

    headers = {
        "Authorization": f"Bearer {plaintext_key}",
        "Content-Type": "application/json",
        **sig_headers,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=request.app),
        base_url="http://demo-ingress.local",
    ) as client:
        upstream = await client.post(route_path, content=raw_body, headers=headers)

    if upstream.status_code >= 400:
        raise HTTPException(
            status_code=upstream.status_code,
            detail=f"Webhook ingress rejected simulated event: {upstream.text}",
        )

    upstream_data = upstream.json()
    return SimulateWebhookResponse(
        status=upstream_data["status"],
        event_id=UUID(upstream_data["event_id"]),
        deduplicated=bool(upstream_data.get("deduplicated", False)),
        tenant_slug=body.tenant_slug,
        provider=body.provider,
        scenario=body.scenario,
        api_key=plaintext_key,
    )
