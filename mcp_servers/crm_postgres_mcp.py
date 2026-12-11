"""Streamable HTTP MCP server exposing tenant-scoped CRM and history lookup tools."""

from typing import Any

from mcp.server.mcpserver import MCPServer
from sqlalchemy import desc, func, select, text
from starlette.requests import Request
from starlette.responses import JSONResponse

from core.config import get_settings
from core.database import get_app_engine, tenant_session
from core.models import AgentRun, Customer, WebhookEvent
from mcp_servers.auth import MCPJwtAuthMiddleware, get_locked_org_id

mcp = MCPServer("crm-postgres-mcp")


def _extract_payload_domain(payload: dict[str, Any]) -> str:
    raw_inner = payload.get("event")
    inner = raw_inner if isinstance(raw_inner, dict) else payload
    raw_email = str(
        payload.get("from_email")
        or inner.get("user_email")
        or inner.get("user")
        or ""
    )
    if "@" not in raw_email:
        return ""
    return raw_email.rsplit("@", 1)[-1].strip("<> ").lower()


@mcp.tool()
async def lookup_customer_by_domain(domain: str) -> dict[str, Any]:
    """Lookup customer contract tier, ARR, SLA minutes, repo, and Slack channel by domain."""
    org_id = get_locked_org_id()
    settings = get_settings()
    normalized_domain = domain.lower().strip()

    async with tenant_session(org_id) as session:
        stmt = select(Customer).where(
            Customer.org_id == org_id,
            func.lower(Customer.domain) == normalized_domain,
        )
        customer = (await session.execute(stmt)).scalar_one_or_none()

    if customer is None:
        return {
            "org_id": str(org_id),
            "domain": normalized_domain,
            "company_name": "Unknown",
            "tier": "unknown",
            "arr_usd": 0,
            "sla_minutes": 1440,
            "github_repo": settings.github_default_repo,
            "slack_channel": settings.slack_default_channel,
            "found": False,
        }

    tier_val = customer.tier.value if hasattr(customer.tier, "value") else str(customer.tier)
    return {
        "org_id": str(org_id),
        "domain": customer.domain,
        "company_name": customer.company_name,
        "tier": tier_val,
        "arr_usd": customer.arr_usd,
        "sla_minutes": customer.sla_minutes,
        "github_repo": customer.github_repo,
        "slack_channel": customer.slack_channel,
        "found": True,
    }


@mcp.tool()
async def get_recent_escalations(domain: str, limit: int = 5) -> list[dict[str, Any]]:
    """Query recent agent_runs for the locked tenant and sender domain for historical context."""
    org_id = get_locked_org_id()
    normalized_domain = domain.lower().strip()
    bounded_limit = max(1, min(limit, 25))

    async with tenant_session(org_id) as session:
        stmt = (
            select(AgentRun, WebhookEvent)
            .join(WebhookEvent, WebhookEvent.id == AgentRun.webhook_event_id)
            .where(AgentRun.org_id == org_id, WebhookEvent.org_id == org_id)
            .order_by(desc(AgentRun.created_at))
            .limit(50)
        )
        rows = (await session.execute(stmt)).all()

    history: list[dict[str, Any]] = []
    for run, event in rows:
        decision = run.decision_json or {}
        decision_domain = str(decision.get("customer_domain") or "").lower().strip()
        payload_domain = _extract_payload_domain(event.payload or {})
        if normalized_domain and normalized_domain not in (decision_domain, payload_domain):
            continue
        history.append(
            {
                "run_id": str(run.id),
                "webhook_event_id": str(run.webhook_event_id),
                "provider": event.provider,
                "provider_event_id": event.provider_event_id,
                "status": run.status,
                "action_taken": run.action_taken,
                "severity": decision.get("severity"),
                "issue_title": decision.get("issue_title"),
                "existing_issue_number": decision.get("existing_issue_number"),
                "created_at": run.created_at.isoformat() if run.created_at else None,
            }
        )
        if len(history) >= bounded_limit:
            break

    return history


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request) -> JSONResponse:
    """Verify PostgreSQL readiness."""
    engine = get_app_engine()
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return JSONResponse({"status": "ok", "service": "mcp-crm"})


def create_app() -> MCPJwtAuthMiddleware:
    """Create a fresh ASGI app instance with an isolated StreamableHTTPSessionManager."""
    starlette_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host="0.0.0.0",
    )
    return MCPJwtAuthMiddleware(starlette_app)


app = create_app()
