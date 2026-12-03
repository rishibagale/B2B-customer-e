"""Streamable HTTP MCP server exposing tenant-isolated CRM lookups from PostgreSQL."""

from uuid import UUID

from mcp.server.mcpserver import MCPServer
from sqlalchemy import func, select, text
from starlette.requests import Request
from starlette.responses import JSONResponse

from core.database import get_app_engine, tenant_session
from core.models import CustomerAccount
from mcp_servers.auth import MCPJwtAuthMiddleware, get_locked_org_id

mcp = MCPServer("crm-postgres-mcp")


def _assert_locked_org(org_id: UUID, requested_org_id: str | None) -> None:
    if requested_org_id and requested_org_id.strip() != str(org_id):
        raise PermissionError(
            f"Tenant lock violation: requested org_id={requested_org_id} does not match JWT org_id={org_id}"
        )


@mcp.tool()
async def lookup_customer_by_domain(
    domain: str,
    requested_org_id: str | None = None,
) -> dict:
    """Lookup customer tier, ARR, and SLA by domain strictly within the JWT-locked org_id."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)
    normalized_domain = domain.lower().strip()

    async with tenant_session(org_id) as session:
        stmt = select(CustomerAccount).where(
            CustomerAccount.org_id == org_id,
            func.lower(CustomerAccount.domain) == normalized_domain,
        )
        account = (await session.execute(stmt)).scalar_one_or_none()

    if account is None:
        return {
            "org_id": str(org_id),
            "domain": normalized_domain,
            "company_name": "Unknown",
            "tier": "starter",
            "arr_usd": 0,
            "sla_hours": 24,
            "found": False,
        }

    return {
        "org_id": str(org_id),
        "domain": account.domain,
        "company_name": account.company_name,
        "tier": account.tier,
        "arr_usd": account.arr_usd,
        "sla_hours": account.sla_hours,
        "found": True,
    }


@mcp.tool()
async def list_org_customers(requested_org_id: str | None = None) -> dict:
    """List CRM customer accounts belonging strictly to the JWT-locked org_id."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)

    async with tenant_session(org_id) as session:
        stmt = (
            select(CustomerAccount)
            .where(CustomerAccount.org_id == org_id)
            .order_by(CustomerAccount.arr_usd.desc())
        )
        accounts = (await session.execute(stmt)).scalars().all()

    return {
        "org_id": str(org_id),
        "customers": [
            {
                "domain": acct.domain,
                "company_name": acct.company_name,
                "tier": acct.tier,
                "arr_usd": acct.arr_usd,
                "sla_hours": acct.sla_hours,
            }
            for acct in accounts
        ],
    }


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
