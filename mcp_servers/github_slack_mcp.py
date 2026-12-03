"""Streamable HTTP MCP server for GitHub issue sync & Slack alerts with Live/Webhook/Sandbox alternates."""

import hashlib
import logging
from typing import Any
from uuid import UUID

import httpx
from mcp.server.mcpserver import MCPServer
from sqlalchemy import desc, select
from starlette.requests import Request
from starlette.responses import JSONResponse

from core.config import Settings, get_settings
from core.database import tenant_session
from core.models import OutboundAction
from core.resilience import request_with_retry
from mcp_servers.auth import MCPJwtAuthMiddleware, get_locked_org_id

logger = logging.getLogger(__name__)

mcp = MCPServer("github-slack-mcp")


def _assert_locked_org(org_id: UUID, requested_org_id: str | None) -> None:
    if requested_org_id and requested_org_id.strip() != str(org_id):
        raise PermissionError(
            f"Tenant lock violation: requested org_id={requested_org_id} does not match JWT org_id={org_id}"
        )


def _resolve_github_mode(settings: Settings) -> str:
    if settings.integration_mode == "sandbox":
        return "sandbox"
    if settings.integration_mode == "webhook":
        return "webhook" if settings.fallback_alert_webhook_url else "sandbox"
    if settings.github_token:
        return "live"
    if settings.fallback_alert_webhook_url:
        return "webhook"
    return "sandbox"


def _resolve_slack_mode(settings: Settings) -> str:
    if settings.integration_mode == "sandbox":
        return "sandbox"
    if settings.integration_mode == "webhook":
        return "webhook" if settings.fallback_alert_webhook_url else "sandbox"
    if settings.slack_bot_token:
        return "live"
    if settings.fallback_alert_webhook_url:
        return "webhook"
    return "sandbox"


def _deterministic_issue_number(org_id: UUID, idempotency_key: str, title: str) -> int:
    digest = hashlib.sha256(f"{org_id}:{idempotency_key}:{title}".encode()).hexdigest()
    return 100 + (int(digest[:6], 16) % 9000)


async def _dispatch_generic_webhook(
    settings: Settings, payload: dict[str, Any]
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await request_with_retry(
            client,
            "POST",
            settings.fallback_alert_webhook_url,
            json=payload,
            max_attempts=2,
        )
    return {"mode": "webhook", "status_code": resp.status_code, "url": settings.fallback_alert_webhook_url}


@mcp.tool()
async def search_github_issues(
    query: str,
    repo: str | None = None,
    requested_org_id: str | None = None,
) -> dict:
    """Search tenant-scoped open GitHub issues across Live API or durable DB sandbox."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)
    settings = get_settings()
    target_repo = repo or settings.github_default_repo
    mode = _resolve_github_mode(settings)

    if mode == "live":
        headers = {
            "Authorization": f"Bearer {settings.github_token}",
            "Accept": "application/vnd.github+json",
        }
        q = f"repo:{target_repo} is:issue is:open {query}".strip()
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await request_with_retry(
                client,
                "GET",
                "https://api.github.com/search/issues",
                headers=headers,
                params={"q": q, "per_page": 5},
                max_attempts=2,
            )
        items = resp.json().get("items", [])
        return {
            "org_id": str(org_id),
            "mode": "live",
            "repo": target_repo,
            "issues": [
                {
                    "number": item["number"],
                    "title": item["title"],
                    "url": item["html_url"],
                    "state": item["state"],
                }
                for item in items
            ],
        }

    # Durable DB sandbox search strictly isolated by org_id via tenant_session
    terms = [tok.lower() for tok in query.split() if len(tok) > 2]
    async with tenant_session(org_id) as session:
        stmt = (
            select(OutboundAction)
            .where(
                OutboundAction.org_id == org_id,
                OutboundAction.action_type == "create_github_issue",
                OutboundAction.status == "succeeded",
            )
            .order_by(desc(OutboundAction.created_at))
            .limit(25)
        )
        rows = (await session.execute(stmt)).scalars().all()

    matched: list[dict[str, Any]] = []
    for row in rows:
        payload = row.response_payload or {}
        title = str(payload.get("title", ""))
        if not terms or any(term in title.lower() for term in terms):
            matched.append(
                {
                    "number": payload.get("issue_number"),
                    "title": title,
                    "url": payload.get("url", ""),
                    "state": "open",
                }
            )

    return {
        "org_id": str(org_id),
        "mode": mode,
        "repo": target_repo,
        "issues": matched[:5],
    }


@mcp.tool()
async def create_github_issue(
    title: str,
    body: str,
    labels: list[str] | None = None,
    idempotency_key: str = "",
    repo: str | None = None,
    requested_org_id: str | None = None,
) -> dict:
    """Create a GitHub issue (or dispatch via webhook/sandbox alternate) under locked org_id."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)
    settings = get_settings()
    target_repo = repo or settings.github_default_repo
    mode = _resolve_github_mode(settings)

    if mode == "live":
        headers = {
            "Authorization": f"Bearer {settings.github_token}",
            "Accept": "application/vnd.github+json",
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await request_with_retry(
                client,
                "POST",
                f"https://api.github.com/repos/{target_repo}/issues",
                headers=headers,
                json={"title": title, "body": body, "labels": labels or ["escalation"]},
                max_attempts=3,
            )
        data = resp.json()
        return {
            "org_id": str(org_id),
            "mode": "live",
            "issue_number": data["number"],
            "title": data["title"],
            "url": data["html_url"],
            "idempotency_key": idempotency_key,
        }

    issue_num = _deterministic_issue_number(org_id, idempotency_key, title)
    result = {
        "org_id": str(org_id),
        "mode": mode,
        "repo": target_repo,
        "issue_number": issue_num,
        "title": title,
        "labels": labels or ["escalation"],
        "url": f"sandbox://github/{target_repo}/issues/{issue_num}",
        "idempotency_key": idempotency_key,
    }
    if mode == "webhook":
        result["webhook_dispatch"] = await _dispatch_generic_webhook(
            settings, {"event": "github_issue_created", **result, "body": body}
        )
    return result


@mcp.tool()
async def comment_github_issue(
    issue_number: int,
    comment: str,
    idempotency_key: str = "",
    repo: str | None = None,
    requested_org_id: str | None = None,
) -> dict:
    """Append a comment to an existing GitHub issue under locked org_id."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)
    settings = get_settings()
    target_repo = repo or settings.github_default_repo
    mode = _resolve_github_mode(settings)

    if mode == "live":
        headers = {
            "Authorization": f"Bearer {settings.github_token}",
            "Accept": "application/vnd.github+json",
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await request_with_retry(
                client,
                "POST",
                f"https://api.github.com/repos/{target_repo}/issues/{issue_number}/comments",
                headers=headers,
                json={"body": comment},
                max_attempts=3,
            )
        data = resp.json()
        return {
            "org_id": str(org_id),
            "mode": "live",
            "issue_number": issue_number,
            "comment_id": data.get("id"),
            "url": data.get("html_url", ""),
            "idempotency_key": idempotency_key,
        }

    result = {
        "org_id": str(org_id),
        "mode": mode,
        "repo": target_repo,
        "issue_number": issue_number,
        "comment_preview": comment[:180],
        "url": f"sandbox://github/{target_repo}/issues/{issue_number}#comment",
        "idempotency_key": idempotency_key,
    }
    if mode == "webhook":
        result["webhook_dispatch"] = await _dispatch_generic_webhook(
            settings, {"event": "github_issue_commented", **result}
        )
    return result


@mcp.tool()
async def post_slack_alert(
    message: str,
    channel: str | None = None,
    severity: str = "high",
    idempotency_key: str = "",
    requested_org_id: str | None = None,
) -> dict:
    """Post a Slack escalation alert (or dispatch via webhook/sandbox alternate)."""
    org_id = get_locked_org_id()
    _assert_locked_org(org_id, requested_org_id)
    settings = get_settings()
    target_channel = channel or settings.slack_default_channel
    mode = _resolve_slack_mode(settings)

    if mode == "live":
        headers = {
            "Authorization": f"Bearer {settings.slack_bot_token}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await request_with_retry(
                client,
                "POST",
                "https://slack.com/api/chat.postMessage",
                headers=headers,
                json={"channel": target_channel, "text": f"[{severity.upper()}] {message}"},
                max_attempts=3,
            )
        data = resp.json()
        return {
            "org_id": str(org_id),
            "mode": "live",
            "channel": target_channel,
            "ok": bool(data.get("ok", False)),
            "ts": data.get("ts", ""),
            "idempotency_key": idempotency_key,
        }

    result = {
        "org_id": str(org_id),
        "mode": mode,
        "channel": target_channel,
        "severity": severity,
        "message_preview": message[:200],
        "ok": True,
        "idempotency_key": idempotency_key,
    }
    if mode == "webhook":
        result["webhook_dispatch"] = await _dispatch_generic_webhook(
            settings, {"event": "slack_alert", **result, "message": message}
        )
    return result


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request) -> JSONResponse:
    """Return service health status."""
    return JSONResponse({"status": "ok", "service": "mcp-github-slack"})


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
