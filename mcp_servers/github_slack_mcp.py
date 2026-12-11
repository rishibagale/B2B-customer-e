"""Streamable HTTP MCP server for GitHub issue sync and Slack escalation alerts."""

import hashlib
import time
from typing import Any
from uuid import UUID

import httpx
from mcp.server.mcpserver import MCPServer
from sqlalchemy import desc, select
from starlette.requests import Request
from starlette.responses import JSONResponse

from core.config import Settings, get_settings
from core.database import tenant_session
from core.http_retry import NonRetryableUpstreamError, RetryableUpstreamError, request_with_retry
from core.models import ActionStatus, OutboundAction
from mcp_servers.auth import MCPJwtAuthMiddleware, get_locked_org_id

mcp = MCPServer("github-slack-mcp")


def _require_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


def _deterministic_issue_number(org_id: UUID, repo: str, title: str) -> int:
    digest = hashlib.sha256(f"{org_id}:{repo}:{title}".encode()).hexdigest()
    return 100 + (int(digest[:6], 16) % 9000)


def _github_headers(settings: Settings) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.github_token or 'dry-run-token'}",
        "Accept": "application/vnd.github+json",
    }


def _slack_headers(settings: Settings) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.slack_bot_token or 'dry-run-token'}",
        "Content-Type": "application/json",
    }


async def _dispatch_connector_http(
    *,
    method: str,
    endpoint: str,
    headers: dict[str, str],
    live_enabled: bool,
    settings: Settings,
    params: dict[str, Any] | None = None,
    json_payload: dict[str, Any] | None = None,
    fallback_webhook_payload: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Build outbound request; execute with retry if live, or relay fallback webhook."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        built_req = client.build_request(
            method,
            endpoint,
            headers=headers,
            params=params,
            json=json_payload,
        )
        request_url = str(built_req.url)
        if live_enabled:
            resp = await request_with_retry(
                client,
                built_req.method,
                request_url,
                headers=headers,
                json=json_payload,
                max_attempts=settings.http_max_attempts,
                base_wait=1.0,
                max_wait=30.0,
            )
            return request_url, resp.json()

        if not settings.dry_run and settings.fallback_alert_webhook_url and fallback_webhook_payload:
            await request_with_retry(
                client,
                "POST",
                settings.fallback_alert_webhook_url,
                json=fallback_webhook_payload,
                max_attempts=2,
            )

    return request_url, None


@mcp.tool()
async def search_open_issues(repo: str, query: str) -> dict[str, Any]:
    """Search open GitHub issues scoped to the caller's tenant."""
    org_id = get_locked_org_id()
    target_repo = _require_text(repo, "repo")
    clean_query = query.strip()
    settings = get_settings()

    q_param = f"repo:{target_repo} is:issue is:open {clean_query}".strip()
    request_url, live_data = await _dispatch_connector_http(
        method="GET",
        endpoint="https://api.github.com/search/issues",
        headers=_github_headers(settings),
        params={"q": q_param, "per_page": 5},
        live_enabled=not settings.dry_run and bool(settings.github_token),
        settings=settings,
    )
    if live_data is not None:
        return {
            "org_id": str(org_id),
            "dry_run": False,
            "repo": target_repo,
            "request_url": request_url,
            "issues": [
                {
                    "number": item["number"],
                    "title": item["title"],
                    "url": item["html_url"],
                    "state": item["state"],
                }
                for item in live_data.get("items", [])
            ],
        }

    terms = [tok.lower() for tok in clean_query.split() if len(tok) > 2]
    async with tenant_session(org_id) as session:
        stmt = (
            select(OutboundAction)
            .where(
                OutboundAction.org_id == org_id,
                OutboundAction.action_type == "create_issue",
                OutboundAction.status == ActionStatus.COMPLETED,
            )
            .order_by(desc(OutboundAction.created_at))
            .limit(25)
        )
        rows = (await session.execute(stmt)).scalars().all()

    issues: list[dict[str, Any]] = []
    for row in rows:
        payload = row.response_payload or {}
        if payload.get("repo") and payload.get("repo") != target_repo:
            continue
        title = str(payload.get("title") or "")
        if not terms or any(term in title.lower() for term in terms):
            issues.append(
                {
                    "number": payload.get("issue_number"),
                    "title": title,
                    "url": payload.get("url", ""),
                    "state": "open",
                }
            )

    return {
        "org_id": str(org_id),
        "dry_run": True,
        "repo": target_repo,
        "request_url": request_url,
        "issues": issues[:5],
    }


@mcp.tool()
async def create_github_issue(
    repo: str,
    title: str,
    body: str,
    labels: list[str],
) -> dict[str, Any]:
    """Create a GitHub issue in ``repo`` for the caller's tenant."""
    org_id = get_locked_org_id()
    target_repo = _require_text(repo, "repo")
    clean_title = _require_text(title, "title")
    clean_body = _require_text(body, "body")
    settings = get_settings()

    json_payload = {"title": clean_title, "body": clean_body, "labels": labels}
    request_url, live_data = await _dispatch_connector_http(
        method="POST",
        endpoint=f"https://api.github.com/repos/{target_repo}/issues",
        headers=_github_headers(settings),
        json_payload=json_payload,
        live_enabled=not settings.dry_run and bool(settings.github_token),
        settings=settings,
        fallback_webhook_payload={
            "event": "github_issue_created",
            "repo": target_repo,
            **json_payload,
        },
    )
    if live_data is not None:
        return {
            "org_id": str(org_id),
            "dry_run": False,
            "repo": target_repo,
            "issue_number": live_data["number"],
            "title": live_data["title"],
            "labels": labels,
            "url": live_data["html_url"],
            "request_url": request_url,
        }

    issue_number = _deterministic_issue_number(org_id, target_repo, clean_title)
    return {
        "org_id": str(org_id),
        "dry_run": True,
        "repo": target_repo,
        "issue_number": issue_number,
        "title": clean_title,
        "labels": labels,
        "url": f"https://github.com/{target_repo}/issues/{issue_number}",
        "request_url": request_url,
    }


@mcp.tool()
async def comment_github_issue(repo: str, issue_number: int, body: str) -> dict[str, Any]:
    """Post a follow-up comment on an existing GitHub issue."""
    org_id = get_locked_org_id()
    target_repo = _require_text(repo, "repo")
    clean_body = _require_text(body, "body")
    if issue_number <= 0:
        raise ValueError("issue_number must be positive")
    settings = get_settings()

    json_payload = {"body": clean_body}
    request_url, live_data = await _dispatch_connector_http(
        method="POST",
        endpoint=f"https://api.github.com/repos/{target_repo}/issues/{issue_number}/comments",
        headers=_github_headers(settings),
        json_payload=json_payload,
        live_enabled=not settings.dry_run and bool(settings.github_token),
        settings=settings,
        fallback_webhook_payload={
            "event": "github_issue_commented",
            "repo": target_repo,
            "issue_number": issue_number,
            **json_payload,
        },
    )
    if live_data is not None:
        return {
            "org_id": str(org_id),
            "dry_run": False,
            "repo": target_repo,
            "issue_number": issue_number,
            "comment_id": live_data.get("id"),
            "url": live_data.get("html_url", ""),
            "request_url": request_url,
        }

    comment_id = 10000 + (_deterministic_issue_number(org_id, target_repo, clean_body) % 9000)
    return {
        "org_id": str(org_id),
        "dry_run": True,
        "repo": target_repo,
        "issue_number": issue_number,
        "comment_id": comment_id,
        "url": f"https://github.com/{target_repo}/issues/{issue_number}#issuecomment-{comment_id}",
        "request_url": request_url,
    }


@mcp.tool()
async def post_slack_alert(channel: str, text: str) -> dict[str, Any]:
    """Send an escalation alert to a Slack channel."""
    org_id = get_locked_org_id()
    target_channel = _require_text(channel, "channel")
    clean_text = _require_text(text, "text")
    settings = get_settings()

    json_payload = {"channel": target_channel, "text": clean_text}
    request_url, live_data = await _dispatch_connector_http(
        method="POST",
        endpoint="https://slack.com/api/chat.postMessage",
        headers=_slack_headers(settings),
        json_payload=json_payload,
        live_enabled=not settings.dry_run and bool(settings.slack_bot_token),
        settings=settings,
        fallback_webhook_payload={"event": "slack_alert", **json_payload},
    )
    if live_data is not None:
        if not live_data.get("ok", False):
            err_code = str(live_data.get("error") or "slack_api_error")
            if err_code in ("ratelimited", "internal_error", "request_timeout", "service_unavailable"):
                raise RetryableUpstreamError(
                    f"Slack API transient error: {err_code}",
                    status_code=429 if err_code == "ratelimited" else 503,
                )
            raise NonRetryableUpstreamError(
                f"Slack API rejected post_slack_alert: {err_code}",
                status_code=400,
            )
        return {
            "org_id": str(org_id),
            "dry_run": False,
            "channel": target_channel,
            "ok": True,
            "ts": live_data.get("ts", ""),
            "request_url": request_url,
        }

    return {
        "org_id": str(org_id),
        "dry_run": True,
        "channel": target_channel,
        "ok": True,
        "ts": f"{int(time.time())}.000100",
        "text_preview": clean_text[:200],
        "request_url": request_url,
    }


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request) -> JSONResponse:
    """Return service readiness."""
    return JSONResponse({"status": "ok", "service": "mcp-github-slack"})


def create_app() -> MCPJwtAuthMiddleware:
    """Build an isolated ASGI app instance for the MCP HTTP transport."""
    starlette_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host="0.0.0.0",  # noqa: S104
    )
    return MCPJwtAuthMiddleware(starlette_app)


app = create_app()
