"""Streamable HTTP MCP server for GitHub issues & Slack alerts with DRY_RUN and live httpx execution."""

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
from core.models import OutboundAction
from core.resilience import request_with_retry
from mcp_servers.auth import MCPJwtAuthMiddleware, get_locked_org_id

mcp = MCPServer("github-slack-mcp")


def _validate_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


def _deterministic_issue_number(org_id: UUID, repo: str, title: str) -> int:
    digest = hashlib.sha256(f"{org_id}:{repo}:{title}".encode()).hexdigest()
    return 100 + (int(digest[:6], 16) % 9000)


def _should_use_live_github(settings: Settings) -> bool:
    return not settings.dry_run and bool(settings.github_token)


def _should_use_live_slack(settings: Settings) -> bool:
    return not settings.dry_run and bool(settings.slack_bot_token)


@mcp.tool()
async def search_open_issues(repo: str, query: str) -> dict[str, Any]:
    """Search open GitHub issues for the locked org_id (dry-run DB ledger or live GitHub API)."""
    org_id = get_locked_org_id()
    target_repo = _validate_non_empty(repo, "repo")
    clean_query = query.strip()
    settings = get_settings()

    q_param = f"repo:{target_repo} is:issue is:open {clean_query}".strip()
    headers = {
        "Authorization": f"Bearer {settings.github_token or 'dry-run-token'}",
        "Accept": "application/vnd.github+json",
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        built_req = client.build_request(
            "GET",
            "https://api.github.com/search/issues",
            headers=headers,
            params={"q": q_param, "per_page": 5},
        )
        if _should_use_live_github(settings):
            resp = await request_with_retry(
                client,
                built_req.method,
                str(built_req.url),
                headers=headers,
                max_attempts=settings.http_max_attempts,
                base_wait=1.0,
                max_wait=30.0,
            )
            items = resp.json().get("items", [])
            return {
                "org_id": str(org_id),
                "dry_run": False,
                "repo": target_repo,
                "request_url": str(built_req.url),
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

    # DRY_RUN=True (or no live GitHub token): inspect tenant-scoped DB outbound ledger
    terms = [tok.lower() for tok in clean_query.split() if len(tok) > 2]
    async with tenant_session(org_id) as session:
        stmt = (
            select(OutboundAction)
            .where(
                OutboundAction.org_id == org_id,
                OutboundAction.action_type == "create_issue",
                OutboundAction.status == "completed",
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
        "request_url": str(built_req.url),
        "issues": issues[:5],
    }


@mcp.tool()
async def create_github_issue(
    repo: str,
    title: str,
    body: str,
    labels: list[str],
) -> dict[str, Any]:
    """Create a GitHub issue in ``repo`` under the locked org_id."""
    org_id = get_locked_org_id()
    target_repo = _validate_non_empty(repo, "repo")
    clean_title = _validate_non_empty(title, "title")
    clean_body = _validate_non_empty(body, "body")
    settings = get_settings()

    headers = {
        "Authorization": f"Bearer {settings.github_token or 'dry-run-token'}",
        "Accept": "application/vnd.github+json",
    }
    json_payload = {"title": clean_title, "body": clean_body, "labels": labels}
    endpoint = f"https://api.github.com/repos/{target_repo}/issues"

    async with httpx.AsyncClient(timeout=10.0) as client:
        built_req = client.build_request("POST", endpoint, headers=headers, json=json_payload)
        if _should_use_live_github(settings):
            resp = await request_with_retry(
                client,
                built_req.method,
                str(built_req.url),
                headers=headers,
                json=json_payload,
                max_attempts=settings.http_max_attempts,
                base_wait=1.0,
                max_wait=30.0,
            )
            data = resp.json()
            return {
                "org_id": str(org_id),
                "dry_run": False,
                "repo": target_repo,
                "issue_number": data["number"],
                "title": data["title"],
                "labels": labels,
                "url": data["html_url"],
                "request_url": str(built_req.url),
            }

        if not settings.dry_run and settings.fallback_alert_webhook_url:
            await request_with_retry(
                client,
                "POST",
                settings.fallback_alert_webhook_url,
                json={"event": "github_issue_created", "repo": target_repo, **json_payload},
                max_attempts=2,
            )

    issue_number = _deterministic_issue_number(org_id, target_repo, clean_title)
    return {
        "org_id": str(org_id),
        "dry_run": True,
        "repo": target_repo,
        "issue_number": issue_number,
        "title": clean_title,
        "labels": labels,
        "url": f"https://github.com/{target_repo}/issues/{issue_number}",
        "request_url": str(built_req.url),
    }


@mcp.tool()
async def comment_github_issue(repo: str, issue_number: int, body: str) -> dict[str, Any]:
    """Post a follow-up comment on an existing GitHub issue under the locked org_id."""
    org_id = get_locked_org_id()
    target_repo = _validate_non_empty(repo, "repo")
    clean_body = _validate_non_empty(body, "body")
    if issue_number <= 0:
        raise ValueError("issue_number must be positive")
    settings = get_settings()

    headers = {
        "Authorization": f"Bearer {settings.github_token or 'dry-run-token'}",
        "Accept": "application/vnd.github+json",
    }
    endpoint = f"https://api.github.com/repos/{target_repo}/issues/{issue_number}/comments"
    json_payload = {"body": clean_body}

    async with httpx.AsyncClient(timeout=10.0) as client:
        built_req = client.build_request("POST", endpoint, headers=headers, json=json_payload)
        if _should_use_live_github(settings):
            resp = await request_with_retry(
                client,
                built_req.method,
                str(built_req.url),
                headers=headers,
                json=json_payload,
                max_attempts=settings.http_max_attempts,
                base_wait=1.0,
                max_wait=30.0,
            )
            data = resp.json()
            return {
                "org_id": str(org_id),
                "dry_run": False,
                "repo": target_repo,
                "issue_number": issue_number,
                "comment_id": data.get("id"),
                "url": data.get("html_url", ""),
                "request_url": str(built_req.url),
            }

        if not settings.dry_run and settings.fallback_alert_webhook_url:
            await request_with_retry(
                client,
                "POST",
                settings.fallback_alert_webhook_url,
                json={
                    "event": "github_issue_commented",
                    "repo": target_repo,
                    "issue_number": issue_number,
                    **json_payload,
                },
                max_attempts=2,
            )

    comment_id = 10000 + (_deterministic_issue_number(org_id, target_repo, clean_body) % 9000)
    return {
        "org_id": str(org_id),
        "dry_run": True,
        "repo": target_repo,
        "issue_number": issue_number,
        "comment_id": comment_id,
        "url": f"https://github.com/{target_repo}/issues/{issue_number}#issuecomment-{comment_id}",
        "request_url": str(built_req.url),
    }


@mcp.tool()
async def post_slack_alert(channel: str, text: str) -> dict[str, Any]:
    """Send an escalation alert to a Slack channel under the locked org_id."""
    org_id = get_locked_org_id()
    target_channel = _validate_non_empty(channel, "channel")
    clean_text = _validate_non_empty(text, "text")
    settings = get_settings()

    headers = {
        "Authorization": f"Bearer {settings.slack_bot_token or 'dry-run-token'}",
        "Content-Type": "application/json",
    }
    endpoint = "https://slack.com/api/chat.postMessage"
    json_payload = {"channel": target_channel, "text": clean_text}

    async with httpx.AsyncClient(timeout=10.0) as client:
        built_req = client.build_request("POST", endpoint, headers=headers, json=json_payload)
        if _should_use_live_slack(settings):
            resp = await request_with_retry(
                client,
                built_req.method,
                str(built_req.url),
                headers=headers,
                json=json_payload,
                max_attempts=settings.http_max_attempts,
                base_wait=1.0,
                max_wait=30.0,
            )
            data = resp.json()
            return {
                "org_id": str(org_id),
                "dry_run": False,
                "channel": target_channel,
                "ok": bool(data.get("ok", False)),
                "ts": data.get("ts", ""),
                "request_url": str(built_req.url),
            }

        if not settings.dry_run and settings.fallback_alert_webhook_url:
            await request_with_retry(
                client,
                "POST",
                settings.fallback_alert_webhook_url,
                json={"event": "slack_alert", **json_payload},
                max_attempts=2,
            )

    mock_ts = f"{int(time.time())}.000100"
    return {
        "org_id": str(org_id),
        "dry_run": True,
        "channel": target_channel,
        "ok": True,
        "ts": mock_ts,
        "text_preview": clean_text[:200],
        "request_url": str(built_req.url),
    }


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
