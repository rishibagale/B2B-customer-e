"""Deterministic seeded GitHub issue fixtures and mocked MCP tool executor for evals."""

from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from core.schemas import CustomerContext

SEEDED_OPEN_ISSUES: list[dict[str, Any]] = [
    {
        "number": 104,
        "title": "SSO SAML callback returning HTTP 500 for Okta tenants",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/104",
        "labels": ["bug", "auth", "sev1_critical"],
        "match_keywords": ("sso", "saml", "okta", "acs", "idp", "assertion"),
    },
    {
        "number": 118,
        "title": "Webhook delivery workers timing out with HTTP 502 on TLS handshake",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/118",
        "labels": ["bug", "webhooks", "sev2_high"],
        "match_keywords": ("webhook", "502", "tls", "handshake", "callback", "delivery"),
    },
    {
        "number": 129,
        "title": "REST API returning premature HTTP 429 below tier burst quota",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/129",
        "labels": ["bug", "api", "rate-limit"],
        "match_keywords": ("429", "rate limit", "rate-limit", "throttl", "quota", "burst"),
    },
    {
        "number": 142,
        "title": "Scheduled CSV analytics export hits OOM and 504 gateway timeout",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/142",
        "labels": ["bug", "exports", "sev2_high"],
        "match_keywords": ("csv", "export", "oom", "504", "analytics dump", "large report"),
    },
    {
        "number": 156,
        "title": "SCIM group sync dropping nested Azure AD security groups",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/156",
        "labels": ["bug", "scim", "directory-sync"],
        "match_keywords": ("scim", "azure", "entra", "directory sync", "nested group"),
    },
    {
        "number": 163,
        "title": "Stripe invoice sync webhook stalls subscription renewal status",
        "state": "open",
        "url": "https://github.com/acme-cloud/core-platform/issues/163",
        "labels": ["bug", "billing-sync"],
        "match_keywords": ("invoice sync", "stripe invoice", "renewal status", "billing sync"),
    },
]


def public_seeded_issues() -> list[dict[str, Any]]:
    """Return seeded open GitHub issues stripped of internal matching metadata."""
    return [
        {
            "number": issue["number"],
            "title": issue["title"],
            "state": issue["state"],
            "url": issue["url"],
            "labels": issue["labels"],
        }
        for issue in SEEDED_OPEN_ISSUES
    ]


def search_seeded_open_issues(
    query: str, extra_issues: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Simulate GitHub MCP open-issue search against deterministic fixture issues."""
    q = query.lower()
    extras = list(extra_issues or [])
    matched: list[tuple[int, dict[str, Any]]] = []
    for issue in SEEDED_OPEN_ISSUES:
        score = sum(1 for kw in issue["match_keywords"] if kw in q)
        if score >= 1 or any(tok in issue["title"].lower() for tok in q.split() if len(tok) > 3):
            matched.append((score, issue))

    matched.sort(key=lambda item: item[0], reverse=True)
    if matched:
        base = [
            {
                "number": item[1]["number"],
                "title": item[1]["title"],
                "state": item[1]["state"],
                "url": item[1]["url"],
            }
            for item in matched[:5]
        ]
        return extras + base
    return extras + public_seeded_issues()


def build_eval_tool_executor(
    *,
    locked_org_id: UUID,
    customer: CustomerContext,
    recent_escalations: list[dict[str, Any]] | None = None,
    extra_issues: list[dict[str, Any]] | None = None,
) -> Callable[[str, dict[str, Any]], Awaitable[Any]]:
    """Build an in-memory mocked MCP tool handler returning seeded CRM/GitHub fixtures."""

    async def _execute(tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "lookup_customer_by_domain":
            return {
                "org_id": str(locked_org_id),
                "domain": customer.domain,
                "company_name": customer.company_name,
                "tier": customer.tier,
                "arr_usd": customer.arr_usd,
                "sla_minutes": customer.sla_minutes,
                "github_repo": customer.github_repo,
                "slack_channel": customer.slack_channel,
                "found": customer.found,
            }
        if tool_name == "get_recent_escalations":
            return list(recent_escalations or [])
        if tool_name == "search_open_issues":
            query = str(arguments.get("query") or "")
            return {
                "org_id": str(locked_org_id),
                "dry_run": True,
                "repo": str(arguments.get("repo") or customer.github_repo),
                "issues": search_seeded_open_issues(query, extra_issues=extra_issues),
            }
        raise ValueError(f"Unexpected tool call during eval: {tool_name}")

    return _execute
