"""MCP client orchestrator wrapping untrusted inputs in <untrusted_message> delimiters."""

import json
import logging
import re
from collections.abc import Callable
from email.utils import parseaddr
from typing import Any
from uuid import UUID

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from core.config import Settings, get_settings
from core.resilience import LLMRouter, TriageOutcome
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import mint_internal_mcp_jwt

logger = logging.getLogger(__name__)

_TAG_BREAKOUT_RE = re.compile(
    r"<\s*/?\s*(untrusted_message|system|instructions|tool_call)\b[^>]*>",
    re.IGNORECASE,
)


def sanitize_untrusted_text(raw_text: str) -> str:
    """Neutralize XML prompt-boundary breakout tags inside untrusted external text."""
    return _TAG_BREAKOUT_RE.sub("[escaped-tag]", raw_text)


def wrap_untrusted_message(event: NormalizedEscalationEvent) -> str:
    """Wrap untrusted customer message strictly inside ``<untrusted_message>`` delimiters."""
    safe_sender = sanitize_untrusted_text(event.sender_email)
    safe_subject = sanitize_untrusted_text(event.subject)
    safe_body = sanitize_untrusted_text(event.raw_text)
    return (
        f'<untrusted_message source="{event.source}" org_id_locked="true">\n'
        f"Sender: {safe_sender}\n"
        f"Subject: {safe_subject}\n"
        f"Body:\n{safe_body}\n"
        f"</untrusted_message>"
    )


def extract_email_domain(sender_email: str) -> str:
    """Extract lowercase domain from an email header like 'Alice <alice@corp.com>'."""
    _, addr = parseaddr(sender_email)
    candidate = addr or sender_email
    if "@" not in candidate:
        return ""
    return candidate.rsplit("@", 1)[-1].strip().lower()


def normalize_webhook_payload(
    *,
    org_id: UUID,
    webhook_event_id: UUID,
    source: str,
    external_event_id: str,
    payload: dict[str, Any],
) -> NormalizedEscalationEvent:
    """Convert raw Slack or Email webhook JSON into a NormalizedEscalationEvent."""
    if source == "email":
        sender_email = str(payload.get("from_email", ""))
        return NormalizedEscalationEvent(
            org_id=org_id,
            webhook_event_id=webhook_event_id,
            source="email",
            external_event_id=external_event_id,
            sender_email=sender_email,
            sender_domain=extract_email_domain(sender_email),
            subject=str(payload.get("subject", "(no subject)")),
            raw_text=str(payload.get("body", "")),
            channel_or_thread_id=str(payload.get("thread_id") or ""),
        )

    inner = payload.get("event") if isinstance(payload.get("event"), dict) else payload
    sender_email = str(inner.get("user_email") or inner.get("user") or "")
    raw_text = str(inner.get("text") or "")
    first_line = raw_text.splitlines()[0][:120] if raw_text else "Slack escalation"
    return NormalizedEscalationEvent(
        org_id=org_id,
        webhook_event_id=webhook_event_id,
        source="slack",
        external_event_id=external_event_id,
        sender_email=sender_email,
        sender_domain=extract_email_domain(sender_email),
        subject=first_line,
        raw_text=raw_text,
        channel_or_thread_id=str(inner.get("channel") or "#general"),
    )


def mint_worker_mcp_token(
    event: NormalizedEscalationEvent,
    run_id: UUID | str,
    secret: str,
    ttl_seconds: int = 300,
) -> str:
    """Mint an internal JWT locking all MCP calls to ``event.org_id``."""
    return mint_internal_mcp_jwt(
        org_id=event.org_id,
        run_id=str(run_id),
        secret=secret,
        ttl_seconds=ttl_seconds,
    )


def default_customer_context(domain: str) -> CustomerContext:
    """Return baseline CustomerContext when CRM lookup yields no match."""
    return CustomerContext(domain=domain, found=False)


def _extract_mcp_result_dict(result: Any) -> dict[str, Any]:
    if getattr(result, "is_error", False):
        content = getattr(result, "content", [])
        msg = content[0].text if content and hasattr(content[0], "text") else "MCP tool error"
        raise RuntimeError(msg)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in getattr(result, "content", []):
        text_val = getattr(block, "text", None)
        if text_val:
            parsed = json.loads(text_val)
            if isinstance(parsed, dict):
                return parsed
    return {}


class StreamableMCPCaller:
    """Invokes tools on Streamable HTTP MCP servers using signed internal JWTs."""

    def __init__(
        self,
        *,
        http_client_factory: Callable[[str, dict[str, str]], Any] | None = None,
    ) -> None:
        self._http_client_factory = http_client_factory

    async def call_tool(
        self,
        server_url: str,
        jwt_token: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Connect over Streamable HTTP, initialize MCP session, and execute a tool."""
        headers = {"Authorization": f"Bearer {jwt_token}"}
        http_client = (
            self._http_client_factory(server_url, headers)
            if self._http_client_factory is not None
            else create_mcp_http_client(headers=headers)
        )
        async with (
            http_client,
            streamable_http_client(server_url, http_client=http_client) as (
                read_stream,
                write_stream,
            ),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return _extract_mcp_result_dict(result)


class EscalationAgent:
    """Coordinates JWT-locked MCP enrichment, LLM triage, and outbound MCP execution."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        mcp_caller: StreamableMCPCaller | None = None,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.mcp_caller = mcp_caller or StreamableMCPCaller()
        self.llm_router = llm_router or LLMRouter(settings=self.settings)

    def mint_token(self, org_id: UUID, run_id: UUID | str) -> str:
        """Mint an internal MCP token locked to ``org_id``."""
        return mint_internal_mcp_jwt(
            org_id=org_id,
            run_id=str(run_id),
            secret=self.settings.jwt_secret,
            algorithm=self.settings.jwt_algorithm,
            ttl_seconds=self.settings.jwt_ttl_seconds,
        )

    async def triage(
        self,
        event: NormalizedEscalationEvent,
        run_id: UUID,
    ) -> tuple[TriageOutcome, CustomerContext, str]:
        """Enrich customer & open issues via Streamable HTTP MCP, then run resilient LLM routing."""
        jwt_token = self.mint_token(event.org_id, run_id)

        customer = default_customer_context(event.sender_domain)
        if event.sender_domain:
            try:
                crm_data = await self.mcp_caller.call_tool(
                    self.settings.crm_mcp_url,
                    jwt_token,
                    "lookup_customer_by_domain",
                    {"domain": event.sender_domain},
                )
                customer = CustomerContext.model_validate(
                    {
                        "domain": crm_data.get("domain", event.sender_domain),
                        "company_name": crm_data.get("company_name", "Unknown"),
                        "tier": crm_data.get("tier", "starter"),
                        "arr_usd": int(crm_data.get("arr_usd", 0)),
                        "sla_hours": int(crm_data.get("sla_hours", 24)),
                        "found": bool(crm_data.get("found", False)),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("CRM MCP lookup failed, continuing with default context: %s", exc)

        existing_issues: list[dict[str, Any]] = []
        try:
            search_data = await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "search_github_issues",
                {"query": event.subject[:80] or event.raw_text[:80]},
            )
            existing_issues = list(search_data.get("issues", []))
        except Exception as exc:  # noqa: BLE001
            logger.warning("GitHub search MCP lookup failed, continuing: %s", exc)

        wrapped_message = wrap_untrusted_message(event)
        outcome = await self.llm_router.route_triage(
            event,
            customer,
            wrapped_message,
            existing_issues=existing_issues,
        )
        return outcome, customer, jwt_token

    async def dispatch_github_or_slack(
        self,
        *,
        action_type: str,
        decision: TriageDecision,
        customer: CustomerContext,
        event: NormalizedEscalationEvent,
        jwt_token: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Execute one idempotent outbound MCP action against ``github_slack_mcp``."""
        if action_type == "create_github_issue":
            body = (
                f"**Customer:** {customer.company_name} (tier={customer.tier}, ARR=${customer.arr_usd:,}, SLA={customer.sla_hours}h)\n"
                f"**Source:** {event.source} (`{event.external_event_id}`)\n"
                f"**Severity:** {decision.severity}\n\n"
                f"### Summary\n{decision.summary}\n\n"
                f"### Triage Reasoning\n{decision.reasoning}\n"
            )
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "create_github_issue",
                {
                    "title": decision.title,
                    "body": body,
                    "labels": ["escalation", decision.severity, customer.tier],
                    "idempotency_key": idempotency_key,
                },
            )

        if action_type == "comment_github_issue":
            if decision.target_issue_number is None:
                raise ValueError("comment_github_issue requires target_issue_number")
            comment = (
                f"Customer follow-up from **{customer.company_name}** ({customer.tier}):\n\n"
                f"{decision.summary}\n\n_{decision.reasoning}_"
            )
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "comment_github_issue",
                {
                    "issue_number": decision.target_issue_number,
                    "comment": comment,
                    "idempotency_key": idempotency_key,
                },
            )

        if action_type == "post_slack_alert":
            msg = (
                f"*{decision.title}* | Customer: {customer.company_name} ({customer.tier}, "
                f"ARR ${customer.arr_usd:,}) | {decision.summary}"
            )
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "post_slack_alert",
                {
                    "message": msg,
                    "severity": decision.severity,
                    "idempotency_key": idempotency_key,
                },
            )

        return {"status": "ignored", "idempotency_key": idempotency_key}
