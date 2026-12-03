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


def default_customer_context(domain: str, settings: Settings | None = None) -> CustomerContext:
    """Return baseline CustomerContext when CRM lookup yields no match."""
    cfg = settings or get_settings()
    return CustomerContext(
        domain=domain,
        company_name="Unknown",
        tier="unknown",
        arr_usd=0,
        sla_minutes=1440,
        github_repo=cfg.github_default_repo,
        slack_channel=cfg.slack_default_channel,
        found=False,
    )


def _extract_mcp_result(result: Any) -> Any:
    if getattr(result, "is_error", False):
        content = getattr(result, "content", [])
        msg = content[0].text if content and hasattr(content[0], "text") else "MCP tool error"
        raise RuntimeError(msg)
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured
    items: list[Any] = []
    for block in getattr(result, "content", []):
        text_val = getattr(block, "text", None)
        if text_val:
            parsed = json.loads(text_val)
            items.append(parsed)
    if len(items) == 1:
        return items[0]
    return items if items else {}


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
    ) -> Any:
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
            return _extract_mcp_result(result)


class EscalationAgent:
    """Coordinates JWT-locked MCP enrichment, LLM tool-calling triage, and outbound execution."""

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

    async def _execute_read_tool(
        self, jwt_token: str, tool_name: str, arguments: dict[str, Any]
    ) -> Any:
        """Route read-only MCP tool calls requested by the LLM strictly with locked JWT."""
        if tool_name in ("lookup_customer_by_domain", "get_recent_escalations"):
            safe_args = {k: v for k, v in arguments.items() if k in ("domain", "limit")}
            return await self.mcp_caller.call_tool(
                self.settings.crm_mcp_url, jwt_token, tool_name, safe_args
            )
        if tool_name == "search_open_issues":
            safe_args = {k: v for k, v in arguments.items() if k in ("repo", "query")}
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url, jwt_token, tool_name, safe_args
            )
        raise ValueError(f"Unsupported read tool requested by model: {tool_name}")

    async def triage(
        self,
        event: NormalizedEscalationEvent,
        run_id: UUID,
    ) -> tuple[TriageOutcome, CustomerContext, str]:
        """Enrich via Streamable HTTP MCP, execute LLM triage loop, and return outcome."""
        jwt_token = self.mint_token(event.org_id, run_id)

        customer = default_customer_context(event.sender_domain, self.settings)
        recent_escalations: list[dict[str, Any]] = []
        if event.sender_domain:
            try:
                crm_data = await self.mcp_caller.call_tool(
                    self.settings.crm_mcp_url,
                    jwt_token,
                    "lookup_customer_by_domain",
                    {"domain": event.sender_domain},
                )
                if isinstance(crm_data, dict):
                    customer = CustomerContext.model_validate(
                        {
                            "domain": crm_data.get("domain", event.sender_domain),
                            "company_name": crm_data.get("company_name", "Unknown"),
                            "tier": crm_data.get("tier", "unknown"),
                            "arr_usd": int(crm_data.get("arr_usd", 0)),
                            "sla_minutes": int(crm_data.get("sla_minutes", 1440)),
                            "github_repo": crm_data.get(
                                "github_repo", self.settings.github_default_repo
                            ),
                            "slack_channel": crm_data.get(
                                "slack_channel", self.settings.slack_default_channel
                            ),
                            "found": bool(crm_data.get("found", False)),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("CRM lookup_customer_by_domain failed: %s", exc)

            try:
                hist_data = await self.mcp_caller.call_tool(
                    self.settings.crm_mcp_url,
                    jwt_token,
                    "get_recent_escalations",
                    {"domain": event.sender_domain, "limit": 5},
                )
                if isinstance(hist_data, list):
                    recent_escalations = hist_data
            except Exception as exc:  # noqa: BLE001
                logger.warning("CRM get_recent_escalations failed: %s", exc)

        existing_issues: list[dict[str, Any]] = []
        try:
            search_data = await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "search_open_issues",
                {
                    "repo": customer.github_repo,
                    "query": event.subject[:80] or event.raw_text[:80],
                },
            )
            if isinstance(search_data, dict):
                existing_issues = list(search_data.get("issues", []))
        except Exception as exc:  # noqa: BLE001
            logger.warning("GitHub search_open_issues failed: %s", exc)

        wrapped_message = wrap_untrusted_message(event)

        async def _tool_exec(name: str, args: dict[str, Any]) -> Any:
            return await self._execute_read_tool(jwt_token, name, args)

        outcome = await self.llm_router.route_triage(
            event,
            customer,
            wrapped_message,
            existing_issues=existing_issues,
            recent_escalations=recent_escalations,
            tool_executor=_tool_exec,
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
        if action_type == "create_issue":
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "create_github_issue",
                {
                    "repo": customer.github_repo,
                    "title": decision.issue_title,
                    "body": decision.issue_body,
                    "labels": ["escalation", decision.severity, customer.tier],
                },
            )

        if action_type == "append_duplicate":
            if decision.existing_issue_number is None:
                raise ValueError("append_duplicate requires existing_issue_number")
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "comment_github_issue",
                {
                    "repo": customer.github_repo,
                    "issue_number": decision.existing_issue_number,
                    "body": decision.issue_body,
                },
            )

        if action_type == "escalate_sla":
            return await self.mcp_caller.call_tool(
                self.settings.github_slack_mcp_url,
                jwt_token,
                "post_slack_alert",
                {
                    "channel": customer.slack_channel,
                    "text": decision.slack_summary,
                },
            )

        return {"status": "ignored", "idempotency_key": idempotency_key}
