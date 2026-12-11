"""MCP client orchestrator isolating untrusted text and tracing tool calls."""

import json
import logging
from collections.abc import Callable
from email.utils import parseaddr
from typing import Any, Protocol
from urllib.parse import urlparse
from uuid import UUID

import httpx2  # mcp>=2.3.0 StreamableHTTP requires httpx2.AsyncClient rather than httpx.
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from core.config import Settings, get_settings
from core.resilience import LLMRouter, TriageOutcome
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import (
    mint_internal_mcp_jwt,
    sanitize_error_message,
    sanitize_inbound_text,
    sanitize_untrusted_text,
)
from core.telemetry import measure_latency, trace_span

logger = logging.getLogger(__name__)


def format_mcp_exception(exc: BaseException) -> str:
    """Flatten BaseExceptionGroup wrappers into concrete root error messages."""
    if isinstance(exc, BaseExceptionGroup):
        parts = [format_mcp_exception(sub) for sub in exc.exceptions]
        return "; ".join(parts)
    return sanitize_error_message(f"{type(exc).__name__}: {exc}")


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
    provider: str,
    provider_event_id: str,
    payload: dict[str, Any],
) -> NormalizedEscalationEvent:
    """Convert raw Slack or Email webhook JSON into a NormalizedEscalationEvent."""
    if provider == "email":
        sender_email = sanitize_inbound_text(str(payload.get("from_email", "")))
        return NormalizedEscalationEvent(
            org_id=org_id,
            webhook_event_id=webhook_event_id,
            source="email",
            external_event_id=provider_event_id,
            sender_email=sender_email,
            sender_domain=extract_email_domain(sender_email),
            subject=sanitize_inbound_text(str(payload.get("subject", "(no subject)"))),
            raw_text=sanitize_inbound_text(str(payload.get("body", ""))),
            channel_or_thread_id=sanitize_inbound_text(str(payload.get("thread_id") or "")),
        )

    raw_inner = payload.get("event")
    inner = raw_inner if isinstance(raw_inner, dict) else payload
    sender_email = sanitize_inbound_text(str(inner.get("user_email") or inner.get("user") or ""))
    raw_text = sanitize_inbound_text(str(inner.get("text") or ""))
    first_line = raw_text.splitlines()[0][:120] if raw_text else "Slack escalation"
    return NormalizedEscalationEvent(
        org_id=org_id,
        webhook_event_id=webhook_event_id,
        source="slack",
        external_event_id=provider_event_id,
        sender_email=sender_email,
        sender_domain=extract_email_domain(sender_email),
        subject=first_line,
        raw_text=raw_text,
        channel_or_thread_id=sanitize_inbound_text(str(inner.get("channel") or "#general")),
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
    return items or {}


class AgentProtocol(Protocol):
    """Contract satisfied by EscalationAgent and worker test doubles."""

    async def triage(
        self,
        event: NormalizedEscalationEvent,
        run_id: UUID,
        tool_calls_log: list[dict[str, Any]] | None = None,
    ) -> tuple[TriageOutcome, CustomerContext, str]: ...

    async def dispatch_github_or_slack(
        self,
        *,
        action_type: str,
        decision: TriageDecision,
        customer: CustomerContext,
        jwt_token: str,
        idempotency_key: str,
        channel_override: str | None = None,
        slack_text_override: str | None = None,
        tool_calls_log: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...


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
        if self._http_client_factory is not None:
            http_client = self._http_client_factory(server_url, headers)
        else:
            host = (urlparse(server_url).hostname or "").lower()
            is_internal = host in ("localhost", "127.0.0.1", "::1") or "." not in host
            http_client = httpx2.AsyncClient(
                headers=headers,
                timeout=httpx2.Timeout(30.0, read=300.0),
                trust_env=not is_internal,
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

    async def _traced_mcp_call(
        self,
        *,
        server_name: str,
        server_url: str,
        jwt_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        phase: str,
        tool_calls_log: list[dict[str, Any]] | None,
    ) -> Any:
        with measure_latency() as timer, trace_span(
            f"mcp.{tool_name}", {"mcp.server": server_name, "mcp.phase": phase}
        ):
            try:
                result = await self.mcp_caller.call_tool(
                    server_url, jwt_token, tool_name, arguments
                )
            except Exception as exc:
                err_text = format_mcp_exception(exc)
                if tool_calls_log is not None:
                    tool_calls_log.append(
                        {
                            "server": server_name,
                            "tool": tool_name,
                            "phase": phase,
                            "arguments": arguments,
                            "duration_ms": timer.elapsed_ms,
                            "status": f"error: {err_text}",
                        }
                    )
                raise RuntimeError(err_text) from exc
        if tool_calls_log is not None:
            tool_calls_log.append(
                {
                    "server": server_name,
                    "tool": tool_name,
                    "phase": phase,
                    "arguments": arguments,
                    "duration_ms": timer.elapsed_ms,
                    "status": "ok",
                }
            )
        return result

    async def _execute_read_tool(
        self,
        jwt_token: str,
        tool_name: str,
        arguments: dict[str, Any],
        tool_calls_log: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Route read-only MCP tool calls requested by the LLM strictly with locked JWT."""
        if tool_name in ("lookup_customer_by_domain", "get_recent_escalations"):
            safe_args = {k: v for k, v in arguments.items() if k in ("domain", "limit")}
            return await self._traced_mcp_call(
                server_name="crm-postgres-mcp",
                server_url=self.settings.crm_mcp_url,
                jwt_token=jwt_token,
                tool_name=tool_name,
                arguments=safe_args,
                phase="llm_tool_loop",
                tool_calls_log=tool_calls_log,
            )
        if tool_name == "search_open_issues":
            safe_args = {k: v for k, v in arguments.items() if k in ("repo", "query")}
            return await self._traced_mcp_call(
                server_name="github-slack-mcp",
                server_url=self.settings.github_slack_mcp_url,
                jwt_token=jwt_token,
                tool_name=tool_name,
                arguments=safe_args,
                phase="llm_tool_loop",
                tool_calls_log=tool_calls_log,
            )
        raise ValueError(f"Unsupported read tool requested by model: {tool_name}")

    async def triage(
        self,
        event: NormalizedEscalationEvent,
        run_id: UUID,
        tool_calls_log: list[dict[str, Any]] | None = None,
    ) -> tuple[TriageOutcome, CustomerContext, str]:
        """Enrich via Streamable HTTP MCP, execute LLM triage loop, and return outcome."""
        jwt_token = self.mint_token(event.org_id, run_id)

        customer = default_customer_context(event.sender_domain, self.settings)
        recent_escalations: list[dict[str, Any]] = []
        read_cache: dict[tuple[str, str], Any] = {}
        if event.sender_domain:
            try:
                crm_args = {"domain": event.sender_domain}
                crm_data = await self._traced_mcp_call(
                    server_name="crm-postgres-mcp",
                    server_url=self.settings.crm_mcp_url,
                    jwt_token=jwt_token,
                    tool_name="lookup_customer_by_domain",
                    arguments=crm_args,
                    phase="mcp_enrichment",
                    tool_calls_log=tool_calls_log,
                )
                read_cache[
                    ("lookup_customer_by_domain", json.dumps(crm_args, sort_keys=True))
                ] = crm_data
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
                logger.warning("CRM lookup_customer_by_domain failed: %s", format_mcp_exception(exc))

            try:
                hist_args = {"domain": event.sender_domain, "limit": 5}
                hist_data = await self._traced_mcp_call(
                    server_name="crm-postgres-mcp",
                    server_url=self.settings.crm_mcp_url,
                    jwt_token=jwt_token,
                    tool_name="get_recent_escalations",
                    arguments=hist_args,
                    phase="mcp_enrichment",
                    tool_calls_log=tool_calls_log,
                )
                read_cache[
                    ("get_recent_escalations", json.dumps(hist_args, sort_keys=True))
                ] = hist_data
                if isinstance(hist_data, list):
                    recent_escalations = hist_data
            except Exception as exc:  # noqa: BLE001
                logger.warning("CRM get_recent_escalations failed: %s", format_mcp_exception(exc))

        existing_issues: list[dict[str, Any]] = []
        try:
            search_args = {
                "repo": customer.github_repo,
                "query": event.subject[:80] or event.raw_text[:80],
            }
            search_data = await self._traced_mcp_call(
                server_name="github-slack-mcp",
                server_url=self.settings.github_slack_mcp_url,
                jwt_token=jwt_token,
                tool_name="search_open_issues",
                arguments=search_args,
                phase="mcp_enrichment",
                tool_calls_log=tool_calls_log,
            )
            read_cache[
                ("search_open_issues", json.dumps(search_args, sort_keys=True))
            ] = search_data
            if isinstance(search_data, dict):
                existing_issues = list(search_data.get("issues", []))
        except Exception as exc:  # noqa: BLE001
            logger.warning("GitHub search_open_issues failed: %s", format_mcp_exception(exc))

        wrapped_message = wrap_untrusted_message(event)

        async def _tool_exec(name: str, args: dict[str, Any]) -> Any:
            cache_key = (name, json.dumps(args, sort_keys=True))
            if cache_key in read_cache:
                return read_cache[cache_key]
            result = await self._execute_read_tool(jwt_token, name, args, tool_calls_log)
            read_cache[cache_key] = result
            return result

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
        jwt_token: str,
        idempotency_key: str,
        channel_override: str | None = None,
        slack_text_override: str | None = None,
        tool_calls_log: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Dispatch an outbound GitHub or Slack mutation over MCP."""
        if action_type == "create_issue":
            labels = ["escalation", decision.severity, customer.tier]
            if "needs_manual_triage" in decision.issue_title or "needs_manual_triage" in decision.issue_body:
                labels.append("needs_manual_triage")
            return await self._traced_mcp_call(
                server_name="github-slack-mcp",
                server_url=self.settings.github_slack_mcp_url,
                jwt_token=jwt_token,
                tool_name="create_github_issue",
                arguments={
                    "repo": customer.github_repo,
                    "title": decision.issue_title,
                    "body": decision.issue_body,
                    "labels": labels,
                },
                phase="outbound_dispatch",
                tool_calls_log=tool_calls_log,
            )

        if action_type in ("append_duplicate", "comment_issue"):
            if decision.existing_issue_number is None:
                raise ValueError("comment_issue requires existing_issue_number")
            return await self._traced_mcp_call(
                server_name="github-slack-mcp",
                server_url=self.settings.github_slack_mcp_url,
                jwt_token=jwt_token,
                tool_name="comment_github_issue",
                arguments={
                    "repo": customer.github_repo,
                    "issue_number": decision.existing_issue_number,
                    "body": decision.issue_body,
                },
                phase="outbound_dispatch",
                tool_calls_log=tool_calls_log,
            )

        if action_type in ("escalate_sla", "slack_alert"):
            return await self._traced_mcp_call(
                server_name="github-slack-mcp",
                server_url=self.settings.github_slack_mcp_url,
                jwt_token=jwt_token,
                tool_name="post_slack_alert",
                arguments={
                    "channel": channel_override or customer.slack_channel,
                    "text": slack_text_override or decision.slack_summary,
                },
                phase="outbound_dispatch",
                tool_calls_log=tool_calls_log,
            )

        return {"status": "ignored", "idempotency_key": idempotency_key}
