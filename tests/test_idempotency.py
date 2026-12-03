"""Concurrent duplicate webhook storm & outbound_actions idempotency tests."""

import asyncio
import json
import time
from typing import Any
from uuid import UUID, uuid4

import httpx
from sqlalchemy import func, select

from core.config import get_settings
from core.database import tenant_session
from core.models import OutboundAction, WebhookEvent
from core.resilience import TriageOutcome
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import compute_email_hmac_signature, compute_slack_signature
from tests.conftest import SpyArqPool, TenantFixture
from worker.agent import EscalationAgent
from worker.tasks import execute_webhook_event


async def test_healthz_and_schema_tables_present(
    api_client: httpx.AsyncClient,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Verify /healthz returns 200 and dashboard root loads cleanly."""
    resp = await api_client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["checks"]["database"] == "ok"
    assert body["checks"]["redis"] == "ok"

    ui_resp = await api_client.get("/")
    assert ui_resp.status_code == 200
    assert "Escalation" in ui_resp.text


async def test_invalid_hmac_signatures_rejected(
    api_client: httpx.AsyncClient,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Verify Slack and Email webhooks reject bad or missing HMAC signatures."""
    tenant_a, _ = isolated_tenants
    headers = {"Authorization": f"Bearer {tenant_a.api_key}", "Content-Type": "application/json"}

    email_resp = await api_client.post(
        "/webhooks/email",
        content=b'{"message_id":"m-bad","from_email":"a@b.com","subject":"x","body":"y"}',
        headers={
            **headers,
            "X-Webhook-Timestamp": str(int(time.time())),
            "X-Webhook-Signature": "sha256=deadbeef",
        },
    )
    assert email_resp.status_code == 401

    slack_resp = await api_client.post(
        "/webhooks/slack",
        content=b'{"type":"event_callback","event_id":"Ev-bad","event":{"text":"hi"}}',
        headers={
            **headers,
            "X-Slack-Request-Timestamp": str(int(time.time())),
            "X-Slack-Signature": "v0=deadbeef",
        },
    )
    assert slack_resp.status_code == 401


async def test_concurrent_duplicate_email_webhook_storm(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """10 concurrent identical email webhooks create 1 DB row and enqueue 1 arq job."""
    tenant_a, _ = isolated_tenants
    settings = get_settings()
    ts = str(int(time.time()))
    payload = {
        "message_id": f"storm-email-{uuid4().hex[:8]}",
        "from_email": "cto@alpha-client.example",
        "subject": "Production SSO returning 500",
        "body": "Users cannot log in since 14:00 UTC.",
    }
    raw_body = json.dumps(payload).encode("utf-8")
    sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)
    headers = {
        "Authorization": f"Bearer {tenant_a.api_key}",
        "Content-Type": "application/json",
        "X-Webhook-Timestamp": ts,
        "X-Webhook-Signature": sig,
    }

    responses = await asyncio.gather(
        *[api_client.post("/webhooks/email", content=raw_body, headers=headers) for _ in range(10)]
    )
    assert all(r.status_code == 202 for r in responses)
    bodies = [r.json() for r in responses]
    assert sum(1 for b in bodies if b["deduplicated"] is False) == 1
    assert sum(1 for b in bodies if b["deduplicated"] is True) == 9
    assert len({b["event_id"] for b in bodies}) == 1
    assert len(arq_pool.enqueued_jobs) == 1

    async with tenant_session(tenant_a.org_id) as session:
        count = (
            await session.execute(
                select(func.count())
                .select_from(WebhookEvent)
                .where(
                    WebhookEvent.org_id == tenant_a.org_id,
                    WebhookEvent.external_event_id == payload["message_id"],
                )
            )
        ).scalar_one()
    assert count == 1


async def test_concurrent_duplicate_slack_webhook_storm(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """10 concurrent identical Slack webhooks create 1 DB row and enqueue 1 arq job."""
    tenant_a, _ = isolated_tenants
    settings = get_settings()
    ts = str(int(time.time()))
    event_id = f"Ev-{uuid4().hex[:8]}"
    payload = {
        "type": "event_callback",
        "event_id": event_id,
        "event": {
            "type": "message",
            "user": "U111",
            "user_email": "ops@alpha-client.example",
            "text": "Production webhook 502 error spike",
            "channel": "#escalations",
            "ts": f"{ts}.0001",
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")
    sig = compute_slack_signature(settings.slack_signing_secret, ts, raw_body)
    headers = {
        "Authorization": f"Bearer {tenant_a.api_key}",
        "Content-Type": "application/json",
        "X-Slack-Request-Timestamp": ts,
        "X-Slack-Signature": sig,
    }

    responses = await asyncio.gather(
        *[api_client.post("/webhooks/slack", content=raw_body, headers=headers) for _ in range(10)]
    )
    assert all(r.status_code == 202 for r in responses)
    bodies = [r.json() for r in responses]
    assert sum(1 for b in bodies if b["deduplicated"] is False) == 1
    assert len(arq_pool.enqueued_jobs) == 1


class _SpyEscalationAgent(EscalationAgent):
    """Spy agent tracking outbound dispatch executions for idempotency tests."""

    def __init__(self) -> None:
        super().__init__()
        self.dispatched: list[tuple[str, str]] = []

    async def triage(
        self, event: NormalizedEscalationEvent, run_id: UUID
    ) -> tuple[TriageOutcome, CustomerContext, str]:
        decision = TriageDecision(
            action="create_issue",
            severity="sev1_critical",
            customer_domain="stripe-enterprise.com",
            existing_issue_number=None,
            issue_title="Production SSO outage",
            issue_body="SAML ACS returning 500.",
            slack_summary="[sev1_critical] Production SSO outage at Stripe Enterprise",
            reasoning="Critical enterprise outage.",
        )
        outcome = TriageOutcome(
            decision=decision,
            model_used="gpt-4o-mini",
            prompt_tokens=100,
            completion_tokens=40,
            cost_usd=0.000039,
            latency_ms=12.4,
            used_fallback=False,
        )
        customer = CustomerContext(
            domain="stripe-enterprise.com",
            company_name="Stripe Enterprise",
            tier="enterprise",
            arr_usd=240000,
            sla_minutes=30,
            github_repo="acme-cloud/core-platform",
            slack_channel="#escalations-enterprise",
            found=True,
        )
        return outcome, customer, "mock-jwt"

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
        self.dispatched.append((action_type, idempotency_key))
        return {
            "mode": "sandbox",
            "issue_number": 777,
            "url": "sandbox://github/acme/issues/777",
            "idempotency_key": idempotency_key,
        }


async def test_outbound_actions_deduplication_across_retries(
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Re-running execute_webhook_event never dispatches duplicate outbound GitHub/Slack actions."""
    tenant_a, _ = isolated_tenants
    event_id = uuid4()
    ext_id = f"retry-dedup-{uuid4().hex[:8]}"

    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                source="email",
                external_event_id=ext_id,
                payload={
                    "message_id": ext_id,
                    "from_email": "cto@alpha-client.example",
                    "subject": "SSO outage",
                    "body": "500 errors on /sso/acs",
                },
                signature_verified=True,
                status="queued",
            )
        )

    spy_agent = _SpyEscalationAgent()
    first = await execute_webhook_event(event_id, tenant_a.org_id, attempt=1, agent=spy_agent)
    second = await execute_webhook_event(event_id, tenant_a.org_id, attempt=2, agent=spy_agent)

    assert first["executed_actions"] == ["create_issue", "post_slack_alert"]
    assert first["deduplicated_actions"] == []
    assert second["executed_actions"] == []
    assert second["deduplicated_actions"] == ["create_issue", "post_slack_alert"]
    assert len(spy_agent.dispatched) == 2

    async with tenant_session(tenant_a.org_id) as session:
        rows = (
            await session.execute(
                select(OutboundAction).where(
                    OutboundAction.org_id == tenant_a.org_id,
                    OutboundAction.webhook_event_id == event_id,
                )
            )
        ).scalars().all()
    assert len(rows) == 2
    assert {r.action_type for r in rows} == {"create_issue", "post_slack_alert"}
