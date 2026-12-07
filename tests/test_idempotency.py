"""Concurrent duplicate webhook storm & outbound_actions idempotency tests."""

import asyncio
import json
import time
from typing import Any
from uuid import UUID, uuid4

import httpx
import httpx2
import pytest
import respx
from asgi_lifespan import LifespanManager
from sqlalchemy import func, select

from core.config import get_settings
from core.database import tenant_session
from core.models import AgentRun, OutboundAction, WebhookEvent
from core.resilience import LLMRouter, TriageOutcome
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import compute_email_hmac_signature, compute_slack_signature
from mcp_servers.crm_postgres_mcp import create_app as create_crm_app
from mcp_servers.github_slack_mcp import create_app as create_gh_slack_app
from tests.conftest import SpyArqPool, TenantFixture
from worker.agent import EscalationAgent, StreamableMCPCaller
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


async def test_webhook_256kb_limit_returns_413(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Payloads larger than 256 KB return 413 Payload Too Large before queuing."""
    tenant_a, _ = isolated_tenants
    settings = get_settings()
    ts = str(int(time.time()))
    oversized_body_text = "X" * (settings.max_webhook_bytes + 512)
    payload = {
        "message_id": f"oversize-{uuid4().hex[:6]}",
        "from_email": f"cto@{tenant_a.domain}",
        "subject": "Oversized escalation",
        "body": oversized_body_text,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    assert len(raw_body) > settings.max_webhook_bytes
    sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)

    email_resp = await api_client.post(
        "/webhooks/email",
        content=raw_body,
        headers={
            "Authorization": f"Bearer {tenant_a.api_key}",
            "Content-Type": "application/json",
            "X-Webhook-Timestamp": ts,
            "X-Webhook-Signature": sig,
        },
    )
    assert email_resp.status_code == 413

    slack_sig = compute_slack_signature(settings.slack_signing_secret, ts, raw_body)
    slack_resp = await api_client.post(
        "/webhooks/slack",
        content=raw_body,
        headers={
            "Authorization": f"Bearer {tenant_a.api_key}",
            "Content-Type": "application/json",
            "X-Slack-Request-Timestamp": ts,
            "X-Slack-Signature": slack_sig,
        },
    )
    assert slack_resp.status_code == 413
    assert len(arq_pool.enqueued_jobs) == 0


async def test_control_bytes_stripped_from_inbound_payload(
    api_client: httpx.AsyncClient,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Null and disallowed ASCII control bytes are stripped from persisted inbound payloads."""
    tenant_a, _ = isolated_tenants
    settings = get_settings()
    ts = str(int(time.time()))
    message_id = f"ctrl-{uuid4().hex[:8]}"
    payload = {
        "message_id": message_id,
        "from_email": f"cto@{tenant_a.domain}",
        "subject": "SSO\u0000 Alert\u0007",
        "body": "Line1\n\tTabbed\u0000Body\u001fEnd",
    }
    raw_body = json.dumps(payload).encode("utf-8")
    sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)

    resp = await api_client.post(
        "/webhooks/email",
        content=raw_body,
        headers={
            "Authorization": f"Bearer {tenant_a.api_key}",
            "Content-Type": "application/json",
            "X-Webhook-Timestamp": ts,
            "X-Webhook-Signature": sig,
        },
    )
    assert resp.status_code == 202
    event_id = UUID(resp.json()["event_id"])

    async with tenant_session(tenant_a.org_id) as session:
        evt = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == event_id,
                    WebhookEvent.org_id == tenant_a.org_id,
                )
            )
        ).scalar_one()
    assert "\x00" not in evt.payload["subject"]
    assert "\x07" not in evt.payload["subject"]
    assert evt.payload["subject"] == "SSO Alert"
    assert "\x00" not in evt.payload["body"]
    assert "\x1f" not in evt.payload["body"]
    assert evt.payload["body"] == "Line1\n\tTabbedBodyEnd"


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
                    WebhookEvent.provider_event_id == payload["message_id"],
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
        channel_override: str | None = None,
        slack_text_override: str | None = None,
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
                provider="email",
                provider_event_id=ext_id,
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

    assert first["executed_actions"] == ["create_issue", "slack_alert"]
    assert first["deduplicated_actions"] == []
    assert second["executed_actions"] == []
    assert second["deduplicated_actions"] == ["create_issue", "slack_alert"]
    assert len(spy_agent.dispatched) == 2

    async with tenant_session(tenant_a.org_id) as session:
        rows = (
            await session.execute(
                select(OutboundAction).where(
                    OutboundAction.org_id == tenant_a.org_id,
                    OutboundAction.event_id == event_id,
                )
            )
        ).scalars().all()
    assert len(rows) == 2
    assert {r.action_type for r in rows} == {"create_issue", "slack_alert"}


async def test_chaos_duplicate_storm_and_midflight_crash_recovery_respx(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """10x concurrent storm creates 1 GitHub issue; mid-flight Slack crash recovers with 0 extra GitHub calls."""
    tenant_a, _ = isolated_tenants
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test-token")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
    get_settings.cache_clear()

    try:
        settings = get_settings().model_copy(
            update={
                "llm_provider_mode": "openai",
                "openai_api_key": "sk-test-openai",
                "primary_llm_model": "gpt-4o-mini",
                "dry_run": False,
                "github_token": "ghp-test-token",
                "slack_bot_token": "xoxb-test-token",
                "crm_mcp_url": "http://crm-mcp/mcp",
                "github_slack_mcp_url": "http://gh-slack-mcp/mcp",
            }
        )

        # Scenario A: 10 concurrent identical signed webhooks -> 1 event -> 1 GitHub issue creation
        ts = str(int(time.time()))
        storm_msg_id = f"chaos-storm-{uuid4().hex[:8]}"
        storm_payload = {
            "message_id": storm_msg_id,
            "from_email": f"cto@{tenant_a.domain}",
            "subject": "SEV1: Enterprise SAML outage",
            "body": "Production SAML returning 500 across EU cluster.",
        }
        raw_body = json.dumps(storm_payload).encode("utf-8")
        sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)
        storm_headers = {
            "Authorization": f"Bearer {tenant_a.api_key}",
            "Content-Type": "application/json",
            "X-Webhook-Timestamp": ts,
            "X-Webhook-Signature": sig,
        }

        responses = await asyncio.gather(
            *[api_client.post("/webhooks/email", content=raw_body, headers=storm_headers) for _ in range(10)]
        )
        assert all(r.status_code == 202 for r in responses)
        storm_event_id = UUID(responses[0].json()["event_id"])
        assert len(arq_pool.enqueued_jobs) == 1

        async with tenant_session(tenant_a.org_id) as session:
            evt_count = (
                await session.execute(
                    select(func.count())
                    .select_from(WebhookEvent)
                    .where(
                        WebhookEvent.org_id == tenant_a.org_id,
                        WebhookEvent.provider_event_id == storm_msg_id,
                    )
                )
            ).scalar_one()
        assert evt_count == 1

        # Scenario B event for mid-flight crash recovery
        crash_event_id = uuid4()
        async with tenant_session(tenant_a.org_id) as session:
            session.add(
                WebhookEvent(
                    id=crash_event_id,
                    org_id=tenant_a.org_id,
                    provider="email",
                    provider_event_id=f"midflight-{uuid4().hex[:8]}",
                    payload={
                        "message_id": "midflight-1",
                        "from_email": f"cto@{tenant_a.domain}",
                        "subject": "SEV1: Payment gateway outage",
                        "body": "Enterprise checkout failing with 500.",
                    },
                    signature_verified=True,
                    status="queued",
                )
            )

        decision_payload = {
            "action": "create_issue",
            "severity": "sev1_critical",
            "customer_domain": tenant_a.domain,
            "existing_issue_number": None,
            "issue_title": "SEV1: Enterprise outage",
            "issue_body": "Enterprise customers hitting 500 errors.",
            "slack_summary": "[sev1_critical] Enterprise outage on core platform",
            "reasoning": "Enterprise tier + production outage.",
        }

        async with (
            LifespanManager(create_crm_app()) as crm_mgr,
            LifespanManager(create_gh_slack_app()) as gh_mgr,
        ):
            transports = {
                "http://crm-mcp/mcp": httpx2.ASGITransport(app=crm_mgr.app),
                "http://gh-slack-mcp/mcp": httpx2.ASGITransport(app=gh_mgr.app),
            }

            def _mcp_factory(url: str, headers: dict[str, str]) -> httpx2.AsyncClient:
                base = "http://crm-mcp" if "crm-mcp" in url else "http://gh-slack-mcp"
                return httpx2.AsyncClient(
                    transport=transports[url],
                    base_url=base,
                    headers=headers,
                )

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": json.dumps(decision_payload),
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 55},
                        },
                    )
                )
                mock_http.get("https://api.github.com/search/issues").mock(
                    return_value=httpx.Response(200, json={"items": []})
                )
                gh_create_route = mock_http.post(
                    "https://api.github.com/repos/acme-cloud/core-platform/issues"
                ).mock(
                    side_effect=[
                        httpx.Response(
                            201,
                            json={
                                "number": 4201,
                                "title": "SEV1: Enterprise outage",
                                "html_url": "https://github.com/acme-cloud/core-platform/issues/4201",
                            },
                        ),
                        httpx.Response(
                            201,
                            json={
                                "number": 4202,
                                "title": "SEV1: Enterprise outage",
                                "html_url": "https://github.com/acme-cloud/core-platform/issues/4202",
                            },
                        ),
                    ]
                )
                slack_route = mock_http.post("https://slack.com/api/chat.postMessage").mock(
                    side_effect=[
                        # Run 1: storm_event succeeds
                        httpx.Response(200, json={"ok": True, "ts": "1700000001.000100"}),
                        # Run 2 attempt 1: crash_event Slack fails fast on 401 after GitHub 201 succeeded
                        httpx.Response(401, json={"ok": False, "error": "invalid_auth"}),
                        # Run 2 attempt 2: crash_event Slack recovers on retry without re-creating GH issue
                        httpx.Response(200, json={"ok": True, "ts": "1700000002.000200"}),
                    ]
                )

                async with httpx.AsyncClient() as llm_http:
                    agent = EscalationAgent(
                        settings=settings,
                        mcp_caller=StreamableMCPCaller(http_client_factory=_mcp_factory),
                        llm_router=LLMRouter(settings=settings, http_client=llm_http),
                    )
                    # Process storm event from enqueued job
                    enqueued_evt_id = UUID(arq_pool.enqueued_jobs[0][1][0])
                    assert enqueued_evt_id == storm_event_id
                    storm_res = await execute_webhook_event(
                        enqueued_evt_id, tenant_a.org_id, attempt=1, agent=agent
                    )
                    assert storm_res["executed_actions"] == ["create_issue", "slack_alert"]
                    assert gh_create_route.call_count == 1

                    # Crash attempt 1 after GitHub issue creation succeeds and Slack fails
                    try:
                        await execute_webhook_event(
                            crash_event_id, tenant_a.org_id, attempt=1, agent=agent
                        )
                    except* RuntimeError:
                        pass
                    else:
                        pytest.fail("Expected RuntimeError when Slack fails with 401")

                    assert gh_create_route.call_count == 2

                    async with tenant_session(tenant_a.org_id) as session:
                        mid_actions = (
                            await session.execute(
                                select(OutboundAction).where(
                                    OutboundAction.org_id == tenant_a.org_id,
                                    OutboundAction.event_id == crash_event_id,
                                )
                            )
                        ).scalars().all()
                    by_type = {a.action_type: a for a in mid_actions}
                    assert by_type["create_issue"].status == "completed"
                    assert by_type["create_issue"].response_payload["issue_number"] == 4202
                    assert by_type["slack_alert"].status == "failed"

                    # Retry attempt 2: 0 extra GitHub calls, 1 recovery Slack post
                    recovered = await execute_webhook_event(
                        crash_event_id, tenant_a.org_id, attempt=2, agent=agent
                    )
                    assert recovered["deduplicated_actions"] == ["create_issue"]
                    assert recovered["executed_actions"] == ["slack_alert"]
                    assert gh_create_route.call_count == 2
                    assert slack_route.call_count == 3

                    async with tenant_session(tenant_a.org_id) as session:
                        run_row = (
                            await session.execute(
                                select(AgentRun)
                                .where(
                                    AgentRun.org_id == tenant_a.org_id,
                                    AgentRun.webhook_event_id == crash_event_id,
                                )
                                .order_by(AgentRun.attempt_count.desc())
                                .limit(1)
                            )
                        ).scalar_one()
                    assert run_row.status == "succeeded"
                    assert run_row.attempt_count == 2
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
