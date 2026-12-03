"""Fault-injection tests: 429 Retry-After backoff, LLM failover, alternates, and DLQ transitions."""

import json
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from arq import Retry
from sqlalchemy import select

from core.config import Settings
from core.database import tenant_session
from core.models import AgentRun, WebhookEvent
from core.resilience import LLMRouter, request_with_retry
from core.schemas import CustomerContext, NormalizedEscalationEvent
from tests.conftest import TenantFixture
from worker.agent import EscalationAgent, wrap_untrusted_message
from worker.tasks import process_webhook_event


def _sample_event() -> NormalizedEscalationEvent:
    return NormalizedEscalationEvent(
        org_id=uuid4(),
        webhook_event_id=uuid4(),
        source="email",
        external_event_id="msg-resilience-1",
        sender_email="ops@alpha-client.example",
        sender_domain="alpha-client.example",
        subject="Production SSO returning 500",
        raw_text="Enterprise users cannot log in due to 500 error in SAML callback.",
    )


def _sample_customer() -> CustomerContext:
    return CustomerContext(
        domain="alpha-client.example",
        company_name="Alpha Client Corp",
        tier="enterprise",
        arr_usd=180000,
        sla_hours=4,
        found=True,
    )


async def test_429_retry_after_backoff_respects_header() -> None:
    """Verify request_with_retry honors Retry-After delays on HTTP 429 before succeeding."""
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.test/v1/resource").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "rate_limit"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        async with httpx.AsyncClient() as client:
            response = await request_with_retry(
                client,
                "GET",
                "https://api.example.test/v1/resource",
                max_attempts=3,
                sleep=fake_sleep,
            )

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert route.call_count == 2
    assert sleep_calls == [1.5]


async def test_llm_failover_primary_to_secondary() -> None:
    """Verify 429/503 exhaustion on primary OpenAI fails over cleanly to secondary Anthropic."""
    settings = Settings(
        llm_provider_mode="auto",
        openai_api_key="sk-test-openai",
        anthropic_api_key="sk-test-anthropic",
        llm_max_attempts=2,
    )
    event = _sample_event()
    customer = _sample_customer()

    async def noop_sleep(_delay: float) -> None:
        return None

    secondary_payload = {
        "action": "create_github_issue",
        "severity": "critical",
        "title": "SSO SAML 500 outage",
        "summary": "Enterprise SSO failing with HTTP 500.",
        "target_issue_number": None,
        "notify_slack": True,
        "reasoning": "Enterprise production auth outage.",
        "confidence": 0.96,
        "idempotency_key": "email:test-failover",
    }

    with respx.mock(assert_all_called=True) as mock:
        openai_route = mock.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.1"}),
                httpx.Response(503, json={"error": "overloaded"}),
            ]
        )
        anthropic_route = mock.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": json.dumps(secondary_payload)}],
                    "usage": {"input_tokens": 120, "output_tokens": 45},
                },
            )
        )
        async with httpx.AsyncClient() as client:
            router = LLMRouter(settings=settings, http_client=client, sleep=noop_sleep)
            outcome = await router.route_triage(
                event, customer, wrap_untrusted_message(event)
            )

    assert openai_route.call_count == 2
    assert anthropic_route.call_count == 1
    assert outcome.model_used == settings.secondary_llm_model
    assert outcome.decision.action == "create_github_issue"
    assert outcome.cost_usd > 0.0
    assert outcome.used_fallback is False


async def test_local_openai_compatible_alternate_when_cloud_keys_absent() -> None:
    """Verify LOCAL_LLM_BASE_URL (e.g. Ollama) activates when cloud API keys are unset."""
    settings = Settings(
        llm_provider_mode="auto",
        openai_api_key="",
        anthropic_api_key="",
        local_llm_base_url="http://ollama.local:11434/v1",
        local_llm_model="llama3.1:8b",
        llm_max_attempts=1,
    )
    event = _sample_event()
    customer = _sample_customer()

    local_payload = {
        "action": "create_github_issue",
        "severity": "critical",
        "title": "Local LLM Triaged SSO Outage",
        "summary": "SAML returning 500",
        "target_issue_number": None,
        "notify_slack": True,
        "reasoning": "Triaged by local open-weights model.",
        "confidence": 0.91,
        "idempotency_key": "email:local-llm",
    }

    with respx.mock(assert_all_called=True) as mock:
        local_route = mock.post("http://ollama.local:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(local_payload)}}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 30},
                },
            )
        )
        async with httpx.AsyncClient() as client:
            router = LLMRouter(settings=settings, http_client=client)
            outcome = await router.route_triage(
                event, customer, wrap_untrusted_message(event)
            )

    assert local_route.call_count == 1
    assert outcome.model_used == "local:llama3.1:8b"
    assert outcome.cost_usd == 0.0
    assert outcome.used_fallback is False


async def test_deterministic_fallback_when_all_llms_fail() -> None:
    """Verify deterministic rule-based fallback produces valid TriageDecision on total LLM outage."""
    settings = Settings(
        llm_provider_mode="auto",
        openai_api_key="sk-test-openai",
        anthropic_api_key="sk-test-anthropic",
        llm_max_attempts=1,
    )
    event = _sample_event()
    customer = _sample_customer()

    async def noop_sleep(_delay: float) -> None:
        return None

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(503)
        )
        mock.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(500)
        )
        async with httpx.AsyncClient() as client:
            router = LLMRouter(settings=settings, http_client=client, sleep=noop_sleep)
            outcome = await router.route_triage(
                event, customer, wrap_untrusted_message(event)
            )

    assert outcome.used_fallback is True
    assert outcome.model_used == "rule-based-fallback"
    assert outcome.decision.action == "create_github_issue"
    assert outcome.decision.severity == "critical"
    assert outcome.cost_usd == 0.0


class _AlwaysFailAgent(EscalationAgent):
    async def triage(self, event: NormalizedEscalationEvent, run_id: UUID) -> Any:
        raise RuntimeError("Simulated hard worker crash")


async def test_worker_retry_and_dlq_transition(
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Verify process_webhook_event raises Retry before max_tries and sets dlq when exhausted."""
    tenant_a, _ = isolated_tenants
    event_id = uuid4()
    ext_id = f"dlq-test-{uuid4().hex[:8]}"

    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                source="email",
                external_event_id=ext_id,
                payload={
                    "message_id": ext_id,
                    "from_email": "ops@alpha-client.example",
                    "subject": "Crash test",
                    "body": "Body",
                },
                signature_verified=True,
                status="queued",
            )
        )

    failing_agent = _AlwaysFailAgent()

    with pytest.raises(Retry) as exc_info:
        await process_webhook_event(
            {"job_try": 1, "max_tries": 3},
            str(event_id),
            str(tenant_a.org_id),
            agent=failing_agent,
        )
    assert exc_info.value.defer_score is not None

    dlq_result = await process_webhook_event(
        {"job_try": 3, "max_tries": 3},
        str(event_id),
        str(tenant_a.org_id),
        agent=failing_agent,
    )
    assert dlq_result["status"] == "dlq"

    async with tenant_session(tenant_a.org_id) as session:
        evt = (
            await session.execute(select(WebhookEvent).where(WebhookEvent.id == event_id))
        ).scalar_one()
        latest_run = (
            await session.execute(
                select(AgentRun)
                .where(AgentRun.webhook_event_id == event_id)
                .order_by(AgentRun.attempt.desc())
                .limit(1)
            )
        ).scalar_one()

    assert evt.status == "dlq"
    assert latest_run.status == "dlq"
    assert "Simulated hard worker crash" in (latest_run.error_message or "")
