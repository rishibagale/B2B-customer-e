"""HTTP retry backoff, LLM failover chain, schema repair, and DLQ transition tests."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from arq import Retry
from pydantic import ValidationError
from sqlalchemy import select

from api import main as api_main_mod
from api.main import InMemoryArqPool
from core.config import Settings, get_settings
from core.database import tenant_session
from core.http_retry import NonRetryableUpstreamError, RetryableUpstreamError, request_with_retry
from core.models import AgentRun, EventStatus, RunStatus, WebhookEvent
from core.resilience import LLMRouter
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import InternalMCPClaims
from mcp_servers import github_slack_mcp
from mcp_servers.auth import _locked_mcp_claims
from tests.conftest import (
    SpyArqPool,
    TenantFixture,
    anthropic_json_response,
    open_inprocess_mcp_harness,
    openai_json_response,
    openai_tool_call_response,
)
from worker.agent import EscalationAgent, wrap_untrusted_message
from worker.main import sweep_stuck_runs
from worker.tasks import execute_webhook_event, process_webhook_event


def _sample_event() -> NormalizedEscalationEvent:
    return NormalizedEscalationEvent(
        org_id=uuid4(),
        webhook_event_id=uuid4(),
        source="email",
        external_event_id="msg-resilience-1",
        sender_email="ops@stripe-enterprise.com",
        sender_domain="stripe-enterprise.com",
        subject="Production SSO returning 500",
        raw_text="Enterprise users cannot log in due to 500 error in SAML callback.",
    )


def _sample_customer() -> CustomerContext:
    return CustomerContext(
        domain="stripe-enterprise.com",
        company_name="Stripe Enterprise",
        tier="enterprise",
        arr_usd=240000,
        sla_minutes=30,
        github_repo="acme-cloud/core-platform",
        slack_channel="#escalations-enterprise",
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
        "action": "create_issue",
        "severity": "sev1_critical",
        "customer_domain": "stripe-enterprise.com",
        "existing_issue_number": None,
        "issue_title": "SSO SAML 500 outage",
        "issue_body": "Enterprise SSO failing with HTTP 500 on /sso/acs.",
        "slack_summary": "[sev1_critical] Stripe Enterprise SSO SAML 500 outage",
        "reasoning": "Enterprise production auth outage.",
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
    assert outcome.decision.action == "create_issue"
    assert outcome.decision.severity == "sev1_critical"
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
        "action": "create_issue",
        "severity": "sev1_critical",
        "customer_domain": "stripe-enterprise.com",
        "existing_issue_number": None,
        "issue_title": "Local LLM Triaged SSO Outage",
        "issue_body": "SAML returning 500.",
        "slack_summary": "[sev1_critical] Stripe Enterprise SSO outage",
        "reasoning": "Triaged by local open-weights model.",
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
    assert "fallback" in outcome.model_used
    assert outcome.decision.action == "escalate_sla"
    assert outcome.decision.severity == "sev1_critical"
    assert outcome.cost_usd == 0.0


class _AlwaysFailAgent(EscalationAgent):
    async def triage(
        self,
        event: NormalizedEscalationEvent,  # noqa: ARG002
        run_id: UUID,  # noqa: ARG002
        tool_calls_log: list[dict[str, Any]] | None = None,  # noqa: ARG002
    ) -> Any:
        raise RuntimeError("Worker crash with leaked token Bearer sk_live_secretvalue999")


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
                provider="email",
                provider_event_id=ext_id,
                payload={
                    "message_id": ext_id,
                    "from_email": "ops@stripe-enterprise.com",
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
    assert exc_info.value.defer_score == 10_000

    with pytest.raises(Retry) as exc_info_2:
        await process_webhook_event(
            {"job_try": 2, "max_tries": 3},
            str(event_id),
            str(tenant_a.org_id),
            agent=failing_agent,
        )
    assert exc_info_2.value.defer_score == 30_000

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
                .order_by(AgentRun.attempt_count.desc())
                .limit(1)
            )
        ).scalar_one()

    assert evt.status == EventStatus.DLQ
    assert evt.attempt_count == 3
    assert latest_run.status == RunStatus.DLQ
    assert latest_run.attempt_count == 3
    assert "Worker crash" in (latest_run.last_error or "")
    assert "sk_live_secretvalue999" not in (latest_run.last_error or "")


async def test_github_slack_mcp_live_mode_executes_resilient_http_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When DRY_RUN=False with tokens set, github_slack_mcp executes live GitHub/Slack HTTP calls."""
    live_settings = Settings(
        dry_run=False,
        github_token="ghp_test_token",
        slack_bot_token="xoxb_test_token",
    )
    monkeypatch.setattr(github_slack_mcp, "get_settings", lambda: live_settings)

    org_id = uuid4()
    tok = _locked_mcp_claims.set(InternalMCPClaims(org_id=org_id, run_id="r-live", sub="worker"))
    try:
        with respx.mock(assert_all_called=True) as mock:
            gh_route = mock.post("https://api.github.com/repos/acme-cloud/core-platform/issues").mock(
                side_effect=[
                    httpx.Response(429, headers={"Retry-After": "0.01"}),
                    httpx.Response(
                        201,
                        json={
                            "number": 901,
                            "title": "Live Issue",
                            "html_url": "https://github.com/acme-cloud/core-platform/issues/901",
                        },
                    ),
                ]
            )
            slack_route = mock.post("https://slack.com/api/chat.postMessage").mock(
                return_value=httpx.Response(200, json={"ok": True, "ts": "1700000000.1234"})
            )

            issue_res = await github_slack_mcp.create_github_issue(
                repo="acme-cloud/core-platform",
                title="Live Issue",
                body="Live body",
                labels=["escalation"],
            )
            slack_res = await github_slack_mcp.post_slack_alert(
                channel="#escalations-enterprise",
                text="Live alert",
            )
    finally:
        _locked_mcp_claims.reset(tok)

    assert gh_route.call_count == 2
    assert slack_route.call_count == 1
    assert issue_res["dry_run"] is False
    assert issue_res["issue_number"] == 901
    assert slack_res["dry_run"] is False
    assert slack_res["ok"] is True


@pytest.mark.parametrize("code", [400, 401, 403, 404])
async def test_http_fail_fast_on_client_errors(code: int) -> None:
    """request_with_retry does not retry 400, 401, 403, or 404 client errors."""
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.example.test/fail-fast").mock(
            return_value=httpx.Response(code, json={"error": "client_error"})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(NonRetryableUpstreamError):
                await request_with_retry(
                    client,
                    "POST",
                    "https://api.example.test/fail-fast",
                    max_attempts=4,
                    json={"hello": "world"},
                )
    assert route.call_count == 1


async def test_primary_llm_schema_repair_retry() -> None:
    """Primary LLM gets 1 automatic schema-repair retry before failing over."""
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

    repaired_payload = {
        "action": "create_issue",
        "severity": "sev1_critical",
        "customer_domain": "stripe-enterprise.com",
        "existing_issue_number": None,
        "issue_title": "Repaired SSO SAML 500 outage",
        "issue_body": "Schema repair retry succeeded on primary.",
        "slack_summary": "[sev1_critical] Stripe Enterprise SSO outage",
        "reasoning": "Repaired JSON schema validation.",
    }

    with respx.mock(assert_all_called=True) as mock:
        openai_route = mock.post("https://api.openai.com/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": '{"action": "invalid_action"}'}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": json.dumps(repaired_payload)}}],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 40},
                    },
                ),
            ]
        )
        async with httpx.AsyncClient() as client:
            router = LLMRouter(settings=settings, http_client=client, sleep=noop_sleep)
            outcome = await router.route_triage(
                event, customer, wrap_untrusted_message(event)
            )

    assert openai_route.call_count == 2
    assert outcome.model_used == settings.primary_llm_model
    assert outcome.used_fallback is False
    assert outcome.decision.issue_title == "Repaired SSO SAML 500 outage"


@pytest.mark.usefixtures("live_connector_env")
async def test_rate_limit_and_secondary_llm_failover(
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """GitHub 429 (Retry-After: 1) -> 201 and Primary LLM 504 -> Secondary LLM -> succeeded."""
    tenant_a, _ = isolated_tenants
    settings = get_settings().model_copy(
        update={
            "llm_provider_mode": "auto",
            "openai_api_key": "sk-test-openai",
            "anthropic_api_key": "sk-test-anthropic",
            "primary_llm_model": "gpt-4o-mini",
            "secondary_llm_model": "claude-3-5-haiku-latest",
            "dry_run": False,
            "github_token": "ghp-test-token",
            "slack_bot_token": "xoxb-test-token",
            "crm_mcp_url": "http://crm-mcp/mcp",
            "github_slack_mcp_url": "http://gh-slack-mcp/mcp",
        }
    )

    event_id = uuid4()
    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                provider="email",
                provider_event_id=f"failover-{uuid4().hex[:8]}",
                payload={
                    "message_id": "failover-1",
                    "from_email": f"cto@{tenant_a.domain}",
                    "subject": "SEV1: Enterprise SSO 500",
                    "body": "Enterprise customers seeing 500 errors.",
                },
                signature_verified=True,
                status="queued",
            )
        )

    secondary_decision = {
        "action": "create_issue",
        "severity": "sev1_critical",
        "customer_domain": tenant_a.domain,
        "existing_issue_number": None,
        "issue_title": "SEV1: Enterprise SSO 500",
        "issue_body": "Recovered via secondary LLM failover.",
        "slack_summary": "[sev1_critical] Enterprise SSO 500 (secondary failover)",
        "reasoning": "Primary timed out with 504; secondary triaged cleanly.",
    }

    async def noop_sleep(_delay: float) -> None:
        return None

    async with open_inprocess_mcp_harness() as (mcp_caller, _):
        with respx.mock(assert_all_called=True) as mock_http:
            openai_route = mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                return_value=httpx.Response(504, json={"error": "gateway_timeout"})
            )
            anthropic_route = mock_http.post("https://api.anthropic.com/v1/messages").mock(
                return_value=anthropic_json_response(secondary_decision)
            )
            gh_search_route = mock_http.get("https://api.github.com/search/issues").mock(
                return_value=httpx.Response(200, json={"items": []})
            )
            gh_create_route = mock_http.post(
                "https://api.github.com/repos/acme-cloud/core-platform/issues"
            ).mock(
                side_effect=[
                    httpx.Response(429, headers={"Retry-After": "1"}),
                    httpx.Response(
                        201,
                        json={
                            "number": 8801,
                            "title": "SEV1: Enterprise SSO 500",
                            "html_url": "https://github.com/acme-cloud/core-platform/issues/8801",
                        },
                    ),
                ]
            )
            slack_route = mock_http.post("https://slack.com/api/chat.postMessage").mock(
                return_value=httpx.Response(200, json={"ok": True, "ts": "1700000010.000100"})
            )

            async with httpx.AsyncClient() as llm_http:
                agent = EscalationAgent(
                    settings=settings,
                    mcp_caller=mcp_caller,
                    llm_router=LLMRouter(settings=settings, http_client=llm_http, sleep=noop_sleep),
                )
                res = await execute_webhook_event(
                    event_id, tenant_a.org_id, attempt=1, agent=agent
                )

    assert openai_route.call_count >= 1
    assert anthropic_route.call_count == 1
    assert gh_search_route.call_count == 1
    assert gh_create_route.call_count == 2
    assert slack_route.call_count == 1
    assert res["status"] == RunStatus.SUCCEEDED

    async with tenant_session(tenant_a.org_id) as session:
        run_row = (
            await session.execute(select(AgentRun).where(AgentRun.webhook_event_id == event_id))
        ).scalar_one()
    assert run_row.status == RunStatus.SUCCEEDED
    assert run_row.model_used == settings.secondary_llm_model
    assert run_row.fallback_used is False


@pytest.mark.usefixtures("live_connector_env")
async def test_total_llm_outage_alerts_fallback_channel(
    api_client: httpx.AsyncClient,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Total 503 LLM outage sets fallback_used=True and posts a warning to #triage-fallback."""
    tenant_a, _ = isolated_tenants
    settings = get_settings().model_copy(
        update={
            "llm_provider_mode": "auto",
            "openai_api_key": "sk-test-openai",
            "anthropic_api_key": "sk-test-anthropic",
            "llm_max_attempts": 1,
            "dry_run": False,
            "github_token": "ghp-test-token",
            "slack_bot_token": "xoxb-test-token",
            "crm_mcp_url": "http://crm-mcp/mcp",
            "github_slack_mcp_url": "http://gh-slack-mcp/mcp",
        }
    )

    event_id = uuid4()
    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                provider="email",
                provider_event_id=f"outage-503-{uuid4().hex[:8]}",
                payload={
                    "message_id": "outage-503-1",
                    "from_email": f"cto@{tenant_a.domain}",
                    "subject": "Service down returning 500",
                    "body": "Total outage reported on API gateway.",
                },
                signature_verified=True,
                status="queued",
            )
        )

    async def noop_sleep(_delay: float) -> None:
        return None

    slack_channels_posted: list[str] = []

    async with open_inprocess_mcp_harness() as (mcp_caller, _):
        with respx.mock(assert_all_called=True) as mock_http:
            mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                return_value=httpx.Response(503, json={"error": "unavailable"})
            )
            mock_http.post("https://api.anthropic.com/v1/messages").mock(
                return_value=httpx.Response(503, json={"error": "unavailable"})
            )
            gh_search_route = mock_http.get("https://api.github.com/search/issues").mock(
                return_value=httpx.Response(200, json={"items": []})
            )

            def _slack_callback(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                slack_channels_posted.append(str(body.get("channel")))
                return httpx.Response(200, json={"ok": True, "ts": "1700000020.000100"})

            slack_route = mock_http.post("https://slack.com/api/chat.postMessage").mock(
                side_effect=_slack_callback
            )

            async with httpx.AsyncClient() as llm_http:
                agent = EscalationAgent(
                    settings=settings,
                    mcp_caller=mcp_caller,
                    llm_router=LLMRouter(settings=settings, http_client=llm_http, sleep=noop_sleep),
                )
                res = await execute_webhook_event(
                    event_id, tenant_a.org_id, attempt=1, agent=agent
                )

    assert gh_search_route.call_count == 1
    assert slack_route.call_count == 2
    assert "#triage-fallback" in slack_channels_posted
    assert res["status"] == RunStatus.FALLBACK_TRIAGED
    assert res["fallback_used"] is True

    async with tenant_session(tenant_a.org_id) as session:
        run_row = (
            await session.execute(select(AgentRun).where(AgentRun.webhook_event_id == event_id))
        ).scalar_one()
    assert run_row.status == RunStatus.FALLBACK_TRIAGED
    assert run_row.fallback_used is True

    replay_resp = await api_client.post(
        f"/api/runs/{run_row.id}/replay",
        headers={"Authorization": f"Bearer {tenant_a.api_key}"},
    )
    assert replay_resp.status_code == 202
    assert replay_resp.json()["status"] == "queued"


@pytest.mark.usefixtures("live_connector_env")
async def test_dlq_exhaustion_and_api_replay_recovery(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Terminal failure transitions to dlq (attempt_count=3); replay API + clean run recovers."""
    tenant_a, _ = isolated_tenants
    event_id = uuid4()

    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                provider="email",
                provider_event_id=f"dlq-replay-{uuid4().hex[:8]}",
                payload={
                    "message_id": "dlq-replay-1",
                    "from_email": f"cto@{tenant_a.domain}",
                    "subject": "SEV1: Database connection pool exhausted",
                    "body": "API returning 500 across US-East.",
                },
                signature_verified=True,
                status="queued",
            )
        )

    failing_agent = _AlwaysFailAgent()
    for attempt in (1, 2):
        with pytest.raises(Retry):
            await process_webhook_event(
                {"job_try": attempt, "max_tries": 3},
                str(event_id),
                str(tenant_a.org_id),
                agent=failing_agent,
            )

    dlq_res = await process_webhook_event(
        {"job_try": 3, "max_tries": 3},
        str(event_id),
        str(tenant_a.org_id),
        agent=failing_agent,
    )
    assert dlq_res["status"] == RunStatus.DLQ

    async with tenant_session(tenant_a.org_id) as session:
        attempt_runs = (
            await session.execute(
                select(AgentRun)
                .where(AgentRun.webhook_event_id == event_id)
                .order_by(AgentRun.attempt_count.asc())
            )
        ).scalars().all()
    assert [r.status for r in attempt_runs] == [RunStatus.FAILED, RunStatus.FAILED, RunStatus.DLQ]
    run_row = attempt_runs[-1]
    assert run_row.attempt_count == 3

    replay_resp = await api_client.post(
        f"/api/runs/{run_row.id}/replay",
        headers={"Authorization": f"Bearer {tenant_a.api_key}"},
    )
    assert replay_resp.status_code == 202
    assert replay_resp.json()["status"] == "queued"
    assert replay_resp.json()["event_id"] == str(event_id)
    assert len(arq_pool.enqueued_jobs) == 1

    settings = get_settings().model_copy(
        update={
            "llm_provider_mode": "openai",
            "openai_api_key": "sk-test-openai",
            "dry_run": False,
            "github_token": "ghp-test-token",
            "slack_bot_token": "xoxb-test-token",
            "crm_mcp_url": "http://crm-mcp/mcp",
            "github_slack_mcp_url": "http://gh-slack-mcp/mcp",
        }
    )
    recovered_decision = {
        "action": "create_issue",
        "severity": "sev1_critical",
        "customer_domain": tenant_a.domain,
        "existing_issue_number": None,
        "issue_title": "SEV1: Connection pool exhausted",
        "issue_body": "Recovered via DLQ replay.",
        "slack_summary": "[sev1_critical] Connection pool exhausted",
        "reasoning": "Enterprise 500 recovered cleanly on replay.",
    }

    async with open_inprocess_mcp_harness() as (mcp_caller, _):
        with respx.mock(assert_all_called=True) as mock_http:
            mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                return_value=openai_json_response(recovered_decision, prompt_tokens=100, completion_tokens=45)
            )
            mock_http.get("https://api.github.com/search/issues").mock(
                return_value=httpx.Response(200, json={"items": []})
            )
            mock_http.post("https://api.github.com/repos/acme-cloud/core-platform/issues").mock(
                return_value=httpx.Response(
                    201,
                    json={
                        "number": 8803,
                        "title": "SEV1: Connection pool exhausted",
                        "html_url": "https://github.com/acme-cloud/core-platform/issues/8803",
                    },
                )
            )
            mock_http.post("https://slack.com/api/chat.postMessage").mock(
                return_value=httpx.Response(200, json={"ok": True, "ts": "1700000030.000100"})
            )

            async with httpx.AsyncClient() as llm_http:
                agent = EscalationAgent(
                    settings=settings,
                    mcp_caller=mcp_caller,
                    llm_router=LLMRouter(settings=settings, http_client=llm_http),
                )
                replayed_evt = arq_pool.enqueued_jobs[0][1][0]
                recovered = await process_webhook_event(
                    {"job_try": 1, "max_tries": 3},
                    replayed_evt,
                    str(tenant_a.org_id),
                    agent=agent,
                )

    assert recovered["status"] == RunStatus.SUCCEEDED
    run_get = await api_client.get(
        f"/api/runs/{run_row.id}",
        headers={"Authorization": f"Bearer {tenant_a.api_key}"},
    )
    assert run_get.status_code == 200
    assert run_get.json()["status"] == RunStatus.SUCCEEDED


async def test_inmemory_arq_pool_handles_retry_without_attribute_error(
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """InMemoryArqPool backs off via retry_delay_for and reaches DLQ cleanly."""
    tenant_a, _ = isolated_tenants
    event_id = uuid4()
    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=event_id,
                org_id=tenant_a.org_id,
                provider="email",
                provider_event_id=f"mem-retry-{uuid4().hex[:8]}",
                payload={"message_id": "mem-1", "from_email": "a@b.com", "subject": "x", "body": "y"},
                signature_verified=True,
                status="queued",
            )
        )

    monkeypatch.setattr(
        api_main_mod,
        "process_webhook_event",
        lambda ctx, evt, org: process_webhook_event(ctx, evt, org, agent=_AlwaysFailAgent()),
    )
    pool = InMemoryArqPool()
    await pool.enqueue_job("process_webhook_event", str(event_id), str(tenant_a.org_id))
    await pool.aclose()

    async with tenant_session(tenant_a.org_id) as session:
        evt = (
            await session.execute(select(WebhookEvent).where(WebhookEvent.id == event_id))
        ).scalar_one()
    assert evt.status == EventStatus.DLQ


async def test_http_retry_handles_500_and_529_transient_errors() -> None:
    """HTTP 500 and Anthropic 529 overloaded responses are retried via Tenacity and recover."""
    async def _noop_sleep(_seconds: float) -> None:
        return None

    with respx.mock(assert_all_called=True) as mock_http:
        route = mock_http.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=[
                httpx.Response(500, json={"error": "internal"}),
                httpx.Response(529, json={"error": "overloaded"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        async with httpx.AsyncClient() as client:
            resp = await request_with_retry(
                client,
                "POST",
                "https://api.anthropic.com/v1/messages",
                max_attempts=4,
                sleep=_noop_sleep,
            )
    assert resp.status_code == 200
    assert route.call_count == 3


async def test_triage_decision_cross_field_validator_and_anthropic_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TriageDecision rejects invalid cross-fields; LLMRouter repairs tool/Anthropic errors."""
    with pytest.raises(ValidationError):
        TriageDecision(
            action="append_duplicate",
            severity="sev2_high",
            existing_issue_number=None,
            issue_title="Missing link",
            issue_body="Body",
            slack_summary="Alert",
            reasoning="Invalid duplicate without issue number.",
        )
    with pytest.raises(ValidationError):
        TriageDecision(
            action="ignore_noise",
            severity="sev1_critical",
            existing_issue_number=104,
            issue_title="Noise",
            issue_body="Body",
            slack_summary="Alert",
            reasoning="Noise cannot carry sev1_critical or issue number.",
        )

    event = _sample_event()
    customer = CustomerContext(domain="stripe-enterprise.com", company_name="Stripe", tier="enterprise")
    wrapped = wrap_untrusted_message(event)

    # Primary OpenAI emits RuntimeError tool failure + duplicate call, then self-repairs missing issue_number.
    seen_calls = 0

    async def _flaky_tool(_name: str, _args: dict[str, Any]) -> Any:
        nonlocal seen_calls
        seen_calls += 1
        raise RuntimeError("transient mcp glitch")

    valid_json = {
        "action": "append_duplicate",
        "severity": "sev1_critical",
        "customer_domain": "stripe-enterprise.com",
        "existing_issue_number": 104,
        "issue_title": "Duplicate SSO failure",
        "issue_body": "Matched #104.",
        "slack_summary": "[sev1_critical] Duplicate SSO report",
        "reasoning": "Repaired missing issue link cleanly.",
    }
    invalid_dup_json = {**valid_json, "existing_issue_number": None}

    monkeypatch.setenv("LLM_PROVIDER_MODE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-repair-test")
    get_settings.cache_clear()
    try:
        with respx.mock(assert_all_called=True) as mock_http:
            mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                side_effect=[
                    openai_tool_call_response([("c1", "lookup_customer_by_domain", {"domain": "stripe-enterprise.com"})]),
                    openai_tool_call_response([("c2", "lookup_customer_by_domain", {"domain": "stripe-enterprise.com"})]),
                    openai_json_response(invalid_dup_json),
                    openai_json_response(valid_json),
                ]
            )
            async with httpx.AsyncClient() as http_client:
                router = LLMRouter(settings=get_settings(), http_client=http_client)
                outcome = await router.route_triage(event, customer, wrapped, tool_executor=_flaky_tool)
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()

    # Duplicate call circuit breaker ensured _flaky_tool ran once instead of looping.
    assert seen_calls == 1
    assert outcome.decision.action == "append_duplicate"
    assert outcome.decision.existing_issue_number == 104
    assert outcome.first_pass_schema_valid is False

    # Anthropic empty/tool_use when tool_executor=None triggers clean repair turn instead of HTTP 400.
    monkeypatch.setenv("LLM_PROVIDER_MODE", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-repair")
    get_settings.cache_clear()
    try:
        with respx.mock(assert_all_called=True) as mock_ant:
            route = mock_ant.post("https://api.anthropic.com/v1/messages").mock(
                side_effect=[
                    httpx.Response(
                        200,
                        json={
                            "content": [{"type": "tool_use", "id": "tu_1", "name": "lookup_customer_by_domain", "input": {"domain": "stripe-enterprise.com"}}],
                            "usage": {"input_tokens": 50, "output_tokens": 20},
                        },
                    ),
                    anthropic_json_response(valid_json),
                ]
            )
            async with httpx.AsyncClient() as http_client:
                router = LLMRouter(settings=get_settings(), http_client=http_client)
                ant_out = await router.route_triage(event, customer, wrapped, tool_executor=None)
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()

    assert ant_out.decision.existing_issue_number == 104
    assert route.call_count == 2


async def test_post_slack_alert_fails_closed_on_ok_false(live_connector_env: Any) -> None:
    """Slack HTTP 200 ok=false raises typed upstream errors instead of completing ledger rows."""
    del live_connector_env
    token = _locked_mcp_claims.set(
        InternalMCPClaims(org_id=uuid4(), run_id="run-slack", sub="worker")
    )
    try:
        with respx.mock(assert_all_called=True) as mock_slack:
            mock_slack.post("https://slack.com/api/chat.postMessage").mock(
                return_value=httpx.Response(200, json={"ok": False, "error": "channel_not_found"})
            )
            with pytest.raises(NonRetryableUpstreamError, match="channel_not_found"):
                await github_slack_mcp.post_slack_alert("#missing", "alert")

        with respx.mock(assert_all_called=True) as mock_slack_rl:
            mock_slack_rl.post("https://slack.com/api/chat.postMessage").mock(
                return_value=httpx.Response(200, json={"ok": False, "error": "ratelimited"})
            )
            with pytest.raises(RetryableUpstreamError, match="ratelimited"):
                await github_slack_mcp.post_slack_alert("#escalations", "alert")
    finally:
        _locked_mcp_claims.reset(token)


async def test_replay_run_rolls_back_on_enqueue_failure_and_htmx_toast(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay restores prior status on Redis error (503) and returns clean HTML on HX-Request."""
    tenant_a, _ = isolated_tenants
    evt_id = uuid4()
    run_id = uuid4()
    async with tenant_session(tenant_a.org_id) as session:
        session.add(
            WebhookEvent(
                id=evt_id,
                org_id=tenant_a.org_id,
                provider="email",
                provider_event_id=f"rb-{uuid4().hex[:6]}",
                payload={"message_id": "rb", "from_email": "a@b.com", "subject": "s", "body": "b"},
                signature_verified=True,
                status=EventStatus.DLQ,
            )
        )
        await session.flush()
        session.add(
            AgentRun(
                id=run_id,
                org_id=tenant_a.org_id,
                webhook_event_id=evt_id,
                status=RunStatus.DLQ,
                last_error="prior error",
            )
        )

    async def _broken_enqueue(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("redis down")

    monkeypatch.setattr(arq_pool, "enqueue_job", _broken_enqueue)
    fail_resp = await api_client.post(
        f"/api/runs/{run_id}/replay",
        headers={"Authorization": f"Bearer {tenant_a.api_key}"},
    )
    assert fail_resp.status_code == 503

    async with tenant_session(tenant_a.org_id) as session:
        restored = (
            await session.execute(select(AgentRun).where(AgentRun.id == run_id))
        ).scalar_one()
    assert restored.status == RunStatus.DLQ

    monkeypatch.undo()
    htmx_resp = await api_client.post(
        f"/api/runs/{run_id}/replay",
        headers={"Authorization": f"Bearer {tenant_a.api_key}", "HX-Request": "true"},
    )
    assert htmx_resp.status_code == 202
    assert "Requeued run" in htmx_resp.text
    assert "{" not in htmx_resp.text


async def test_watchdog_sweeps_stuck_queued_and_processing_runs(
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
) -> None:
    """Cron watchdog re-enqueues stale queued events and marks orphaned processing runs failed."""
    tenant_a, _ = isolated_tenants
    stale_evt_id = uuid4()
    orphan_evt_id = uuid4()
    orphan_run_id = uuid4()
    old_ts = datetime.now(UTC) - timedelta(minutes=15)

    async with tenant_session(tenant_a.org_id) as session:
        session.add_all(
            [
                WebhookEvent(
                    id=stale_evt_id,
                    org_id=tenant_a.org_id,
                    provider="email",
                    provider_event_id=f"stale-{uuid4().hex[:6]}",
                    payload={"message_id": "stale", "from_email": "a@b.com", "subject": "s", "body": "b"},
                    signature_verified=True,
                    status=EventStatus.QUEUED,
                    received_at=old_ts,
                ),
                WebhookEvent(
                    id=orphan_evt_id,
                    org_id=tenant_a.org_id,
                    provider="email",
                    provider_event_id=f"orphan-{uuid4().hex[:6]}",
                    payload={"message_id": "orphan", "from_email": "a@b.com", "subject": "s", "body": "b"},
                    signature_verified=True,
                    status=EventStatus.PROCESSING,
                    received_at=old_ts,
                ),
            ]
        )
        await session.flush()
        session.add(
            AgentRun(
                id=orphan_run_id,
                org_id=tenant_a.org_id,
                webhook_event_id=orphan_evt_id,
                status=RunStatus.PROCESSING,
                created_at=old_ts,
            )
        )

    sweep_res = await sweep_stuck_runs({"redis": arq_pool}, stale_seconds=60)
    assert sweep_res["requeued"] >= 1
    assert sweep_res["failed_orphans"] >= 1

    async with tenant_session(tenant_a.org_id) as session:
        orphan_run = (
            await session.execute(select(AgentRun).where(AgentRun.id == orphan_run_id))
        ).scalar_one()
    assert orphan_run.status == RunStatus.FAILED
    assert "Watchdog" in (orphan_run.last_error or "")
