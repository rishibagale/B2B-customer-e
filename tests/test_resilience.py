"""Fault-injection tests: 429 Retry-After backoff, LLM failover, alternates, and DLQ transitions."""

import json
from typing import Any
from uuid import UUID, uuid4

import httpx
import httpx2
import pytest
import respx
from arq import Retry
from asgi_lifespan import LifespanManager
from sqlalchemy import select

from core.config import Settings, get_settings
from core.database import tenant_session
from core.models import AgentRun, WebhookEvent
from core.resilience import LLMRouter, NonRetryableUpstreamError, request_with_retry
from core.schemas import CustomerContext, NormalizedEscalationEvent
from mcp_servers.crm_postgres_mcp import create_app as create_crm_app
from mcp_servers.github_slack_mcp import create_app as create_gh_slack_app
from tests.conftest import SpyArqPool, TenantFixture
from worker.agent import EscalationAgent, StreamableMCPCaller, wrap_untrusted_message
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
    async def triage(self, event: NormalizedEscalationEvent, run_id: UUID) -> Any:
        raise RuntimeError("Simulated hard worker crash Bearer sk_live_secretvalue999")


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

    assert evt.status == "dlq"
    assert evt.attempt_count == 3
    assert latest_run.status == "dlq"
    assert latest_run.attempt_count == 3
    assert "Simulated hard worker crash" in (latest_run.last_error or "")
    assert "sk_live_secretvalue999" not in (latest_run.last_error or "")


async def test_github_slack_mcp_live_mode_executes_resilient_http_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When DRY_RUN=False with tokens set, github_slack_mcp executes resilient GitHub/Slack HTTP calls."""
    from core.security import InternalMCPClaims
    from mcp_servers import github_slack_mcp
    from mcp_servers.auth import _locked_mcp_claims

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


async def test_chaos_rate_limit_and_secondary_llm_failover_respx(
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitHub 429 (Retry-After: 1) -> 201 and Primary LLM 504 -> Secondary LLM -> succeeded."""
    tenant_a, _ = isolated_tenants
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test-token")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
    get_settings.cache_clear()

    try:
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
                    provider_event_id=f"chaos-failover-{uuid4().hex[:8]}",
                    payload={
                        "message_id": "chaos-failover-1",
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
                return httpx2.AsyncClient(transport=transports[url], base_url=base, headers=headers)

            with respx.mock(assert_all_called=True) as mock_http:
                openai_route = mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                    return_value=httpx.Response(504, json={"error": "gateway_timeout"})
                )
                anthropic_route = mock_http.post("https://api.anthropic.com/v1/messages").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "content": [{"type": "text", "text": json.dumps(secondary_decision)}],
                            "usage": {"input_tokens": 110, "output_tokens": 50},
                        },
                    )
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
                        mcp_caller=StreamableMCPCaller(http_client_factory=_mcp_factory),
                        llm_router=LLMRouter(
                            settings=settings, http_client=llm_http, sleep=noop_sleep
                        ),
                    )
                    res = await execute_webhook_event(
                        event_id, tenant_a.org_id, attempt=1, agent=agent
                    )

        assert openai_route.call_count >= 1
        assert anthropic_route.call_count == 1
        assert gh_search_route.call_count == 1
        assert gh_create_route.call_count == 2
        assert slack_route.call_count == 1
        assert res["status"] == "succeeded"

        async with tenant_session(tenant_a.org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.webhook_event_id == event_id)
                )
            ).scalar_one()
        assert run_row.status == "succeeded"
        assert run_row.model_used == settings.secondary_llm_model
        assert run_row.fallback_used is False
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


async def test_chaos_total_llm_outage_fallback_to_triage_channel_respx(
    api_client: httpx.AsyncClient,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Total 503 LLM outage executes deterministic fallback, sets fallback_used=True, posts #triage-fallback."""
    tenant_a, _ = isolated_tenants
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test-token")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
    get_settings.cache_clear()

    try:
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
                    provider_event_id=f"chaos-503-{uuid4().hex[:8]}",
                    payload={
                        "message_id": "chaos-503-1",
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
                return httpx2.AsyncClient(transport=transports[url], base_url=base, headers=headers)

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
                        mcp_caller=StreamableMCPCaller(http_client_factory=_mcp_factory),
                        llm_router=LLMRouter(
                            settings=settings, http_client=llm_http, sleep=noop_sleep
                        ),
                    )
                    res = await execute_webhook_event(
                        event_id, tenant_a.org_id, attempt=1, agent=agent
                    )

        assert gh_search_route.call_count == 1
        assert slack_route.call_count == 2
        assert "#triage-fallback" in slack_channels_posted
        assert res["status"] == "fallback_triaged"
        assert res["fallback_used"] is True

        async with tenant_session(tenant_a.org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.webhook_event_id == event_id)
                )
            ).scalar_one()
        assert run_row.status == "fallback_triaged"
        assert run_row.fallback_used is True

        # Fallback-triaged runs can also be replayed from API / Ops UI
        replay_resp = await api_client.post(
            f"/api/runs/{run_row.id}/replay",
            headers={"Authorization": f"Bearer {tenant_a.api_key}"},
        )
        assert replay_resp.status_code == 202
        assert replay_resp.json()["status"] == "queued"
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


async def test_dlq_transition_and_api_replay_recovery_respx(
    api_client: httpx.AsyncClient,
    arq_pool: SpyArqPool,
    isolated_tenants: tuple[TenantFixture, TenantFixture],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal failure sends run to dlq (attempt_count=3); replay API + clean retry recovers to succeeded."""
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
    with pytest.raises(Retry):
        await process_webhook_event(
            {"job_try": 1, "max_tries": 3},
            str(event_id),
            str(tenant_a.org_id),
            agent=failing_agent,
        )
    with pytest.raises(Retry):
        await process_webhook_event(
            {"job_try": 2, "max_tries": 3},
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
    assert dlq_res["status"] == "dlq"

    async with tenant_session(tenant_a.org_id) as session:
        run_row = (
            await session.execute(
                select(AgentRun)
                .where(AgentRun.webhook_event_id == event_id)
                .order_by(AgentRun.attempt_count.desc())
                .limit(1)
            )
        ).scalar_one()
    run_id = run_row.id
    assert run_row.status == "dlq"
    assert run_row.attempt_count == 3

    # Clear fault and replay through API
    replay_resp = await api_client.post(
        f"/api/runs/{run_id}/replay",
        headers={"Authorization": f"Bearer {tenant_a.api_key}"},
    )
    assert replay_resp.status_code == 202
    assert replay_resp.json()["status"] == "queued"
    assert replay_resp.json()["event_id"] == str(event_id)
    assert len(arq_pool.enqueued_jobs) == 1

    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test-token")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
    get_settings.cache_clear()

    try:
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
                return httpx2.AsyncClient(transport=transports[url], base_url=base, headers=headers)

            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.post("https://api.openai.com/v1/chat/completions").mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "choices": [
                                {"message": {"role": "assistant", "content": json.dumps(recovered_decision)}}
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 45},
                        },
                    )
                )
                mock_http.get("https://api.github.com/search/issues").mock(
                    return_value=httpx.Response(200, json={"items": []})
                )
                mock_http.post(
                    "https://api.github.com/repos/acme-cloud/core-platform/issues"
                ).mock(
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
                        mcp_caller=StreamableMCPCaller(http_client_factory=_mcp_factory),
                        llm_router=LLMRouter(settings=settings, http_client=llm_http),
                    )
                    replayed_evt = arq_pool.enqueued_jobs[0][1][0]
                    recovered = await process_webhook_event(
                        {"job_try": 1, "max_tries": 3},
                        replayed_evt,
                        str(tenant_a.org_id),
                        agent=agent,
                    )

        assert recovered["status"] == "succeeded"
        run_get = await api_client.get(
            f"/api/runs/{run_id}",
            headers={"Authorization": f"Bearer {tenant_a.api_key}"},
        )
        assert run_get.status_code == 200
        assert run_get.json()["status"] == "succeeded"
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
