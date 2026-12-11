"""Shared pytest fixtures for isolated tenants, ASGI MCP servers, and queue spies."""

import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import httpx2  # Keeps internal ASGI MCP calls separate from respx hooks on httpx.
import pytest
from arq import create_pool
from arq.connections import RedisSettings
from asgi_lifespan import LifespanManager
from sqlalchemy import delete, event

from api.main import app as fastapi_app
from core.config import get_settings
from core.database import (
    admin_session,
    configure_engines,
    dispose_engines,
    get_app_engine,
    tenant_session,
)
from core.models import (
    AgentRun,
    ApiKey,
    Base,
    Customer,
    CustomerTier,
    Organization,
    OutboundAction,
    WebhookEvent,
)
from core.security import generate_api_key
from mcp_servers.crm_postgres_mcp import create_app as create_crm_app
from mcp_servers.github_slack_mcp import create_app as create_gh_slack_app
from worker.agent import StreamableMCPCaller


@dataclass
class TenantFixture:
    """Provisioned organization fixture for tenant isolation tests."""

    org_id: UUID
    slug: str
    api_key: str
    domain: str


class SpyArqPool:
    """Wraps a real or fake Redis pool and records every enqueued job."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.enqueued_jobs: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def ping(self) -> bool:
        return bool(await self._inner.ping())

    async def incr(self, key: str) -> int:
        return int(await self._inner.incr(key))

    async def expire(self, key: str, seconds: int) -> bool:
        return bool(await self._inner.expire(key, seconds))

    async def enqueue_job(
        self, function: str, *args: Any, _job_id: str | None = None, **kwargs: Any
    ) -> Any:
        self.enqueued_jobs.append((function, args, {"_job_id": _job_id, **kwargs}))
        if hasattr(self._inner, "enqueue_job"):
            return await self._inner.enqueue_job(function, *args, _job_id=_job_id, **kwargs)
        return type("FakeJob", (), {"job_id": _job_id or str(uuid4())})()

    async def aclose(self) -> None:
        await self._inner.aclose()


def openai_json_response(
    content_obj: dict[str, Any],
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 50,
) -> httpx.Response:
    """Build an OpenAI-compatible 200 chat completion response."""
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(content_obj)}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        },
    )


def openai_tool_call_response(
    tool_calls: list[tuple[str, str, dict[str, Any]]],
    *,
    prompt_tokens: int = 150,
    completion_tokens: int = 35,
) -> httpx.Response:
    """Build an OpenAI-compatible 200 tool-calling response."""
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                            for call_id, name, args in tool_calls
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        },
    )


def anthropic_json_response(
    content_obj: dict[str, Any],
    *,
    input_tokens: int = 110,
    output_tokens: int = 50,
) -> httpx.Response:
    """Build an Anthropic 200 messages response."""
    return httpx.Response(
        200,
        json={
            "content": [{"type": "text", "text": json.dumps(content_obj)}],
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    )


@asynccontextmanager
async def open_inprocess_mcp_harness() -> AsyncIterator[
    tuple[StreamableMCPCaller, Callable[[str, dict[str, str]], httpx2.AsyncClient]]
]:
    """Mount fresh ASGI instances of CRM and GitHub/Slack MCP servers for one test."""
    async with (
        LifespanManager(create_crm_app()) as crm_mgr,
        LifespanManager(create_gh_slack_app()) as gh_mgr,
    ):
        transports = {
            "http://crm-mcp/mcp": httpx2.ASGITransport(app=crm_mgr.app),
            "http://gh-slack-mcp/mcp": httpx2.ASGITransport(app=gh_mgr.app),
        }

        def _client_factory(url: str, headers: dict[str, str]) -> httpx2.AsyncClient:
            base = "http://crm-mcp" if "crm-mcp" in url else "http://gh-slack-mcp"
            return httpx2.AsyncClient(transport=transports[url], base_url=base, headers=headers)

        yield StreamableMCPCaller(http_client_factory=_client_factory), _client_factory


def _parse_redis_settings(redis_url: str) -> RedisSettings:
    parsed = urlparse(redis_url)
    return RedisSettings(
        host=parsed.hostname or "localhost",
        port=parsed.port or 6379,
        database=int(parsed.path.lstrip("/") or "1"),
        password=parsed.password,
        username=parsed.username,
    )


@pytest.fixture
async def db_setup(tmp_path: Any) -> AsyncIterator[str]:
    """Configure async DB engine using live Postgres RLS when provided, else aiosqlite."""
    test_db_url = os.getenv("TEST_DATABASE_URL")
    test_admin_url = os.getenv("TEST_DATABASE_ADMIN_URL")

    if test_db_url:
        configure_engines(app_url=test_db_url, admin_url=test_admin_url or test_db_url)
        yield "postgresql"
        await dispose_engines()
    else:
        sqlite_path = tmp_path / "test_engine.db"
        sqlite_url = f"sqlite+aiosqlite:///{sqlite_path.as_posix()}"
        configure_engines(app_url=sqlite_url, admin_url=sqlite_url)
        engine = get_app_engine()

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_fk_pragma(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        yield "sqlite"
        await dispose_engines()


@pytest.fixture
async def arq_pool() -> AsyncIterator[SpyArqPool]:
    """Provide real Redis arq pool when TEST_REDIS_URL is set, else FakeRedis."""
    test_redis_url = os.getenv("TEST_REDIS_URL")
    inner = (
        await create_pool(_parse_redis_settings(test_redis_url))
        if test_redis_url
        else fakeredis.aioredis.FakeRedis(decode_responses=True)
    )
    pool = SpyArqPool(inner)
    try:
        yield pool
    finally:
        await pool.aclose()


@pytest.fixture
async def isolated_tenants(db_setup: str) -> AsyncIterator[tuple[TenantFixture, TenantFixture]]:
    """Create two isolated test organizations and clean up afterward."""
    assert db_setup in ("postgresql", "sqlite")
    suffix = uuid4().hex[:8]
    org_a_id = uuid4()
    org_b_id = uuid4()
    key_a, prefix_a, hash_a = generate_api_key()
    key_b, prefix_b, hash_b = generate_api_key()

    async with admin_session() as session:
        session.add_all(
            [
                Organization(id=org_a_id, name=f"Org A {suffix}", slug=f"org-a-{suffix}"),
                Organization(id=org_b_id, name=f"Org B {suffix}", slug=f"org-b-{suffix}"),
                ApiKey(
                    org_id=org_a_id,
                    name="org-a-test",
                    key_prefix=prefix_a,
                    key_hash=hash_a,
                    is_active=True,
                ),
                ApiKey(
                    org_id=org_b_id,
                    name="org-b-test",
                    key_prefix=prefix_b,
                    key_hash=hash_b,
                    is_active=True,
                ),
            ]
        )

    async with tenant_session(org_a_id) as session:
        session.add(
            Customer(
                org_id=org_a_id,
                domain="stripe-enterprise.com",
                company_name="Stripe Enterprise",
                tier=CustomerTier.ENTERPRISE,
                arr_usd=240000,
                sla_minutes=30,
                github_repo="acme-cloud/core-platform",
                slack_channel="#escalations-enterprise",
            )
        )
    async with tenant_session(org_b_id) as session:
        session.add(
            Customer(
                org_id=org_b_id,
                domain="wayne-enterprise.com",
                company_name="Wayne Enterprises",
                tier=CustomerTier.GROWTH,
                arr_usd=48000,
                sla_minutes=240,
                github_repo="globex-systems/cloud-api",
                slack_channel="#escalations-growth",
            )
        )

    tenant_a = TenantFixture(
        org_id=org_a_id,
        slug=f"org-a-{suffix}",
        api_key=key_a,
        domain="stripe-enterprise.com",
    )
    tenant_b = TenantFixture(
        org_id=org_b_id,
        slug=f"org-b-{suffix}",
        api_key=key_b,
        domain="wayne-enterprise.com",
    )

    try:
        yield tenant_a, tenant_b
    finally:
        for oid in (org_a_id, org_b_id):
            async with tenant_session(oid) as session:
                await session.execute(delete(AgentRun).where(AgentRun.org_id == oid))
                await session.execute(delete(OutboundAction).where(OutboundAction.org_id == oid))
                await session.execute(delete(WebhookEvent).where(WebhookEvent.org_id == oid))
                await session.execute(delete(Customer).where(Customer.org_id == oid))
        async with admin_session() as session:
            await session.execute(
                delete(Organization).where(Organization.id.in_([org_a_id, org_b_id]))
            )


@pytest.fixture
async def api_client(
    db_setup: str, arq_pool: SpyArqPool
) -> AsyncIterator[httpx.AsyncClient]:
    """Return AsyncClient wired to FastAPI lifespan with configured DB and SpyArqPool."""
    assert db_setup in ("postgresql", "sqlite")
    fastapi_app.state.arq_pool = arq_pool
    try:
        async with LifespanManager(fastapi_app) as manager:
            transport = httpx.ASGITransport(app=manager.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                yield client
    finally:
        fastapi_app.state.arq_pool = None


@pytest.fixture
def live_connector_env(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None] | Any:
    """Configure DRY_RUN=false with test connector tokens and clear settings cache."""
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-test-token")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
    get_settings.cache_clear()
    try:
        yield
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
