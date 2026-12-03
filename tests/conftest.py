"""Shared async DB, Redis/arq, and HTTP client fixtures supporting Postgres RLS and SQLite fallback."""

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import pytest
from arq import create_pool
from arq.connections import RedisSettings
from asgi_lifespan import LifespanManager
from sqlalchemy import delete

from api.main import app as fastapi_app
from core.database import admin_session, configure_engines, dispose_engines, get_app_engine
from core.models import ApiKey, Base, Customer, CustomerTier, Organization
from core.security import generate_api_key


@dataclass
class TenantFixture:
    """Isolated test organization with API key and customer domain."""

    org_id: UUID
    slug: str
    api_key: str
    domain: str


class SpyArqPool:
    """Wraps either a real ArqRedis pool or FakeRedis to record enqueued jobs cleanly."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.enqueued_jobs: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def ping(self) -> bool:
        return bool(await self._inner.ping())

    async def enqueue_job(
        self, function: str, *args: Any, _job_id: str | None = None, **kwargs: Any
    ) -> Any:
        self.enqueued_jobs.append((function, args, {"_job_id": _job_id, **kwargs}))
        if hasattr(self._inner, "enqueue_job"):
            return await self._inner.enqueue_job(function, *args, _job_id=_job_id, **kwargs)
        return type("FakeJob", (), {"job_id": _job_id or str(uuid4())})()

    async def aclose(self) -> None:
        await self._inner.aclose()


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
    """Configure async DB engine: live PostgreSQL RLS when TEST_DATABASE_URL is set, else aiosqlite."""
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
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        yield "sqlite"
        await dispose_engines()


@pytest.fixture
async def arq_pool() -> AsyncIterator[SpyArqPool]:
    """Provide real Redis arq pool when TEST_REDIS_URL is set, else FakeRedis."""
    test_redis_url = os.getenv("TEST_REDIS_URL")
    if test_redis_url:
        inner = await create_pool(_parse_redis_settings(test_redis_url))
    else:
        inner = fakeredis.aioredis.FakeRedis(decode_responses=True)

    pool = SpyArqPool(inner)
    try:
        yield pool
    finally:
        await pool.aclose()


@pytest.fixture
async def isolated_tenants(db_setup: str) -> AsyncIterator[tuple[TenantFixture, TenantFixture]]:
    """Provision two isolated organizations (Org A and Org B) and clean them up afterward."""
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
                Customer(
                    org_id=org_a_id,
                    domain="stripe-enterprise.com",
                    company_name="Stripe Enterprise",
                    tier=CustomerTier.ENTERPRISE,
                    arr_usd=240000,
                    sla_minutes=30,
                    github_repo="acme-cloud/core-platform",
                    slack_channel="#escalations-enterprise",
                ),
                Customer(
                    org_id=org_b_id,
                    domain="wayne-enterprise.com",
                    company_name="Wayne Enterprises",
                    tier=CustomerTier.GROWTH,
                    arr_usd=48000,
                    sla_minutes=240,
                    github_repo="globex-systems/cloud-api",
                    slack_channel="#escalations-growth",
                ),
            ]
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
        async with admin_session() as session:
            await session.execute(
                delete(Organization).where(Organization.id.in_([org_a_id, org_b_id]))
            )


@pytest.fixture
async def api_client(
    db_setup: str, arq_pool: SpyArqPool
) -> AsyncIterator[httpx.AsyncClient]:
    """HTTP client wired to FastAPI lifespan with configured DB and SpyArqPool."""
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
