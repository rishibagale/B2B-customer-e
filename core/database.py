"""Async SQLAlchemy engine management, tenant RLS scoping, and dialect helpers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from core.config import get_settings
from core.models import ApiKey, Organization

_app_engine: AsyncEngine | None = None
_admin_engine: AsyncEngine | None = None
_app_session_factory: async_sessionmaker[AsyncSession] | None = None
_admin_session_factory: async_sessionmaker[AsyncSession] | None = None


def _build_engine(url: str) -> AsyncEngine:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_async_engine(url, **kwargs)


def configure_engines(
    app_url: str | None = None,
    admin_url: str | None = None,
    *,
    app_engine: AsyncEngine | None = None,
    admin_engine: AsyncEngine | None = None,
) -> None:
    """Configure or override global async engines (used at startup and in tests)."""
    global _app_engine, _admin_engine, _app_session_factory, _admin_session_factory
    settings = get_settings()
    _app_engine = app_engine or _build_engine(app_url or settings.database_url)
    _admin_engine = admin_engine or (
        _app_engine
        if (app_url and app_url.startswith("sqlite")) or (app_engine is not None and admin_url is None)
        else _build_engine(admin_url or settings.database_admin_url)
    )
    _app_session_factory = async_sessionmaker(_app_engine, expire_on_commit=False)
    _admin_session_factory = async_sessionmaker(_admin_engine, expire_on_commit=False)


def get_app_engine() -> AsyncEngine:
    """Return the runtime app engine (using non-superuser ``app_user`` on PostgreSQL)."""
    if _app_engine is None:
        configure_engines()
    assert _app_engine is not None
    return _app_engine


def get_admin_engine() -> AsyncEngine:
    """Return the admin engine used for migrations and tenant provisioning."""
    if _admin_engine is None:
        configure_engines()
    assert _admin_engine is not None
    return _admin_engine


def get_app_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return sessionmaker bound to ``app_engine``."""
    if _app_session_factory is None:
        configure_engines()
    assert _app_session_factory is not None
    return _app_session_factory


def get_admin_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return sessionmaker bound to ``admin_engine``."""
    if _admin_session_factory is None:
        configure_engines()
    assert _admin_session_factory is not None
    return _admin_session_factory


async def dispose_engines() -> None:
    """Dispose active SQLAlchemy connection pools cleanly."""
    global _app_engine, _admin_engine, _app_session_factory, _admin_session_factory
    if _app_engine is not None:
        await _app_engine.dispose()
    if _admin_engine is not None and _admin_engine is not _app_engine:
        await _admin_engine.dispose()
    _app_engine = None
    _admin_engine = None
    _app_session_factory = None
    _admin_session_factory = None


async def set_tenant_rls(session: AsyncSession, org_id: UUID) -> None:
    """Bind ``app.current_org_id`` transaction-locally for PostgreSQL RLS enforcement.

    Uses PostgreSQL's ``set_config(..., is_local=true)`` which executes ``SET LOCAL``
    safely with bind parameters inside the active transaction.
    """
    session.info["org_id"] = org_id
    bind = session.get_bind()
    if bind.dialect.name == "postgresql":
        await session.execute(
            text("SELECT set_config('app.current_org_id', :org_id, true)"),
            {"org_id": str(org_id)},
        )


@asynccontextmanager
async def tenant_session(org_id: UUID) -> AsyncIterator[AsyncSession]:
    """Provide an atomic transaction scoped strictly to ``org_id`` via RLS."""
    factory = get_app_session_factory()
    async with factory() as session, session.begin():
        await set_tenant_rls(session, org_id)
        yield session


@asynccontextmanager
async def admin_session() -> AsyncIterator[AsyncSession]:
    """Provide an admin transaction for CLI org creation, seeding, and migrations."""
    factory = get_admin_session_factory()
    async with factory() as session, session.begin():
        yield session


async def resolve_api_key_record(key_hash: str) -> tuple[UUID, str, UUID] | None:
    """Resolve ``(org_id, org_slug, api_key_id)`` from a SHA-256 API key hash.

    On PostgreSQL, calls the ``SECURITY DEFINER`` function ``resolve_api_key`` so the
    runtime ``app_user`` role remains strictly bound by RLS on all tenant tables.
    """
    factory = get_app_session_factory()
    async with factory() as session:
        bind = session.get_bind()
        if bind.dialect.name == "postgresql":
            row = (
                await session.execute(
                    text(
                        "SELECT org_id, org_slug, api_key_id "
                        "FROM resolve_api_key(:key_hash)"
                    ),
                    {"key_hash": key_hash},
                )
            ).first()
            if row is None:
                return None
            return UUID(str(row[0])), str(row[1]), UUID(str(row[2]))

        stmt = (
            select(ApiKey.org_id, Organization.slug, ApiKey.id)
            .join(Organization, Organization.id == ApiKey.org_id)
            .where(ApiKey.key_hash == key_hash, ApiKey.is_active.is_(True))
        )
        row = (await session.execute(stmt)).first()
        if row is None:
            return None
        return row[0], row[1], row[2]


def dialect_insert(session: AsyncSession, model: type[Any]) -> Any:
    """Return a dialect-specific ``INSERT`` statement supporting ``on_conflict_do_nothing``."""
    bind = session.get_bind()
    if bind.dialect.name == "postgresql":
        return pg_insert(model)
    return sqlite_insert(model)
