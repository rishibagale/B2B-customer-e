"""Async SQLAlchemy engine registry and transaction-scoped RLS helpers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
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


@dataclass(slots=True)
class _EngineRegistry:
    app_engine: AsyncEngine | None = None
    admin_engine: AsyncEngine | None = None
    app_session_factory: async_sessionmaker[AsyncSession] | None = None
    admin_session_factory: async_sessionmaker[AsyncSession] | None = None


_registry = _EngineRegistry()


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
    """Initialize or replace shared async engines and session factories."""
    settings = get_settings()
    resolved_app = app_engine or _build_engine(app_url or settings.database_url)
    use_shared_sqlite = bool(app_url and app_url.startswith("sqlite")) or (
        app_engine is not None and admin_url is None
    )
    resolved_admin = admin_engine or (
        resolved_app
        if use_shared_sqlite
        else _build_engine(admin_url or settings.effective_admin_database_url)
    )
    _registry.app_engine = resolved_app
    _registry.admin_engine = resolved_admin
    _registry.app_session_factory = async_sessionmaker(resolved_app, expire_on_commit=False)
    _registry.admin_session_factory = async_sessionmaker(resolved_admin, expire_on_commit=False)


def get_app_engine() -> AsyncEngine:
    """Return the runtime engine (bound to non-superuser ``app_user`` on PostgreSQL)."""
    if _registry.app_engine is None:
        configure_engines()
    if _registry.app_engine is None:
        raise RuntimeError("App database engine failed to initialize")
    return _registry.app_engine


def get_admin_engine() -> AsyncEngine:
    """Return the admin engine used for migrations and tenant provisioning."""
    if _registry.admin_engine is None:
        configure_engines()
    if _registry.admin_engine is None:
        raise RuntimeError("Admin database engine failed to initialize")
    return _registry.admin_engine


def get_app_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return sessionmaker bound to the app engine."""
    if _registry.app_session_factory is None:
        configure_engines()
    if _registry.app_session_factory is None:
        raise RuntimeError("App session factory failed to initialize")
    return _registry.app_session_factory


def get_admin_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return sessionmaker bound to the admin engine."""
    if _registry.admin_session_factory is None:
        configure_engines()
    if _registry.admin_session_factory is None:
        raise RuntimeError("Admin session factory failed to initialize")
    return _registry.admin_session_factory


async def dispose_engines() -> None:
    """Close and reset active database connection pools."""
    if _registry.app_engine is not None:
        await _registry.app_engine.dispose()
    if _registry.admin_engine is not None and _registry.admin_engine is not _registry.app_engine:
        await _registry.admin_engine.dispose()
    _registry.app_engine = None
    _registry.admin_engine = None
    _registry.app_session_factory = None
    _registry.admin_session_factory = None


async def set_tenant_rls(session: AsyncSession, org_id: UUID) -> None:
    """Bind ``app.current_org_id`` to the active PostgreSQL transaction."""
    session.info["org_id"] = org_id
    bind = session.get_bind()
    if bind.dialect.name == "postgresql":
        # Parameterized set_config(..., is_local=true) avoids string interpolation in SET LOCAL.
        await session.execute(
            text("SELECT set_config('app.current_org_id', :org_id, true)"),
            {"org_id": str(org_id)},
        )


@asynccontextmanager
async def tenant_session(org_id: UUID) -> AsyncIterator[AsyncSession]:
    """Yield an atomic transaction bound to ``org_id`` via RLS."""
    factory = get_app_session_factory()
    async with factory() as session, session.begin():
        await set_tenant_rls(session, org_id)
        yield session


@asynccontextmanager
async def admin_session() -> AsyncIterator[AsyncSession]:
    """Yield an admin transaction for migrations and tenant provisioning."""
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
