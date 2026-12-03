"""FastAPI dependencies for tenant authentication and RLS-scoped database sessions."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import resolve_api_key_record, tenant_session
from core.security import API_KEY_PREFIX, hash_api_key


@dataclass(frozen=True)
class TenantContext:
    """Authenticated tenant context derived from a Bearer ``sk_live_*`` API key."""

    org_id: UUID
    org_slug: str
    api_key_id: UUID


async def get_tenant_context(
    authorization: Annotated[str | None, Header()] = None,
) -> TenantContext:
    """Resolve ``org_id`` strictly from a valid ``Bearer sk_live_*`` API key."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer API key",
        )
    raw_key = authorization.removeprefix("Bearer ").strip()
    if not raw_key.startswith(API_KEY_PREFIX):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key prefix",
        )
    record = await resolve_api_key_record(hash_api_key(raw_key))
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key",
        )
    org_id, org_slug, api_key_id = record
    return TenantContext(org_id=org_id, org_slug=org_slug, api_key_id=api_key_id)


TenantDep = Annotated[TenantContext, Depends(get_tenant_context)]


async def get_tenant_db(tenant: TenantDep) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession bound to ``tenant.org_id`` via RLS."""
    async with tenant_session(tenant.org_id) as session:
        yield session


def get_arq_pool(request: Request) -> Any:
    """Retrieve the shared arq Redis pool from FastAPI application state."""
    return request.app.state.arq_pool


ArqPoolDep = Annotated[Any, Depends(get_arq_pool)]
