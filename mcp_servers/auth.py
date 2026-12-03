"""Internal JWT validation middleware and locked org_id ContextVar for MCP servers."""

from contextvars import ContextVar
from uuid import UUID

import jwt
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from core.config import get_settings
from core.security import InternalMCPClaims, verify_internal_mcp_jwt

_locked_mcp_claims: ContextVar[InternalMCPClaims | None] = ContextVar(
    "locked_mcp_claims", default=None
)


def get_locked_claims() -> InternalMCPClaims:
    """Return verified JWT claims for the active MCP tool invocation."""
    claims = _locked_mcp_claims.get()
    if claims is None:
        raise PermissionError("Missing authenticated internal MCP context")
    return claims


def get_locked_org_id() -> UUID:
    """Return the cryptographically locked ``org_id`` for the active MCP request."""
    return get_locked_claims().org_id


class MCPJwtAuthMiddleware:
    """Pure ASGI middleware enforcing Bearer internal JWT auth on ``/mcp`` routes."""

    def __init__(self, app: ASGIApp, *, protected_prefix: str = "/mcp") -> None:
        self.app = app
        self.protected_prefix = protected_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith(self.protected_prefix):
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        auth_bytes = headers.get(b"authorization", b"")
        auth_header = auth_bytes.decode("latin1")
        if not auth_header.startswith("Bearer "):
            resp = JSONResponse({"detail": "Missing Bearer internal MCP token"}, status_code=401)
            await resp(scope, receive, send)
            return

        token = auth_header.removeprefix("Bearer ").strip()
        settings = get_settings()
        try:
            claims = verify_internal_mcp_jwt(
                token,
                secret=settings.jwt_secret,
                algorithm=settings.jwt_algorithm,
            )
        except jwt.PyJWTError as exc:
            resp = JSONResponse(
                {"detail": f"Invalid internal MCP token: {exc}"}, status_code=401
            )
            await resp(scope, receive, send)
            return

        token_ctx = _locked_mcp_claims.set(claims)
        try:
            await self.app(scope, receive, send)
        finally:
            _locked_mcp_claims.reset(token_ctx)
