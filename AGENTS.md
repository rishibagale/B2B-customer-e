# Repository Engineering Rules

- **Multi-Tenancy & RLS:** Bind `app.current_org_id` via PostgreSQL `set_config(..., true)` inside `tenant_session` and never trust caller-supplied `org_id` arguments in API routes or MCP tool schemas; `org_id` comes exclusively from verified `sk_live_*` keys or internal HS256 MCP JWTs.
- **State Machine Invariants:** Use `EventStatus`, `RunStatus`, and `ActionStatus` `StrEnum`s—never raw status string literals. Intermediate failed attempts transition `AgentRun` to `failed`, reserving `dlq` for exhausted retries; DLQ/fallback replay reuses the reset `queued` `AgentRun` row.
- **Dependencies & Testing:** `mcp` requires `httpx2.AsyncClient` for Streamable HTTP transports; declare `httpx2` in `pyproject.toml`. In tests, keep `httpx2` isolated to ASGI MCP clients so `respx` intercepts outbound `httpx` traffic without masking MCP calls. Keep `ruff check .` green under the strict `[tool.ruff.lint]` rules in `pyproject.toml`.
