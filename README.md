# Multi-Tenant B2B Customer Escalation & Issue-Sync Engine

Production-grade Python 3.12 asynchronous escalation triage and issue-sync platform featuring PostgreSQL Row-Level Security (RLS), HMAC-verified webhook ingestion, `arq` + Redis async queuing with DLQ replay, `outbound_actions` idempotency, resilient LLM failover (`OpenAI -> Anthropic -> Local OpenAI-Compatible -> Rule Fallback`), and JWT-locked Streamable HTTP MCP servers.

## Quick Start

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Boot the multi-container stack (`postgres`, `redis`, `migrate`, `mcp-crm`, `mcp-github-slack`, `api`, `worker`):
   ```bash
   make up
   ```
3. Seed demo tenants (Org A & Org B) and print their `sk_live_*` API keys:
   ```bash
   make seed
   ```
4. Run tests and evaluations:
   ```bash
   make test
   make eval
   ```
5. Open the Ops Dashboard at `http://localhost:8000/`.

## Local Development (Without Docker)

```bash
uv sync --extra dev --python 3.12
make verify-imports
make test-local
make eval-local
```
