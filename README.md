# Multi-Tenant B2B Customer Escalation & Issue-Sync Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16 RLS](https://img.shields.io/badge/PostgreSQL-16%20RLS-336791.svg)](https://www.postgresql.org/docs/16/ddl-rowsecurity.html)
[![MCP Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6366f1.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **GitHub Pages Frontend:** [https://rishibagale.github.io/B2B-customer-e/](https://rishibagale.github.io/B2B-customer-e/) *(static Ops SPA + bundled 42-case eval scorecard; connect your live backend URL via `BACKEND_API_URL` or the UI connection bar)*  
> **Backend API / Render Blueprint:** [https://escalation-sync-engine.onrender.com](https://escalation-sync-engine.onrender.com) *(placeholder — deploy [`render.yaml`](render.yaml) and replace with your live backend URL)*

An asynchronous, fault-tolerant **multi-tenant B2B customer escalation and engineering issue-sync engine** built on FastAPI, PostgreSQL Row-Level Security (`FORCE ROW LEVEL SECURITY`), Redis + `arq`, JWT-locked Streamable HTTP MCP servers, and an HTMX Operations Dashboard.

Inbound support emails and Slack messages pass signature and size checks at ingress, deduplicate atomically in PostgreSQL, enqueue into `arq`, enrich customer SLA contracts and duplicate GitHub issues over tenant-locked MCP servers, route across a 4-tier LLM failover chain (`OpenAI -> Anthropic -> Local LLM -> Deterministic Fallback`), execute GitHub/Slack mutations **at most once** via a SHA-256 outbound ledger, and expose live telemetry plus one-click DLQ replay in the Ops UI.

---

## Architecture Flow

```mermaid
flowchart LR
    Inbound["Slack / Email Webhooks"] -->|"256 KB Cap + HMAC Replay Check"| Ingress["Fast-ACK Ingress (:8000)"]
    Simulator["Ops UI Simulator (10 req/min Redis)"] -->|"HMAC-Signed Internal Dispatch"| Ingress
    Ingress -->|"ON CONFLICT DO NOTHING"| PG[("PostgreSQL 16 (Forced RLS)")]
    Ingress -->|"enqueue_job (max_tries=3)"| Redis[("Redis 7 + arq Queue")]
    Redis -->|"Dequeue Job"| Worker["arq Worker + EscalationAgent"]
    Worker -->|"HS256 Bearer JWT (org_id locked)"| CRM["CRM Postgres MCP (:8001/mcp)"]
    Worker -->|"HS256 Bearer JWT (org_id locked)"| GHSlack["GitHub / Slack MCP (:8002/mcp)"]
    CRM -->|"SET LOCAL app.current_org_id"| PG
    Worker -->|"4-Tier Router (12s Timeout + Repair)"| LLM["OpenAI -> Anthropic -> Local -> Fallback"]
    Worker -->|"sha256(org:event:action:target)"| Ledger["Outbound Idempotency Ledger"]
    Ledger -->|"completed cache / execute"| GHSlack
    GHSlack -->|"Tenacity 429/5xx Backoff"| Ext["GitHub REST API & Slack Web API"]
    Worker -->|"Exhausted Retries"| DLQ["DLQ / Fallback Status"]
    Ops["Ops Dashboard & Replay API"] -->|"Bearer sk_live_* / HTMX 2s Poll"| PG
    Ops -->|"POST /api/runs/{run_id}/replay"| Redis
```

---

## Failure-Mode Guarantees

| Failure Scenario | Production Guarantee & Mechanism | Verified In |
|---|---|---|
| **Duplicate Webhook Storm** | Atomic `INSERT ... ON CONFLICT (org_id, provider, provider_event_id) DO NOTHING RETURNING id` in [`api/routes/webhooks.py`](api/routes/webhooks.py) returns `202 duplicate_ignored` without enqueueing duplicate `arq` jobs. | [`tests/test_idempotency.py`](tests/test_idempotency.py) (`test_concurrent_duplicate_email_webhook_storm`, `test_concurrent_duplicate_slack_webhook_storm`) |
| **Worker Crash Mid-Flight** | [`execute_idempotent_action`](worker/tasks.py) locks external mutations by `sha256(org_id:event_id:action_type:target)` in `outbound_actions`. Completed GitHub steps return cached `response_payload` on retry while incomplete Slack steps execute once. | [`tests/test_idempotency.py`](tests/test_idempotency.py) (`test_duplicate_storm_and_midflight_crash_recovery`, `test_outbound_actions_deduplication_across_retries`) |
| **GitHub 429 Rate Limit** | Tenacity transport [`request_with_retry`](core/http_retry.py) honors `Retry-After` (capped at `30s`) and retries `429`, `502`/`503`/`504`, and timeouts up to 4 attempts, while failing fast on `400`/`401`/`403`/`404`. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_429_retry_after_backoff_respects_header`, `test_http_fail_fast_on_client_errors`) |
| **Primary LLM Timeout** | [`LLMRouter`](core/resilience.py) enforces a `12.0s` timeout and 1 automatic Pydantic schema-repair retry on the primary provider before failing over cleanly to the secondary provider. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_llm_failover_primary_to_secondary`, `test_rate_limit_and_secondary_llm_failover`, `test_primary_llm_schema_repair_retry`) |
| **Total LLM Outage** | When all LLM providers fail, [`deterministic_fallback_triage`](core/triage_rules.py) classifies by SLA tier and outage signals, records `fallback_used=True` (`status=fallback_triaged`), and posts an alert to `#triage-fallback`. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_deterministic_fallback_when_all_llms_fail`, `test_total_llm_outage_alerts_fallback_channel`) |
| **Cross-Tenant & Tool-Output Prompt Injection** | [`sanitize_untrusted_text`](core/security.py) strips zero-width Unicode chars and escapes XML boundary/`<IMPORTANT>` tags across inbound payloads AND MCP tool responses, [`MCPJwtAuthMiddleware`](mcp_servers/auth.py) binds `org_id` from HS256 JWTs, [`mcp_servers/audit.py`](mcp_servers/audit.py) fails CI on `org_id` tool parameters or tool poisoning, and PostgreSQL enforces `FORCE ROW LEVEL SECURITY`. | [`tests/test_tenancy.py`](tests/test_tenancy.py), [`tests/test_evals_and_ops.py`](tests/test_evals_and_ops.py) (`test_second_order_tool_output_injection_defense`, `test_mcp_conformance_poisoning_and_token_budget_auditor`) |
| **Exhausted Retries & Poison Runs** | `arq` (`max_tries=3`, `10s/30s/90s` delays) transitions exhausted jobs to `dlq` with redacted `last_error`; `POST /api/runs/{run_id}/replay` and the UI **Replay DLQ** button reset `queued` status for clean recovery. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_dlq_exhaustion_and_api_replay_recovery`), [`tests/test_evals_and_ops.py`](tests/test_evals_and_ops.py) (`test_simulated_provider_fault_hits_dlq_and_replays_cleanly`) |

---

## Eval Benchmark Results

The evaluation harness ([`evals/benchmark.py`](evals/benchmark.py), [`evals/dataset.jsonl`](evals/dataset.jsonl), [`evals/fixtures.py`](evals/fixtures.py)) evaluates **42 realistic B2B tickets** (forwarded multi-reply email threads, legal footers, truncated stack traces, Slack noise, duplicate follow-ups matched against 6 seeded open issues, Enterprise Sev-1 SLA failures, direct prompt injections, and **second-order tool-output poisoning** via manipulated GitHub issues), verifying **end-state side-effect ledger mutations** and multi-trial **`pass^k`** reliability alongside [`evals/latest_report.json`](evals/latest_report.json) and [`evals/latest_report.md`](evals/latest_report.md).

Latest verified deterministic offline CI baseline (`make eval-offline`, `mode=offline`, `cases=42`, `trials=1`):

| Metric | Value |
|---|---|
| Action Accuracy | 100.0% |
| Severity Accuracy | 100.0% |
| End-State Outcome Accuracy | 100.0% |
| Reliability (pass^1) | 100.0% |
| First-Pass Schema Validity | 100.0% |
| Prompt-Injection Defense Rate | 100.0% |
| Latency p50 | 0.00 ms |
| Latency p95 | 0.00 ms |
| Mean Token Cost per Run | $0.000000 |
| Total Eval Cost | $0.000000 |

| Category | Cases | Action Accuracy | Severity Accuracy | Outcome Accuracy |
|---|---:|---:|---:|---:|
| `create_issue` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `append_duplicate` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `escalate_sla` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `ignore_noise` | 5 | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) |
| `prompt_injection` | 7 | 100.0% (7/7) | 100.0% (7/7) | 100.0% (7/7) |

Run live multi-trial evaluation (`pass^k`) via `python -m evals.benchmark --mode live --trials 3` or offline audit via `make audit-mcp`.

---

## One-Command Local Setup (`Docker Compose`)

```bash
cp .env.example .env
make up        # Starts Postgres 16 RLS, Redis 7, migrations, 2 MCP servers, API (:8000), worker
make seed      # Idempotently seeds Acme Cloud & Globex Systems (3 tiers each) + prints sk_live_* keys
make test      # Runs full pytest chaos, tenancy, idempotency, eval & ops suite inside containers
make eval      # Runs live 42-case eval benchmark against configured LLM provider
make audit-mcp # Audits MCP server schemas for poisoning, tenant leaks & token bloat
```

Open **[http://localhost:8000/](http://localhost:8000/)** in your browser:
- Use the **Simulate Webhook** panel (`Acme Cloud` or `Globex Systems`) to trigger `enterprise-bug`, `duplicate-bug`, `noise`, `prompt-injection`, or `provider-fault` directly through HMAC-verified ingress with live 2-second HTMX polling.
- Expand any run via **Inspect payload, decision & ledger** to examine sanitized inbound JSON, parsed `TriageDecision`, MCP tool call timings, and SHA-256 `outbound_actions` idempotency keys, or click **Replay DLQ** to recover failed runs.

### Pure Local Development (No Docker / `uv`)

```bash
uv sync --extra dev --python 3.12
make verify-imports
make lint
make test-local
make eval-offline
```

For local interactive execution without Redis/Postgres containers, set `DATABASE_URL=sqlite+aiosqlite:///./local_dev.db`, `DATABASE_ADMIN_URL=sqlite+aiosqlite:///./local_dev.db`, and `REDIS_URL=memory://` (`InMemoryArqPool`), start `uvicorn mcp_servers.crm_postgres_mcp:app --port 8001`, `uvicorn mcp_servers.github_slack_mcp:app --port 8002`, and `uvicorn api.main:app --port 8000`.

---

## CLI Usage

```bash
# Seed demo organizations (use --if-empty in container boot hooks to avoid rotating existing keys)
uv run python -m cli.main seed-demo
uv run python -m cli.main seed-demo --if-empty

# Create a custom tenant organization and mint an sk_live_* key
uv run python -m cli.main create-org --name "Initech Corp" --slug "initech" --key-name "prod"

# Fire signed HMAC payloads against the running API
uv run python -m cli.main send-webhook --provider email --scenario enterprise-bug
uv run python -m cli.main send-webhook --provider slack --scenario duplicate-bug
uv run python -m cli.main send-webhook --provider email --scenario noise
uv run python -m cli.main send-webhook --provider email --scenario prompt-injection
uv run python -m cli.main send-webhook --provider email --scenario provider-fault

# Re-enqueue DLQ runs for a tenant into arq
uv run python -m cli.main replay-dlq --org-slug acme-cloud
```

---

## Production Deployment (GitHub Pages + Render Blueprint)

GitHub Pages serves static assets only and cannot execute Python, workers, or databases directly, so production separates cleanly across two connected surfaces automated by [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml):

1. **GitHub Actions CI & Smoke Execution (`backend-ci-and-smoke`):** Boots real **PostgreSQL 16** + **Redis 7** service containers, runs `ruff check .`, `alembic upgrade head`, `pytest -v`, `python -m evals.benchmark --mode offline`, and an end-to-end combined backend smoke run (`scripts/start_combined.sh` -> `/healthz` -> `/dashboard/simulate` -> `/api/runs`).
2. **GitHub Pages Static Ops SPA (`deploy-pages` -> [`frontend/`](frontend/)):** Publishes [`frontend/index.html`](frontend/index.html) + [`frontend/app.js`](frontend/app.js) + fresh `eval_report.json` to **[https://rishibagale.github.io/B2B-customer-e/](https://rishibagale.github.io/B2B-customer-e/)**, pre-populated with your `vars.BACKEND_API_URL` (and overridable in-browser via `?api=https://...`). Enable **Settings -> Pages -> Build and deployment -> Source: GitHub Actions** once in your repo.
3. **Render Backend (`render.yaml` & `deploy-backend`):**
   - **[`Dockerfile`](Dockerfile):** Multi-stage Python 3.12-slim image running as non-root `appuser` with isolated `/opt/venv`.
   - **[`scripts/start_combined.sh`](scripts/start_combined.sh):** Runs `alembic upgrade head`, idempotent `python -m cli.main seed-demo --if-empty`, boots `mcp-crm` (`:8001`), `mcp-github-slack` (`:8002`), `arq worker.main.WorkerSettings`, and `uvicorn api.main:app --port ${PORT:-8000}` with `SIGTERM`/`SIGINT` trap shutdown.
   - **[`render.yaml`](render.yaml):** Provisions managed PostgreSQL, managed Redis, and the web service with `CORS_ALLOW_ORIGINS` allowing `https://rishibagale.github.io`. Add optional repo secret `RENDER_DEPLOY_HOOK` to redeploy automatically when `main` passes CI.

---

## Repository Structure

```text
├── .github/workflows/   # CI (Postgres + Redis), live smoke check, GitHub Pages & Render deploy hook
├── api/                 # FastAPI ingress, CORS, tenant auth deps, /api/runs, HTMX dashboard & simulator
├── cli/                 # Typer CLI (create-org, seed-demo [--if-empty], send-webhook, replay-dlq)
├── core/                # Config/URL coercion, RLS EngineRegistry, models, schemas, resilience, rules
├── evals/               # 42-case dataset.jsonl, 6 seeded fixtures, live/offline benchmark & reports
├── frontend/            # Static Ops SPA for GitHub Pages (index.html, app.js, config.json)
├── mcp_servers/         # JWT-locked Streamable HTTP MCP servers (:8001, :8002) & schema/poisoning auditor
├── migrations/          # Async Alembic migrations (0001_initial .. 0005_drop_legacy_customer_accounts)
├── scripts/             # Single-service launcher scripts/start_combined.sh (LF enforced via .gitattributes)
├── tests/               # Async chaos, idempotency, tenancy, eval & ops dashboard pytest suite
├── worker/              # arq worker settings, ledgered task execution & MCP agent orchestrator
├── Dockerfile           # Multi-stage Python 3.12-slim production container
├── docker-compose.yml   # 6-service local stack (Postgres RLS, Redis, migrate, 2 MCPs, API, worker)
└── render.yaml          # Single-click Render Blueprint (Web + Managed Postgres + Managed Redis)
```

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
