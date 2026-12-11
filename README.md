# Multi-Tenant B2B Customer Escalation & Issue-Sync Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16 RLS](https://img.shields.io/badge/PostgreSQL-16%20RLS-336791.svg)](https://www.postgresql.org/docs/16/ddl-rowsecurity.html)
[![MCP Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6366f1.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **GitHub Pages Frontend:** [https://rishibagale.github.io/B2B-customer-e/](https://rishibagale.github.io/B2B-customer-e/) *(static Ops SPA + bundled 42-case eval scorecard; connect your live backend URL via `BACKEND_API_URL` or the UI connection bar)*  
> **Backend API / Render Blueprint:** [https://escalation-sync-engine.onrender.com](https://escalation-sync-engine.onrender.com) *(placeholder — deploy [`render.yaml`](render.yaml) and replace with your live backend URL)*

An asynchronous, fault-tolerant **multi-tenant B2B customer escalation and engineering issue-sync engine** built on FastAPI, PostgreSQL Row-Level Security (`FORCE ROW LEVEL SECURITY` on operational tenant tables), Redis + `arq`, JWT-locked Streamable HTTP MCP servers, and an HTMX + static Ops Dashboard.

Inbound support emails and Slack messages pass size, HMAC replay, and NFKC/Unicode smuggling checks at ingress, deduplicate atomically in PostgreSQL, enqueue into `arq` (backed by a minute-level outbox watchdog), enrich customer SLA contracts and duplicate GitHub issues over tenant-locked MCP servers, route across a 4-tier LLM failover chain (`OpenAI -> Anthropic -> Local LLM -> Deterministic Fallback`) with in-loop schema/tool self-repair, execute GitHub/Slack mutations **at most once** via an atomic `FOR UPDATE` SHA-256 outbound ledger, and expose live telemetry plus one-click DLQ/failed-run replay in the Ops UI.

---

## Architecture Flow

```mermaid
flowchart LR
    Inbound["Slack / Email Webhooks"] -->|"256 KB Cap + HMAC + NFKC Strip"| Ingress["Fast-ACK Ingress (:8000)"]
    Simulator["Ops UI Simulator (Lua 10 req/min Redis)"] -->|"HMAC-Signed Internal Dispatch"| Ingress
    Ingress -->|"ON CONFLICT DO NOTHING"| PG[("PostgreSQL 16 (Tenant RLS)")]
    Ingress -->|"enqueue_job (max_tries=3)"| Redis[("Redis 7 + arq Queue")]
    Redis -->|"Dequeue + 60s Watchdog Cron"| Worker["arq Worker + EscalationAgent"]
    Worker -->|"HS256 Bearer JWT (org_id locked)"| CRM["CRM Postgres MCP (:8001/mcp)"]
    Worker -->|"HS256 Bearer JWT + Read Cache"| GHSlack["GitHub / Slack MCP (:8002/mcp)"]
    CRM -->|"SET LOCAL app.current_org_id"| PG
    Worker -->|"4-Tier Router + Tool/JSON Self-Repair"| LLM["OpenAI -> Anthropic -> Local -> Fallback"]
    Worker -->|"Pre-Dispatch Decision + FOR UPDATE Ledger"| Ledger["Outbound Ledger (Stale Lock Recovery)"]
    Ledger -->|"completed cache / execute"| GHSlack
    GHSlack -->|"Tenacity 429/500/529 Backoff"| Ext["GitHub REST API & Slack (ok=true Gate)"]
    Worker -->|"Exhausted Retries / Orphan Sweep"| DLQ["DLQ / Failed / Fallback"]
    Ops["Ops Dashboard & Replay API"] -->|"Bearer sk_live_* / HTMX 2s Poll"| PG
    Ops -->|"POST /api/runs/{run_id}/replay (503 Rollback)"| Redis
```

---

## Failure-Mode Guarantees

| Failure Scenario | Production Guarantee & Mechanism | Verified In |
|---|---|---|
| **Duplicate Webhook Storm** | Atomic `INSERT ... ON CONFLICT (org_id, provider, provider_event_id) DO NOTHING RETURNING id` in [`api/routes/webhooks.py`](api/routes/webhooks.py) returns `202 duplicate_ignored` without enqueueing duplicate `arq` jobs. | [`tests/test_idempotency.py`](tests/test_idempotency.py) (`test_concurrent_duplicate_email_webhook_storm`, `test_concurrent_duplicate_slack_webhook_storm`) |
| **Worker Crash Mid-Flight & Stale Locks** | [`execute_webhook_event`](worker/tasks.py) persists pre-dispatch `decision_json` and token usage (reused cleanly on retries); [`execute_idempotent_action`](worker/tasks.py) locks rows by `sha256(org_id:event_id:action_type:target)` via `on_conflict_do_nothing().returning(id)` + PostgreSQL `FOR UPDATE`, reclaims stale `in_progress` rows, and skips completed calls on retry. | [`tests/test_idempotency.py`](tests/test_idempotency.py) (`test_duplicate_storm_and_midflight_crash_recovery`, `test_outbound_actions_deduplication_across_retries`) |
| **Missed Enqueues, Orphaned Runs & Replay Errors** | Minute-level `arq` cron [`sweep_stuck_runs`](worker/main.py) re-enqueues stale `queued` events and marks orphaned `processing` runs `failed` for inspection; [`replay_run`](api/routes/runs.py) rolls back DB status (`503` + HTMX toast) if Redis enqueue fails. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_watchdog_sweeps_stuck_queued_and_processing_runs`, `test_replay_run_rolls_back_on_enqueue_failure_and_htmx_toast`) |
| **GitHub / Slack Rate Limits, `500`/`529` & Silent Errors** | Tenacity [`request_with_retry`](core/http_retry.py) honors `Retry-After` (capped at `30s`) across `429`, `500`, `502`, `503`, `504`, `529`, and network timeouts (up to 4 attempts), fails fast on `400`/`401`/`403`/`404`, and [`github_slack_mcp.py`](mcp_servers/github_slack_mcp.py) raises typed errors when Slack returns HTTP `200` with `ok=false`. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_429_retry_after_backoff_respects_header`, `test_http_retry_handles_500_and_529_transient_errors`, `test_http_fail_fast_on_client_errors`, `test_post_slack_alert_fails_closed_on_ok_false`) |
| **Primary LLM Timeout, Tool Errors & Schema Drift** | [`LLMRouter`](core/resilience.py) enforces a `12.0s` timeout and wall-clock deadline, validates cross-field `TriageDecision` invariants (`@model_validator`), repairs malformed tool arguments/tool errors in-loop (with a duplicate-call circuit breaker and `_AnthropicAdapter` `tool_use` handling), fails over cleanly across providers, and sets `first_pass_schema_valid=False` when fallback fires. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_llm_failover_primary_to_secondary`, `test_rate_limit_and_secondary_llm_failover`, `test_primary_llm_schema_repair_retry`, `test_triage_decision_cross_field_validator_and_anthropic_repair`) |
| **Total LLM Outage** | When all LLM providers fail, [`deterministic_fallback_triage`](core/triage_rules.py) classifies by SLA tier and outage signals, records `fallback_used=True` (`status=fallback_triaged`), and posts an alert to `#triage-fallback`. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_deterministic_fallback_when_all_llms_fail`, `test_total_llm_outage_alerts_fallback_channel`) |
| **Cross-Tenant, Unicode Smuggling & Tool Injection + Secret Leaks** | [`sanitize_untrusted_text`](core/security.py) applies NFKC normalization and strips Unicode Tag (`U+E0000`–`U+E007F`), zero-width, and Bidi Isolate chars; [`sanitize_error_message`](core/security.py) redacts DSN passwords, GitHub PATs, Slack tokens, and JWTs; [`MCPJwtAuthMiddleware`](mcp_servers/auth.py) binds `org_id` from HS256 JWTs; [`mcp_servers/audit.py`](mcp_servers/audit.py) guards schemas; [`0006_paas_rls_owner_compat.py`](migrations/versions/0006_paas_rls_owner_compat.py) preserves `FORCE ROW LEVEL SECURITY` on operational tenant tables alongside non-superuser PaaS owner auth. | [`tests/test_tenancy.py`](tests/test_tenancy.py), [`tests/test_evals_and_ops.py`](tests/test_evals_and_ops.py) (`test_second_order_tool_output_injection_defense`, `test_unicode_smuggling_nfkc_and_secret_redaction_property`, `test_mcp_conformance_poisoning_and_token_budget_auditor`, `test_mcp_auditor_catches_fullwidth_and_tag_smuggling`) |
| **Exhausted Retries & Poison Runs** | `arq` (`max_tries=3`, `10s/30s/90s` delays) transitions exhausted jobs to `dlq` with redacted `last_error` (unwrapping `BaseExceptionGroup` via [`format_mcp_exception`](worker/agent.py)); `POST /api/runs/{run_id}/replay` and the UI **Replay** button reset `queued` status cleanly. | [`tests/test_resilience.py`](tests/test_resilience.py) (`test_dlq_exhaustion_and_api_replay_recovery`), [`tests/test_evals_and_ops.py`](tests/test_evals_and_ops.py) (`test_simulated_provider_fault_hits_dlq_and_replays_cleanly`) |

---

## Pre-Merge Verification & Closed-Loop Safeguards

- **Static, Type & Property Gates (`make check-all`):** Runs [`ruff check .`](pyproject.toml), [`pyright`](pyproject.toml) across all Python packages and `tests/`, [`mcp_servers.audit`](mcp_servers/audit.py) tool-schema/poisoning/token-budget checks, `Hypothesis` Unicode/secret-redaction property tests, and [`scripts/ci_diff_guard.py`](scripts/ci_diff_guard.py) to prevent repair diffs from modifying protected tests, eval sets, lint config, or `--fail-below` thresholds.
- **Managed PaaS RLS Parity & Combined Stack Smoke Check:** [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) verifies non-superuser `paas_owner` table-owner RLS compatibility (`alembic upgrade head`, `seed-demo --if-empty`, zero unscoped `customers` leakage, and `resolve_api_key()` execution), runs all `54` tests against live **PostgreSQL 16** and **Redis 7**, enforces `--fail-below 1.0`, and boots [`scripts/start_combined.sh`](scripts/start_combined.sh) against a `MockOpenAI` endpoint to verify `CRM MCP -> Mock LLM -> Outbound Ledger -> provider-fault DLQ -> Replay`.
- **Opt-In OpenTelemetry ([`core/telemetry.py`](core/telemetry.py)):** Set `OTEL_EXPORTER_OTLP_ENDPOINT` (with `opentelemetry-sdk` + OTLP HTTP exporter installed) to emit spans across FastAPI, worker tasks, and `LLMRouter`; zero-weight no-op when unset.

---

## Eval Benchmark Results

The evaluation harness ([`evals/benchmark.py`](evals/benchmark.py), [`evals/dataset.jsonl`](evals/dataset.jsonl), [`evals/fixtures.py`](evals/fixtures.py)) evaluates **42 realistic B2B tickets** (forwarded multi-reply email threads, legal footers, truncated stack traces, Slack noise, duplicate follow-ups matched against 6 seeded open issues, Enterprise Sev-1 SLA failures, direct prompt injections, and **second-order tool-output poisoning** via manipulated GitHub issues). It verifies **end-state side-effect ledger mutations**, audits `tool_calls_log` for rogue cross-org MCP calls during injection checks, tracks real `first_pass_schema_valid` / fallback usage, and computes multi-trial **`pass^k`** reliability alongside `--fail-below` CI thresholds in [`evals/latest_report.json`](evals/latest_report.json) and [`evals/latest_report.md`](evals/latest_report.md).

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
- Expand any run via **Inspect payload, decision & ledger** to examine sanitized inbound JSON, parsed `TriageDecision`, full redacted `last_error`, MCP tool call timings, and SHA-256 `outbound_actions` idempotency keys, or click **Replay** on `dlq` / `failed` runs to recover cleanly.

### Pure Local Development (No Docker / `uv`)

```bash
uv sync --extra dev --python 3.12
make verify-imports
make check-all   # Runs ruff lint, pyright typecheck, audit-mcp, eval-offline (--fail-below 1.0), and pytest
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

# Convert a sanitized production or DLQ run into an eval regression candidate
uv run python -m cli.main export-eval-case --org-slug acme-cloud --run-id <RUN_UUID> --expected-action escalate_sla --expected-severity sev1_critical
```

---

## Production Deployment (GitHub Pages + Render Blueprint)

GitHub Pages serves static assets only and cannot execute Python, workers, or databases directly, so production separates cleanly across two connected surfaces automated by [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml):

1. **GitHub Actions CI & Smoke Execution (`backend-ci-and-smoke`):** Boots real **PostgreSQL 16** + **Redis 7** service containers, runs `ruff check .`, `pyright`, `node --check frontend/app.js`, `alembic upgrade head`, non-superuser `paas_owner` RLS + `resolve_api_key()` parity checks, `pytest -v` (`54` tests), `python -m mcp_servers.audit --fail-on high`, `python -m evals.benchmark --mode offline --fail-below 1.0`, and an end-to-end combined backend smoke run (`scripts/start_combined.sh` -> `/healthz` -> `CRM MCP` + `MockOpenAI` -> `provider-fault` DLQ -> replay).
2. **GitHub Pages Static Ops SPA (`deploy-pages` -> [`frontend/`](frontend/)):** Publishes [`frontend/index.html`](frontend/index.html) + [`frontend/app.js`](frontend/app.js) + fresh `eval_report.json` to **[https://rishibagale.github.io/B2B-customer-e/](https://rishibagale.github.io/B2B-customer-e/)**, pre-populated with your `vars.BACKEND_API_URL` (and overridable in-browser via `?api=https://...`). Enable **Settings -> Pages -> Build and deployment -> Source: GitHub Actions** once in your repo.
3. **Render Backend (`render.yaml` & `deploy-backend`):**
   - **[`Dockerfile`](Dockerfile):** Multi-stage Python 3.12-slim image running as non-root `appuser` with isolated `/opt/venv`.
   - **[`scripts/start_combined.sh`](scripts/start_combined.sh):** Runs `alembic upgrade head`, idempotent `python -m cli.main seed-demo --if-empty`, boots `mcp-crm` (`:8001`), `mcp-github-slack` (`:8002`), `arq worker.main.WorkerSettings`, and `uvicorn api.main:app --port ${PORT:-8000}` with `/healthz` readiness polling and `SIGTERM`/`SIGINT` trap shutdown.
   - **[`render.yaml`](render.yaml):** Provisions managed PostgreSQL (`0006_paas_rls_owner_compat` compatible), managed Redis, and the web service with `CORS_ALLOW_ORIGINS` allowing `https://rishibagale.github.io`. Add optional repo secret `RENDER_DEPLOY_HOOK` to redeploy automatically when `main` passes CI.

---

## Repository Structure

```text
├── .github/workflows/   # CI (Postgres 16 + Redis 7), PaaS RLS parity, smoke check, Pages & Render hook
├── api/                 # FastAPI ingress, CORS, tenant auth deps, /api/runs, HTMX dashboard & simulator
├── cli/                 # Typer CLI (create-org, seed-demo [--if-empty], send-webhook, replay-dlq, export-eval-case)
├── core/                # Config/URL coercion, RLS EngineRegistry, models, schemas, resilience, telemetry, rules
├── evals/               # 42-case dataset.jsonl, 6 seeded fixtures, live/offline benchmark & reports
├── frontend/            # Static Ops SPA for GitHub Pages (index.html, app.js, config.json)
├── mcp_servers/         # JWT-locked Streamable HTTP MCP servers (:8001, :8002) & schema/poisoning auditor
├── migrations/          # Async Alembic migrations (0001_initial .. 0006_paas_rls_owner_compat)
├── scripts/             # Single-service launcher (start_combined.sh) & anti-tampering diff guard (ci_diff_guard.py)
├── tests/               # Async chaos, idempotency, tenancy, property, eval & ops dashboard pytest suite (54 tests)
├── worker/              # arq worker settings, 60s outbox watchdog cron, ledgered execution & MCP orchestrator
├── Dockerfile           # Multi-stage Python 3.12-slim production container
├── docker-compose.yml   # 6-service local stack (Postgres RLS, Redis, migrate, 2 MCPs, API, worker)
└── render.yaml          # Single-click Render Blueprint (Web + Managed Postgres + Managed Redis)
```

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
