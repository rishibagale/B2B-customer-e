.PHONY: up down build logs migrate seed test test-local eval eval-offline eval-live-local audit-mcp typecheck check-all verify-imports lint

UV_PY := uv run --python 3.12

up:
	docker compose up --build -d --wait

down:
	docker compose down -v --remove-orphans

build:
	docker compose build

logs:
	docker compose logs -f --tail=100

migrate:
	docker compose run --rm migrate

seed:
	docker compose exec -T api python -m cli.main seed-demo

test:
	docker compose exec -T api pytest -v

test-local:
	$(UV_PY) pytest -v

eval:
	docker compose exec -T api python -m evals.benchmark --mode live

eval-offline:
	$(UV_PY) python -m evals.benchmark --mode offline --fail-below 1.0

eval-live-local:
	$(UV_PY) python -m evals.benchmark --mode live --trials 3

audit-mcp:
	$(UV_PY) python -m mcp_servers.audit --fail-on high

typecheck:
	$(UV_PY) pyright core api worker mcp_servers cli evals scripts tests

check-all: lint typecheck audit-mcp eval-offline test-local

verify-imports:
	$(UV_PY) python -c "import core.config, core.database, core.demo_scenarios, core.http_retry, core.models, core.schemas, core.security, core.resilience, core.telemetry, core.triage_rules, api.main, api.deps, api.routes.webhooks, api.routes.runs, api.routes.dashboard, worker.main, worker.tasks, worker.agent, mcp_servers.audit, mcp_servers.auth, mcp_servers.crm_postgres_mcp, mcp_servers.github_slack_mcp, cli.main, evals.fixtures, evals.benchmark; print('ALL_IMPORTS_OK')"

lint:
	$(UV_PY) ruff check .
