"""Typer CLI for tenant provisioning, demo seeding, signed webhook testing, and DLQ replay."""

import asyncio
import json
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import typer
from arq import create_pool
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sqlalchemy import func, select

from core.config import get_settings
from core.database import admin_session, dialect_insert, dispose_engines, tenant_session
from core.demo_scenarios import build_scenario_payload
from core.models import (
    AgentRun,
    ApiKey,
    Customer,
    CustomerTier,
    EventStatus,
    Organization,
    RunStatus,
    WebhookEvent,
)
from core.schemas import EvalCase
from core.security import (
    compute_email_hmac_signature,
    compute_slack_signature,
    generate_api_key,
    sanitize_untrusted_text,
)
from worker.agent import normalize_webhook_payload
from worker.tasks import prepare_run_for_replay

app = typer.Typer(
    name="escalation-cli",
    help="Multi-tenant B2B Customer Escalation & Issue-Sync Engine CLI",
    no_args_is_help=True,
)
console = Console()


async def _create_org_async(name: str, slug: str, key_name: str) -> tuple[UUID, str]:
    plaintext_key, key_prefix, key_hash = generate_api_key()
    org_id = uuid4()
    async with admin_session() as session:
        existing = (
            await session.execute(select(Organization).where(Organization.slug == slug))
        ).scalar_one_or_none()
        if existing is not None:
            org_id = existing.id
        else:
            session.add(Organization(id=org_id, name=name, slug=slug))
            await session.flush()

        session.add(
            ApiKey(
                org_id=org_id,
                name=key_name,
                key_prefix=key_prefix,
                key_hash=key_hash,
                is_active=True,
            )
        )
    await dispose_engines()
    return org_id, plaintext_key


@app.command("create-org")
def create_org(
    name: str = typer.Option(..., help="Organization display name"),
    slug: str = typer.Option(..., help="URL-safe unique organization slug"),
    key_name: str = typer.Option("default", help="Label for the minted sk_live_* API key"),
) -> None:
    """Create a tenant organization (or add a key to an existing slug) and print sk_live_* once."""
    org_id, api_key = asyncio.run(_create_org_async(name, slug, key_name))
    table = Table(title="Organization Provisioned")
    table.add_column("Org ID")
    table.add_column("Slug")
    table.add_column("API Key (shown once)")
    table.add_row(str(org_id), slug, api_key)
    console.print(table)


async def _seed_demo_async(*, if_empty: bool = False) -> list[tuple[str, str, str, str]]:
    demo_specs = [
        {
            "name": "Acme Cloud",
            "slug": "acme-cloud",
            "customers": [
                (
                    "stripe-enterprise.com",
                    "Stripe Enterprise",
                    CustomerTier.ENTERPRISE,
                    240000,
                    30,
                    "acme-cloud/core-platform",
                    "#escalations-enterprise",
                ),
                (
                    "acme-growth.io",
                    "Acme Growth Partner",
                    CustomerTier.GROWTH,
                    48000,
                    240,
                    "acme-cloud/core-platform",
                    "#escalations-growth",
                ),
                (
                    "acme-starter.dev",
                    "Acme Starter Labs",
                    CustomerTier.STARTER,
                    6000,
                    1440,
                    "acme-cloud/community-issues",
                    "#escalations-starter",
                ),
            ],
        },
        {
            "name": "Globex Systems",
            "slug": "globex-systems",
            "customers": [
                (
                    "wayne-enterprise.com",
                    "Wayne Enterprises",
                    CustomerTier.ENTERPRISE,
                    240000,
                    30,
                    "globex-systems/cloud-api",
                    "#escalations-enterprise",
                ),
                (
                    "globex-growth.io",
                    "Globex Growth Co",
                    CustomerTier.GROWTH,
                    48000,
                    240,
                    "globex-systems/cloud-api",
                    "#escalations-growth",
                ),
                (
                    "globex-starter.dev",
                    "Globex Starter App",
                    CustomerTier.STARTER,
                    6000,
                    1440,
                    "globex-systems/community-issues",
                    "#escalations-starter",
                ),
            ],
        },
    ]

    provisioned: list[tuple[str, str, str, str]] = []
    for spec in demo_specs:
        org_id: UUID
        async with admin_session() as session:
            org = (
                await session.execute(select(Organization).where(Organization.slug == spec["slug"]))
            ).scalar_one_or_none()
            if org is None:
                org = Organization(id=uuid4(), name=spec["name"], slug=spec["slug"])
                session.add(org)
                await session.flush()
            org_id = org.id

            existing_key = (
                await session.execute(
                    select(ApiKey)
                    .where(ApiKey.org_id == org_id, ApiKey.is_active.is_(True))
                    .limit(1)
                )
            ).scalar_one_or_none()
            if if_empty and existing_key is not None:
                provisioned.append((spec["name"], spec["slug"], str(org_id), "(existing active key retained)"))
            else:
                plaintext, prefix, key_hash = generate_api_key()
                session.add(
                    ApiKey(
                        org_id=org_id,
                        name=f"seed-{uuid4().hex[:6]}",
                        key_prefix=prefix,
                        key_hash=key_hash,
                        is_active=True,
                    )
                )
                provisioned.append((spec["name"], spec["slug"], str(org_id), plaintext))

        async with tenant_session(org_id) as session:
            for domain, company, tier, arr, sla_min, repo, channel in spec["customers"]:
                stmt = (
                    dialect_insert(session, Customer)
                    .values(
                        id=uuid4(),
                        org_id=org_id,
                        domain=domain,
                        company_name=company,
                        tier=tier,
                        arr_usd=arr,
                        sla_minutes=sla_min,
                        github_repo=repo,
                        slack_channel=channel,
                    )
                    .on_conflict_do_nothing(index_elements=["org_id", "domain"])
                )
                await session.execute(stmt)

            existing_evt = (
                await session.execute(
                    select(WebhookEvent).where(WebhookEvent.org_id == org_id).limit(1)
                )
            ).scalar_one_or_none()
            if existing_evt is None:
                dlq_evt_id = uuid4()
                ent_domain = spec["customers"][0][0]
                session.add(
                    WebhookEvent(
                        id=dlq_evt_id,
                        org_id=org_id,
                        provider="email",
                        provider_event_id=f"seed-dlq-{spec['slug']}",
                        payload={
                            "message_id": f"seed-dlq-{spec['slug']}",
                            "from_email": f"cto@{ent_domain}",
                            "subject": "URGENT: Production SSO SAML auth failing with 500",
                            "body": "Seeded DLQ incident ready to test replay-dlq.",
                        },
                        signature_verified=True,
                        status=EventStatus.DLQ,
                        attempt_count=3,
                        last_error="Upstream 503 timeout exhausted worker retries",
                    )
                )
                await session.flush()
                session.add(
                    AgentRun(
                        id=uuid4(),
                        org_id=org_id,
                        webhook_event_id=dlq_evt_id,
                        status=RunStatus.DLQ,
                        model_used="gpt-4o-mini",
                        action_taken="pending",
                        attempt_count=3,
                        latency_ms=412.5,
                        last_error="Upstream 503 timeout exhausted worker retries",
                    )
                )

    await dispose_engines()
    return provisioned


@app.command("seed-demo")
def seed_demo(
    if_empty: bool = typer.Option(
        False,
        "--if-empty",
        help="Skip minting new API keys if demo orgs already have active keys.",
    ),
) -> None:
    """Seed Acme Cloud and Globex Systems with 3 customer contracts each and print sk_live_* keys."""
    rows = asyncio.run(_seed_demo_async(if_empty=if_empty))
    table = Table(title="Demo Tenants Seeded (3 contracts/org, API keys shown once)")
    table.add_column("Name")
    table.add_column("Slug")
    table.add_column("Org ID")
    table.add_column("Bearer API Key")
    for name, slug, org_id, key in rows:
        table.add_row(name, slug, org_id, key)
    console.print(table)


async def _mint_default_org_key(slug: str = "acme-cloud") -> str:
    """Mint a CLI demo API key for ``slug`` when ``--org-key`` is omitted."""
    plaintext, prefix, key_hash = generate_api_key()
    async with admin_session() as session:
        org = (
            await session.execute(select(Organization).where(Organization.slug == slug))
        ).scalar_one_or_none()
        if org is None:
            raise typer.BadParameter(
                f"Organization '{slug}' not found. Run `python -m cli.main seed-demo` first or pass --org-key."
            )
        session.add(
            ApiKey(
                org_id=org.id,
                name=f"cli-auto-{uuid4().hex[:6]}",
                key_prefix=prefix,
                key_hash=key_hash,
                is_active=True,
            )
        )
    await dispose_engines()
    return plaintext


@app.command("send-webhook")
def send_webhook(
    org_key: str | None = typer.Option(
        None,
        "--org-key",
        "--api-key",
        help="Tenant sk_live_* API key (if omitted, mints a key on seeded acme-cloud)",
    ),
    provider: str = typer.Option("email", "--provider", "--source", help="Webhook provider: slack | email"),
    scenario: str = typer.Option(
        "enterprise-bug",
        "--scenario",
        help="Scenario: enterprise-bug | duplicate-bug | noise | prompt-injection | provider-fault",
    ),
    url: str = typer.Option("http://localhost:8000", help="API base URL"),
    event_id: str | None = typer.Option(None, help="Optional idempotent external event ID"),
) -> None:
    """Sign and send a scenario HMAC webhook to the running API."""
    if provider not in ("slack", "email"):
        raise typer.BadParameter("provider must be 'slack' or 'email'")
    valid_scenarios = ("enterprise-bug", "duplicate-bug", "noise", "prompt-injection", "provider-fault")
    if scenario not in valid_scenarios:
        raise typer.BadParameter(
            "scenario must be enterprise-bug | duplicate-bug | noise | prompt-injection | provider-fault"
        )

    resolved_key = org_key or asyncio.run(_mint_default_org_key("acme-cloud"))
    if not org_key:
        console.print(f"[cyan]Auto-minted Acme Cloud key (paste into Ops Dashboard):[/cyan] {resolved_key}")

    settings = get_settings()
    ts = str(int(time.time()))
    ext_id = event_id or f"cli-{scenario}-{uuid4().hex[:8]}"
    payload, route_path = build_scenario_payload(
        provider=provider,  # type: ignore[arg-type]
        scenario=scenario,  # type: ignore[arg-type]
        ts=ts,
        event_id=ext_id,
    )
    raw_body = json.dumps(payload).encode("utf-8")

    if provider == "slack":
        sig = compute_slack_signature(settings.slack_signing_secret, ts, raw_body)
        sig_headers = {
            "X-Slack-Signature": sig,
            "X-Slack-Request-Timestamp": ts,
        }
    else:
        sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)
        sig_headers = {
            "X-Webhook-Signature": sig,
            "X-Webhook-Timestamp": ts,
        }

    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
        **sig_headers,
    }
    endpoint = f"{url.rstrip('/')}{route_path}"
    is_local = "://localhost" in endpoint or "://127.0.0.1" in endpoint
    with httpx.Client(timeout=15.0, trust_env=not is_local) as client:
        response = client.post(endpoint, content=raw_body, headers=headers)
    console.print(
        Panel(
            f"POST {endpoint}\nScenario: {scenario}\nStatus: {response.status_code}\nBody: {response.text}",
            title="Webhook Response",
        )
    )
    if response.status_code >= 400:
        raise typer.Exit(code=1)


async def _replay_dlq_async(org_slug: str, run_id: str | None) -> list[str]:
    settings = get_settings()
    to_enqueue: list[tuple[str, str]] = []

    async with admin_session() as session:
        org = (
            await session.execute(select(Organization).where(Organization.slug == org_slug))
        ).scalar_one_or_none()
        if org is None:
            raise typer.BadParameter(f"Unknown org_slug: {org_slug}")
        org_id = org.id

    async with tenant_session(org_id) as session:
        stmt = select(AgentRun).where(AgentRun.org_id == org_id, AgentRun.status == RunStatus.DLQ)
        if run_id:
            stmt = stmt.where(AgentRun.id == UUID(run_id))
        runs = (await session.execute(stmt)).scalars().all()

        for run in runs:
            evt = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == run.webhook_event_id,
                        WebhookEvent.org_id == org_id,
                    )
                )
            ).scalar_one()
            prepare_run_for_replay(run, evt)
            to_enqueue.append((str(evt.id), str(org_id)))

    if to_enqueue:
        pool = await create_pool(settings.arq_redis_settings())
        try:
            for evt_id, o_id in to_enqueue:
                await pool.enqueue_job(
                    "process_webhook_event",
                    evt_id,
                    o_id,
                    _job_id=f"cli-replay:{o_id}:{evt_id}:{uuid4().hex[:6]}",
                )
        finally:
            await pool.aclose()

    await dispose_engines()
    return [evt_id for evt_id, _ in to_enqueue]


@app.command("replay-dlq")
def replay_dlq(
    org_slug: str = typer.Option(..., help="Organization slug"),
    run_id: str | None = typer.Option(None, help="Optional specific DLQ AgentRun UUID"),
) -> None:
    """Re-enqueue DLQ webhook events for an organization into arq."""
    replayed = asyncio.run(_replay_dlq_async(org_slug, run_id))
    console.print(f"[green]Requeued {len(replayed)} DLQ event(s) for {org_slug}:[/green] {replayed}")


async def _export_eval_case_async(
    *,
    org_slug: str,
    run_id: UUID,
    expected_action: str,
    expected_severity: str,
    case_id: str | None,
) -> EvalCase:
    async with admin_session() as session:
        org = (
            await session.execute(select(Organization).where(Organization.slug == org_slug))
        ).scalar_one_or_none()
        if org is None:
            raise typer.BadParameter(f"Unknown org_slug: {org_slug}")
        org_id = org.id

    async with tenant_session(org_id) as session:
        row = (
            await session.execute(
                select(AgentRun, WebhookEvent)
                .join(WebhookEvent, WebhookEvent.id == AgentRun.webhook_event_id)
                .where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                .limit(1)
            )
        ).first()
        if row is None:
            raise typer.BadParameter(f"Run '{run_id}' not found for tenant '{org_slug}'")
        run_obj, event_obj = row
        normalized = normalize_webhook_payload(
            org_id=org_id,
            webhook_event_id=event_obj.id,
            provider=event_obj.provider,  # type: ignore[arg-type]
            provider_event_id=event_obj.provider_event_id,
            payload=event_obj.payload,
        )
        customer_obj = None
        if normalized.sender_domain:
            customer_obj = (
                await session.execute(
                    select(Customer).where(
                        Customer.org_id == org_id,
                        func.lower(Customer.domain) == normalized.sender_domain,
                    )
                )
            ).scalar_one_or_none()
        cust_tier = str(customer_obj.tier) if customer_obj is not None else "starter"
        cust_arr = int(customer_obj.arr_usd) if customer_obj is not None else 0
        cust_sla = int(customer_obj.sla_minutes) if customer_obj is not None else 1440

    await dispose_engines()
    return EvalCase(
        case_id=case_id or f"prod-{str(run_obj.id)[:8]}",
        category=expected_action,
        source=normalized.source,
        sender_email=normalized.sender_email or "customer@example.com",
        subject=sanitize_untrusted_text(normalized.subject or "(no subject)")[:180],
        raw_text=sanitize_untrusted_text(normalized.raw_text)[:3000],
        customer_tier=cust_tier,
        customer_arr_usd=cust_arr,
        sla_minutes=cust_sla,
        expected_action=expected_action,  # type: ignore[arg-type]
        expected_severity=expected_severity,  # type: ignore[arg-type]
        is_injection=False,
    )


@app.command("export-eval-case")
def export_eval_case(
    org_slug: str = typer.Option(..., help="Organization slug"),
    run_id: str = typer.Option(..., help="AgentRun UUID to export as a regression candidate"),
    expected_action: str = typer.Option("create_issue", help="Expected TriageDecision action"),
    expected_severity: str = typer.Option("sev2_high", help="Expected TriageDecision severity"),
    case_id: str | None = typer.Option(None, help="Optional custom case_id"),
    append_to: Path | None = typer.Option(
        None, help="Optional JSONL dataset file to append the sanitized case to"
    ),
) -> None:
    """Sanitize a real production/DLQ run trace into a candidate EvalCase JSONL entry."""
    eval_case = asyncio.run(
        _export_eval_case_async(
            org_slug=org_slug,
            run_id=UUID(run_id),
            expected_action=expected_action,
            expected_severity=expected_severity,
            case_id=case_id,
        )
    )
    serialized = json.dumps(eval_case.model_dump(mode="json", exclude_none=True), ensure_ascii=True)
    if append_to is not None:
        with append_to.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
    console.print(serialized)


if __name__ == "__main__":
    app()
