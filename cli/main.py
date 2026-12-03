"""Typer CLI for tenant provisioning, demo seeding, signed webhook testing, and DLQ replay."""

import asyncio
import json
import time
from uuid import UUID, uuid4

import httpx
import typer
from arq import create_pool
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sqlalchemy import select

from core.config import get_settings
from core.database import admin_session, dialect_insert, dispose_engines
from core.models import AgentRun, ApiKey, CustomerAccount, Organization, WebhookEvent
from core.security import compute_email_hmac_signature, compute_slack_signature, generate_api_key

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


async def _seed_demo_async() -> list[tuple[str, str, str]]:
    demo_specs = [
        {
            "name": "Acme Corp (Org A)",
            "slug": "acme-corp",
            "customers": [
                ("bigbank.example", "BigBank Financial", "enterprise", 250000, 4),
                ("acme-vip.example", "Acme VIP Retail", "enterprise", 120000, 4),
            ],
        },
        {
            "name": "Globex Inc (Org B)",
            "slug": "globex-inc",
            "customers": [
                ("globex-client.example", "Globex Partner", "growth", 48000, 12),
            ],
        },
    ]

    provisioned: list[tuple[str, str, str]] = []
    async with admin_session() as session:
        for spec in demo_specs:
            org = (
                await session.execute(select(Organization).where(Organization.slug == spec["slug"]))
            ).scalar_one_or_none()
            if org is None:
                org = Organization(id=uuid4(), name=spec["name"], slug=spec["slug"])
                session.add(org)
                await session.flush()

            plaintext, prefix, key_hash = generate_api_key()
            session.add(
                ApiKey(
                    org_id=org.id,
                    name=f"seed-{uuid4().hex[:6]}",
                    key_prefix=prefix,
                    key_hash=key_hash,
                    is_active=True,
                )
            )
            provisioned.append((spec["slug"], str(org.id), plaintext))

            for domain, company, tier, arr, sla in spec["customers"]:
                stmt = (
                    dialect_insert(session, CustomerAccount)
                    .values(
                        id=uuid4(),
                        org_id=org.id,
                        domain=domain,
                        company_name=company,
                        tier=tier,
                        arr_usd=arr,
                        sla_hours=sla,
                    )
                    .on_conflict_do_nothing(index_elements=["org_id", "domain"])
                )
                await session.execute(stmt)

            existing_evt = (
                await session.execute(
                    select(WebhookEvent).where(WebhookEvent.org_id == org.id).limit(1)
                )
            ).scalar_one_or_none()
            if existing_evt is None:
                dlq_evt_id = uuid4()
                session.add(
                    WebhookEvent(
                        id=dlq_evt_id,
                        org_id=org.id,
                        source="email",
                        external_event_id=f"seed-dlq-{spec['slug']}",
                        payload={
                            "message_id": f"seed-dlq-{spec['slug']}",
                            "from_email": f"cto@{spec['customers'][0][0]}",
                            "subject": "URGENT: Production SSO SAML auth failing with 500",
                            "body": "Seeded DLQ incident ready to test replay-dlq.",
                        },
                        signature_verified=True,
                        status="dlq",
                        attempts=3,
                        last_error="Simulated upstream 503 exhaustion during demo seed",
                    )
                )
                await session.flush()
                session.add(
                    AgentRun(
                        id=uuid4(),
                        org_id=org.id,
                        webhook_event_id=dlq_evt_id,
                        status="dlq",
                        model_used="gpt-4o-mini",
                        action_taken="pending",
                        attempt=3,
                        latency_ms=412.5,
                        error_message="Simulated upstream 503 exhaustion during demo seed",
                    )
                )

    await dispose_engines()
    return provisioned


@app.command("seed-demo")
def seed_demo() -> None:
    """Seed isolated Org A (acme-corp) and Org B (globex-inc) with CRM accounts, DLQ item, and API keys."""
    rows = asyncio.run(_seed_demo_async())
    table = Table(title="Demo Tenants Seeded (API keys shown once)")
    table.add_column("Slug")
    table.add_column("Org ID")
    table.add_column("Bearer API Key")
    for slug, org_id, key in rows:
        table.add_row(slug, org_id, key)
    console.print(table)


@app.command("send-webhook")
def send_webhook(
    source: str = typer.Option("email", help="Webhook source: email | slack"),
    api_key: str = typer.Option(..., help="Tenant sk_live_* API key"),
    url: str = typer.Option("http://localhost:8000", help="API base URL"),
    from_email: str = typer.Option("cto@bigbank.example", help="Sender email"),
    subject: str = typer.Option("Production SSO returning 500", help="Email subject / headline"),
    body: str = typer.Option(
        "Enterprise users are blocked from logging in on /sso/acs with HTTP 500.",
        help="Escalation body text",
    ),
    event_id: str | None = typer.Option(None, help="Optional idempotent external event ID"),
) -> None:
    """Sign and send a sample Slack or Email webhook to the running API."""
    settings = get_settings()
    ts = str(int(time.time()))
    ext_id = event_id or f"cli-{uuid4().hex[:10]}"

    if source == "slack":
        payload = {
            "type": "event_callback",
            "event_id": ext_id,
            "event": {
                "type": "message",
                "user": "U12345",
                "user_email": from_email,
                "text": f"{subject}\n{body}",
                "channel": "#escalations",
                "ts": f"{ts}.000100",
            },
        }
        raw_body = json.dumps(payload).encode("utf-8")
        sig = compute_slack_signature(settings.slack_signing_secret, ts, raw_body)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Slack-Signature": sig,
            "X-Slack-Request-Timestamp": ts,
        }
        endpoint = f"{url.rstrip('/')}/webhooks/slack"
    else:
        payload = {
            "message_id": ext_id,
            "from_email": from_email,
            "subject": subject,
            "body": body,
        }
        raw_body = json.dumps(payload).encode("utf-8")
        sig = compute_email_hmac_signature(settings.email_webhook_secret, ts, raw_body)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Webhook-Signature": sig,
            "X-Webhook-Timestamp": ts,
        }
        endpoint = f"{url.rstrip('/')}/webhooks/email"

    response = httpx.post(endpoint, content=raw_body, headers=headers, timeout=15.0)
    console.print(
        Panel(
            f"POST {endpoint}\nStatus: {response.status_code}\nBody: {response.text}",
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

        stmt = select(AgentRun).where(AgentRun.org_id == org.id, AgentRun.status == "dlq")
        if run_id:
            stmt = stmt.where(AgentRun.id == UUID(run_id))
        runs = (await session.execute(stmt)).scalars().all()

        for run in runs:
            evt = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == run.webhook_event_id,
                        WebhookEvent.org_id == org.id,
                    )
                )
            ).scalar_one()
            evt.status = "queued"
            evt.last_error = None
            to_enqueue.append((str(evt.id), str(org.id)))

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


if __name__ == "__main__":
    app()
