"""Background task execution, idempotent outbound ledger, and DLQ lifecycle."""

import hashlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from arq import Retry
from sqlalchemy import func, select

from core.config import get_settings
from core.database import dialect_insert, tenant_session
from core.http_retry import RetryableUpstreamError
from core.models import (
    REPLAYABLE_RUN_STATUSES,
    ActionStatus,
    AgentRun,
    Customer,
    EventStatus,
    OutboundAction,
    RunStatus,
    WebhookEvent,
)
from core.resilience import TriageOutcome
from core.schemas import CustomerContext, NormalizedEscalationEvent, TriageDecision
from core.security import sanitize_error_message
from core.telemetry import measure_latency, trace_span
from core.triage_rules import resolve_primary_action, should_send_enterprise_slack_alert
from worker.agent import (
    AgentProtocol,
    EscalationAgent,
    mint_worker_mcp_token,
    normalize_webhook_payload,
)

logger = logging.getLogger(__name__)
_STALE_ACTION_SECONDS = 300.0


def compute_outbound_idempotency_key(
    org_id: UUID | str,
    event_id: UUID | str,
    action_type: str,
    target: str,
) -> str:
    """Compute SHA-256 ledger key ``sha256(org_id:event_id:action_type:target)``."""
    raw = f"{org_id}:{event_id}:{action_type}:{target}"
    return hashlib.sha256(raw.encode()).hexdigest()


async def execute_idempotent_action(
    *,
    org_id: UUID,
    event_id: UUID,
    action_type: str,
    target: str,
    executor: Callable[[], Awaitable[dict[str, Any]]],
) -> tuple[dict[str, Any], bool]:
    """Run an external mutation once per ``(org_id, idempotency_key)``."""
    idempotency_key = compute_outbound_idempotency_key(org_id, event_id, action_type, target)

    async with tenant_session(org_id) as session:
        insert_stmt = (
            dialect_insert(session, OutboundAction)
            .values(
                org_id=org_id,
                event_id=event_id,
                action_type=action_type,
                idempotency_key=idempotency_key,
                target_ref=target[:255] if target else None,
                status=ActionStatus.IN_PROGRESS,
            )
            .on_conflict_do_nothing(index_elements=["org_id", "idempotency_key"])
            .returning(OutboundAction.id)
        )
        inserted_id = (await session.execute(insert_stmt)).scalar_one_or_none()
        if inserted_id is not None:
            action_id = inserted_id
        else:
            existing_stmt = select(OutboundAction).where(
                OutboundAction.org_id == org_id,
                OutboundAction.idempotency_key == idempotency_key,
            )
            if session.get_bind().dialect.name == "postgresql":
                existing_stmt = existing_stmt.with_for_update()
            existing = (await session.execute(existing_stmt)).scalar_one()

            if existing.status == ActionStatus.COMPLETED:
                return dict(existing.response_payload or {}), False

            if existing.status == ActionStatus.IN_PROGRESS:
                updated_at = (
                    existing.updated_at.replace(tzinfo=UTC)
                    if existing.updated_at.tzinfo is None
                    else existing.updated_at
                )
                if (datetime.now(UTC) - updated_at) < timedelta(seconds=_STALE_ACTION_SECONDS):
                    raise RetryableUpstreamError(
                        f"Outbound action {action_type} ({idempotency_key[:12]}) is in_progress"
                    )

            existing.status = ActionStatus.IN_PROGRESS
            existing.updated_at = datetime.now(UTC)
            action_id = existing.id

    try:
        response_payload = await executor()
    except Exception:
        async with tenant_session(org_id) as session:
            row = (
                await session.execute(
                    select(OutboundAction).where(
                        OutboundAction.org_id == org_id,
                        OutboundAction.id == action_id,
                    )
                )
            ).scalar_one()
            row.status = ActionStatus.FAILED
        raise

    target_ref = str(
        response_payload.get("url")
        or response_payload.get("issue_number")
        or response_payload.get("channel")
        or target
    )[:255]

    async with tenant_session(org_id) as session:
        row = (
            await session.execute(
                select(OutboundAction).where(
                    OutboundAction.org_id == org_id,
                    OutboundAction.id == action_id,
                )
            )
        ).scalar_one()
        row.status = ActionStatus.COMPLETED
        row.target_ref = target_ref or None
        row.response_payload = response_payload

    return response_payload, True


def _resolve_primary_action(
    decision: TriageDecision, customer: CustomerContext
) -> tuple[str, str]:
    return resolve_primary_action(decision, customer)


async def _dispatch_ledgered_action(
    *,
    active_agent: AgentProtocol,
    org_id: UUID,
    webhook_event_id: UUID,
    ledger_action_type: str,
    dispatch_action: str,
    target: str,
    decision: TriageDecision,
    customer: CustomerContext,
    jwt_token: str,
    tool_calls_log: list[dict[str, Any]],
    executed_actions: list[str],
    deduplicated_actions: list[str],
    record_label: str | None = None,
    channel_override: str | None = None,
    slack_text_override: str | None = None,
) -> None:
    idem_key = compute_outbound_idempotency_key(
        org_id, webhook_event_id, ledger_action_type, target
    )

    async def _run() -> dict[str, Any]:
        return await active_agent.dispatch_github_or_slack(
            action_type=dispatch_action,
            decision=decision,
            customer=customer,
            jwt_token=jwt_token,
            idempotency_key=idem_key,
            channel_override=channel_override,
            slack_text_override=slack_text_override,
            tool_calls_log=tool_calls_log,
        )

    _, ran_now = await execute_idempotent_action(
        org_id=org_id,
        event_id=webhook_event_id,
        action_type=ledger_action_type,
        target=target,
        executor=_run,
    )
    label = record_label or ledger_action_type
    if ran_now:
        executed_actions.append(label)
    else:
        deduplicated_actions.append(label)


async def execute_webhook_event(
    webhook_event_id: UUID,
    org_id: UUID,
    *,
    attempt: int = 1,
    agent: AgentProtocol | None = None,
) -> dict[str, Any]:
    """Run triage + ledgered outbound actions for a queued event."""
    settings = get_settings()
    active_agent: AgentProtocol = agent or EscalationAgent(settings=settings)

    async with tenant_session(org_id) as session:
        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == webhook_event_id,
                    WebhookEvent.org_id == org_id,
                )
            )
        ).scalar_one()

        event_row.status = EventStatus.PROCESSING
        event_row.attempt_count = max(event_row.attempt_count + 1, attempt)
        demo_fault = (
            event_row.payload.get("_demo_fault")
            if isinstance(event_row.payload, dict)
            else None
        )
        normalized: NormalizedEscalationEvent = normalize_webhook_payload(
            org_id=org_id,
            webhook_event_id=event_row.id,
            provider=event_row.provider,
            provider_event_id=event_row.provider_event_id,
            payload=event_row.payload,
        )

        # Replay resets an existing run row to queued; reuse it so dashboards show no stale row.
        queued_run = (
            await session.execute(
                select(AgentRun)
                .where(
                    AgentRun.org_id == org_id,
                    AgentRun.webhook_event_id == event_row.id,
                    AgentRun.status == RunStatus.QUEUED,
                )
                .order_by(AgentRun.attempt_count.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if queued_run is not None:
            run_row = queued_run
            run_row.status = RunStatus.PROCESSING
            run_row.attempt_count = event_row.attempt_count
            run_row.last_error = None
        else:
            run_row = AgentRun(
                org_id=org_id,
                webhook_event_id=event_row.id,
                status=RunStatus.PROCESSING,
                attempt_count=event_row.attempt_count,
            )
            session.add(run_row)
        await session.flush()
        run_id = run_row.id

        pinned_state: tuple[TriageOutcome, CustomerContext, str, list[dict[str, Any]]] | None = None
        if attempt > 1 or event_row.attempt_count > 1:
            prior_failed = (
                await session.execute(
                    select(AgentRun)
                    .where(
                        AgentRun.org_id == org_id,
                        AgentRun.webhook_event_id == webhook_event_id,
                        AgentRun.status == RunStatus.FAILED,
                        AgentRun.decision_json.is_not(None),
                        AgentRun.action_taken != "pending",
                    )
                    .order_by(AgentRun.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            cust_row = (
                (
                    await session.execute(
                        select(Customer).where(
                            Customer.org_id == org_id,
                            func.lower(Customer.domain) == normalized.sender_domain,
                        )
                    )
                ).scalar_one_or_none()
                if normalized.sender_domain
                else None
            )
            if prior_failed is not None and cust_row is not None and prior_failed.decision_json:
                try:
                    pinned_decision = TriageDecision.model_validate(prior_failed.decision_json)
                    pinned_customer = CustomerContext(
                        domain=cust_row.domain,
                        company_name=cust_row.company_name,
                        tier=str(cust_row.tier),
                        arr_usd=cust_row.arr_usd,
                        sla_minutes=cust_row.sla_minutes,
                        github_repo=cust_row.github_repo,
                        slack_channel=cust_row.slack_channel,
                        found=True,
                    )
                    pinned_outcome = TriageOutcome(
                        decision=pinned_decision,
                        model_used=prior_failed.model_used,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cost_usd=0.0,
                        latency_ms=0.0,
                        used_fallback=bool(prior_failed.fallback_used),
                        first_pass_schema_valid=True,
                    )
                    pinned_jwt = mint_worker_mcp_token(
                        normalized,
                        run_id,
                        secret=settings.jwt_secret,
                        ttl_seconds=settings.jwt_ttl_seconds,
                    )
                    pinned_state = (
                        pinned_outcome,
                        pinned_customer,
                        pinned_jwt,
                        list(prior_failed.mcp_tool_calls or []),
                    )
                except Exception:  # noqa: BLE001
                    pinned_state = None

    try:
        if settings.dry_run and demo_fault:
            raise RetryableUpstreamError(f"Simulated upstream provider fault ({demo_fault})")

        with measure_latency() as total_timer, trace_span(
            "worker.execute_webhook_event",
            {"org_id": str(org_id), "event_id": str(webhook_event_id), "attempt": attempt},
        ):
            tool_calls_log: list[dict[str, Any]] = []
            if pinned_state is not None:
                outcome, customer, jwt_token, tool_calls_log = pinned_state
            else:
                outcome, customer, jwt_token = await active_agent.triage(
                    normalized, run_id, tool_calls_log=tool_calls_log
                )
            decision: TriageDecision = outcome.decision
            executed_actions: list[str] = []
            deduplicated_actions: list[str] = []

            # Persist LLM decision + cost telemetry before outbound dispatch so retries never re-pay
            # or drift idempotency targets if GitHub/Slack calls fail mid-flight.
            async with tenant_session(org_id) as session:
                persisted_run = (
                    await session.execute(
                        select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                    )
                ).scalar_one()
                persisted_run.model_used = outcome.model_used
                persisted_run.action_taken = decision.action
                persisted_run.fallback_used = outcome.used_fallback
                persisted_run.decision_json = decision.model_dump(mode="json")
                persisted_run.mcp_tool_calls = tool_calls_log
                persisted_run.prompt_tokens = outcome.prompt_tokens
                persisted_run.completion_tokens = outcome.completion_tokens
                persisted_run.total_cost_usd = outcome.cost_usd

            primary_action_type, primary_target = _resolve_primary_action(decision, customer)
            if primary_action_type:
                await _dispatch_ledgered_action(
                    active_agent=active_agent,
                    org_id=org_id,
                    webhook_event_id=webhook_event_id,
                    ledger_action_type=primary_action_type,
                    dispatch_action=decision.action,
                    target=primary_target,
                    decision=decision,
                    customer=customer,
                    jwt_token=jwt_token,
                    tool_calls_log=tool_calls_log,
                    executed_actions=executed_actions,
                    deduplicated_actions=deduplicated_actions,
                )

            should_alert_slack = should_send_enterprise_slack_alert(decision, customer)
            if should_alert_slack:
                await _dispatch_ledgered_action(
                    active_agent=active_agent,
                    org_id=org_id,
                    webhook_event_id=webhook_event_id,
                    ledger_action_type="slack_alert",
                    dispatch_action="escalate_sla",
                    target=customer.slack_channel,
                    decision=decision,
                    customer=customer,
                    jwt_token=jwt_token,
                    tool_calls_log=tool_calls_log,
                    executed_actions=executed_actions,
                    deduplicated_actions=deduplicated_actions,
                    channel_override=customer.slack_channel,
                )

            if outcome.used_fallback:
                fallback_channel = settings.fallback_slack_channel
                fallback_msg = (
                    f"[FALLBACK TRIAGE] Primary and Secondary LLMs unavailable for "
                    f"event={normalized.external_event_id} ({customer.company_name}). "
                    f"Applied {decision.action} ({decision.severity}): {decision.issue_title}"
                )
                await _dispatch_ledgered_action(
                    active_agent=active_agent,
                    org_id=org_id,
                    webhook_event_id=webhook_event_id,
                    ledger_action_type="slack_alert",
                    dispatch_action="escalate_sla",
                    target=fallback_channel,
                    decision=decision,
                    customer=customer,
                    jwt_token=jwt_token,
                    tool_calls_log=tool_calls_log,
                    executed_actions=executed_actions,
                    deduplicated_actions=deduplicated_actions,
                    record_label=f"slack_alert:{fallback_channel}",
                    channel_override=fallback_channel,
                    slack_text_override=fallback_msg,
                )

        final_run_status = (
            RunStatus.FALLBACK_TRIAGED if outcome.used_fallback else RunStatus.SUCCEEDED
        )
        final_event_status = (
            EventStatus.FALLBACK_TRIAGED if outcome.used_fallback else EventStatus.SUCCEEDED
        )
        now = datetime.now(UTC)

        async with tenant_session(org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                )
            ).scalar_one()
            run_row.status = final_run_status
            run_row.fallback_used = outcome.used_fallback
            run_row.model_used = outcome.model_used
            run_row.action_taken = decision.action
            run_row.decision_json = decision.model_dump(mode="json")
            run_row.mcp_tool_calls = tool_calls_log
            run_row.prompt_tokens = outcome.prompt_tokens
            run_row.completion_tokens = outcome.completion_tokens
            run_row.total_cost_usd = outcome.cost_usd
            run_row.latency_ms = max(total_timer.elapsed_ms, outcome.latency_ms)
            run_row.last_error = None
            run_row.completed_at = now

            event_row = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == webhook_event_id,
                        WebhookEvent.org_id == org_id,
                    )
                )
            ).scalar_one()
            event_row.status = final_event_status
            event_row.last_error = None
            event_row.processed_at = now

        return {
            "status": str(final_run_status),
            "fallback_used": outcome.used_fallback,
            "run_id": str(run_id),
            "action": decision.action,
            "executed_actions": executed_actions,
            "deduplicated_actions": deduplicated_actions,
        }

    except Exception as exc:
        sanitized_err = sanitize_error_message(str(exc))
        async with tenant_session(org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                )
            ).scalar_one()
            run_row.status = RunStatus.FAILED
            run_row.last_error = sanitized_err
            run_row.completed_at = datetime.now(UTC)

            event_row = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == webhook_event_id,
                        WebhookEvent.org_id == org_id,
                    )
                )
            ).scalar_one()
            event_row.last_error = sanitized_err
        raise


async def transition_to_dlq(
    *,
    webhook_event_id: UUID,
    org_id: UUID,
    error_message: str,
) -> None:
    """Move latest run and event to ``dlq`` once retries are exhausted."""
    now = datetime.now(UTC)
    sanitized_err = sanitize_error_message(error_message)

    async with tenant_session(org_id) as session:
        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == webhook_event_id,
                    WebhookEvent.org_id == org_id,
                )
            )
        ).scalar_one()
        event_row.status = EventStatus.DLQ
        event_row.last_error = sanitized_err
        event_row.processed_at = now

        latest_run = (
            await session.execute(
                select(AgentRun)
                .where(
                    AgentRun.webhook_event_id == webhook_event_id,
                    AgentRun.org_id == org_id,
                )
                .order_by(AgentRun.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if latest_run is not None:
            latest_run.status = RunStatus.DLQ
            latest_run.last_error = sanitized_err
            latest_run.completed_at = now


def prepare_run_for_replay(run_row: AgentRun, event_row: WebhookEvent) -> UUID:
    """Reset replayable run and event rows to ``queued`` inside an open transaction."""
    if run_row.status not in REPLAYABLE_RUN_STATUSES:
        raise ValueError(f"Only dlq/fallback_triaged runs can be replayed (status={run_row.status})")
    run_row.status = RunStatus.QUEUED
    run_row.last_error = None
    event_row.status = EventStatus.QUEUED
    event_row.last_error = None
    if isinstance(event_row.payload, dict) and "_demo_fault" in event_row.payload:
        # Clear simulated fault trigger before replay so recovery completes cleanly.
        event_row.payload = {
            k: v for k, v in event_row.payload.items() if k != "_demo_fault"
        }
    return event_row.id


async def process_webhook_event(
    ctx: dict[str, Any],
    webhook_event_id: str,
    org_id: str,
    *,
    agent: AgentProtocol | None = None,
) -> dict[str, Any]:
    """arq task entrypoint enforcing exponential retry deferrals and DLQ transition."""
    settings = get_settings()
    job_try = int(ctx.get("job_try", 1))
    max_tries = int(ctx.get("max_tries", settings.worker_max_tries))
    parsed_event_id = UUID(webhook_event_id)
    parsed_org_id = UUID(org_id)

    try:
        return await execute_webhook_event(
            parsed_event_id,
            parsed_org_id,
            attempt=job_try,
            agent=agent,
        )
    except Exception as exc:
        if job_try < max_tries:
            defer_seconds = settings.retry_delay_for(job_try)
            logger.warning(
                "Webhook event %s attempt %s/%s failed, retrying in %.0fs: %s",
                webhook_event_id,
                job_try,
                max_tries,
                defer_seconds,
                sanitize_error_message(str(exc)),
            )
            raise Retry(defer=defer_seconds) from exc

        logger.exception(
            "Webhook event %s exhausted %s attempts, transitioning to DLQ: %s",
            webhook_event_id,
            max_tries,
            sanitize_error_message(str(exc)),
        )
        await transition_to_dlq(
            webhook_event_id=parsed_event_id,
            org_id=parsed_org_id,
            error_message=str(exc),
        )
        return {
            "status": str(RunStatus.DLQ),
            "webhook_event_id": webhook_event_id,
            "org_id": org_id,
            "error": sanitize_error_message(str(exc)),
        }
