"""arq background tasks enforcing outbound_actions idempotency and DLQ state transitions."""

import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from arq import Retry
from sqlalchemy import select

from core.config import get_settings
from core.database import dialect_insert, tenant_session
from core.models import AgentRun, OutboundAction, WebhookEvent
from core.resilience import deterministic_idempotency_key
from core.schemas import NormalizedEscalationEvent, TriageDecision
from core.telemetry import measure_latency
from worker.agent import EscalationAgent, normalize_webhook_payload

logger = logging.getLogger(__name__)


async def _claim_and_execute_outbound_action(
    *,
    org_id: UUID,
    webhook_event_id: UUID,
    action_type: str,
    idempotency_key: str,
    executor: Callable[[], Awaitable[dict[str, Any]]],
) -> tuple[dict[str, Any], bool]:
    """Claim ``(org_id, idempotency_key)`` in ``outbound_actions`` and execute at most once."""
    async with tenant_session(org_id) as session:
        insert_stmt = (
            dialect_insert(session, OutboundAction)
            .values(
                org_id=org_id,
                webhook_event_id=webhook_event_id,
                action_type=action_type,
                idempotency_key=idempotency_key,
                status="pending",
            )
            .on_conflict_do_nothing(index_elements=["org_id", "idempotency_key"])
        )
        await session.execute(insert_stmt)

        existing = (
            await session.execute(
                select(OutboundAction).where(
                    OutboundAction.org_id == org_id,
                    OutboundAction.idempotency_key == idempotency_key,
                )
            )
        ).scalar_one()

        if existing.status == "succeeded":
            return dict(existing.response_payload or {}), False

        existing.status = "pending"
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
            row.status = "failed"
        raise

    target_ref = str(
        response_payload.get("url")
        or response_payload.get("issue_number")
        or response_payload.get("channel")
        or ""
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
        row.status = "succeeded"
        row.target_ref = target_ref or None
        row.response_payload = response_payload

    return response_payload, True


async def execute_webhook_event(
    webhook_event_id: UUID,
    org_id: UUID,
    *,
    attempt: int = 1,
    agent: EscalationAgent | None = None,
) -> dict[str, Any]:
    """Execute one triage attempt for a persisted WebhookEvent with outbound idempotency."""
    active_agent = agent or EscalationAgent()

    async with tenant_session(org_id) as session:
        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == webhook_event_id,
                    WebhookEvent.org_id == org_id,
                )
            )
        ).scalar_one()

        event_row.status = "processing"
        event_row.attempts = max(event_row.attempts + 1, attempt)
        normalized: NormalizedEscalationEvent = normalize_webhook_payload(
            org_id=org_id,
            webhook_event_id=event_row.id,
            source=event_row.source,
            external_event_id=event_row.external_event_id,
            payload=event_row.payload,
        )

        run_row = AgentRun(
            org_id=org_id,
            webhook_event_id=event_row.id,
            status="running",
            attempt=attempt,
        )
        session.add(run_row)
        await session.flush()
        run_id = run_row.id

    try:
        with measure_latency() as total_timer:
            tool_calls_log: list[dict[str, Any]] = []
            triage_sig = inspect.signature(active_agent.triage)
            if "tool_calls_log" in triage_sig.parameters:
                outcome, customer, jwt_token = await active_agent.triage(
                    normalized, run_id, tool_calls_log=tool_calls_log
                )
            else:
                outcome, customer, jwt_token = await active_agent.triage(normalized, run_id)
            decision: TriageDecision = outcome.decision
            base_idem_key = deterministic_idempotency_key(normalized)

            executed_actions: list[str] = []
            deduplicated_actions: list[str] = []
            dispatch_sig = inspect.signature(active_agent.dispatch_github_or_slack)

            if decision.action != "ignore_noise":
                async def _run_primary() -> dict[str, Any]:
                    kwargs: dict[str, Any] = {
                        "action_type": decision.action,
                        "decision": decision,
                        "customer": customer,
                        "event": normalized,
                        "jwt_token": jwt_token,
                        "idempotency_key": base_idem_key,
                    }
                    if "tool_calls_log" in dispatch_sig.parameters:
                        kwargs["tool_calls_log"] = tool_calls_log
                    return await active_agent.dispatch_github_or_slack(**kwargs)

                _, ran_now = await _claim_and_execute_outbound_action(
                    org_id=org_id,
                    webhook_event_id=webhook_event_id,
                    action_type=decision.action,
                    idempotency_key=base_idem_key,
                    executor=_run_primary,
                )
                if ran_now:
                    executed_actions.append(decision.action)
                else:
                    deduplicated_actions.append(decision.action)

            should_alert_slack = (
                decision.action != "ignore_noise"
                and decision.action != "escalate_sla"
                and (customer.tier == "enterprise" or decision.severity == "sev1_critical")
            )
            if should_alert_slack:
                slack_key = f"{base_idem_key}:slack_alert"

                async def _run_slack() -> dict[str, Any]:
                    kwargs: dict[str, Any] = {
                        "action_type": "escalate_sla",
                        "decision": decision,
                        "customer": customer,
                        "event": normalized,
                        "jwt_token": jwt_token,
                        "idempotency_key": slack_key,
                    }
                    if "tool_calls_log" in dispatch_sig.parameters:
                        kwargs["tool_calls_log"] = tool_calls_log
                    return await active_agent.dispatch_github_or_slack(**kwargs)

                _, ran_slack = await _claim_and_execute_outbound_action(
                    org_id=org_id,
                    webhook_event_id=webhook_event_id,
                    action_type="post_slack_alert",
                    idempotency_key=slack_key,
                    executor=_run_slack,
                )
                if ran_slack:
                    executed_actions.append("post_slack_alert")
                else:
                    deduplicated_actions.append("post_slack_alert")

        final_status = "fallback" if outcome.used_fallback else "completed"
        now = datetime.now(UTC)

        async with tenant_session(org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                )
            ).scalar_one()
            run_row.status = final_status
            run_row.model_used = outcome.model_used
            run_row.action_taken = decision.action
            run_row.decision_json = decision.model_dump(mode="json")
            run_row.mcp_tool_calls = tool_calls_log
            run_row.prompt_tokens = outcome.prompt_tokens
            run_row.completion_tokens = outcome.completion_tokens
            run_row.total_cost_usd = outcome.cost_usd
            run_row.latency_ms = max(total_timer.elapsed_ms, outcome.latency_ms)
            run_row.completed_at = now

            event_row = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == webhook_event_id,
                        WebhookEvent.org_id == org_id,
                    )
                )
            ).scalar_one()
            event_row.status = "completed"
            event_row.last_error = None
            event_row.processed_at = now

        return {
            "status": final_status,
            "run_id": str(run_id),
            "action": decision.action,
            "executed_actions": executed_actions,
            "deduplicated_actions": deduplicated_actions,
        }

    except Exception as exc:
        async with tenant_session(org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                )
            ).scalar_one()
            run_row.status = "failed"
            run_row.error_message = str(exc)[:1500]
            run_row.completed_at = datetime.now(UTC)

            event_row = (
                await session.execute(
                    select(WebhookEvent).where(
                        WebhookEvent.id == webhook_event_id,
                        WebhookEvent.org_id == org_id,
                    )
                )
            ).scalar_one()
            event_row.last_error = str(exc)[:1500]
        raise


async def transition_to_dlq(
    *,
    webhook_event_id: UUID,
    org_id: UUID,
    error_message: str,
) -> None:
    """Mark the latest run and webhook event as ``dlq`` once retries are exhausted."""
    now = datetime.now(UTC)
    async with tenant_session(org_id) as session:
        event_row = (
            await session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.id == webhook_event_id,
                    WebhookEvent.org_id == org_id,
                )
            )
        ).scalar_one()
        event_row.status = "dlq"
        event_row.last_error = error_message[:1500]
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
            latest_run.status = "dlq"
            latest_run.error_message = error_message[:1500]
            latest_run.completed_at = now


async def process_webhook_event(
    ctx: dict[str, Any],
    webhook_event_id: str,
    org_id: str,
    *,
    agent: EscalationAgent | None = None,
) -> dict[str, Any]:
    """arq task entrypoint with exponential retry and DLQ transition."""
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
            defer_seconds = settings.worker_base_backoff_seconds * (2 ** (job_try - 1))
            logger.warning(
                "Webhook event %s attempt %s/%s failed, retrying in %.1fs: %s",
                webhook_event_id,
                job_try,
                max_tries,
                defer_seconds,
                exc,
            )
            raise Retry(defer=defer_seconds) from exc

        logger.error(
            "Webhook event %s exhausted %s attempts, transitioning to DLQ: %s",
            webhook_event_id,
            max_tries,
            exc,
        )
        await transition_to_dlq(
            webhook_event_id=parsed_event_id,
            org_id=parsed_org_id,
            error_message=str(exc),
        )
        return {
            "status": "dlq",
            "webhook_event_id": webhook_event_id,
            "org_id": org_id,
            "error": str(exc),
        }
