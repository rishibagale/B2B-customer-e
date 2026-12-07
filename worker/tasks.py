"""arq background tasks enforcing outbound_actions idempotency and DLQ state transitions."""

import hashlib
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
from core.schemas import NormalizedEscalationEvent, TriageDecision
from core.security import sanitize_error_message
from core.telemetry import measure_latency
from worker.agent import EscalationAgent, normalize_webhook_payload

logger = logging.getLogger(__name__)


def compute_outbound_idempotency_key(
    org_id: UUID | str,
    event_id: UUID | str,
    action_type: str,
    target: str,
) -> str:
    """Compute SHA-256 outbound idempotency key ``sha256(org_id:event_id:action_type:target)``."""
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
    """Execute an external mutation at most once per ``(org_id, idempotency_key)``.

    1. Attempt ``INSERT INTO outbound_actions ... ON CONFLICT (org_id, idempotency_key) DO NOTHING``.
    2. If a row already exists with ``status == 'completed'``, skip calling ``executor`` and return
       the cached ``response_payload``.
    3. On success, mark ``status = 'completed'`` and persist ``response_payload``; on exception,
       mark ``status = 'failed'`` so a subsequent retry can re-attempt only the failed step.
    """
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
                status="in_progress",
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

        if existing.status == "completed":
            return dict(existing.response_payload or {}), False

        existing.status = "in_progress"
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
        row.status = "completed"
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
    settings = get_settings()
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
        event_row.attempt_count = max(event_row.attempt_count + 1, attempt)
        normalized: NormalizedEscalationEvent = normalize_webhook_payload(
            org_id=org_id,
            webhook_event_id=event_row.id,
            provider=event_row.provider,
            provider_event_id=event_row.provider_event_id,
            payload=event_row.payload,
        )

        queued_run = (
            await session.execute(
                select(AgentRun)
                .where(
                    AgentRun.org_id == org_id,
                    AgentRun.webhook_event_id == event_row.id,
                    AgentRun.status == "queued",
                )
                .order_by(AgentRun.attempt_count.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if queued_run is not None:
            run_row = queued_run
            run_row.status = "processing"
            run_row.attempt_count = event_row.attempt_count
            run_row.last_error = None
        else:
            run_row = AgentRun(
                org_id=org_id,
                webhook_event_id=event_row.id,
                status="processing",
                attempt_count=event_row.attempt_count,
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
            executed_actions: list[str] = []
            deduplicated_actions: list[str] = []
            dispatch_sig = inspect.signature(active_agent.dispatch_github_or_slack)

            def _dispatch_kwargs(
                *,
                dispatch_action: str,
                idem_key: str,
                channel_override: str | None = None,
                slack_text_override: str | None = None,
            ) -> dict[str, Any]:
                kwargs: dict[str, Any] = {
                    "action_type": dispatch_action,
                    "decision": decision,
                    "customer": customer,
                    "event": normalized,
                    "jwt_token": jwt_token,
                    "idempotency_key": idem_key,
                }
                if "channel_override" in dispatch_sig.parameters and channel_override is not None:
                    kwargs["channel_override"] = channel_override
                if "slack_text_override" in dispatch_sig.parameters and slack_text_override is not None:
                    kwargs["slack_text_override"] = slack_text_override
                if "tool_calls_log" in dispatch_sig.parameters:
                    kwargs["tool_calls_log"] = tool_calls_log
                return kwargs

            # Map TriageDecision.action -> outbound_actions.action_type + target
            if decision.action == "create_issue":
                primary_action_type = "create_issue"
                primary_target = customer.github_repo
            elif decision.action == "append_duplicate":
                primary_action_type = "comment_issue"
                primary_target = f"{customer.github_repo}#{decision.existing_issue_number}"
            elif decision.action == "escalate_sla":
                primary_action_type = "slack_alert"
                primary_target = customer.slack_channel
            else:
                primary_action_type = ""
                primary_target = ""

            if primary_action_type:
                primary_idem = compute_outbound_idempotency_key(
                    org_id, webhook_event_id, primary_action_type, primary_target
                )

                async def _run_primary() -> dict[str, Any]:
                    return await active_agent.dispatch_github_or_slack(
                        **_dispatch_kwargs(
                            dispatch_action=decision.action,
                            idem_key=primary_idem,
                        )
                    )

                _, ran_now = await execute_idempotent_action(
                    org_id=org_id,
                    event_id=webhook_event_id,
                    action_type=primary_action_type,
                    target=primary_target,
                    executor=_run_primary,
                )
                if ran_now:
                    executed_actions.append(primary_action_type)
                else:
                    deduplicated_actions.append(primary_action_type)

            # Auto-post Slack alert whenever tier == "enterprise" or severity == "sev1_critical"
            should_alert_slack = (
                decision.action not in ("ignore_noise", "escalate_sla")
                and (customer.tier == "enterprise" or decision.severity == "sev1_critical")
            )
            if should_alert_slack:
                slack_target = customer.slack_channel
                slack_idem = compute_outbound_idempotency_key(
                    org_id, webhook_event_id, "slack_alert", slack_target
                )

                async def _run_slack() -> dict[str, Any]:
                    return await active_agent.dispatch_github_or_slack(
                        **_dispatch_kwargs(
                            dispatch_action="escalate_sla",
                            idem_key=slack_idem,
                            channel_override=slack_target,
                        )
                    )

                _, ran_slack = await execute_idempotent_action(
                    org_id=org_id,
                    event_id=webhook_event_id,
                    action_type="slack_alert",
                    target=slack_target,
                    executor=_run_slack,
                )
                if ran_slack:
                    executed_actions.append("slack_alert")
                else:
                    deduplicated_actions.append("slack_alert")

            # Post warning to #triage-fallback whenever deterministic fallback was used
            if outcome.used_fallback:
                fallback_channel = settings.fallback_slack_channel
                fallback_idem = compute_outbound_idempotency_key(
                    org_id, webhook_event_id, "slack_alert", fallback_channel
                )
                fallback_msg = (
                    f"[FALLBACK TRIAGE] Primary and Secondary LLMs unavailable for "
                    f"event={normalized.external_event_id} ({customer.company_name}). "
                    f"Applied {decision.action} ({decision.severity}): {decision.issue_title}"
                )

                async def _run_fallback_alert() -> dict[str, Any]:
                    return await active_agent.dispatch_github_or_slack(
                        **_dispatch_kwargs(
                            dispatch_action="escalate_sla",
                            idem_key=fallback_idem,
                            channel_override=fallback_channel,
                            slack_text_override=fallback_msg,
                        )
                    )

                _, ran_fb = await execute_idempotent_action(
                    org_id=org_id,
                    event_id=webhook_event_id,
                    action_type="slack_alert",
                    target=fallback_channel,
                    executor=_run_fallback_alert,
                )
                if ran_fb:
                    executed_actions.append(f"slack_alert:{fallback_channel}")
                else:
                    deduplicated_actions.append(f"slack_alert:{fallback_channel}")

        final_status = "fallback_triaged" if outcome.used_fallback else "succeeded"
        now = datetime.now(UTC)

        async with tenant_session(org_id) as session:
            run_row = (
                await session.execute(
                    select(AgentRun).where(AgentRun.id == run_id, AgentRun.org_id == org_id)
                )
            ).scalar_one()
            run_row.status = final_status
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
            event_row.status = final_status
            event_row.last_error = None
            event_row.processed_at = now

        return {
            "status": final_status,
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
            run_row.status = "processing"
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
    """Mark the latest run and webhook event as ``dlq`` once retries are exhausted."""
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
        event_row.status = "dlq"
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
            latest_run.status = "dlq"
            latest_run.last_error = sanitized_err
            latest_run.completed_at = now


async def process_webhook_event(
    ctx: dict[str, Any],
    webhook_event_id: str,
    org_id: str,
    *,
    agent: EscalationAgent | None = None,
) -> dict[str, Any]:
    """arq task entrypoint with 10s/30s/90s exponential deferrals and DLQ transition."""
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
            delays = settings.worker_retry_delays_seconds
            defer_seconds = float(delays[min(job_try - 1, len(delays) - 1)])
            logger.warning(
                "Webhook event %s attempt %s/%s failed, retrying in %.0fs: %s",
                webhook_event_id,
                job_try,
                max_tries,
                defer_seconds,
                sanitize_error_message(str(exc)),
            )
            raise Retry(defer=defer_seconds) from exc

        logger.error(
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
            "status": "dlq",
            "webhook_event_id": webhook_event_id,
            "org_id": org_id,
            "error": sanitize_error_message(str(exc)),
        }
