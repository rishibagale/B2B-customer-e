"""HMAC-verified, deduplicated webhook ingestion routes for Slack and Email."""

import json
import logging
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Request, status
from pydantic import ValidationError
from sqlalchemy import select

from api.deps import ArqPoolDep, TenantContext, TenantDep
from core.config import get_settings
from core.database import dialect_insert, tenant_session
from core.models import WebhookEvent
from core.schemas import EmailWebhookPayload, SlackWebhookPayload, WebhookAcceptedResponse
from core.security import sanitize_payload_tree, verify_email_hmac_signature, verify_slack_signature

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["webhooks"])

_STATUS_PAYLOAD_TOO_LARGE = 413


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body while strictly enforcing the max payload size."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(
                    status_code=_STATUS_PAYLOAD_TOO_LARGE,
                    detail=f"Webhook payload exceeds maximum size of {max_bytes} bytes",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=_STATUS_PAYLOAD_TOO_LARGE,
                detail=f"Webhook payload exceeds maximum size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _persist_and_enqueue(
    *,
    tenant: TenantContext,
    arq_pool: Any,
    provider: Literal["slack", "email"],
    provider_event_id: str,
    payload: dict[str, Any],
) -> WebhookAcceptedResponse:
    """Atomically deduplicate inbound webhook events and enqueue arq job once."""
    inserted_id = None
    existing_id = None

    async with tenant_session(tenant.org_id) as session:
        stmt = (
            dialect_insert(session, WebhookEvent)
            .values(
                id=uuid4(),
                org_id=tenant.org_id,
                provider=provider,
                provider_event_id=provider_event_id,
                payload=payload,
                signature_verified=True,
                status="queued",
                attempt_count=0,
            )
            .on_conflict_do_nothing(
                index_elements=["org_id", "provider", "provider_event_id"]
            )
            .returning(WebhookEvent.id)
        )
        inserted_id = (await session.execute(stmt)).scalar_one_or_none()

        if inserted_id is None:
            existing_id = (
                await session.execute(
                    select(WebhookEvent.id).where(
                        WebhookEvent.org_id == tenant.org_id,
                        WebhookEvent.provider == provider,
                        WebhookEvent.provider_event_id == provider_event_id,
                    )
                )
            ).scalar_one()

    if inserted_id is not None:
        await arq_pool.enqueue_job(
            "process_webhook_event",
            str(inserted_id),
            str(tenant.org_id),
            _job_id=f"webhook:{tenant.org_id}:{inserted_id}",
        )
        return WebhookAcceptedResponse(
            status="queued",
            event_id=inserted_id,
            deduplicated=False,
        )

    assert existing_id is not None
    return WebhookAcceptedResponse(
        status="duplicate_ignored",
        event_id=existing_id,
        deduplicated=True,
    )


@router.post(
    "/slack",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=WebhookAcceptedResponse | dict[str, str],
)
async def ingest_slack_webhook(
    request: Request,
    tenant: TenantDep,
    arq_pool: ArqPoolDep,
    x_slack_signature: Annotated[str | None, Header()] = None,
    x_slack_request_timestamp: Annotated[str | None, Header()] = None,
) -> WebhookAcceptedResponse | dict[str, str]:
    """Verify Slack HMAC signature, deduplicate event in DB, enqueue arq job, return 202."""
    settings = get_settings()
    raw_body = await _read_bounded_body(request, settings.max_webhook_bytes)
    if not verify_slack_signature(
        secret=settings.slack_signing_secret,
        timestamp_header=x_slack_request_timestamp,
        signature_header=x_slack_signature,
        raw_body=raw_body,
        tolerance_seconds=settings.hmac_tolerance_seconds,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Slack webhook signature",
        )

    try:
        raw_json = sanitize_payload_tree(json.loads(raw_body.decode("utf-8")))
        payload = SlackWebhookPayload.model_validate(raw_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid Slack payload: {exc}",
        ) from exc

    if payload.type == "url_verification" and payload.challenge:
        return {"challenge": payload.challenge}

    provider_event_id = payload.event_id or (payload.event.ts if payload.event else None)
    if not provider_event_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Missing Slack event_id or event.ts",
        )

    return await _persist_and_enqueue(
        tenant=tenant,
        arq_pool=arq_pool,
        provider="slack",
        provider_event_id=provider_event_id,
        payload=raw_json,
    )


@router.post(
    "/email",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=WebhookAcceptedResponse,
)
async def ingest_email_webhook(
    request: Request,
    tenant: TenantDep,
    arq_pool: ArqPoolDep,
    x_webhook_signature: Annotated[str | None, Header()] = None,
    x_webhook_timestamp: Annotated[str | None, Header()] = None,
) -> WebhookAcceptedResponse:
    """Verify Email webhook HMAC signature, deduplicate by message_id, enqueue arq job, return 202."""
    settings = get_settings()
    raw_body = await _read_bounded_body(request, settings.max_webhook_bytes)
    if not verify_email_hmac_signature(
        secret=settings.email_webhook_secret,
        timestamp_header=x_webhook_timestamp,
        signature_header=x_webhook_signature,
        raw_body=raw_body,
        tolerance_seconds=settings.hmac_tolerance_seconds,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email webhook signature",
        )

    try:
        raw_json = sanitize_payload_tree(json.loads(raw_body.decode("utf-8")))
        payload = EmailWebhookPayload.model_validate(raw_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid email payload: {exc}",
        ) from exc

    return await _persist_and_enqueue(
        tenant=tenant,
        arq_pool=arq_pool,
        provider="email",
        provider_event_id=payload.message_id,
        payload=raw_json,
    )
