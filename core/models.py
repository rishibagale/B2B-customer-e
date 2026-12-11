"""SQLAlchemy models and finite state enums for tenant data, events, runs, and ledger rows."""

import enum
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy import (
    Enum as SAEnum,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONBCompat = JSON().with_variant(JSONB(), "postgresql")


class CustomerTier(enum.StrEnum):
    """Contract tier governing customer SLA and escalation routing."""

    ENTERPRISE = "enterprise"
    GROWTH = "growth"
    STARTER = "starter"


class EventStatus(enum.StrEnum):
    """Lifecycle states of an ingested webhook_events record."""

    QUEUED = "queued"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FALLBACK_TRIAGED = "fallback_triaged"
    DLQ = "dlq"


class RunStatus(enum.StrEnum):
    """Lifecycle states of a worker triage attempt in agent_runs."""

    QUEUED = "queued"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FALLBACK_TRIAGED = "fallback_triaged"
    FAILED = "failed"
    DLQ = "dlq"


class ActionStatus(enum.StrEnum):
    """Ledger states guarding idempotent outbound mutations."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


REPLAYABLE_RUN_STATUSES: frozenset[str] = frozenset(
    {RunStatus.DLQ, RunStatus.FALLBACK_TRIAGED, RunStatus.FAILED}
)


class Base(DeclarativeBase):
    """Shared declarative base for ORM models."""


class Organization(Base):
    """Top-level tenant boundary."""

    __tablename__ = "organizations"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(String(100), nullable=False, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    api_keys: Mapped[list["ApiKey"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", passive_deletes=True
    )
    customers: Mapped[list["Customer"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", passive_deletes=True
    )
    webhook_events: Mapped[list["WebhookEvent"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", passive_deletes=True
    )
    outbound_actions: Mapped[list["OutboundAction"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", passive_deletes=True
    )
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan", passive_deletes=True
    )


class ApiKey(Base):
    """Tenant API key persisted only as a SHA-256 digest."""

    __tablename__ = "api_keys"

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    org_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False, default="default")
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    organization: Mapped[Organization] = relationship(back_populates="api_keys")


class Customer(Base):
    """Customer contract profile storing tier, ARR, SLA window, and routing targets."""

    __tablename__ = "customers"
    __table_args__ = (
        UniqueConstraint("org_id", "domain", name="uq_customers_org_domain"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    org_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    domain: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    company_name: Mapped[str] = mapped_column(String(200), nullable=False)
    tier: Mapped[CustomerTier] = mapped_column(
        SAEnum(
            CustomerTier,
            name="customer_tier",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            length=32,
        ),
        nullable=False,
        default=CustomerTier.STARTER,
    )
    arr_usd: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sla_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=1440)
    github_repo: Mapped[str] = mapped_column(String(255), nullable=False)
    slack_channel: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    organization: Mapped[Organization] = relationship(back_populates="customers")


class WebhookEvent(Base):
    """Deduplicated inbound Slack or Email event queued for worker execution."""

    __tablename__ = "webhook_events"
    __table_args__ = (
        UniqueConstraint("org_id", "provider", "provider_event_id", name="uq_webhook_event_dedup"),
        Index("ix_webhook_events_org_status", "org_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    org_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    provider_event_id: Mapped[str] = mapped_column(String(255), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONBCompat, nullable=False)
    signature_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=EventStatus.QUEUED)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    organization: Mapped[Organization] = relationship(back_populates="webhook_events")
    outbound_actions: Mapped[list["OutboundAction"]] = relationship(
        back_populates="webhook_event", cascade="all, delete-orphan", passive_deletes=True
    )
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        back_populates="webhook_event", cascade="all, delete-orphan", passive_deletes=True
    )


class OutboundAction(Base):
    """Ledger enforcing at-most-once execution for GitHub and Slack mutations."""

    __tablename__ = "outbound_actions"
    __table_args__ = (
        UniqueConstraint("org_id", "idempotency_key", name="uq_outbound_action_idempotency"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    org_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("webhook_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(255), nullable=False)
    target_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=ActionStatus.IN_PROGRESS)
    response_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONBCompat, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    organization: Mapped[Organization] = relationship(back_populates="outbound_actions")
    webhook_event: Mapped[WebhookEvent] = relationship(back_populates="outbound_actions")


class AgentRun(Base):
    """Per-attempt triage trace capturing model metrics, MCP tool calls, and errors."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_agent_runs_org_created", "org_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    org_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    webhook_event_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("webhook_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=RunStatus.PROCESSING)
    model_used: Mapped[str] = mapped_column(String(120), nullable=False, default="pending")
    action_taken: Mapped[str] = mapped_column(String(64), nullable=False, default="pending")
    decision_json: Mapped[dict[str, Any] | None] = mapped_column(JSONBCompat, nullable=True)
    mcp_tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSONBCompat, nullable=True
    )
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    organization: Mapped[Organization] = relationship(back_populates="agent_runs")
    webhook_event: Mapped[WebhookEvent] = relationship(back_populates="agent_runs")
