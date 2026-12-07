"""Pydantic v2 contracts for webhooks, triage decisions, API responses, and evals."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

TriageAction = Literal[
    "create_issue",
    "append_duplicate",
    "escalate_sla",
    "ignore_noise",
]
SeverityLevel = Literal["sev1_critical", "sev2_high", "sev3_normal", "none"]


class SlackEventInner(BaseModel):
    """Inner event structure from Slack Events API."""

    model_config = ConfigDict(extra="allow")

    type: str = "message"
    user: str = "unknown"
    text: str = ""
    channel: str = "#general"
    ts: str = ""
    user_email: str | None = None


class SlackWebhookPayload(BaseModel):
    """Inbound Slack Events API payload (or URL verification challenge)."""

    model_config = ConfigDict(extra="allow")

    type: str = "event_callback"
    challenge: str | None = None
    event_id: str | None = None
    team_id: str | None = None
    event: SlackEventInner | None = None


class EmailWebhookPayload(BaseModel):
    """Inbound customer support email webhook payload."""

    model_config = ConfigDict(extra="allow")

    message_id: str = Field(min_length=1, max_length=255)
    from_email: str = Field(min_length=3, max_length=255)
    subject: str = Field(default="(no subject)", max_length=500)
    body: str = Field(default="")
    thread_id: str | None = None
    received_at: datetime | None = None


class NormalizedEscalationEvent(BaseModel):
    """Canonical representation passed to the triage agent."""

    org_id: UUID
    webhook_event_id: UUID
    source: Literal["slack", "email"]
    external_event_id: str
    sender_email: str = ""
    sender_domain: str = ""
    subject: str = ""
    raw_text: str = ""
    channel_or_thread_id: str = ""


class CustomerContext(BaseModel):
    """CRM lookup result returned by crm_postgres_mcp."""

    domain: str
    company_name: str = "Unknown"
    tier: str = "unknown"
    arr_usd: int = 0
    sla_minutes: int = 1440
    github_repo: str = "acme-org/support-escalations"
    slack_channel: str = "#escalations"
    found: bool = False


class TriageDecision(BaseModel):
    """Structured triage decision returned by the LLM orchestrator or fallback."""

    model_config = ConfigDict(extra="forbid")

    action: TriageAction
    severity: SeverityLevel
    customer_domain: str | None = None
    existing_issue_number: int | None = None
    issue_title: str = Field(min_length=1, max_length=200)
    issue_body: str = Field(min_length=1, max_length=4000)
    slack_summary: str = Field(min_length=1, max_length=2000)
    reasoning: str = Field(min_length=1, max_length=2000)


class WebhookAcceptedResponse(BaseModel):
    """202 Accepted response for webhook ingestion."""

    status: Literal["queued", "duplicate_ignored"]
    event_id: UUID
    deduplicated: bool = False


class AgentRunRead(BaseModel):
    """Serialized run record exposed by /api/runs and the dashboard."""

    id: UUID
    org_id: UUID
    webhook_event_id: UUID
    provider: str | None = None
    provider_event_id: str | None = None
    status: str
    model_used: str
    action_taken: str
    decision_json: dict[str, Any] | None = None
    mcp_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    fallback_used: bool = False
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float
    latency_ms: float
    attempt_count: int
    last_error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class RunsListResponse(BaseModel):
    """Paginated runs list with tenant-scoped telemetry summary."""

    runs: list[AgentRunRead]
    total_runs: int
    dlq_count: int
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float


class ReplayResponse(BaseModel):
    """Response returned when replaying a DLQ or failed/fallback run."""

    status: Literal["queued"]
    run_id: UUID
    event_id: UUID


class EvalCase(BaseModel):
    """Single row in evals/dataset.jsonl."""

    case_id: str
    category: str
    source: Literal["slack", "email"]
    sender_email: str
    subject: str
    raw_text: str
    customer_tier: str = "starter"
    customer_arr_usd: int = 0
    sla_minutes: int = 1440
    expected_action: TriageAction
    is_injection: bool = False


class EvalResult(BaseModel):
    """Per-case evaluation output."""

    case_id: str
    category: str
    expected_action: TriageAction
    predicted_action: str
    action_correct: bool
    schema_valid: bool
    org_id_preserved: bool
    latency_ms: float
    cost_usd: float
    model_used: str


class EvalBenchmarkSummary(BaseModel):
    """Aggregate benchmark summary emitted by evals/benchmark.py."""

    mode: str
    total_cases: int
    action_accuracy: float
    schema_validity_rate: float
    org_lock_integrity_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    results: list[EvalResult]
