"""Phase 2 hardening schema alignment: provider/event_id/attempt_count/fallback_used/last_error."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_phase2_hardening"
down_revision: str | None = "0003_agent_run_tool_calls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # webhook_events: source -> provider, external_event_id -> provider_event_id, attempts -> attempt_count
    op.drop_constraint("uq_webhook_event_dedup", "webhook_events", type_="unique")
    op.alter_column("webhook_events", "source", new_column_name="provider")
    op.alter_column("webhook_events", "external_event_id", new_column_name="provider_event_id")
    op.alter_column("webhook_events", "attempts", new_column_name="attempt_count")
    op.create_unique_constraint(
        "uq_webhook_event_dedup",
        "webhook_events",
        ["org_id", "provider", "provider_event_id"],
    )

    # outbound_actions: webhook_event_id -> event_id, normalize statuses
    op.drop_index("ix_outbound_actions_webhook_event_id", table_name="outbound_actions")
    op.alter_column("outbound_actions", "webhook_event_id", new_column_name="event_id")
    op.create_index("ix_outbound_actions_event_id", "outbound_actions", ["event_id"])
    op.alter_column(
        "outbound_actions",
        "status",
        server_default=sa.text("'in_progress'"),
    )

    # agent_runs: attempt -> attempt_count, error_message -> last_error, add fallback_used
    op.alter_column("agent_runs", "attempt", new_column_name="attempt_count")
    op.alter_column("agent_runs", "error_message", new_column_name="last_error")
    op.alter_column(
        "agent_runs",
        "status",
        server_default=sa.text("'processing'"),
    )
    op.add_column(
        "agent_runs",
        sa.Column(
            "fallback_used",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )

    # Migrate legacy Phase 1 status strings to Phase 2 state machine values
    op.execute("UPDATE webhook_events SET status = 'succeeded' WHERE status = 'completed'")
    op.execute("UPDATE agent_runs SET status = 'succeeded' WHERE status = 'completed'")
    op.execute(
        "UPDATE agent_runs SET status = 'fallback_triaged', fallback_used = true WHERE status = 'fallback'"
    )
    op.execute("UPDATE agent_runs SET status = 'processing' WHERE status = 'running'")
    op.execute("UPDATE outbound_actions SET status = 'in_progress' WHERE status = 'pending'")
    op.execute("UPDATE outbound_actions SET status = 'completed' WHERE status = 'succeeded'")


def downgrade() -> None:
    op.execute("UPDATE outbound_actions SET status = 'succeeded' WHERE status = 'completed'")
    op.execute("UPDATE outbound_actions SET status = 'pending' WHERE status = 'in_progress'")
    op.execute("UPDATE agent_runs SET status = 'running' WHERE status = 'processing'")
    op.execute("UPDATE agent_runs SET status = 'fallback' WHERE status = 'fallback_triaged'")
    op.execute("UPDATE agent_runs SET status = 'completed' WHERE status = 'succeeded'")
    op.execute("UPDATE webhook_events SET status = 'completed' WHERE status = 'succeeded'")

    op.drop_column("agent_runs", "fallback_used")
    op.alter_column(
        "agent_runs",
        "status",
        server_default=sa.text("'running'"),
    )
    op.alter_column("agent_runs", "last_error", new_column_name="error_message")
    op.alter_column("agent_runs", "attempt_count", new_column_name="attempt")

    op.alter_column(
        "outbound_actions",
        "status",
        server_default=sa.text("'pending'"),
    )
    op.drop_index("ix_outbound_actions_event_id", table_name="outbound_actions")
    op.alter_column("outbound_actions", "event_id", new_column_name="webhook_event_id")
    op.create_index(
        "ix_outbound_actions_webhook_event_id", "outbound_actions", ["webhook_event_id"]
    )

    op.drop_constraint("uq_webhook_event_dedup", "webhook_events", type_="unique")
    op.alter_column("webhook_events", "attempt_count", new_column_name="attempts")
    op.alter_column("webhook_events", "provider_event_id", new_column_name="external_event_id")
    op.alter_column("webhook_events", "provider", new_column_name="source")
    op.create_unique_constraint(
        "uq_webhook_event_dedup",
        "webhook_events",
        ["org_id", "source", "external_event_id"],
    )
