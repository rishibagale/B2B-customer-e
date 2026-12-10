"""Add customers table with tier enum, SLA minutes, GitHub repo, Slack channel, and RLS."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_customers_table"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "customers",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("org_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("domain", sa.String(length=255), nullable=False),
        sa.Column("company_name", sa.String(length=200), nullable=False),
        sa.Column(
            "tier",
            sa.Enum(
                "enterprise",
                "growth",
                "starter",
                name="customer_tier",
                native_enum=False,
                length=32,
            ),
            nullable=False,
            server_default="starter",
        ),
        sa.Column("arr_usd", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("sla_minutes", sa.Integer(), nullable=False, server_default="1440"),
        sa.Column("github_repo", sa.String(length=255), nullable=False),
        sa.Column("slack_channel", sa.String(length=120), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("org_id", "domain", name="uq_customers_org_domain"),
    )
    op.create_index("ix_customers_org_id", "customers", ["org_id"])
    op.create_index("ix_customers_domain", "customers", ["domain"])

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            """
            DO $$
            BEGIN
                GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE customers TO app_user;
            EXCEPTION WHEN insufficient_privilege OR undefined_object THEN
                NULL;
            END
            $$;
            """
        )
        op.execute("ALTER TABLE customers ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE customers FORCE ROW LEVEL SECURITY")
        op.execute(
            """
            CREATE POLICY tenant_isolation_customers ON customers
            USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid)
            WITH CHECK (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid)
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP POLICY IF EXISTS tenant_isolation_customers ON customers")
    op.drop_index("ix_customers_domain", table_name="customers")
    op.drop_index("ix_customers_org_id", table_name="customers")
    op.drop_table("customers")
