"""Drop legacy customer_accounts table superseded by customers."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_drop_legacy_customer_accounts"
down_revision: str | None = "0004_phase2_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP POLICY IF EXISTS tenant_isolation_customer_accounts ON customer_accounts;")
    op.drop_index("ix_customer_accounts_domain", table_name="customer_accounts")
    op.drop_index("ix_customer_accounts_org_id", table_name="customer_accounts")
    op.drop_table("customer_accounts")


def downgrade() -> None:
    op.create_table(
        "customer_accounts",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("org_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("domain", sa.String(length=255), nullable=False),
        sa.Column("company_name", sa.String(length=200), nullable=False),
        sa.Column("tier", sa.String(length=40), nullable=False, server_default="starter"),
        sa.Column("arr_usd", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("sla_hours", sa.Integer(), nullable=False, server_default="24"),
        sa.Column("owner_email", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("org_id", "domain", name="uq_customer_org_domain"),
    )
    op.create_index("ix_customer_accounts_org_id", "customer_accounts", ["org_id"])
    op.create_index("ix_customer_accounts_domain", "customer_accounts", ["domain"])

    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE customer_accounts TO app_user;")
        op.execute("ALTER TABLE customer_accounts ENABLE ROW LEVEL SECURITY;")
        op.execute("ALTER TABLE customer_accounts FORCE ROW LEVEL SECURITY;")
        op.execute(
            """
            CREATE POLICY tenant_isolation_customer_accounts ON customer_accounts
            USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid)
            WITH CHECK (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);
            """
        )
