"""Enable non-superuser PaaS table-owner auth and seeding alongside tenant RLS."""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_paas_rls_owner_compat"
down_revision: str | None = "0005_drop_customer_accounts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # Non-owner runtime roles (app_user) remain blocked by ENABLE ROW LEVEL SECURITY,
        # while PaaS table-owner roles (e.g. Render escalation_user) can bootstrap orgs
        # and run SECURITY DEFINER resolve_api_key() before app.current_org_id is bound.
        op.execute("ALTER TABLE organizations NO FORCE ROW LEVEL SECURITY;")
        op.execute("ALTER TABLE api_keys NO FORCE ROW LEVEL SECURITY;")


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TABLE organizations FORCE ROW LEVEL SECURITY;")
        op.execute("ALTER TABLE api_keys FORCE ROW LEVEL SECURITY;")
