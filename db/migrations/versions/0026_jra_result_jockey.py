"""Preserve the JRA result's jockey name and carried weight for display."""

import sqlalchemy as sa
from alembic import op

revision = "0026_jra_result_jockey"
down_revision = "0025_jrdb_source"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.add_column("race_results", sa.Column("jra_jockey_name", sa.Text(), nullable=True))
    op.add_column("race_results", sa.Column("jra_jockey_weight", sa.Numeric(), nullable=True))


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.drop_column("race_results", "jra_jockey_weight")
    op.drop_column("race_results", "jra_jockey_name")
