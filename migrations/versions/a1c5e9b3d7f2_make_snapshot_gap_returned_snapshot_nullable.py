"""a provider gap may have no returned snapshot

Revision ID: a1c5e9b3d7f2
Revises: d3a7f1c9e2b4
Create Date: 2026-12-07 15:00:00.000000

A request earlier than any snapshot the provider holds returns a null ``timestamp``, so the
recorded gap has no returned snapshot. The downgrade deletes those gaps, which the old column
cannot hold; a rerun then buys those calls again.
"""

import sqlalchemy as sa
from alembic import op

revision = "a1c5e9b3d7f2"
down_revision = "d3a7f1c9e2b4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.alter_column("odds_api_snapshot_gaps", "returned_snapshot", nullable=True)


def downgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.execute(sa.text("DELETE FROM odds_api_snapshot_gaps WHERE returned_snapshot IS NULL"))
    op.alter_column("odds_api_snapshot_gaps", "returned_snapshot", nullable=False)
