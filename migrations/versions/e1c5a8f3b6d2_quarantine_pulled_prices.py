"""quarantine pulled prices

Revision ID: e1c5a8f3b6d2
Revises: d4b7e2a9c1f3
Create Date: 2026-11-30 12:00:00.000000

Adds ``pulled`` to the reasons ``quarantined_prices`` takes: the OddsPortal prices the site
shows struck through (#350). The downgrade deletes the pulled rows, which no earlier writer
stored anywhere.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "e1c5a8f3b6d2"
down_revision = "d4b7e2a9c1f3"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_quarantined_prices_reason"


def upgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.drop_constraint(CONSTRAINT, "quarantined_prices", type_="check")
    op.create_check_constraint(
        CONSTRAINT, "quarantined_prices", "reason IN ('long_retail_outlier', 'pulled')"
    )


def downgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.execute(sa.text("DELETE FROM quarantined_prices WHERE reason = 'pulled'"))
    op.drop_constraint(CONSTRAINT, "quarantined_prices", type_="check")
    op.create_check_constraint(
        CONSTRAINT, "quarantined_prices", "reason IN ('long_retail_outlier')"
    )
