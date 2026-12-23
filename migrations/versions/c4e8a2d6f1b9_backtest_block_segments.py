"""a stored development block lists its segments

Revision ID: c4e8a2d6f1b9
Revises: a1c5e9b3d7f2
Create Date: 2026-12-23 12:00:00.000000

A development block can cover different days per league, so each entry of
``candidate_backtests.blocks`` holds ``segments`` of ``start``, ``end`` and ``leagues`` in place of
its own. The upgrade makes each stored block one segment. The downgrade gives a block its
segments' first start, last end and every league, which overstates the days of a block whose
segments differ.
"""

import sqlalchemy as sa
from alembic import op

revision = "c4e8a2d6f1b9"
down_revision = "a1c5e9b3d7f2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.execute(
        sa.text(
            """
            UPDATE candidate_backtests SET blocks = (
                SELECT jsonb_agg(
                    jsonb_build_object(
                        'name', b->'name',
                        'segments', jsonb_build_array(
                            jsonb_build_object(
                                'start', b->'start', 'end', b->'end', 'leagues', b->'leagues'
                            )
                        ),
                        'bets', b->'bets',
                        'mean_ev', b->'mean_ev'
                    )
                    ORDER BY i
                )
                FROM jsonb_array_elements(blocks) WITH ORDINALITY AS t(b, i)
            )
            WHERE jsonb_typeof(blocks) = 'array' AND blocks <> '[]'::jsonb
            """
        )
    )


def downgrade() -> None:
    op.execute(sa.text("SET lock_timeout = '10s'"))
    op.execute(
        sa.text(
            """
            UPDATE candidate_backtests SET blocks = (
                SELECT jsonb_agg(
                    jsonb_build_object(
                        'name', b->'name',
                        'start', (
                            SELECT to_jsonb(min(s->>'start'))
                            FROM jsonb_array_elements(b->'segments') AS s
                        ),
                        'end', (
                            SELECT to_jsonb(max(s->>'end'))
                            FROM jsonb_array_elements(b->'segments') AS s
                        ),
                        'leagues', (
                            SELECT jsonb_agg(league)
                            FROM jsonb_array_elements(b->'segments') AS s,
                                jsonb_array_elements(s->'leagues') AS league
                        ),
                        'bets', b->'bets',
                        'mean_ev', b->'mean_ev'
                    )
                    ORDER BY i
                )
                FROM jsonb_array_elements(blocks) WITH ORDINALITY AS t(b, i)
            )
            WHERE jsonb_typeof(blocks) = 'array' AND blocks <> '[]'::jsonb
            """
        )
    )
