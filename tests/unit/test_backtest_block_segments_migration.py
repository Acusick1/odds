"""Tests for the c4e8a2d6f1b9 migration: stored development blocks as segments."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import pytest
from odds_core.candidate_backtest_models import CandidateBacktest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.unit.test_candidate_backtests_migration import _load, _run, backtest

FLAT = [
    {
        "name": "EPL 2024-26",
        "start": "2024-08-01",
        "end": "2026-07-31",
        "leagues": ["soccer_epl"],
        "bets": 55,
        "mean_ev": 0.06,
    },
    {
        "name": "five leagues 2024-25",
        "start": "2024-08-01",
        "end": "2025-07-31",
        "leagues": ["soccer_spain_la_liga", "soccer_italy_serie_a"],
        "bets": 0,
        "mean_ev": None,
    },
]
SEGMENTED = [
    {
        "name": "EPL 2024-26",
        "segments": [{"start": "2024-08-01", "end": "2026-07-31", "leagues": ["soccer_epl"]}],
        "bets": 55,
        "mean_ev": 0.06,
    },
    {
        "name": "five leagues 2024-25",
        "segments": [
            {
                "start": "2024-08-01",
                "end": "2025-07-31",
                "leagues": ["soccer_spain_la_liga", "soccer_italy_serie_a"],
            }
        ],
        "bets": 0,
        "mean_ev": None,
    },
]


@pytest.fixture(scope="module")
def migration() -> ModuleType:
    return _load("c4e8a2d6f1b9_backtest_block_segments.py")


async def _step(session: AsyncSession, migration: ModuleType, step: str) -> list[Any]:
    connection = await session.connection()
    await connection.run_sync(lambda c: _run(c, migration, step))
    session.expire_all()
    found = await session.execute(select(CandidateBacktest).order_by(CandidateBacktest.id))
    return [r.blocks for r in found.scalars()]


class TestBlockSegmentsMigration:
    async def test_upgrade_makes_each_block_one_segment_and_downgrade_reverses_it(
        self, paper_trades_session: AsyncSession, migration: ModuleType
    ) -> None:
        session = paper_trades_session
        session.add_all([backtest(blocks=FLAT), backtest(candidate_name="replay", blocks=None)])
        await session.flush()

        assert await _step(session, migration, "upgrade") == [SEGMENTED, None]
        assert await _step(session, migration, "downgrade") == [FLAT, None]

    async def test_downgrade_spans_a_block_whose_segments_differ(
        self, paper_trades_session: AsyncSession, migration: ModuleType
    ) -> None:
        session = paper_trades_session
        six = {
            "name": "six leagues 2024-26",
            "segments": [
                {"start": "2024-08-01", "end": "2026-07-31", "leagues": ["soccer_epl"]},
                {"start": "2024-08-01", "end": "2025-07-31", "leagues": ["soccer_efl_champ"]},
            ],
            "bets": 3,
            "mean_ev": 0.01,
        }
        session.add(backtest(blocks=[six]))
        await session.flush()

        assert await _step(session, migration, "downgrade") == [
            [
                {
                    "name": "six leagues 2024-26",
                    "start": "2024-08-01",
                    "end": "2026-07-31",
                    "leagues": ["soccer_epl", "soccer_efl_champ"],
                    "bets": 3,
                    "mean_ev": 0.01,
                }
            ]
        ]
