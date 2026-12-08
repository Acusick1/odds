"""A registered candidate replicated on stored events of the replication blocks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from odds_analytics import replication
from odds_core.vocabulary import Source

from tests.integration.test_candidate_backtest import add_event, candidate

pytestmark = pytest.mark.integration


def at(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, 15, 0, tzinfo=UTC)


class TestReplicate:
    async def test_replays_each_block_on_its_leagues_and_days_only(
        self, pglite_async_session: Any
    ) -> None:
        session = pglite_async_session
        # Each bets the home price at EV +10% against its Betfair close.
        await add_event(session, 1, at(2021, 10, 2))
        await add_event(session, 2, at(2023, 3, 4), sport="soccer_spain_la_liga")
        await add_event(session, 3, at(2024, 3, 2), sport="soccer_netherlands_eredivisie")
        await add_event(session, 4, at(2024, 2, 3), sport="soccer_italy_serie_b")
        await add_event(session, 8, at(2022, 10, 1), sport="soccer_greece_super_league")
        # A league issue 969 failed for 2021-23, a development block's day and a sealed day.
        await add_event(session, 5, at(2022, 3, 5), sport="soccer_italy_serie_b")
        await add_event(session, 6, at(2023, 3, 11))
        await add_event(session, 7, at(2025, 9, 6), sport="soccer_spain_la_liga")

        result = await replication.replicate(
            session, candidate(leagues=["soccer_epl", "soccer_spain_la_liga"])
        )

        placed = {b.block.name: [bet.event_id for bet in b.placed] for b in result.blocks}
        assert placed == {
            "EPL 2021-22": [1],
            "five leagues 2021-22": [],
            "five leagues 2022-24": [2],
            "twelve leagues 2021-23": [],
            "Greek Super League 2021-23, close untested": [8],
            "twelve leagues 2023-25": [4, 3],
        }
        assert [(b.block.name, b.score.bets, b.score.events) for b in result.blocks] == [
            ("EPL 2021-22", 1, 1),
            ("five leagues 2021-22", 0, 0),
            ("five leagues 2022-24", 1, 1),
            ("twelve leagues 2021-23", 0, 0),
            ("Greek Super League 2021-23, close untested", 1, 1),
            ("twelve leagues 2023-25", 2, 2),
        ]
        scores = {b.block.name: b.score for b in result.blocks}
        empty = scores["five leagues 2021-22"]
        assert (empty.mean_ev, empty.interval, empty.closes) == (None, None, {})
        scored = scores["twelve leagues 2023-25"]
        assert scored.mean_ev == pytest.approx(0.1)
        assert scored.interval == (pytest.approx(0.1), pytest.approx(0.1))
        assert scored.closes == {Source.BETFAIR: 2}
