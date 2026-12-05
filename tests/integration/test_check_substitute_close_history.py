"""Issue 969's check over stored snapshots, on the test database."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

# Imported as the script imports its sibling, so both share one ``compare_substitute_close``.
import check_substitute_close_history as chk
import pytest
from odds_core.models import EventStatus
from odds_core.vocabulary import Source, TimeBasis
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_shaped_snapshot
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import (
    betfair_exchange_bookmaker,
    make_epl_event,
    store_tagged,
    three_way_bookmaker,
)
from tests.test_helpers import make_tagged_snapshot as tagged

PINNACLE = (2.0, 3.5, 4.0)
FDUK_BETFAIR = (3.0, 3.0, 3.0)
API = (2.1, 3.4, 3.9)


def fair(prices: tuple[float, ...]) -> list[float]:
    implied = [1 / p for p in prices]
    return [p / sum(implied) for p in implied]


async def add_game(
    session: AsyncSession,
    event_id: int,
    kickoff: datetime,
    lead_minutes: float | None = None,
    status: EventStatus = EventStatus.FINAL,
) -> None:
    event = make_epl_event(event_id, kickoff, f"Home {event_id}", f"Away {event_id}", status=status)
    session.add(event)
    await session.flush()
    home, away = event.home_team, event.away_team
    books = [
        three_way_bookmaker("pinnacle", PINNACLE, home_team=home, away_team=away),
        betfair_exchange_bookmaker(FDUK_BETFAIR, home_team=home, away_team=away),
    ]
    await store_tagged(session, tagged(event_id, kickoff, books, "football_data_uk", "kickoff"))
    if lead_minutes is not None:
        await store_shaped_snapshot(
            session,
            event,
            {"bookmakers": [betfair_exchange_bookmaker(API, home_team=home, away_team=away)]},
            kickoff - timedelta(minutes=lead_minutes),
            SnapshotShape(Source.ODDS_API, TimeBasis.SOURCE_STAMPED, None),
        )


class TestLoadPeriod:
    @pytest.fixture
    async def stored(self, pglite_async_session: AsyncSession) -> AsyncSession:
        session = pglite_async_session
        await add_game(session, 1, datetime(2022, 3, 5, 15, 0, tzinfo=UTC), 5)
        await add_game(session, 2, datetime(2022, 3, 5, 17, 30, tzinfo=UTC), 10)
        await add_game(session, 3, datetime(2022, 3, 6, 14, 0, tzinfo=UTC))
        await add_game(session, 4, datetime(2023, 7, 1, 15, 0, tzinfo=UTC), 5)
        await add_game(session, 5, datetime(2025, 3, 1, 15, 0, tzinfo=UTC), 4.4)
        await session.commit()
        return session

    async def test_dp_is_against_fduks_pinnacle_close_within_six_minutes(
        self, stored: AsyncSession
    ) -> None:
        found = await chk.load_period(stored, "soccer_epl", chk.SAMPLE)
        expected = [(a - p) * 100 for a, p in zip(fair(API), fair(PINNACLE), strict=True)]
        assert found.dp_pp.tolist() == [pytest.approx(expected)]
        assert found.leads == {"5": 1, "10": 1}
        assert found.counts["final_events"] == 3
        assert found.counts["no_oddsapi_snapshot"] == 1
        assert (found.counts["compared"], found.counts["kept"]) == (2, 1)

    async def test_the_baseline_reads_its_own_season(self, stored: AsyncSession) -> None:
        found = await chk.load_period(stored, "soccer_epl", chk.BASELINE)
        assert found.counts["kept"] == 1 and found.leads == {"4": 1}


class TestLoadSampleEvents:
    async def test_samples_final_games_of_the_sample_period_on_the_grid(
        self, pglite_async_session: AsyncSession
    ) -> None:
        session = pglite_async_session
        games: list[tuple[int, datetime, EventStatus]] = [
            (1, datetime(2021, 6, 30, 15, 0, tzinfo=UTC), EventStatus.FINAL),
            (2, datetime(2021, 8, 14, 15, 0, tzinfo=UTC), EventStatus.FINAL),
            (3, datetime(2021, 8, 14, 15, 15, tzinfo=UTC), EventStatus.FINAL),
            (4, datetime(2021, 8, 15, 15, 0, tzinfo=UTC), EventStatus.POSTPONED),
            (5, datetime(2022, 10, 1, 11, 45, tzinfo=UTC), EventStatus.FINAL),
            (6, datetime(2023, 7, 1, 15, 0, tzinfo=UTC), EventStatus.FINAL),
        ]
        for event_id, kickoff, status in games:
            session.add(
                make_epl_event(event_id, kickoff, f"H{event_id}", f"A{event_id}", status=status)
            )
        await session.commit()
        assert await chk.load_sample_events(session, "soccer_epl", 100, 969) == [2, 5]
        assert len(await chk.load_sample_events(session, "soccer_epl", 1, 969)) == 1
