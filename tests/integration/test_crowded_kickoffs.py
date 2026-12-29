"""The Odds API's snapshots of moved games as candidate inputs, the quota guard, and the plan read
from the stored fixtures (#736)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from odds_core.api_models import OddsResponse, parse_api_event
from odds_core.bookmakers import UK_RETAIL_BOOKMAKERS
from odds_core.models import Event, EventStatus, FetchLog, OddsSnapshot
from odds_core.vocabulary import Market
from odds_lambda import crowded_kickoffs
from odds_lambda.candidate_rules import Lookback, SharpInput, load_market_state
from odds_lambda.crowded_kickoffs import Move, crowded_plan, has_spare_units
from odds_lambda.ingestion import OddsIngestionService
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import SessionFactory, StubOddsClient

pytestmark = pytest.mark.integration

CHAMP = "soccer_efl_champ"
KICKOFF = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
MAX_AGE = timedelta(minutes=10)


def _champ_event(event_id: int, home: str, away: str, kickoff: datetime = KICKOFF) -> Event:
    return Event(
        id=event_id,
        sport_key=CHAMP,
        sport_title="Championship",
        commence_time=kickoff,
        home_team=home,
        away_team=away,
        status=EventStatus.SCHEDULED,
    )


def _listed(api_id: str, home: str, away: str, kickoff: datetime = KICKOFF) -> dict[str, Any]:
    """An Odds API game as ``get_odds`` returns it: three-way ``h2h`` relabelled ``1x2`` and
    ``betfair_ex_uk`` keyed ``betfair_exchange``."""

    def book(key: str, prices: tuple[int, int, int]) -> dict[str, Any]:
        names = (home, "Draw", away)
        return {
            "key": key,
            "title": key,
            "last_update": kickoff.isoformat(),
            "markets": [
                {
                    "key": "1x2",
                    "outcomes": [
                        {"name": n, "price": p} for n, p in zip(names, prices, strict=True)
                    ],
                }
            ],
        }

    return {
        "id": api_id,
        "sport_key": CHAMP,
        "sport_title": "Championship",
        "commence_time": kickoff.isoformat(),
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            # American odds, the format the client requests.
            book("williamhill", (110, 250, 300)),
            book("betfair_exchange", (100, 260, 320)),
        ],
    }


async def _ingest(
    session: AsyncSession, mock_settings: Any, games: list[dict[str, Any]], at: datetime
) -> tuple[Any, StubOddsClient]:
    response = OddsResponse(
        events=[parse_api_event(g) for g in games],
        raw_events_data=games,
        response_time_ms=10,
        quota_remaining=300,
        quota_used=200,
        timestamp=at,
    )
    client = StubOddsClient(response)
    service = OddsIngestionService(
        client=client,  # type: ignore[arg-type]
        settings=mock_settings,
        session_factory=SessionFactory(session),
    )
    result = await service.ingest_sport(
        CHAMP,
        regions=["uk"],
        markets=["h2h"],
        keep=lambda event: event.commence_time == KICKOFF,
    )
    return result, client


@pytest.fixture
def crowded_session(
    pglite_async_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> AsyncSession:
    monkeypatch.setattr(
        crowded_kickoffs, "async_session_maker", SessionFactory(pglite_async_session)
    )
    return pglite_async_session


class TestOddsApiInputs:
    async def test_a_uk_region_snapshot_is_a_uk_retail_candidates_input_at_its_points(
        self, pglite_async_session: AsyncSession, mock_settings: Any
    ) -> None:
        session = pglite_async_session
        event = _champ_event(1, "Barnsley", "Blackpool")
        session.add(event)
        await session.flush()
        game = _listed("api1", "Barnsley", "Blackpool")

        # One call 1 minute before the 65-minute lookback point, one before the 50 decision.
        _, client = await _ingest(session, mock_settings, [game], KICKOFF - timedelta(minutes=66))
        await _ingest(session, mock_settings, [game], KICKOFF - timedelta(minutes=51))

        assert client.get_odds_calls == [
            {"sport": CHAMP, "regions": ["uk"], "markets": ["h2h"], "bookmakers": []}
        ]
        state = await load_market_state(
            session,
            event,
            Market.ONE_X_TWO,
            KICKOFF - timedelta(minutes=50),
            MAX_AGE,
            frozenset({SharpInput.EXCHANGE}),
            UK_RETAIL_BOOKMAKERS,
            lookbacks=(Lookback(15, MAX_AGE),),
        )
        assert state.has_input
        assert set(state.retail[None]) == {"williamhill"}
        assert state.exchange[None] is not None
        assert state.lookbacks[15].snapshot_time == KICKOFF - timedelta(minutes=66)
        assert state.lookbacks[15].exchange[None] is not None

    async def test_only_the_moved_games_of_a_response_are_stored(
        self, pglite_async_session: AsyncSession, mock_settings: Any
    ) -> None:
        session = pglite_async_session
        later = KICKOFF + timedelta(hours=2)
        session.add_all(
            [_champ_event(1, "Barnsley", "Blackpool"), _champ_event(2, "Burnley", "Cardiff", later)]
        )
        await session.flush()

        result, _ = await _ingest(
            session,
            mock_settings,
            [
                _listed("api1", "Barnsley", "Blackpool"),
                _listed("api2", "Burnley", "Cardiff", later),
            ],
            KICKOFF - timedelta(minutes=31),
        )

        stored = (await session.execute(select(OddsSnapshot.event_id))).scalars().all()
        assert set(stored) == {1}
        assert (result.total_events, result.processed_events) == (1, 1)
        log = (await session.execute(select(FetchLog))).scalar_one()
        assert (log.sport_key, log.events_count, log.api_quota_remaining) == (CHAMP, 2, 300)


def _quota(remaining: int, sport_key: str = "soccer_epl") -> FetchLog:
    return FetchLog(
        sport_key=sport_key,
        events_count=10,
        bookmakers_count=10,
        success=True,
        api_quota_remaining=remaining,
        api_quota_used=500 - remaining,
        response_time_ms=10,
        fetch_time=datetime.now(UTC),
    )


class TestQuotaGuard:
    @pytest.mark.parametrize(("remaining", "spare"), [(101, True), (100, False), (40, False)])
    async def test_a_key_at_or_below_the_reserve_makes_no_call(
        self,
        crowded_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
        remaining: int,
        spare: bool,
    ) -> None:
        crowded_session.add(_quota(remaining))
        await crowded_session.flush()
        alert = AsyncMock()
        monkeypatch.setattr(crowded_kickoffs, "send_recorded_alert", alert)

        assert await has_spare_units(CHAMP) is spare

        assert alert.await_count == (0 if spare else 1)
        if not spare:
            args, kwargs = alert.await_args  # type: ignore[misc]
            assert args[:2] == ("odds_api_reserve:key0", "warning")
            assert kwargs["reset_by"] == "odds_api_crowded_call:key0"

    async def test_the_championships_own_reading_counts_for_the_key_it_spends(
        self, crowded_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        crowded_session.add(_quota(90, CHAMP))
        await crowded_session.flush()
        monkeypatch.setattr(crowded_kickoffs, "send_recorded_alert", AsyncMock())

        assert not await has_spare_units("soccer_spain_la_liga")

    async def test_a_key_with_no_reading_has_spare_units(
        self, crowded_session: AsyncSession
    ) -> None:
        assert await has_spare_units(CHAMP)


LEAGUES = (CHAMP, "soccer_epl")


async def _boxing_day(session: AsyncSession) -> None:
    session.add_all(
        [
            *(_champ_event(i, f"H{i}", f"A{i}") for i in range(1, 11)),
            *(
                Event(
                    id=100 + i,
                    sport_key="soccer_epl",
                    sport_title="EPL",
                    commence_time=KICKOFF,
                    home_team=f"H{100 + i}",
                    away_team=f"A{100 + i}",
                    status=EventStatus.SCHEDULED,
                )
                for i in range(4)
            ),
            # A postponed game does not crowd its kick-off.
            _postponed(),
        ]
    )
    await session.flush()


def _postponed() -> Event:
    event = _champ_event(50, "P1", "P2")
    event.status = EventStatus.POSTPONED
    return event


class TestCrowdedPlan:
    async def test_boxing_day_moves_the_championships_three_pm_games(
        self, crowded_session: AsyncSession
    ) -> None:
        await _boxing_day(crowded_session)

        plan = await crowded_plan(LEAGUES, KICKOFF - timedelta(hours=7))

        assert plan.moves == (Move(CHAMP, KICKOFF, KICKOFF),)
        assert [g.event_id for g in plan.moved_games(CHAMP)] == list(range(1, 11))
        assert plan.moved_games("soccer_epl") == []

    async def test_stored_prices_do_not_change_the_plan(
        self, crowded_session: AsyncSession, mock_settings: Any
    ) -> None:
        await _boxing_day(crowded_session)
        before = await crowded_plan(LEAGUES, KICKOFF - timedelta(hours=7))

        await _ingest(
            crowded_session,
            mock_settings,
            [_listed("api1", "H1", "A1")],
            KICKOFF - timedelta(hours=8),
        )

        assert await crowded_plan(LEAGUES, KICKOFF - timedelta(hours=7)) == before

    async def test_the_moved_games_go_back_to_oddsportal_when_the_key_is_spent(
        self, crowded_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _boxing_day(crowded_session)
        crowded_session.add(_quota(80))
        await crowded_session.flush()
        monkeypatch.setattr(crowded_kickoffs, "send_recorded_alert", AsyncMock())

        plan = await crowded_plan(LEAGUES, KICKOFF - timedelta(hours=7))

        assert plan.moves == ()
        assert not plan.moved(CHAMP, KICKOFF)
