"""Exchange totals bought from the historical event-odds endpoint and stored through the
writer (#974)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from odds_analytics.exchange_totals import (
    DEFAULT_LEADS_MINUTES,
    FIRST_SNAPSHOT,
    ExchangeTotalsRunner,
    TotalsCall,
    TotalsGame,
    TotalsStopped,
    load_games,
    plan_calls,
)
from odds_core.models import (
    Event,
    EventExternalId,
    EventStatus,
    OddsSnapshot,
    Price,
    SnapshotPayload,
)
from odds_core.vocabulary import Market, Source, TimeBasis
from odds_lambda.data_fetcher import HistoricalEventOddsResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import SessionFactory, make_epl_event

KICKOFF = datetime(2026, 10, 3, 14, 0, tzinfo=UTC)


def totals_body(timestamp: str = "2026-10-03T12:55:38Z", *markets: str) -> dict[str, Any]:
    """An event-odds response in the API's shape, with American prices."""
    outcomes = {
        "alternate_totals": [
            {"name": "Over", "price": -400, "point": 1.5},
            {"name": "Under", "price": 360, "point": 1.5},
            {"name": "Over", "price": 102, "point": 2.5},
        ],
        "alternate_totals_lay": [
            {"name": "Over", "price": -250, "point": 1.5},
            {"name": "Under", "price": 106, "point": 2.5},
        ],
    }
    keys = markets or tuple(outcomes)
    return {
        "timestamp": timestamp,
        "previous_timestamp": "2026-10-03T12:50:00Z",
        "next_timestamp": "2026-10-03T13:00:00Z",
        "data": {
            "id": "api1",
            "sport_key": "soccer_epl",
            "commence_time": "2026-10-03T14:00:00Z",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "bookmakers": [
                {
                    "key": "betfair_ex_uk",
                    "title": "Betfair",
                    "last_update": "2026-10-03T12:54:30Z",
                    "markets": [
                        {"key": k, "last_update": "2026-10-03T12:54:30Z", "outcomes": outcomes[k]}
                        for k in keys
                    ],
                }
            ],
        },
    }


def empty_body() -> dict[str, Any]:
    body = totals_body()
    body["data"]["bookmakers"] = []
    return body


class FakeClient:
    """Answers each event-odds request with the next outcome, billing 10 units per market."""

    def __init__(self, *outcomes: dict[str, Any] | Exception) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[tuple[Any, ...]] = []
        self.units_used: int | None = None
        self.quota_remaining: int | None = 1000

    async def get_historical_event_odds(self, *args: Any) -> HistoricalEventOddsResponse:
        self.requests.append(args)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            self.units_used = 0
            raise outcome
        books = outcome["data"]["bookmakers"]
        self.units_used = 10 * sum(len(b["markets"]) for b in books)
        return HistoricalEventOddsResponse(outcome, 5, 1000, 0, self.units_used)


def http_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(None, (), status=status)  # type: ignore[arg-type]


def runner(session: AsyncSession, client: FakeClient, **kwargs: Any) -> ExchangeTotalsRunner:
    return ExchangeTotalsRunner(
        client=client,  # type: ignore[arg-type]
        session_factory=SessionFactory(session),
        **kwargs,
    )


async def add_totals_game(
    session: AsyncSession,
    event_id: int = 1,
    kickoff: datetime = KICKOFF,
    status: EventStatus = EventStatus.FINAL,
    odds_api_id: str | None = "api1",
) -> TotalsGame:
    session.add(make_epl_event(event_id, kickoff, status=status))
    await session.flush()
    if odds_api_id is not None:
        session.add(
            EventExternalId(source=Source.ODDS_API, external_id=odds_api_id, event_id=event_id)
        )
    await session.commit()
    return TotalsGame("soccer_epl", event_id, odds_api_id or "", kickoff)


@pytest.fixture
async def game(pglite_async_session: AsyncSession) -> TotalsGame:
    return await add_totals_game(pglite_async_session)


class TestPlan:
    def test_one_call_per_game_and_lead_with_leads_outermost(self) -> None:
        later = TotalsGame("soccer_epl", 2, "api2", KICKOFF + timedelta(days=1))
        first = TotalsGame("soccer_epl", 1, "api1", KICKOFF)

        calls = plan_calls([later, first], (60, 5))

        assert [(c.game.event_id, c.lead_minutes) for c in calls] == [
            (1, 60),
            (2, 60),
            (1, 5),
            (2, 5),
        ]
        assert calls[0].date == datetime(2026, 10, 3, 13, 0, tzinfo=UTC)

    def test_drops_calls_outside_the_window(self) -> None:
        early = TotalsGame("soccer_epl", 1, "api1", FIRST_SNAPSHOT + timedelta(hours=2))

        assert plan_calls([early], (60, 1440), until=FIRST_SNAPSHOT + timedelta(minutes=30)) == []
        assert [c.lead_minutes for c in plan_calls([early], (60, 1440))] == [60]

    def test_the_default_leads_hold_the_decision_times_and_the_close(self) -> None:
        assert sorted(DEFAULT_LEADS_MINUTES) == [5, 30, 40, 50, 60, 120, 360, 1440]

    async def test_loads_final_games_with_an_odds_api_id(
        self, pglite_async_session: AsyncSession
    ) -> None:
        session = pglite_async_session
        await add_totals_game(session, 1)
        await add_totals_game(session, 2, status=EventStatus.SCHEDULED, odds_api_id="api2")
        await add_totals_game(session, 3, odds_api_id=None)
        await add_totals_game(session, 4, KICKOFF + timedelta(days=30), odds_api_id="api4")

        games = await load_games(
            ["soccer_epl"], FIRST_SNAPSHOT, KICKOFF + timedelta(days=1), SessionFactory(session)
        )

        assert games == [TotalsGame("soccer_epl", 1, "api1", KICKOFF)]


class TestRun:
    async def test_stores_both_keys_as_totals_back_and_lay_per_line_and_nothing_else(
        self,
        pglite_async_session: AsyncSession,
        game: TotalsGame,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session = pglite_async_session
        monkeypatch.chdir(tmp_path)
        client = FakeClient(totals_body())

        result = await runner(session, client).run([TotalsCall(game, 60)])

        assert client.requests == [
            (
                "soccer_epl",
                "api1",
                "2026-10-03T13:00:00Z",
                ["alternate_totals", "alternate_totals_lay"],
                ["betfair_ex_uk"],
            )
        ]
        [snapshot] = (await session.execute(select(OddsSnapshot))).scalars().all()
        assert (snapshot.event_id, snapshot.market, snapshot.source, snapshot.time_basis) == (
            1,
            Market.TOTALS,
            Source.ODDS_API,
            TimeBasis.SOURCE_STAMPED,
        )
        assert snapshot.snapshot_time == datetime(2026, 10, 3, 12, 55, 38, tzinfo=UTC)
        prices = (await session.execute(select(Price))).scalars().all()
        assert {(p.bookmaker, p.outcome, p.line, p.side, p.price) for p in prices} == {
            ("betfair_exchange", "over", Decimal("1.5"), "back", Decimal("1.25")),
            ("betfair_exchange", "under", Decimal("1.5"), "back", Decimal("4.6")),
            ("betfair_exchange", "over", Decimal("2.5"), "back", Decimal("2.02")),
            ("betfair_exchange", "over", Decimal("1.5"), "lay", Decimal("1.4")),
            ("betfair_exchange", "under", Decimal("2.5"), "lay", Decimal("2.06")),
        }
        payload = await session.get(SnapshotPayload, snapshot.payload_id)
        assert payload is not None and payload.payload == totals_body()
        assert (result.calls_made, result.units_used, result.snapshots_stored) == (1, 20, 1)
        assert list(tmp_path.iterdir()) == []

    async def test_a_rerun_skips_a_call_already_stored(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        session = pglite_async_session
        calls = [TotalsCall(game, 60), TotalsCall(game, 30)]
        await runner(session, FakeClient(totals_body())).run(calls[:1])
        client = FakeClient(totals_body("2026-10-03T13:25:38Z"))

        result = await runner(session, client).run(calls)

        assert (result.calls_made, result.calls_skipped) == (1, 1)
        assert [r[2] for r in client.requests] == ["2026-10-03T13:30:00Z"]

    async def test_a_dry_run_counts_the_calls_from_the_database_alone(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        session = pglite_async_session
        await runner(session, FakeClient(totals_body())).run([TotalsCall(game, 60)])
        client = FakeClient()

        result = await runner(session, client, dry_run=True).run(
            [TotalsCall(game, 60), TotalsCall(game, 30)]
        )

        assert (result.would_fetch, result.calls_skipped, result.calls_made) == (1, 1, 0)
        assert client.requests == []

    async def test_stops_before_a_call_that_could_pass_max_units(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        client = FakeClient(totals_body())

        with pytest.raises(TotalsStopped) as stop:
            await runner(pglite_async_session, client, max_units=30).run(
                [TotalsCall(game, 60), TotalsCall(game, 30)]
            )

        assert stop.value.result.calls_made == 1
        assert len(client.requests) == 1

    async def test_a_no_data_status_is_counted_and_the_run_goes_on(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        client = FakeClient(http_error(404), totals_body("2026-10-03T13:25:38Z"))

        result = await runner(pglite_async_session, client).run(
            [TotalsCall(game, 60), TotalsCall(game, 30)]
        )

        assert (result.calls_made, result.no_data, result.snapshots_stored) == (2, 1, 1)

    async def test_another_http_error_stops_the_run(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        with pytest.raises(aiohttp.ClientResponseError):
            await runner(pglite_async_session, FakeClient(http_error(401))).run(
                [TotalsCall(game, 60)]
            )

    async def test_an_empty_response_stores_nothing_and_consecutive_ones_stop_the_run(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        session = pglite_async_session
        calls = [TotalsCall(game, lead) for lead in (60, 30, 5)]

        with pytest.raises(TotalsStopped, match="2 consecutive"):
            await runner(
                session, FakeClient(empty_body(), empty_body()), max_consecutive_empty=2
            ).run(calls)

        assert (await session.execute(select(OddsSnapshot))).first() is None
        assert (await session.execute(select(SnapshotPayload))).first() is None

    async def test_a_null_timestamp_response_is_empty_and_stores_nothing(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        session = pglite_async_session
        client = FakeClient(empty_body() | {"timestamp": None, "next_timestamp": None})

        result = await runner(session, client).run([TotalsCall(game, 60)])

        assert (result.calls_made, result.snapshots_stored) == (1, 0)
        assert (await session.execute(select(OddsSnapshot))).first() is None

    async def test_a_snapshot_later_than_its_date_is_stored_and_stops_the_run(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        client = FakeClient(totals_body("2026-10-03T13:05:00Z"))

        with pytest.raises(TotalsStopped, match="returned a snapshot at"):
            await runner(pglite_async_session, client).run(
                [TotalsCall(game, 60), TotalsCall(game, 30)]
            )

        assert len(client.requests) == 1
        assert (await pglite_async_session.execute(select(Event))).first() is not None

    async def test_a_snapshot_already_stored_keeps_no_second_payload(
        self, pglite_async_session: AsyncSession, game: TotalsGame
    ) -> None:
        session = pglite_async_session
        await runner(session, FakeClient(totals_body())).run([TotalsCall(game, 60)])
        # The provider's previous snapshot answers a call after a gap.
        client = FakeClient(totals_body())

        result = await runner(session, client).run([TotalsCall(game, 55)])

        assert (result.calls_made, result.snapshots_stored) == (1, 0)
        assert len((await session.execute(select(SnapshotPayload))).all()) == 1
