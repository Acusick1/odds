"""The OddsPortal collector's loop on a virtual clock, against a stand-in site."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from odds_core.models import EventStatus
from odds_core.vocabulary import Market
from odds_lambda import oddsportal_collector
from odds_lambda.crowded_kickoffs import CrowdedPlan, Move
from odds_lambda.live_events import DroppedGame, ListingWrites, SkipReason
from odds_lambda.oddsportal_client import (
    BookmakerPrices,
    ListingEvent,
    OddsPortalClient,
    OddsPortalError,
    Region,
    RequestRefused,
    ResultsPage,
)
from odds_lambda.oddsportal_collector import PACE, OddsPortalCollector, crowded_points
from odds_lambda.oddsportal_leagues import LEAGUE_SPECS
from odds_lambda.oddsportal_schedule import InputPoint
from odds_lambda.pending_results import PendingEvent

from tests.virtual_time import VirtualTime

START = datetime(2026, 11, 21, 12, tzinfo=UTC)
EPL = LEAGUE_SPECS[0]
RATE_LIMITED = RequestRefused("HTTP 429", rate_limited=True)

type Answer = Callable[[str], Exception | None]


def price(*, pulled: bool = False) -> BookmakerPrices:
    return BookmakerPrices("bet365", (2.0, 3.0, 4.0), None, None, pulled=pulled)


class Site(OddsPortalClient):
    """Answers every request, unless ``answer`` gives a failure for it."""

    def __init__(self, time: VirtualTime) -> None:
        super().__init__()
        self.time = time
        self.games: list[ListingEvent] = []
        self.prices = [price()]
        self.pages: list[ResultsPage] = []
        self.answer: Answer = lambda request: None
        self.requests: list[tuple[datetime, str]] = []

    def _asked(self, request: str) -> None:
        self.requests.append((self.time.now(), request))
        failure = self.answer(request)
        if failure is not None:
            raise failure

    async def fetch_region(self) -> Region:
        self._asked("region")
        return Region("GB", "X0")

    async def fetch_names(self) -> dict[str, str]:
        self._asked("names")
        return {"16": "bet365"}

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        self._asked("listing")
        return self.games

    async def fetch_archive_path(self, results_path: str) -> str:
        self._asked("results address")
        return "/archive"

    async def fetch_results_page(self, archive_path: str, page: int) -> ResultsPage:
        self._asked(f"results {page}")
        return self.pages[page - 1]

    async def fetch_odds(
        self, event: ListingEvent, market: Market, region: Region, names: object
    ) -> list[BookmakerPrices]:
        self._asked(f"{event.event_id} {market}")
        return self.prices

    def names_asked(self) -> list[str]:
        return [request for _, request in self.requests]

    def gaps(self) -> list[timedelta]:
        times = [at for at, _ in self.requests]
        return [later - earlier for earlier, later in zip(times, times[1:], strict=False)]


class Harness:
    def __init__(self, time: VirtualTime, site: Site) -> None:
        self.time = time
        self.site = site
        self.beats = AsyncMock()
        self.store = AsyncMock(return_value=ListingWrites(snapshots_stored=1))
        self.pending = AsyncMock(return_value=[])
        self.settle = AsyncMock(return_value=[])
        self.alert = AsyncMock()

    def collector(self, *points: InputPoint) -> OddsPortalCollector:
        return OddsPortalCollector(
            self.site,
            [EPL],
            {EPL.sport_key: list(points)},
            now=self.time.now,
            sleep=self.time.sleep,
        )

    async def run(self, length: timedelta, *points: InputPoint) -> None:
        with pytest.raises(asyncio.CancelledError):
            await self.time.run(self.collector(*points).run(), until=self.time.now() + length)


class _NoSession:
    async def __aenter__(self) -> _NoSession:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Harness:
    time = VirtualTime(START)
    harness = Harness(time, Site(time))
    monkeypatch.setattr(oddsportal_collector, "async_session_maker", _NoSession)
    monkeypatch.setattr(oddsportal_collector, "record_to_alert_history", harness.beats)
    monkeypatch.setattr(oddsportal_collector, "store_odds", harness.store)
    monkeypatch.setattr(oddsportal_collector, "get_pending_events", harness.pending)
    monkeypatch.setattr(oddsportal_collector, "settle_page", harness.settle)
    monkeypatch.setattr(oddsportal_collector, "alert_dropped_games", harness.alert)
    # Restoring from the database is tested against one (tests/integration).
    monkeypatch.setattr(OddsPortalCollector, "_restore", AsyncMock())
    return harness


def game(event_id: str, after: timedelta) -> ListingEvent:
    return ListingEvent(event_id, 1, "Arsenal", "Everton", START + after, "")


class TestPace:
    async def test_every_kind_of_request_waits_for_the_one_pace(self, harness: Harness) -> None:
        harness.site.games = [game(f"g{i}", timedelta(hours=5)) for i in range(3)]
        harness.site.pages = [ResultsPage([], [], 1, START - timedelta(days=9), 1)]
        harness.pending.return_value = [
            PendingEvent(1, START - timedelta(hours=5), EventStatus.LIVE)
        ]

        await harness.run(timedelta(minutes=30))

        # A process starting up cannot know when the one before it last asked.
        assert harness.site.requests[0][0] == START + PACE
        assert set(harness.site.gaps()) == {PACE}
        assert harness.site.names_asked() == [
            "region",
            "names",
            "listing",
            "g0 1x2",
            "g1 1x2",
            "g2 1x2",
            "results address",
            "results 1",
        ]

    async def test_a_429_slows_every_request_until_one_is_served(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=5))]
        refused = iter([RATE_LIMITED] * 3)
        harness.site.answer = lambda request: next(refused, None)

        await harness.run(timedelta(minutes=45))

        assert harness.site.gaps()[:5] == [PACE * 2, PACE * 4, PACE * 4, PACE, PACE]

    async def test_a_retry_after_is_waited_out(self, harness: Harness) -> None:
        limited = RequestRefused("HTTP 429", rate_limited=True, retry_after=timedelta(hours=1))
        answers = iter([limited])
        harness.site.answer = lambda request: next(answers, None)

        await harness.run(timedelta(hours=2))

        assert harness.site.gaps()[0] == timedelta(hours=1)

    async def test_another_failure_does_not_slow_the_pace(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=5)), game("b", timedelta(hours=6))]
        harness.site.answer = lambda request: (
            OddsPortalError("unreadable") if request.startswith("a") else None
        )

        await harness.run(timedelta(minutes=15))

        assert set(harness.site.gaps()) == {PACE}
        assert harness.site.names_asked()[3:] == ["a 1x2", "b 1x2", "a 1x2", "a 1x2"]


class TestCrowdedKickoffs:
    async def test_a_new_plan_takes_games_away_and_gives_them_back(self, harness: Harness) -> None:
        kickoff = START + timedelta(hours=2)
        harness.site.games = [game("moved", timedelta(hours=2))]
        collector = harness.collector(
            InputPoint(Market.ONE_X_TWO, timedelta(0), timedelta(hours=2))
        )
        collector.take_plan(CrowdedPlan(moves=(Move(EPL.sport_key, kickoff, kickoff),)))

        async def give_back() -> None:
            await harness.time.sleep(3600)
            assert not harness.store.await_count
            collector.take_plan(CrowdedPlan())

        async def both() -> None:
            await asyncio.gather(collector.run(), give_back())

        with pytest.raises(asyncio.CancelledError):
            await harness.time.run(both(), until=kickoff)

        assert harness.store.await_count

    def test_only_a_host_that_runs_candidates_buys_inputs_for_them(self) -> None:
        points = {
            "soccer_efl_champ": [InputPoint(Market.ONE_X_TWO, timedelta(0), timedelta(hours=1))],
            "basketball_nba": [InputPoint(Market.H2H, timedelta(0), timedelta(hours=1))],
            "soccer_italy_serie_a": [],
        }

        assert set(crowded_points(points, ["run-candidates"])) == {"soccer_efl_champ"}
        assert crowded_points(points, ["fetch-odds"]) == {}


class TestStoring:
    async def test_a_decisions_input_is_stored_inside_its_window(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=2))]
        point = InputPoint(Market.TOTALS, timedelta(minutes=60), timedelta(minutes=10))

        await harness.run(timedelta(hours=1, minutes=5), point)

        stored = [c.args for c in harness.store.await_args_list if c.args[2] is Market.TOTALS]
        assert len(stored) == 1
        assert timedelta(minutes=50) <= stored[0][5] - START <= timedelta(minutes=60)

    async def test_prices_that_could_not_be_stored_are_asked_for_again(
        self, harness: Harness
    ) -> None:
        harness.site.games = [game("a", timedelta(hours=5))]
        harness.store.side_effect = [RuntimeError("database away"), harness.store.return_value]

        await harness.run(timedelta(minutes=30))

        assert harness.site.names_asked().count("a 1x2") == 2

    async def test_a_game_no_book_prices_is_not_asked_for_again_at_once(
        self, harness: Harness
    ) -> None:
        harness.site.games = [game("a", timedelta(hours=5))]
        harness.site.prices = []

        await harness.run(timedelta(minutes=30))

        harness.store.assert_not_awaited()
        assert harness.site.names_asked().count("a 1x2") == 1

    async def test_dropped_games_are_alerted_together(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=5)), game("b", timedelta(hours=6))]

        async def drop(*args: object) -> ListingWrites:
            row = oddsportal_collector._game(args[1])  # type: ignore[arg-type]
            return ListingWrites(dropped={row: DroppedGame(row, SkipReason.UNKNOWN_TEAM)})

        harness.store.side_effect = drop

        await harness.run(timedelta(minutes=15))

        assert [len(call.args[1]) for call in harness.alert.await_args_list] == [1, 2]


class TestResults:
    OLD = PendingEvent(1, START - timedelta(days=9), EventStatus.SCHEDULED)

    async def test_pages_are_read_back_to_the_oldest_game_owed(self, harness: Harness) -> None:
        harness.pending.return_value = harness.settle.return_value = [self.OLD]
        harness.site.pages = [
            ResultsPage([], [], 50, START - timedelta(days=days), 9) for days in (4, 8, 12)
        ]

        await harness.run(timedelta(hours=1))

        assert harness.site.names_asked()[3:] == [
            "results address",
            "results 1",
            "results 2",
            "results 3",
        ]

    async def test_a_page_that_settles_everything_ends_the_look(self, harness: Harness) -> None:
        harness.pending.return_value = [self.OLD]
        harness.site.pages = [ResultsPage([], [], 50, START - timedelta(days=4), 9)]

        await harness.run(timedelta(hours=1))

        assert harness.site.names_asked()[3:] == ["results address", "results 1"]

    async def test_settling_the_fresh_games_does_not_start_a_look_for_old_ones(
        self, harness: Harness
    ) -> None:
        fresh = PendingEvent(2, START - timedelta(hours=5), EventStatus.LIVE)
        harness.pending.return_value = [self.OLD, fresh]
        harness.settle.return_value = [self.OLD]
        harness.site.pages = [ResultsPage([], [], 50, START - timedelta(hours=6), 9)]

        await harness.run(timedelta(hours=1))

        assert harness.site.names_asked()[3:] == ["results address", "results 1"]

    async def test_a_game_that_finishes_during_a_look_for_old_ones_starts_a_new_one(
        self, harness: Harness
    ) -> None:
        fresh = PendingEvent(2, START - timedelta(hours=2), EventStatus.LIVE)
        harness.pending.return_value = harness.settle.return_value = [self.OLD, fresh]
        # The fresh game counts as finished 15 minutes in, after the first pages.
        harness.site.pages = [
            ResultsPage([], [], 50, START - timedelta(hours=9), 9) for _ in range(9)
        ]

        await harness.run(timedelta(minutes=20))

        asked = harness.site.names_asked()[3:]
        assert asked[:4] == ["results address", "results 1", "results 2", "results 3"]
        assert "results 1" in asked[4:]

    async def test_an_unreadable_page_asks_for_the_address_again(self, harness: Harness) -> None:
        harness.pending.return_value = [self.OLD]
        harness.site.pages = [ResultsPage([], [], 50, START - timedelta(days=12), 1)]
        faults = iter([OddsPortalError("HTTP 404")])
        harness.site.answer = lambda request: (
            next(faults, None) if request == "results 1" else None
        )

        await harness.run(timedelta(hours=1))

        assert harness.site.names_asked()[3:] == [
            "results address",
            "results 1",
            "results address",
            "results 1",
        ]


class TestHeartbeat:
    async def test_beats_while_prices_arrive_and_counts_the_answers(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=5))]
        refused = iter([RequestRefused("notFound")])
        harness.site.answer = lambda request: next(refused, None) if "a" == request[0] else None

        await harness.run(timedelta(minutes=30))

        first = harness.beats.await_args_list[0]
        assert first.args[0] == "heartbeat:oddsportal-collector"
        assert first.kwargs["context"] == {"served": 4, "notFound": 1}

    async def test_beats_while_there_is_nothing_to_ask_for(self, harness: Harness) -> None:
        await harness.run(timedelta(hours=2))

        assert len(harness.site.requests) == 3
        assert harness.beats.await_count >= 10

    @pytest.mark.parametrize("prices", [[price(pulled=True)], []])
    async def test_stays_silent_when_no_price_is_usable(
        self, harness: Harness, prices: list[BookmakerPrices]
    ) -> None:
        harness.site.games = [game(f"g{i:02}", timedelta(hours=5)) for i in range(40)]
        harness.site.prices = prices

        await harness.run(timedelta(hours=1))

        # Only the listing, region and names were answered in the first interval.
        assert harness.beats.await_count == 0

    async def test_stays_silent_however_long_the_site_answers_nothing(
        self, harness: Harness
    ) -> None:
        harness.site.answer = lambda request: RequestRefused("HTTP 503")

        await harness.run(timedelta(hours=24))

        harness.beats.assert_not_awaited()

    async def test_one_dead_game_does_not_stop_the_heartbeat(self, harness: Harness) -> None:
        harness.site.games = [game("dead", timedelta(hours=30))]
        harness.site.answer = lambda request: (
            OddsPortalError("HTTP 404") if request.startswith("dead") else None
        )

        await harness.run(timedelta(hours=6))

        gaps = harness.beats.await_count
        assert gaps >= 25


class TestBadAnswers:
    @pytest.mark.parametrize("error", [TypeError("null kick-off"), KeyError("home-name")])
    async def test_a_malformed_answer_does_not_end_the_loop(
        self, harness: Harness, error: Exception
    ) -> None:
        harness.site.games = [game("bad", timedelta(hours=5)), game("good", timedelta(hours=6))]
        harness.site.answer = lambda request: error if request.startswith("bad") else None

        await harness.run(timedelta(minutes=30))

        assert "good 1x2" in harness.site.names_asked()
        assert harness.store.await_count == 1

    async def test_an_empty_listing_keeps_the_games_still_to_come(self, harness: Harness) -> None:
        harness.site.games = [game("a", timedelta(hours=20))]
        collector = harness.collector()

        async def empty_the_listing() -> None:
            await harness.time.sleep(3600)
            harness.site.games = []

        async def both() -> None:
            await asyncio.gather(collector.run(), empty_the_listing())

        with pytest.raises(asyncio.CancelledError):
            await harness.time.run(both(), until=START + timedelta(hours=9))

        assert harness.site.names_asked().count("a 1x2") == 3
