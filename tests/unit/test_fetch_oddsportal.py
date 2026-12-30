"""Tests for fetch_oddsportal job utilities."""

from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from odds_core.config import get_settings
from odds_core.vocabulary import Market
from odds_lambda import oddsportal_feeds
from odds_lambda.jobs import fetch_oddsportal
from odds_lambda.jobs.fetch_oddsportal import (
    FEED_ATTEMPTS,
    LEAGUE_SPECS,
    POSTPONEMENT,
    RUN_BUDGET,
    SMOKE_BUDGET,
    FeedUse,
    IngestionStats,
    LeagueScrape,
    LeagueSpec,
    alert_on_feed_outage,
    ingest_league,
    scrape_league,
)
from odds_lambda.oddsportal_client import (
    FEED_FAULT,
    FEED_MARKETS,
    FEED_SERVED,
    BookmakerContext,
    BookmakerPrices,
    ListingEvent,
    OddsPortalError,
    OddsPortalThrottled,
    SlotWaiter,
)
from odds_lambda.oddsportal_feeds import OUTAGE_AGE, OUTAGE_FAILURES, FeedQueue, InputPoint
from odds_lambda.scheduling.decision import OVERNIGHT_WINDOWS
from odds_lambda.scheduling.helpers import apply_overnight_skip
from odds_lambda.scheduling.jobs import JobContext

from tests.virtual_time import VirtualTime

NOW = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
INTERVAL = timedelta(seconds=105)


def _event(event_id: str, start: datetime) -> ListingEvent:
    return ListingEvent(
        event_id=event_id,
        sport_id=1,
        home_team=f"Home {event_id}",
        away_team=f"Away {event_id}",
        start_time=start,
        url=f"https://www.oddsportal.com/football/h2h/a/b/#{event_id}",
    )


def _spec(sport_key: str) -> LeagueSpec:
    return next(spec for spec in LEAGUE_SPECS if spec.sport_key == sport_key)


EPL = _spec("soccer_epl")
NBA = _spec("basketball_nba")
SERIE_A = _spec("soccer_italy_serie_a")
CHAMPIONSHIP = _spec("soccer_efl_champ")


class FakeSite:
    """OddsPortal behind the client: scripted listings, and an answer to each feed request."""

    def __init__(self, time: VirtualTime) -> None:
        self.time = time
        self.listings: dict[str, list[ListingEvent]] = {}
        self.context_fetches = 0
        self.pages_refused = False
        # Every feed request: when, the event and its market.
        self.requests: list[tuple[datetime, str, str]] = []
        self.answer: Callable[[str, str], str] = lambda event_id, market: FEED_SERVED
        self.pulled: Callable[[str], bool] = lambda event_id: False

    def client(self, on_feed_response: Callable[[str], None]) -> FakeClient:
        return FakeClient(self, on_feed_response)

    def served(self) -> list[tuple[str, str]]:
        return [(event_id, market) for _, event_id, market in self.requests]


class FakeClient:
    def __init__(self, site: FakeSite, on_feed_response: Callable[[str], None]) -> None:
        self.site = site
        self.on_feed_response = on_feed_response

    async def __aenter__(self) -> FakeClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        if self.site.pages_refused:
            raise OddsPortalThrottled("HTTP 429")
        return self.site.listings[path]

    async def fetch_bookmaker_context(self) -> BookmakerContext:
        self.site.context_fetches += 1
        return BookmakerContext("h", "GB", {"16": "bet365"})

    async def fetch_market(
        self,
        event: ListingEvent,
        market: str,
        context: BookmakerContext,
        wait_for_slot: SlotWaiter,
    ) -> list[BookmakerPrices]:
        for held_scopes in range(len(FEED_MARKETS[market].scopes)):
            refusals = 0
            while True:
                await wait_for_slot(held_scopes, refusals)
                self.site.requests.append((self.site.time.now(), event.event_id, market))
                answer = self.site.answer(event.event_id, market)
                self.on_feed_response(answer)
                if answer == FEED_FAULT:
                    raise OddsPortalError("boom")
                if answer == FEED_SERVED:
                    break
                refusals += 1
        outcomes = len(FEED_MARKETS[market].outcomes)
        pulled = self.site.pulled(event.event_id)
        line = 2.5 if FEED_MARKETS[market].ladder else None
        return [
            BookmakerPrices("16", "bet365", (3.0,) * outcomes, None, None, pulled=pulled, line=line)
        ]


@pytest.fixture
def time(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    virtual = VirtualTime(NOW)
    monkeypatch.setattr(oddsportal_feeds, "_sleep", virtual.sleep)
    queue = FeedQueue(INTERVAL, clock=virtual.now)
    monkeypatch.setattr(fetch_oddsportal, "process_feed_queue", lambda: queue)
    return virtual


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch, time: VirtualTime) -> FakeSite:
    fake = FakeSite(time)
    monkeypatch.setattr(fetch_oddsportal, "OddsPortalClient", fake.client)
    monkeypatch.setattr(fetch_oddsportal, "record_feed_responses", AsyncMock())
    return fake


def _point(before: int, market: Market = Market.ONE_X_TWO, max_age: int = 10) -> InputPoint:
    return InputPoint(market, timedelta(minutes=before), timedelta(minutes=max_age))


class TestLeagueSpecs:
    def test_listing_paths(self) -> None:
        paths = {s.league: s.listing_path for s in LEAGUE_SPECS}

        assert paths == {
            "england-premier-league": "/football/england/premier-league/",
            "england-championship": "/football/england/championship/",
            "spain-laliga": "/football/spain/laliga/",
            "italy-serie-a": "/football/italy/serie-a/",
            "germany-bundesliga": "/football/germany/bundesliga/",
            "france-ligue-1": "/football/france/ligue-1/",
            "mlb": "/baseball/usa/mlb/",
            "nba": "/basketball/usa/nba/",
        }

    def test_football_leagues_scrape_only_the_three_way_routinely(self) -> None:
        football = [s for s in LEAGUE_SPECS if s.listing_path.startswith("/football/")]

        assert [s.sport_key for s in football] == [
            "soccer_epl",
            "soccer_efl_champ",
            "soccer_spain_la_liga",
            "soccer_italy_serie_a",
            "soccer_germany_bundesliga",
            "soccer_france_ligue_one",
        ]
        assert {tuple(s.markets) for s in football} == {("1x2",)}

    def test_nba_spec_is_two_way_h2h_with_ladders_and_a_daytime_overnight_window(self) -> None:
        spec = NBA

        assert (spec.sport_key, spec.markets, spec.primary_market, spec.num_outcomes) == (
            "basketball_nba",
            ["home_away", "totals_ladder", "spreads_ladder"],
            "home_away",
            2,
        )
        assert OVERNIGHT_WINDOWS["basketball_nba"] == (7, 15)


class TestScrapeLeague:
    async def test_past_events_are_dropped_and_skip_context(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW - timedelta(hours=1))]

        scrape = await time.run(scrape_league(EPL))

        assert (scrape.events_listed, scrape.upcoming_listed, scrape.feeds.planned) == (1, 0, 0)
        assert site.context_fetches == 0

    async def test_a_game_beyond_the_horizon_is_not_fetched(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event("soon", NOW + timedelta(hours=47)),
            _event("far", NOW + timedelta(hours=49)),
        ]

        scrape = await time.run(scrape_league(EPL))

        assert site.served() == [("soon", "1x2")]
        assert scrape.upcoming_listed == 2

    async def test_the_nba_fetches_every_market_moneylines_first(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[NBA.listing_path] = [
            _event(name, NOW + timedelta(hours=5)) for name in ("a", "b")
        ]

        scrape = await time.run(scrape_league(NBA))

        assert site.served()[:4] == [
            ("a", "home_away"),
            ("b", "home_away"),
            # One request per scope of a ladder.
            ("a", "totals_ladder"),
            ("a", "totals_ladder"),
        ]
        assert {m.market for m in scrape.matches} >= {"home_away", "totals_ladder"}

    async def test_a_faulty_market_is_recorded_and_the_scrape_continues(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event(name, NOW + timedelta(hours=5)) for name in ("a", "b")
        ]
        site.answer = lambda event_id, market: FEED_FAULT if event_id == "a" else FEED_SERVED

        scrape = await time.run(scrape_league(EPL))

        assert [m.home_team for m in scrape.matches] == ["Home b"]
        assert len(scrape.errors) == 1 and "Home a vs Away a (1x2): boom" in scrape.errors[0]

    @pytest.mark.parametrize(("games", "fails"), [(1, False), (2, True)])
    async def test_only_several_unreadable_games_fail_the_run(
        self, time: VirtualTime, site: FakeSite, games: int, fails: bool
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event(f"game-{i}", NOW + timedelta(hours=5)) for i in range(games)
        ]
        site.answer = lambda event_id, market: FEED_FAULT

        expected = pytest.raises(OddsPortalError, match="no feed could be read")
        with expected if fails else contextlib.nullcontext():
            await time.run(scrape_league(EPL))

    @pytest.mark.parametrize("answer", ["notFound", FEED_FAULT])
    async def test_a_feed_that_keeps_failing_is_left_alone_for_an_hour(
        self, time: VirtualTime, site: FakeSite, answer: str
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=20))]
        site.answer = lambda event_id, market: answer

        scrape = await time.run(scrape_league(EPL))

        assert scrape.feeds.next_due is not None
        assert scrape.feeds.next_due == site.requests[-1][0] + POSTPONEMENT

    async def test_a_run_refused_every_feed_ends_without_failing(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=5))]
        site.answer = lambda event_id, market: "notFound"

        scrape = await time.run(scrape_league(EPL))

        assert len(site.requests) == FEED_ATTEMPTS
        assert (scrape.feeds.planned, scrape.feeds.fetched) == (1, 0)
        assert scrape.feeds.responses == {"notFound": FEED_ATTEMPTS}

    async def test_every_book_pulled_across_events_raises_and_stores_nothing(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event(name, NOW + timedelta(hours=5)) for name in ("a", "b", "c")
        ]
        site.pulled = lambda event_id: True
        sink = AsyncMock()

        with pytest.raises(OddsPortalError, match="every book of 3 markets for 3 events"):
            await time.run(scrape_league(EPL, sink=sink))

        sink.assert_not_awaited()

    @pytest.mark.parametrize("names", [("a", "b"), ("a", "b", "c", "live")])
    async def test_pulled_books_are_stored_for_few_events_or_beside_a_price(
        self, time: VirtualTime, site: FakeSite, names: tuple[str, ...]
    ) -> None:
        site.listings[EPL.listing_path] = [_event(name, NOW + timedelta(hours=5)) for name in names]
        site.pulled = lambda event_id: event_id != "live"
        sink = AsyncMock()

        await time.run(scrape_league(EPL, sink=sink))

        assert [call.args[0].home_team for call in sink.await_args_list] == [
            f"Home {name}" for name in names
        ]

    async def test_runs_share_one_listing_and_book_context(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=20))]

        async def two_runs() -> None:
            await scrape_league(EPL)
            await time.sleep(5 * 3600)
            site.pages_refused = True
            await scrape_league(EPL)

        await time.run(two_runs())

        assert site.served() == [("a", "1x2"), ("a", "1x2")]
        assert site.context_fetches == 1


class TestSharedPace:
    async def test_every_league_and_every_retry_shares_one_pace(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        for spec in (EPL, SERIE_A, NBA):
            site.listings[spec.listing_path] = [
                _event(f"{spec.league}-{i}", NOW + timedelta(hours=5)) for i in range(4)
            ]
        answers = iter(["notFound", FEED_SERVED] * 100)
        site.answer = lambda event_id, market: next(answers)

        async def runs() -> None:
            await asyncio.gather(*(scrape_league(spec) for spec in (EPL, SERIE_A, NBA)))

        await time.run(runs())

        times = [at for at, _, _ in site.requests]
        assert {later - earlier for earlier, later in zip(times, times[1:], strict=False)} == {
            INTERVAL
        }
        assert times[-1] - NOW < RUN_BUDGET

    async def test_decisions_go_first_then_nba_moneylines_then_the_rest(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[SERIE_A.listing_path] = [_event("routine", NOW + timedelta(hours=9))]
        site.listings[NBA.listing_path] = [_event("nba", NOW + timedelta(hours=5))]
        # Its window opens five minutes into the runs.
        site.listings[EPL.listing_path] = [_event("decides", NOW + timedelta(minutes=75))]

        async def runs() -> None:
            await asyncio.gather(
                scrape_league(SERIE_A), scrape_league(NBA), scrape_league(EPL, [_point(60)])
            )

        await time.run(runs())

        order = [event_id for _, event_id, _ in site.requests]
        assert order[0] == "nba"
        assert order.index("decides") == 3
        assert sorted(order[1:3] + order[4:]) == ["nba"] * 4 + ["routine"]
        assert site.requests[3][0] == NOW + 3 * INTERVAL

    async def test_the_next_run_asks_only_for_the_feeds_the_first_never_got(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event(f"game-{i:02}", NOW + timedelta(hours=13 + i)) for i in range(20)
        ]

        async def two_runs() -> tuple[LeagueScrape, LeagueScrape]:
            return await scrape_league(EPL), await scrape_league(EPL)

        first, second = await time.run(two_runs())

        assert [event_id for _, event_id, _ in site.requests] == [f"game-{i:02}" for i in range(18)]
        assert first.feeds.next_due == NOW + RUN_BUDGET
        assert second.feeds.planned == 11

    async def test_a_feed_is_not_asked_for_again_before_it_is_due(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=20))]

        async def two_runs() -> tuple[LeagueScrape, LeagueScrape]:
            return await scrape_league(EPL), await scrape_league(EPL)

        first, second = await time.run(two_runs())

        assert len(site.requests) == 1
        assert first.feeds.next_due == NOW + timedelta(hours=4)
        assert (second.feeds.planned, second.feeds.in_horizon) == (0, 1)

    async def test_football_gets_its_feeds_beside_a_full_nba_slate(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[NBA.listing_path] = [
            _event(f"nba-{i}", NOW + timedelta(hours=14 + 24 * (i // 8))) for i in range(16)
        ]
        site.listings[EPL.listing_path] = [
            _event(f"epl-{i}", NOW + timedelta(hours=30)) for i in range(10)
        ]
        ends = NOW + timedelta(hours=8)

        async def chain(spec: LeagueSpec) -> None:
            while time.now() < ends:
                scrape = await scrape_league(spec)
                due = scrape.feeds.next_due
                assert due is not None
                await time.sleep(max((due - time.now()).total_seconds(), 60))

        async def chains() -> None:
            await asyncio.gather(chain(NBA), chain(EPL))

        await time.run(chains())

        epl = Counter(event_id for _, event_id, _ in site.requests if event_id.startswith("epl"))
        assert len(epl) == 10
        assert min(epl.values()) >= 2


class TestGamesMovedToTheOddsApi:
    async def test_a_moved_game_gets_no_feed_for_its_points(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        moved_at = NOW + timedelta(minutes=65)
        site.listings[CHAMPIONSHIP.listing_path] = [
            _event("moved", moved_at),
            _event("stays", NOW + timedelta(minutes=66)),
        ]

        scrape = await time.run(
            scrape_league(CHAMPIONSHIP, [_point(60)], moved=lambda kickoff: kickoff == moved_at)
        )

        assert site.served() == [("stays", "1x2")]
        assert scrape.feeds.moved == 1

    async def test_a_moved_game_inside_its_window_is_not_due(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        moved_at = NOW + timedelta(minutes=65)
        site.listings[CHAMPIONSHIP.listing_path] = [_event("moved", moved_at)]

        scrape = await time.run(
            scrape_league(CHAMPIONSHIP, [_point(60)], moved=lambda kickoff: kickoff == moved_at)
        )

        assert site.served() == []
        assert (scrape.feeds.planned, scrape.feeds.next_due) == (0, None)

    async def test_a_moved_game_due_again_only_inside_its_window_is_not_due(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        # Its 60-minute window opens ten minutes from now, before its next routine fetch.
        moved_at = NOW + timedelta(minutes=80)
        site.listings[CHAMPIONSHIP.listing_path] = [_event("moved", moved_at)]

        scrape = await time.run(
            scrape_league(CHAMPIONSHIP, [_point(60)], moved=lambda kickoff: kickoff == moved_at)
        )

        assert site.served() == [("moved", "1x2")]
        assert scrape.feeds.next_due is None

    async def test_a_routine_feed_of_a_moved_game_never_lands_in_its_windows(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        # Its 60-minute window opens one minute from now, before the queue's next slot.
        moved_at = NOW + timedelta(minutes=71)
        site.listings[CHAMPIONSHIP.listing_path] = [
            _event("stays", NOW + timedelta(minutes=65)),
            _event("moved", moved_at),
        ]

        await time.run(
            scrape_league(CHAMPIONSHIP, [_point(60)], moved=lambda kickoff: kickoff == moved_at)
        )

        assert site.served() == [("stays", "1x2")]

    async def test_a_moved_game_is_fetched_routinely_before_its_first_window(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        moved_at = NOW + timedelta(hours=3)
        site.listings[CHAMPIONSHIP.listing_path] = [_event("moved", moved_at)]

        await time.run(
            scrape_league(CHAMPIONSHIP, [_point(60)], moved=lambda kickoff: kickoff == moved_at)
        )

        assert site.served() == [("moved", "1x2")]


class TestDecisionFeeds:
    async def test_a_refused_decision_feed_is_retried_until_its_window_closes(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        # The window is open now and closes in five minutes.
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(minutes=65))]
        site.answer = lambda event_id, market: "notFound"

        scrape = await time.run(scrape_league(EPL, [_point(60)]))

        assert [at - NOW for at, _, _ in site.requests] == [timedelta(0), INTERVAL, 2 * INTERVAL]
        assert scrape.feeds.fetched == 0
        assert not scrape.feeds.decisions_waiting

    async def test_totals_are_fetched_only_for_the_points_that_read_them(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [
            _event("decides", NOW + timedelta(minutes=65)),
            _event("later", NOW + timedelta(hours=9)),
        ]

        await time.run(scrape_league(EPL, [_point(60), _point(60, Market.TOTALS)]))

        assert site.served() == [
            ("decides", "1x2"),
            ("decides", "over_under_2_5"),
            ("later", "1x2"),
        ]

    async def test_one_run_serves_the_windows_that_open_during_it(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(minutes=70))]

        await time.run(scrape_league(EPL, [_point(60), _point(50)]))

        assert [at for at, _, _ in site.requests] == [NOW, NOW + timedelta(minutes=10)]

    async def test_a_long_window_still_open_at_the_end_asks_for_another_run(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=5))]
        site.answer = lambda event_id, market: "notFound"

        scrape = await time.run(scrape_league(EPL, [_point(240, max_age=60)]))

        assert scrape.feeds.decisions_waiting
        assert time.now() - NOW <= RUN_BUDGET

    async def test_an_unreadable_decision_feed_is_asked_for_again(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(minutes=70))]
        answers = iter([FEED_FAULT, FEED_SERVED])
        site.answer = lambda event_id, market: next(answers)

        scrape = await time.run(scrape_league(EPL, [_point(60)]))

        assert scrape.feeds.fetched == 1

    async def test_an_unreadable_feed_does_not_hold_up_the_other_games(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        # Six slots fit the window; the first game's feed cannot be read.
        site.listings[EPL.listing_path] = [
            _event(f"game-{i}", NOW + timedelta(minutes=70)) for i in range(5)
        ]
        site.answer = lambda event_id, market: FEED_FAULT if event_id == "game-0" else FEED_SERVED

        await time.run(scrape_league(EPL, [_point(60)]))

        assert [event_id for _, event_id, _ in site.requests[:6]] == [
            *(f"game-{i}" for i in range(5)),
            "game-0",
        ]

    async def test_a_held_pulled_market_counts_as_served_once_stored(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=5))]
        site.pulled = lambda event_id: True

        scrape = await time.run(scrape_league(EPL, [_point(240, max_age=60)]))

        assert not scrape.feeds.decisions_waiting

    @pytest.mark.parametrize(("settled", "fetches"), [(True, 1), (False, 2)])
    async def test_a_market_that_was_not_stored_is_fetched_again_by_the_next_run(
        self, time: VirtualTime, site: FakeSite, settled: bool, fetches: int
    ) -> None:
        site.listings[EPL.listing_path] = [_event("a", NOW + timedelta(hours=5))]
        points = [_point(240, max_age=60)]
        sink = AsyncMock(return_value=settled)

        async def two_runs() -> list[LeagueScrape]:
            return [await scrape_league(EPL, points, sink=sink) for _ in range(2)]

        await time.run(two_runs())

        assert sink.await_count == len(site.requests) == fetches

    async def test_a_ladders_scopes_are_fetched_one_after_the_other(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        site.listings[NBA.listing_path] = [
            _event(f"nba-{i}", NOW + timedelta(hours=5)) for i in range(2)
        ]

        await time.run(scrape_league(NBA))

        ladders = [r[1:] for r in site.requests if r[2] != "home_away"]
        assert all(
            first == second for first, second in zip(ladders[::2], ladders[1::2], strict=False)
        )

    async def test_fourteen_games_at_one_kick_off_spend_every_feed_on_decisions(
        self, time: VirtualTime, site: FakeSite
    ) -> None:
        """With the times the registered candidates read, whose windows overlap."""
        kickoff = NOW + timedelta(minutes=75)
        site.listings[EPL.listing_path] = [_event(f"epl-{i:02}", kickoff) for i in range(6)]
        site.listings[SERIE_A.listing_path] = [_event(f"ita-{i:02}", kickoff) for i in range(8)]
        site.listings[NBA.listing_path] = [
            _event(f"nba-{i}", NOW + timedelta(hours=5)) for i in range(10)
        ]
        points = [_point(before) for before in (65, 60, 55, 50, 40, 30)]
        last_input = kickoff - timedelta(minutes=30)

        async def league(spec: LeagueSpec, points: Sequence[InputPoint]) -> None:
            while time.now() < last_input:
                scrape = await scrape_league(spec, points)
                if not scrape.feeds.planned:
                    await time.sleep(60)

        async def runs() -> None:
            await asyncio.gather(league(EPL, points), league(SERIE_A, points), league(NBA, []))

        await time.run(runs())

        in_time = [request for request in site.requests if request[0] < last_input]
        assert len(in_time) == timedelta(minutes=45) // INTERVAL + 1
        useful = [
            any(p.window_for(kickoff).holds(at) for p in points) and not event_id.startswith("nba")
            for at, event_id, _ in in_time
        ]
        assert all(useful)


class TestAlertsAndRecords:
    async def test_an_outage_alerts_once_for_all_leagues(self, time: VirtualTime) -> None:
        queue = fetch_oddsportal.process_feed_queue()
        with patch.object(fetch_oddsportal, "send_recorded_alert", AsyncMock()) as send:
            await alert_on_feed_outage()
            send.assert_not_awaited()

            for _ in range(OUTAGE_FAILURES):
                queue.record_response(served=False)
            time.moment += OUTAGE_AGE
            await alert_on_feed_outage()

        assert send.await_args is not None
        assert send.await_args.args[:2] == ("oddsportal_feed_outage", "critical")

    @pytest.mark.parametrize(("dry_run", "budget"), [(True, SMOKE_BUDGET), (False, RUN_BUDGET)])
    async def test_a_deploy_smoke_waits_only_briefly_for_a_slot(
        self, time: VirtualTime, dry_run: bool, budget: timedelta
    ) -> None:
        ingest = AsyncMock(return_value=IngestionStats(feeds=FeedUse(planned=1)))

        async def collect_only(**kwargs: Any) -> None:
            await kwargs["collect"]()

        settings = get_settings().model_copy(deep=True)
        settings.scheduler.dry_run = dry_run
        with (
            patch.object(fetch_oddsportal, "ingest_league", ingest),
            patch.object(fetch_oddsportal, "run_collection", collect_only),
            patch("odds_core.config.get_settings", return_value=settings),
        ):
            await fetch_oddsportal.main(JobContext(sport="soccer_epl"))

        assert ingest.await_args is not None
        assert ingest.await_args.kwargs["budget"] == budget


class TestIngestLeague:
    async def test_stats_carry_listing_counts(self) -> None:
        stats = await ingest_league(EPL, scraped=LeagueScrape(events_listed=4, upcoming_listed=0))

        assert stats.all_listed_started
        assert stats.snapshots_stored == 0


class TestApplyOvernightSkip:
    def test_epl_defaults_during_day(self) -> None:
        dt = datetime(2026, 4, 13, 14, 0, tzinfo=UTC)
        assert apply_overnight_skip(dt) == dt

    def test_epl_defaults_late_night(self) -> None:
        dt = datetime(2026, 4, 13, 23, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt)
        assert result == datetime(2026, 4, 14, 6, 0, tzinfo=UTC)

    def test_epl_defaults_early_morning(self) -> None:
        dt = datetime(2026, 4, 13, 3, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt)
        assert result == datetime(2026, 4, 13, 6, 0, tzinfo=UTC)

    def test_epl_defaults_boundary_start(self) -> None:
        dt = datetime(2026, 4, 13, 22, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt)
        assert result == datetime(2026, 4, 14, 6, 0, tzinfo=UTC)

    def test_epl_defaults_boundary_resume(self) -> None:
        dt = datetime(2026, 4, 13, 6, 0, tzinfo=UTC)
        assert apply_overnight_skip(dt) == dt

    def test_mlb_hours_during_games(self) -> None:
        dt = datetime(2026, 6, 15, 23, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt, overnight_start_utc=5, overnight_resume_utc=14)
        assert result == dt

    def test_mlb_hours_overnight(self) -> None:
        dt = datetime(2026, 6, 16, 7, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt, overnight_start_utc=5, overnight_resume_utc=14)
        assert result == datetime(2026, 6, 16, 14, 0, tzinfo=UTC)

    def test_mlb_hours_boundary_start(self) -> None:
        dt = datetime(2026, 6, 16, 5, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt, overnight_start_utc=5, overnight_resume_utc=14)
        assert result == datetime(2026, 6, 16, 14, 0, tzinfo=UTC)

    def test_mlb_hours_boundary_resume(self) -> None:
        dt = datetime(2026, 6, 16, 14, 0, tzinfo=UTC)
        result = apply_overnight_skip(dt, overnight_start_utc=5, overnight_resume_utc=14)
        assert result == dt

    def test_mlb_hours_before_overnight(self) -> None:
        dt = datetime(2026, 6, 16, 4, 30, tzinfo=UTC)
        result = apply_overnight_skip(dt, overnight_start_utc=5, overnight_resume_utc=14)
        assert result == dt
