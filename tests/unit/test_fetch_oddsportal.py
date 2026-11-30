"""Tests for fetch_oddsportal job utilities."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from odds_lambda import oddsportal_client
from odds_lambda.jobs.fetch_oddsportal import (
    LEAGUE_SPEC_BY_NAME,
    LEAGUE_SPECS,
    SCRAPE_LEAD,
    LeagueScrape,
    LeagueSpec,
    awaiting_decision,
    ingest_league,
    scrape_league,
)
from odds_lambda.oddsportal_client import (
    FEED_MARKETS,
    BookmakerContext,
    BookmakerPrices,
    ListingEvent,
    OddsPortalError,
    RequestPacer,
)
from odds_lambda.scheduling.decision import OVERNIGHT_WINDOWS, Lead
from odds_lambda.scheduling.helpers import apply_overnight_skip


def _event(event_id: str, start: datetime) -> ListingEvent:
    return ListingEvent(
        event_id=event_id,
        sport_id=1,
        home_team=f"Home {event_id}",
        away_team=f"Away {event_id}",
        start_time=start,
        url=f"https://www.oddsportal.com/football/h2h/a/b/#{event_id}",
    )


class FakeOddsPortalClient:
    """Stands in for OddsPortalClient: scripted listing and per-event feed results."""

    def __init__(
        self, events: list[ListingEvent], failing: set[tuple[str, str]], pulled: bool = False
    ) -> None:
        self.events = events
        self.failing = failing
        self.pulled = pulled
        self.live: set[tuple[str, str]] = set()
        self.context_fetches = 0
        self.prioritised = False

    async def __aenter__(self) -> FakeOddsPortalClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def prioritise(self) -> None:
        self.prioritised = True

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        return self.events

    async def fetch_bookmaker_context(self) -> BookmakerContext:
        self.context_fetches += 1
        return BookmakerContext("h", "GB", {"16": "bet365"})

    async def fetch_market(
        self, event: ListingEvent, market: str, context: BookmakerContext
    ) -> list[BookmakerPrices]:
        if (event.event_id, market) in self.failing:
            raise OddsPortalError("boom")
        prices = (2.0, 3.0, 4.0) if market == "1x2" else (2.0, 1.8)
        pulled = self.pulled and (event.event_id, market) not in self.live
        return [BookmakerPrices("16", "bet365", prices, None, None, pulled=pulled)]


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(
        events: list[ListingEvent],
        failing: set[tuple[str, str]] | None = None,
        pulled: bool = False,
    ) -> FakeOddsPortalClient:
        client = FakeOddsPortalClient(events, failing or set(), pulled)
        monkeypatch.setattr("odds_lambda.jobs.fetch_oddsportal.OddsPortalClient", lambda: client)
        return client

    return install


EPL = LEAGUE_SPECS[0]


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

    def test_football_leagues_scrape_the_three_way_and_the_2_5_goals_line(self) -> None:
        football = [s for s in LEAGUE_SPECS if s.listing_path.startswith("/football/")]

        assert [s.sport_key for s in football] == [
            "soccer_epl",
            "soccer_efl_champ",
            "soccer_spain_la_liga",
            "soccer_italy_serie_a",
            "soccer_germany_bundesliga",
            "soccer_france_ligue_one",
        ]
        assert {tuple(s.markets) for s in football} == {("1x2", "over_under_2_5")}

    def test_nba_spec_is_two_way_h2h_with_ladders_and_a_daytime_overnight_window(self) -> None:
        spec = LEAGUE_SPEC_BY_NAME["nba"]

        assert (spec.sport_key, spec.markets, spec.primary_market, spec.num_outcomes) == (
            "basketball_nba",
            ["home_away", "totals_ladder", "spreads_ladder"],
            "home_away",
            2,
        )
        assert OVERNIGHT_WINDOWS["basketball_nba"] == (7, 15)


class TestScrapeLeague:
    async def test_converts_each_market_for_upcoming_events(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        fake_client([_event("a", future), _event("b", future)])

        scrape = await scrape_league(EPL)

        assert scrape.events_listed == 2
        assert scrape.upcoming_listed == 2
        assert [m.market for m in scrape.matches] == ["1x2", "over_under_2_5"] * 2
        assert scrape.errors == []

    async def test_past_events_are_dropped_and_skip_context(self, fake_client: Any) -> None:
        client = fake_client([_event("a", datetime.now(UTC) - timedelta(hours=1))])

        scrape = await scrape_league(EPL)

        assert scrape.events_listed == 1
        assert scrape.upcoming_listed == 0
        assert scrape.matches == []
        assert client.context_fetches == 0

    async def test_market_failure_is_recorded_and_scrape_continues(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        fake_client([_event("a", future), _event("b", future)], failing={("a", "1x2")})

        scrape = await scrape_league(EPL)

        assert len(scrape.errors) == 1
        assert "Home a vs Away a (1x2)" in scrape.errors[0]
        assert len(scrape.matches) == 3

    async def test_all_market_fetches_failing_raises(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        fake_client(
            [_event("a", future)],
            failing={("a", "1x2"), ("a", "over_under_2_5")},
        )

        with pytest.raises(OddsPortalError, match="every market fetch failed.*boom"):
            await scrape_league(EPL)

    async def test_every_book_pulled_raises(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        fake_client([_event("a", future), _event("b", future)], pulled=True)

        with pytest.raises(OddsPortalError, match="every book of 4 markets for 2 events"):
            await scrape_league(EPL)

    async def test_one_event_with_every_book_pulled_is_stored(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        fake_client([_event("a", future)], pulled=True)

        scrape = await scrape_league(EPL)

        assert [m.bookmaker_count for m in scrape.matches] == [0, 0]

    async def test_a_live_book_anywhere_passes(self, fake_client: Any) -> None:
        future = datetime.now(UTC) + timedelta(days=1)
        client = fake_client([_event("a", future), _event("b", future)], pulled=True)
        client.live = {("b", "1x2")}

        scrape = await scrape_league(EPL)

        assert sorted(m.bookmaker_count for m in scrape.matches) == [0, 0, 0, 1]


class TestIngestLeague:
    async def test_stats_carry_listing_counts(self) -> None:
        stats = await ingest_league(EPL, scraped=LeagueScrape(events_listed=3, upcoming_listed=1))

        assert (stats.events_listed, stats.upcoming_listed) == (3, 1)

    async def test_empty_scrape_returns_zero_stats(self) -> None:
        stats = await ingest_league(EPL, scraped=LeagueScrape(events_listed=0))

        assert stats.matches_scraped == 0

    async def test_scrapes_when_not_given_data(self) -> None:
        spec = LeagueSpec(
            league="x",
            listing_path="/x/",
            sport_key="soccer_x",
            sport_title="X",
            fixture_horizon=timedelta(hours=48),
        )
        with patch(
            "odds_lambda.jobs.fetch_oddsportal.scrape_league",
            return_value=LeagueScrape(events_listed=1),
        ) as mock_scrape:
            stats = await ingest_league(spec)

        mock_scrape.assert_awaited_once_with(spec, ())
        assert stats.matches_scraped == 0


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


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class PacedClient:
    """An OddsPortal client whose requests wait on a shared pacer and return scripted prices."""

    def __init__(self, listings: dict[str, list[ListingEvent]], pacer: RequestPacer) -> None:
        self.listings = listings
        self.pacer = pacer
        self.priority = False

    async def __aenter__(self) -> PacedClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def prioritise(self) -> None:
        self.priority = True

    async def _request(self) -> None:
        await self.pacer.wait(1.0, priority=self.priority)

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        await self._request()
        return self.listings[path]

    async def fetch_bookmaker_context(self) -> BookmakerContext:
        await self._request()
        await self._request()
        return BookmakerContext("h", "GB", {"16": "bet365"})

    async def fetch_market(
        self, event: ListingEvent, market: str, context: BookmakerContext
    ) -> list[BookmakerPrices]:
        for _ in FEED_MARKETS[market].scopes:
            await self._request()
        prices = (2.0, 3.0, 4.0) if market == "1x2" else (2.0, 1.8)
        return [BookmakerPrices("16", "bet365", prices, None, None)]


class TestPreDecisionRuns:
    LEADS = [
        Lead(timedelta(minutes=65), until=timedelta(minutes=60)),
        Lead(timedelta(minutes=35), until=timedelta(minutes=30)),
    ]

    def test_only_matches_awaiting_a_decision_time_this_run_serves_qualify(self) -> None:
        now = datetime(2026, 11, 21, 13, 55, tzinfo=UTC)

        assert awaiting_decision(now + timedelta(minutes=65), now, self.LEADS)
        assert awaiting_decision(now + timedelta(minutes=66), now, self.LEADS)
        assert awaiting_decision(now + timedelta(minutes=31), now, self.LEADS)
        assert not awaiting_decision(now + timedelta(minutes=60), now, self.LEADS)
        assert not awaiting_decision(now + timedelta(minutes=50), now, self.LEADS)
        assert not awaiting_decision(now + timedelta(hours=3), now, self.LEADS)
        assert not awaiting_decision(now + timedelta(minutes=65), now, [])

    @pytest.mark.parametrize("decision_minutes", [60, 30])
    async def test_a_pre_decision_run_stores_before_its_decision_under_contention(
        self, monkeypatch: pytest.MonkeyPatch, decision_minutes: int
    ) -> None:
        clock = FakeClock()

        async def fake_sleep(seconds: float) -> None:
            clock.now += seconds

        monkeypatch.setattr(oddsportal_client, "_sleep", fake_sleep)
        pacer = RequestPacer(clock=clock)
        now = datetime.now(UTC)

        def listing(prefix: str, count: int, first: timedelta) -> list[ListingEvent]:
            return [_event(f"{prefix}{i}", now + first + timedelta(hours=i)) for i in range(count)]

        # Three EPL rounds listed, five matches kicking off at the decision's lead.
        kickoff = timedelta(minutes=decision_minutes + 5)
        epl = [_event(f"epl-now{i}", now + kickoff) for i in range(5)]
        epl += listing("epl-later", 25, timedelta(hours=4))
        football = [s for s in LEAGUE_SPECS if s.sport_key not in ("soccer_epl",)]
        listings = {EPL.listing_path: epl}
        for spec in football:
            count = 15 if spec.sport_key in ("baseball_mlb", "basketball_nba") else 21
            listings[spec.listing_path] = listing(spec.league, count, timedelta(minutes=50))
        monkeypatch.setattr(
            "odds_lambda.jobs.fetch_oddsportal.OddsPortalClient",
            lambda: PacedClient(listings, pacer),
        )
        finished: dict[str, float] = {}

        async def run(spec: LeagueSpec, leads: list[Lead]) -> None:
            scrape = await scrape_league(spec, leads)
            finished[spec.sport_key] = clock.now
            assert scrape.matches

        await asyncio.gather(run(EPL, self.LEADS), *(run(spec, []) for spec in football))

        # The run starts SCRAPE_LEAD before the decision time and stores once its scrape ends.
        assert finished["soccer_epl"] < SCRAPE_LEAD.total_seconds() / 2
        assert max(finished.values()) > SCRAPE_LEAD.total_seconds()
