"""Fetch upcoming odds from OddsPortal over HTTP.

Scrapes pre-match odds for one league per run, converts them to pipeline format and stores each
market as it arrives. Match feeds are scarce, so every league's requests share the process's
``FeedQueue``, which serves candidates' input points first, then NBA moneylines, then every
other feed that is due, the one fetched longest ago first. A run asks for what it could use and stops after ``RUN_BUDGET`` with
whatever it got.

Scheduling strategy: look up the next kickoff, compute interval from game proximity, pre-schedule
before scraping so the chain survives a timeout, then re-query and reschedule after it. With no
game in the stored events or the published schedule within ``DORMANCY_HORIZON_DAYS`` the run only
books its next check-in.

Interval table:
  < 3h  (CLOSING)   → 30 min
  3–12h (PREGAME)   → 1h
  12h+              → 2h
  no game in 28d → 6h check-in, no scrape
  DB unreachable    → 1h (fallback)

A run is also added when the window of each input point opens (``candidate_scrape_leads``), and as
soon as one of the league's own feeds is due again, so feeds a run got no slot for are asked for
straight away instead of a whole interval later.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta

import structlog
from odds_core.alerts import (
    record_to_alert_history,
    send_recorded_alert,
    stale_reminder_interval,
)
from odds_core.database import async_session_maker
from odds_core.job_specs import job_cadence
from odds_core.vocabulary import Market, Source, TimeBasis

from odds_lambda.candidate_rules.snapshot import registry_snapshot
from odds_lambda.collection_calendar import (
    CollectionSource,
    SportCollection,
    decide_collection_run,
    require_rows_for_games,
)
from odds_lambda.crowded_kickoffs import (
    NEVER_MOVED,
    SERVED_MARKET,
    CrowdedPlan,
    crowded_plan,
    serve_moved_games,
)
from odds_lambda.live_events import (
    DroppedGame,
    LiveEventFinder,
    LiveListing,
    SkipReason,
    alert_dropped_games,
    count_dropped,
)
from odds_lambda.mlb_game_resolver import GameRow
from odds_lambda.oddsportal_adapter import MatchOdds, convert_market
from odds_lambda.oddsportal_client import (
    FEED_MARKETS,
    FEED_SERVED,
    THROTTLED,
    BookmakerContext,
    ListingEvent,
    OddsPortalClient,
    OddsPortalError,
    OddsPortalHeld,
    OddsPortalThrottled,
    SlotWaiter,
)
from odds_lambda.oddsportal_feeds import (
    FeedKey,
    FeedQueue,
    FeedTier,
    InputPoint,
    Rank,
    Window,
    WindowClosed,
    decisions_of,
    input_points,
    next_decision_window,
    process_feed_queue,
)
from odds_lambda.scheduling.collection import CollectionResult, run_collection
from odds_lambda.scheduling.decision import (
    MIN_LEAD_RUN_GAP,
    OVERNIGHT_WINDOWS,
    CadenceConfig,
    Lead,
    ScheduleDecision,
)
from odds_lambda.scheduling.helpers import apply_overnight_skip
from odds_lambda.scheduling.jobs import JobContext, make_compound_job_name, require_sport
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_payload
from odds_lambda.tier_utils import calculate_tier

logger = structlog.get_logger()

# Proximity-based polling cadence (hours): feed scrape — moderate cadence.
# 12h+ to kickoff all poll at 2h, matching the previous "far" band.
CADENCE = CadenceConfig(**asdict(job_cadence("fetch-oddsportal")))

# Rows are promised at this pace for the stale-data check, slower than the runs: a league's
# routine feeds wait for every decision and NBA feed in the process.
ROW_CADENCE = replace(CADENCE, closing=1.5, pregame=2.0, day_before=4.0, early=4.0, opening=4.0)

# Leaves a run's last feed 5 minutes to arrive and be stored within the job timeout.
RUN_BUDGET = timedelta(minutes=15)
# A deploy smoke runs every league in turn beside the live scheduler, so it takes a slot only if
# one is free.
SMOKE_BUDGET = timedelta(seconds=10)
# How often one run asks for a feed that is refused (a decision's until its window closes) or that
# cannot be read.
FEED_ATTEMPTS = 3

# Every request counts towards OddsPortal's limit, so runs share these pages. A listing changes
# with a new or moved game, and the book names and region hardly ever.
LISTING_FRESH = timedelta(minutes=30)
LISTING_USABLE = timedelta(hours=6)
CONTEXT_FRESH = timedelta(hours=6)
CONTEXT_USABLE = timedelta(days=2)

# Games whose every book is pulled at once are a feed fault from this many on; a few can be
# postponed together.
PULLED_GAMES_FAULT = 3
# One snapshot holds every scope of a market, so scopes further apart than this are not joined.
SCOPE_SPREAD = timedelta(minutes=8)
# A league's own feed that was refused, unreadable or not stored is left alone this long.
POSTPONEMENT = timedelta(hours=1)
# With this many games fetched or unreadable, a run without a price is no accident of one game.
EMPTY_RUN_GAMES = 2


@dataclass
class LeagueSpec:
    """Configuration for a single league to scrape."""

    league: str  # OddsPortal league slug (e.g. "england-premier-league")
    listing_path: str  # OddsPortal listing page (e.g. "/football/england/premier-league/")
    sport_key: str  # Pipeline sport key (e.g. "soccer_epl")
    sport_title: str  # Display name (e.g. "EPL")
    # How far ahead a scheduled game must be before a run is expected to price it.
    game_horizon: timedelta
    # Fetched whenever a slot is free; a market only a candidate reads is fetched for its points.
    markets: list[str] = field(default_factory=lambda: ["1x2"])
    primary_market: str = "1x2"
    num_outcomes: int = 3
    # The feed of each market a candidate of the league may read.
    decision_feeds: Mapping[Market, str] = field(
        default_factory=lambda: {Market.ONE_X_TWO: "1x2", Market.TOTALS: "over_under_2_5"}
    )
    # The tier of the primary market's feed; the league's other markets are routine.
    tier: FeedTier = FeedTier.ROUTINE


LEAGUE_SPECS: list[LeagueSpec] = [
    LeagueSpec(
        league="england-premier-league",
        listing_path="/football/england/premier-league/",
        sport_key="soccer_epl",
        sport_title="EPL",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="england-championship",
        listing_path="/football/england/championship/",
        sport_key="soccer_efl_champ",
        sport_title="Championship",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="spain-laliga",
        listing_path="/football/spain/laliga/",
        sport_key="soccer_spain_la_liga",
        sport_title="La Liga",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="italy-serie-a",
        listing_path="/football/italy/serie-a/",
        sport_key="soccer_italy_serie_a",
        sport_title="Serie A",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="germany-bundesliga",
        listing_path="/football/germany/bundesliga/",
        sport_key="soccer_germany_bundesliga",
        sport_title="Bundesliga",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="france-ligue-1",
        listing_path="/football/france/ligue-1/",
        sport_key="soccer_france_ligue_one",
        sport_title="Ligue 1",
        game_horizon=timedelta(hours=48),
    ),
    LeagueSpec(
        league="mlb",
        listing_path="/baseball/usa/mlb/",
        sport_key="baseball_mlb",
        sport_title="MLB",
        game_horizon=timedelta(hours=48),
        markets=["home_away"],
        primary_market="home_away",
        num_outcomes=2,
        decision_feeds={Market.H2H: "home_away"},
    ),
    LeagueSpec(
        league="nba",
        listing_path="/basketball/usa/nba/",
        sport_key="basketball_nba",
        sport_title="NBA",
        game_horizon=timedelta(hours=48),
        markets=["home_away", "totals_ladder", "spreads_ladder"],
        primary_market="home_away",
        num_outcomes=2,
        decision_feeds={Market.H2H: "home_away"},
        tier=FeedTier.NBA,
    ),
]

# Index by sport_key for fast lookup from event payload
_LEAGUE_SPEC_BY_SPORT: dict[str, LeagueSpec] = {spec.sport_key: spec for spec in LEAGUE_SPECS}

# Index by league name for fast lookup from scrape commands / MCP tools
LEAGUE_SPEC_BY_NAME: dict[str, LeagueSpec] = {spec.league: spec for spec in LEAGUE_SPECS}


def league_collection(spec: LeagueSpec) -> SportCollection:
    return SportCollection(
        spec.game_horizon,
        tuple(Market(FEED_MARKETS[key].pipeline_key) for key in spec.markets),
    )


def collection_source() -> CollectionSource:
    return CollectionSource(
        key="oddsportal",
        job_name="fetch-oddsportal",
        source=Source.ODDSPORTAL,
        cadence=ROW_CADENCE,
        sports={spec.sport_key: league_collection(spec) for spec in LEAGUE_SPECS},
        skips_overnight=True,
    )


SOURCE = collection_source()

FEED_RESPONSES_PREFIX = "oddsportal_feeds:"
"""Prefix of the ``alert_history`` rows that hold each run's feed counts."""


@dataclass
class FeedUse:
    """What one run asked the feed queue for and got, in types that survive ``dataclasses.asdict``."""

    planned: int = 0
    fetched: int = 0
    games_fetched: list[str] = field(default_factory=list)
    responses: dict[str, int] = field(default_factory=dict)
    # The league's own feeds of the games inside its horizon, due or not.
    in_horizon: int = 0
    # The run ended on its budget with a candidate's input still to fetch.
    decisions_waiting: bool = False
    # Feeds of games moved to the Odds API that the run left to it.
    moved: int = 0
    # When the first of the league's own feeds is due again; the run's end for one it never got.
    next_due: datetime | None = None


@dataclass
class IngestionStats:
    """Tracks results of a single league ingestion run."""

    league: str = ""
    events_listed: int = 0
    upcoming_listed: int = 0
    latest_listed_start: datetime | None = None
    matches_scraped: int = 0
    matches_converted: int = 0
    events_matched: int = 0
    events_created: int = 0
    dropped_games: list[DroppedGame] = field(default_factory=list)
    snapshots_stored: int = 0
    games_not_stored: list[str] = field(default_factory=list)
    feeds: FeedUse = field(default_factory=FeedUse)
    errors: list[str] = field(default_factory=list)

    @property
    def too_few_feeds_to_judge(self) -> bool:
        """Whether the run got too little of what it asked for to call an empty result a fault:
        its slots went elsewhere or were refused, or its one game may have had no prices."""
        return (
            (self.feeds.planned > 0 or self.feeds.in_horizon > 0)
            and len(self.feeds.games_fetched) < EMPTY_RUN_GAMES
            and len(self.games_not_stored) < EMPTY_RUN_GAMES
        )

    @property
    def games_unresolved(self) -> int:
        return count_dropped(self.dropped_games, SkipReason.UNRESOLVED)

    @property
    def games_skipped_schedule_unavailable(self) -> int:
        return count_dropped(self.dropped_games, SkipReason.SCHEDULE_UNAVAILABLE)

    @property
    def all_listed_started(self) -> bool:
        return self.events_listed > 0 and self.upcoming_listed == 0


@dataclass
class LeagueScrape:
    """Converted output of one league scrape."""

    matches: list[MatchOdds] = field(default_factory=list)
    events_listed: int = 0
    upcoming_listed: int = 0
    latest_listed_start: datetime | None = None
    feeds: FeedUse = field(default_factory=FeedUse)
    errors: list[str] = field(default_factory=list)


type MatchSink = Callable[[MatchOdds, Sequence[GameRow]], Awaitable[bool]]
"""Takes one converted market as it arrives, and every upcoming game the run listed; says whether
the market is settled, or worth fetching again."""


def _game_row(match: MatchOdds) -> GameRow:
    return GameRow(match.home_team, match.away_team, match.match_date)


def routine_due_at(queue: FeedQueue, event: ListingEvent, feed: str) -> datetime:
    """When one of the league's own feeds is due: a ``ROW_CADENCE`` interval after it was fetched,
    now if it never was, and not while it is postponed."""
    key, now = (event.event_id, feed), queue.now()
    due = queue.postponed.get(key, now)
    fetched_at = queue.fetched_at.get(key)
    if fetched_at is not None:
        hours_to_kickoff = (event.start_time - now).total_seconds() / 3600
        interval = timedelta(hours=ROW_CADENCE.interval_for(calculate_tier(hours_to_kickoff)))
        due = max(due, fetched_at + interval)
    return max(now, due)


class _LeagueFeeds:
    """One run's match feeds: what to ask the queue for, and what came back."""

    def __init__(
        self,
        spec: LeagueSpec,
        client: OddsPortalClient,
        context: BookmakerContext,
        queue: FeedQueue,
        ends: datetime,
        scrape: LeagueScrape,
        sink: MatchSink | None,
        listed: Sequence[GameRow],
    ) -> None:
        self.spec = spec
        self.client = client
        self.context = context
        self.queue = queue
        self.ends = ends
        self.scrape = scrape
        self.sink = sink
        self.listed = listed
        self.unreadable_games: set[str] = set()
        self._pulled: list[tuple[FeedKey, MatchOdds]] = []
        self._storing = asyncio.Lock()

    async def fetch_for_decisions(
        self, event: ListingEvent, feed: str, points: Sequence[InputPoint]
    ) -> None:
        """Fetch ``feed`` once in each window of ``points`` that opens before the run ends."""
        key = (event.event_id, feed)
        # What this run fetched counts for it even when it could not be stored: fetching the same
        # market again at once would fail the same way.
        fetched_at = self.queue.fetched_at.get(key)
        faults = 0
        while (now := self.queue.now()) < self.ends and faults < FEED_ATTEMPTS:
            window = next_decision_window(
                points, event.start_time, now, fetched_at, self.queue.interval
            )
            if window is None or window.opens >= self.ends:
                return
            try:
                fetched = await self._fetch(
                    event, feed, functools.partial(self._decision_slot, event, feed, window, faults)
                )
            except WindowClosed:
                # Its later points are left to the next pass.
                continue
            if fetched:
                fetched_at = self.queue.now()
            else:
                faults += 1

    async def _decision_slot(
        self,
        event: ListingEvent,
        feed: str,
        window: Window,
        faults: int,
        held_scopes: int,
        refusals: int,
    ) -> None:
        # Games of one kick-off keep their order from one point to the next, so the games served
        # at a lookback point are the ones served at its decision time.
        rank: Rank = (
            FeedTier.DECISION,
            window.closes.timestamp(),
            faults + refusals,
            event.start_time.timestamp(),
            event.event_id,
            feed,
        )
        await self.queue.slot(rank, replace(window, closes=min(window.closes, self.ends)))

    async def fetch_routinely(
        self, event: ListingEvent, feed: str, until: datetime | None = None
    ) -> None:
        """Fetch ``feed`` once it is due, if the queue has a slot to spare before the run ends,
        or ``until``."""
        key = (event.event_id, feed)
        last = self.queue.fetched_at.get(key)
        window = Window(
            routine_due_at(self.queue, event, feed),
            min(self.ends, event.start_time, until or self.ends),
        )
        tier = self.spec.tier if feed == self.spec.primary_market else FeedTier.ROUTINE
        first_scope_at: datetime | None = None

        async def wait_for_slot(held_scopes: int, refusals: int) -> None:
            nonlocal first_scope_at
            if refusals >= FEED_ATTEMPTS:
                if not self.queue.throttled:
                    self.queue.postpone(key, POSTPONEMENT)
                raise WindowClosed
            asked = window
            if held_scopes and first_scope_at is not None:
                asked = replace(window, closes=min(window.closes, first_scope_at + SCOPE_SPREAD))
            rank: Rank = (
                tier,
                # A market's later scopes go before its tier's other feeds.
                -held_scopes,
                refusals,
                last.timestamp() if last else 0.0,
                self.spec.markets.index(feed),
                event.start_time.timestamp(),
                event.event_id,
            )
            await self.queue.slot(rank, asked)
            if not held_scopes:
                first_scope_at = self.queue.now()

        with contextlib.suppress(WindowClosed):
            if not await self._fetch(event, feed, wait_for_slot):
                self.queue.postpone(key, POSTPONEMENT)

    async def _fetch(self, event: ListingEvent, feed: str, wait_for_slot: SlotWaiter) -> bool:
        """Fetch and hand over one market; false when its feed could not be read.

        Raises:
            WindowClosed: when it got no slot.
        """
        try:
            bookmakers = await self.client.fetch_market(event, feed, self.context, wait_for_slot)
        except OddsPortalError as e:
            message = f"{event.home_team} vs {event.away_team} ({feed}): {e}"
            self.scrape.errors.append(message)
            self.unreadable_games.add(event.event_id)
            logger.warning("oddsportal_market_failed", error=message)
            return False
        self.scrape.feeds.fetched += 1
        if event.event_id not in self.scrape.feeds.games_fetched:
            self.scrape.feeds.games_fetched.append(event.event_id)
        key = (event.event_id, feed)
        match = convert_market(event, feed, bookmakers, self.queue.now())
        if match is None:
            # No book has posted odds: there is nothing to come back for in this window.
            self.queue.record_fetched(key)
        else:
            self.scrape.matches.append(match)
            await self._hand_over(key, match)
        return True

    async def _hand_over(self, key: FeedKey, match: MatchOdds) -> None:
        """Store a market now, or hold one whose every book is pulled until another has a price."""
        async with self._storing:
            if match.bookmaker_count == 0:
                self._pulled.append((key, match))
                return
            await self._release_pulled()
            await self._store(key, match)

    async def _release_pulled(self) -> None:
        while self._pulled:
            await self._store(*self._pulled[0])
            self._pulled.pop(0)

    async def _store(self, key: FeedKey, match: MatchOdds) -> None:
        if self.sink is None or await self.sink(match, self.listed):
            self.queue.record_fetched(key, at=match.scraped_date)
        else:
            self.queue.postpone(key, POSTPONEMENT)

    async def finish(self) -> None:
        """Settle the held markets.

        Every book pulled across ``PULLED_GAMES_FAULT`` events is a feed fault, not a market
        state; storing it would pass the stale-data check with no price to bet.
        """
        events = {event_id for (event_id, _), _ in self._pulled}
        priced = any(match.bookmaker_count for match in self.scrape.matches)
        if len(events) >= PULLED_GAMES_FAULT and not priced:
            raise OddsPortalError(
                f"every book of {len(self._pulled)} markets for {len(events)} events is pulled"
            )
        await self._release_pulled()


async def scrape_league(
    spec: LeagueSpec,
    points: Sequence[InputPoint] = (),
    *,
    sink: MatchSink | None = None,
    budget: timedelta = RUN_BUDGET,
    moved: Callable[[datetime], bool] = lambda kickoff: False,
) -> LeagueScrape:
    """Read a league's upcoming events and as many of their feeds as the queue has slots for.

    The run asks for the feed of each input point whose window opens before it ends, and for the
    league's own markets of every other game inside its horizon. ``sink`` gets each market as it
    arrives, so a cancelled run keeps what it handed over.

    A game ``moved`` by its kick-off to the Odds API gets no feed of the market the Odds API
    serves for its points, and a routine one only outside their windows, so no OddsPortal
    snapshot replaces the Odds API's.

    Listing and bookmaker-context failures propagate, and a run that fetched nothing raises when
    the feeds of ``EMPTY_RUN_GAMES`` games could not be read. A refused feed is no such fault:
    the queue's outage check judges those.
    """
    scrape = LeagueScrape()
    queue = process_feed_queue()
    started = queue.now()
    ends = started + budget

    def note_response(outcome: str) -> None:
        scrape.feeds.responses[outcome] = scrape.feeds.responses.get(outcome, 0) + 1
        queue.record_response(
            served=outcome == FEED_SERVED,
            throttled=outcome == THROTTLED,
        )

    async def page[T](fetch: Awaitable[T]) -> T:
        try:
            return await fetch
        except OddsPortalHeld:
            raise
        except OddsPortalThrottled:
            queue.slow_down()
            raise

    async with OddsPortalClient(on_feed_response=note_response) as client:
        events = await queue.copies.get(
            spec.listing_path,
            lambda: page(client.fetch_listing(spec.listing_path)),
            fresh=LISTING_FRESH,
            usable=LISTING_USABLE,
        )
        scrape.events_listed = len(events)
        scrape.latest_listed_start = max((e.start_time for e in events), default=None)
        upcoming = [e for e in events if e.start_time > started]
        scrape.upcoming_listed = len(upcoming)

        points_by_feed: dict[str, list[InputPoint]] = {}
        for point in points:
            decision_feed = spec.decision_feeds.get(point.market)
            if decision_feed is None:
                logger.error(
                    "oddsportal_no_feed_for_market", league=spec.league, market=point.market
                )
                continue
            points_by_feed.setdefault(decision_feed, []).append(point)

        def decides(event: ListingEvent, feed: str) -> bool:
            window = next_decision_window(
                points_by_feed.get(feed, ()),
                event.start_time,
                started,
                queue.fetched_at.get((event.event_id, feed)),
                queue.interval,
            )
            return window is not None and window.opens < ends

        served_feed = spec.decision_feeds.get(SERVED_MARKET)
        handed = {(e, served_feed) for e in upcoming if moved(e.start_time)}

        def quiet_until(event: ListingEvent, feed: str) -> datetime | None:
            """When the next input window of a moved game opens; ``started`` inside one."""
            windows = [p.window_for(event.start_time) for p in points_by_feed.get(feed, ())]
            if any(w.opens <= started < w.closes for w in windows):
                return started
            return min((w.opens for w in windows if w.opens > started), default=None)

        deciding = [
            (e, feed)
            for e in upcoming
            for feed in points_by_feed
            if (e, feed) not in handed and decides(e, feed)
        ]
        in_horizon = [
            (e, feed)
            for e in upcoming
            for feed in spec.markets
            if e.start_time - started <= spec.game_horizon
        ]
        scrape.feeds.in_horizon = len(in_horizon)
        moved_until = {pair: quiet_until(*pair) for pair in in_horizon if pair in handed}

        def due_by(pair: tuple[ListingEvent, str], limit: datetime) -> bool:
            """Whether the feed is due before ``limit`` and, for a moved game, before its next
            input window opens, inside which the Odds API serves it."""
            until = moved_until.get(pair)
            return routine_due_at(queue, *pair) < min(limit, until or limit)

        def next_due() -> datetime | None:
            playable = [
                (e, f)
                for e, f in in_horizon
                if e.start_time > queue.now() and due_by((e, f), e.start_time)
            ]
            return min((routine_due_at(queue, e, f) for e, f in playable), default=None)

        routine = [
            (*pair, moved_until.get(pair))
            for pair in in_horizon
            if pair not in deciding and due_by(pair, ends)
        ]
        scrape.feeds.moved = len(handed)
        scrape.feeds.planned = len(deciding) + len(routine)
        if not scrape.feeds.planned:
            scrape.feeds.next_due = next_due()
            return scrape

        context = await queue.copies.get(
            "bookmaker context",
            lambda: page(client.fetch_bookmaker_context()),
            fresh=CONTEXT_FRESH,
            usable=CONTEXT_USABLE,
        )
        feeds = _LeagueFeeds(
            spec, client, context, queue, ends, scrape, sink, [_listed_row(e) for e in upcoming]
        )
        try:
            async with asyncio.TaskGroup() as tasks:
                for event, feed in deciding:
                    tasks.create_task(feeds.fetch_for_decisions(event, feed, points_by_feed[feed]))
                for event, feed, until in routine:
                    tasks.create_task(feeds.fetch_routinely(event, feed, until))
        except ExceptionGroup as failures:
            raise failures.exceptions[0] from None
        finally:
            if sink is not None:
                await record_feed_responses(spec.sport_key, scrape.feeds.responses)
        if scrape.feeds.fetched == 0 and len(feeds.unreadable_games) >= EMPTY_RUN_GAMES:
            raise OddsPortalError(
                f"no feed could be read for {len(upcoming)} upcoming events "
                f"({len(scrape.errors)} errors); first: {scrape.errors[0]}"
            )
        await feeds.finish()
        scrape.feeds.next_due = next_due()
        scrape.feeds.decisions_waiting = queue.now() >= ends and any(
            window is not None and window.opens <= queue.now()
            for window in (
                next_decision_window(
                    points_by_feed[feed],
                    event.start_time,
                    queue.now(),
                    queue.fetched_at.get((event.event_id, feed)),
                    queue.interval,
                )
                for event, feed in deciding
            )
        )
    return scrape


def _listed_row(event: ListingEvent) -> GameRow:
    return GameRow(event.home_team, event.away_team, event.start_time)


class _LeagueStore:
    """Stores a run's markets one at a time, each in its own transaction."""

    def __init__(self, spec: LeagueSpec, stats: IngestionStats) -> None:
        self.spec = spec
        self.stats = stats
        self._finder: LiveEventFinder | None = None
        self._dropped: dict[GameRow, DroppedGame] = {}

    async def store(self, match: MatchOdds, listed: Sequence[GameRow]) -> bool:
        """Store one market; false when it failed in a way another fetch may not. A dropped game
        is settled: fetching it again would drop it again."""
        try:
            errors = await self._write(match, listed)
        except Exception as e:
            # The league's other markets still have their windows to catch.
            logger.error("oddsportal_store_failed", league=self.spec.league, exc_info=True)
            errors = [
                f"{match.home_team} vs {match.away_team} ({match.market}) not stored: "
                f"{type(e).__name__}: {e}"
            ]
        self.stats.errors.extend(errors)
        if errors and match.match_link not in self.stats.games_not_stored:
            self.stats.games_not_stored.append(match.match_link)
        return not errors

    async def _write(self, match: MatchOdds, listed: Sequence[GameRow]) -> list[str]:
        if self._finder is None:
            # Resolving every listed game at once tells the games of a doubleheader apart.
            self._finder = await LiveEventFinder.for_run(
                self.spec.sport_key, self.spec.sport_title, listed
            )
            if self._finder.schedule_unavailable:
                self.stats.errors.append("MLB schedule unavailable: no new events created")
        row = _game_row(match)
        async with async_session_maker() as session:
            payload_id = await store_payload(session, [match.envelope])
            writes = await self._finder.store_listings(
                session,
                [
                    LiveListing(
                        game=row,
                        external_id=match.envelope.get("oddsportal_event_id"),
                        envelope=match.envelope,
                        snapshot_time=match.scraped_date,
                        label=f"{match.home_team} vs {match.away_team} ({match.market})",
                    )
                ],
                SnapshotShape(Source.ODDSPORTAL, TimeBasis.OBSERVED, payload_id),
            )
            await session.commit()
        self.stats.events_created += writes.events_created
        self.stats.events_matched += writes.events_matched
        self.stats.snapshots_stored += writes.snapshots_stored
        for dropped in writes.dropped.values():
            self._dropped[row] = dropped
        self.stats.dropped_games = list(self._dropped.values())
        return writes.errors


async def ingest_league(
    spec: LeagueSpec,
    *,
    points: Sequence[InputPoint] = (),
    budget: timedelta = RUN_BUDGET,
    moved: Callable[[datetime], bool] = lambda kickoff: False,
    scraped: LeagueScrape | None = None,
) -> IngestionStats:
    """Scrape a single league, storing each market as it arrives.

    Args:
        spec: League configuration.
        points: When the league's candidates read its markets (``scrape_league``).
        budget: How long the run may wait for feeds.
        moved: Whether a game kicking off then is moved to the Odds API (``scrape_league``).
        scraped: Pre-scraped data (skips the network). For testing.

    Returns:
        Ingestion statistics.
    """
    stats = IngestionStats(league=spec.league)
    store = _LeagueStore(spec, stats)

    if scraped is None:
        logger.info("scraping_league", league=spec.league, sport_key=spec.sport_key)
        scraped = await scrape_league(spec, points, sink=store.store, budget=budget, moved=moved)
    else:
        listed = [_game_row(match) for match in scraped.matches]
        for match in scraped.matches:
            await store.store(match, listed)

    stats.events_listed = scraped.events_listed
    stats.upcoming_listed = scraped.upcoming_listed
    stats.latest_listed_start = scraped.latest_listed_start
    stats.feeds = scraped.feeds
    stats.errors = [*scraped.errors, *stats.errors]
    stats.matches_converted = len(scraped.matches)
    stats.matches_scraped = len({m.match_link for m in scraped.matches})

    logger.info(
        "league_ingestion_complete",
        league=spec.league,
        events_listed=stats.events_listed,
        feeds_planned=stats.feeds.planned,
        feeds_fetched=stats.feeds.fetched,
        matches_scraped=stats.matches_scraped,
        events_matched=stats.events_matched,
        events_created=stats.events_created,
        games_unresolved=stats.games_unresolved,
        games_skipped_schedule_unavailable=stats.games_skipped_schedule_unavailable,
        snapshots_stored=stats.snapshots_stored,
        errors=len(stats.errors),
    )

    return stats


def candidate_input_points(sport_key: str) -> list[InputPoint]:
    """When the active rule candidates read the league's markets.

    Reads the process's ``registry_snapshot``. An unreadable registry gives none, so collection
    keeps its cadence.
    """
    try:
        candidates = registry_snapshot().candidates
    except ValueError as e:
        logger.error("candidate_registry_invalid", error=str(e))
        return []
    return input_points(candidates, sport_key)


def crowded_leagues() -> list[str]:
    """The football leagues some active rule candidate decides, whose clusters of games the Odds
    API may serve. An unreadable registry gives none."""
    try:
        candidates = registry_snapshot().candidates
    except ValueError:
        return []
    return [
        spec.sport_key
        for spec in LEAGUE_SPECS
        if SERVED_MARKET in spec.decision_feeds
        and spec.num_outcomes == 3
        and decisions_of(candidates, spec.sport_key)
    ]


def candidate_scrape_leads(points: Sequence[InputPoint]) -> list[Lead]:
    """A run as each point's window opens, which still runs late until the window closes."""
    spans = sorted({(p.before + p.max_age, p.before) for p in points}, reverse=True)
    return [Lead(opens, until=closes) for opens, closes in spans]


async def record_feed_responses(sport_key: str, responses: Mapping[str, int]) -> None:
    """Keep the run's feed counts, for ``odds scrape coverage``. A failure is only logged."""
    if not responses:
        return
    try:
        await record_to_alert_history(
            f"{FEED_RESPONSES_PREFIX}{sport_key}",
            "info",
            "OddsPortal match feed responses of one run",
            context=dict(responses),
        )
    except Exception:
        logger.warning("oddsportal_feed_responses_not_recorded", exc_info=True)


async def alert_on_feed_outage() -> None:
    """One alert for all leagues while OddsPortal serves no match feed at all."""
    problem = process_feed_queue().outage()
    if problem is not None:
        await send_recorded_alert(
            "oddsportal_feed_outage",
            "critical",
            f"🚨 OddsPortal is serving no match feeds: {problem}",
            every=stale_reminder_interval(),
        )


async def main(ctx: JobContext) -> None:
    """Main job execution — scrapes configured league(s), then self-schedules.

    Scheduling strategy: query DB for next kickoff, compute proximity-based
    interval, pre-schedule before scraping. After successful scrape,
    re-query (new events may have appeared) and reschedule.
    """
    from odds_core.config import get_settings

    settings = get_settings()
    sport = require_sport(ctx, "fetch-oddsportal")

    spec = _LEAGUE_SPEC_BY_SPORT.get(sport)
    if spec is None:
        logger.error("unknown_sport_key", sport=sport, available=list(_LEAGUE_SPEC_BY_SPORT))
        return

    compound_job_name = make_compound_job_name("fetch-oddsportal", sport)
    overnight = OVERNIGHT_WINDOWS[spec.sport_key]
    sport_keys = [spec.sport_key]
    points = candidate_input_points(spec.sport_key)
    leads = candidate_scrape_leads(points)
    budget = SMOKE_BUDGET if settings.scheduler.dry_run else RUN_BUDGET
    started = datetime.now(UTC)
    feeds = FeedUse()
    odds_api_waiting = False
    leagues = crowded_leagues()
    # A deploy smoke spends no units.
    crowded = (
        spec.sport_key in leagues
        and spec.sport_key not in NEVER_MOVED
        and not settings.scheduler.dry_run
    )

    async def decide() -> ScheduleDecision:
        decision = await decide_collection_run(
            sport_keys, CADENCE, overnight=overnight, leads=leads, run_started=started
        )
        now = datetime.now(UTC)
        if feeds.decisions_waiting or odds_api_waiting:
            return replace(
                decision, next_execution=now, reason="a candidate's input is still to fetch"
            )
        if feeds.next_due is not None and decision.next_execution is not None:
            due = apply_overnight_skip(
                max(feeds.next_due, now + MIN_LEAD_RUN_GAP),
                overnight_start_utc=overnight[0],
                overnight_resume_utc=overnight[1],
            )
            if due < decision.next_execution:
                return replace(decision, next_execution=due, reason="a routine feed is due")
        return decision

    async def collect() -> CollectionResult:
        nonlocal feeds, odds_api_waiting
        logger.info(
            "fetch_oddsportal_started",
            sport=sport,
        )

        plan = CrowdedPlan()
        if crowded:
            try:
                plan = await crowded_plan(leagues, started)
            except Exception:
                # OddsPortal then serves every game, as when nothing is crowded.
                logger.error("crowded_plan_failed", league=spec.league, exc_info=True)
        odds_api = asyncio.create_task(
            serve_moved_games(spec.sport_key, plan, points, started + budget)
        )
        try:
            stats = await ingest_league(
                spec,
                points=points,
                budget=budget,
                moved=functools.partial(plan.moved, spec.sport_key),
            )
        except Exception as e:
            if isinstance(e, OddsPortalHeld):
                # Waiting as asked is no failure; a long hold has its own alert.
                logger.info("oddsportal_run_held", league=spec.league, reason=str(e))
                return CollectionResult()
            if isinstance(e, OddsPortalThrottled) and settings.scheduler.dry_run:
                # A smoke has no copy to fall back on, and a busy site is no fault of the code.
                logger.warning("oddsportal_smoke_throttled", league=spec.league)
                return CollectionResult()
            logger.error(
                "league_failed",
                league=spec.league,
                error=str(e),
                exc_info=True,
            )
            raise RuntimeError(
                f"{compound_job_name} failed: {spec.league}: {type(e).__name__}: {e}"
            ) from e
        finally:
            try:
                use = await odds_api
                odds_api_waiting = use.waiting or use.stopped
            finally:
                await alert_on_feed_outage()

        feeds = stats.feeds
        total_scraped = stats.matches_scraped
        await alert_dropped_games(compound_job_name, stats.dropped_games)

        logger.info(
            "fetch_oddsportal_completed",
            total_matches_scraped=total_scraped,
            total_snapshots_stored=stats.snapshots_stored,
            total_errors=len(stats.errors),
            odds_api=asdict(use),
        )

        if stats.all_listed_started:
            logger.warning(
                "oddsportal_empty_run_check_skipped",
                sport=spec.sport_key,
                reason="every listed event has already started",
                events_listed=stats.events_listed,
                latest_listed_start=stats.latest_listed_start,
            )
        elif not stats.feeds.planned and stats.feeds.moved:
            logger.info(
                "oddsportal_empty_run_check_skipped",
                sport=spec.sport_key,
                reason="no feed was due and some were left to the Odds API",
                feeds_moved=stats.feeds.moved,
                odds_api_snapshots_stored=use.snapshots_stored,
            )
        elif stats.too_few_feeds_to_judge:
            logger.info(
                "oddsportal_empty_run_check_skipped",
                sport=spec.sport_key,
                reason="too few feeds served",
                feeds_planned=stats.feeds.planned,
                feeds_fetched=stats.feeds.fetched,
            )
        else:
            await require_rows_for_games(
                SOURCE,
                {spec.sport_key: stats.snapshots_stored},
                errors_by_sport={spec.sport_key: stats.errors},
            )

        return CollectionResult()

    await run_collection(
        job_name=compound_job_name,
        sport=sport,
        dry_run=settings.scheduler.dry_run,
        decide=decide,
        collect=collect,
        post_label="post-scrape",
    )
