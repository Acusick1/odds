"""Crowded kick-offs whose decisions the Odds API's free tier serves instead of OddsPortal (#736).

OddsPortal serves about one request every 100 s, too few for every decision of a cluster of
games kicking off together. The fixture list alone picks which games move: never prices, and
never how OddsPortal is doing.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import structlog
from odds_core.alerts import record_to_alert_history, send_recorded_alert, stale_reminder_interval
from odds_core.api_models import ApiEvent
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.models import Event, EventStatus, OddsSnapshot
from odds_core.sports import SportKey
from odds_core.vocabulary import Market, Source
from sqlalchemy import select

from odds_lambda.collection_calendar import EPL_SPORT_KEY
from odds_lambda.data_fetcher import TheOddsAPIClient
from odds_lambda.ingestion import OddsIngestionService
from odds_lambda.oddsportal_schedule import InputPoint, Window
from odds_lambda.storage.readers import OddsReader

logger = structlog.get_logger()

# Games kicking off within this span of a cluster's first game share its decision times.
CLUSTER_SPAN = timedelta(minutes=45)
# The games of one cluster OddsPortal's feeds can serve; above this, leagues move.
ODDSPORTAL_CLUSTER_CAPACITY = 6
# Decided with the user in #736: EPL games always stay on OddsPortal.
NEVER_MOVED: frozenset[str] = frozenset({EPL_SPORT_KEY})
# The market a call serves: the Odds API's three-way ``h2h``, stored as ``1x2``.
SERVED_MARKET = Market.ONE_X_TWO
REQUEST_MARKETS = ["h2h"]
REQUEST_REGIONS = ["uk"]
# A key at or below this balance makes no call, so the fetch-odds and fetch-scores cadence keeps
# its units.
RESERVE_UNITS = 100
# A call is made this long before the window it serves closes, so the snapshot is stored before
# the decision reads it.
CALL_MARGIN = timedelta(minutes=1)
# Fixtures read before now, so a cluster that has begun keeps the games it began with.
FIXTURE_HISTORY = timedelta(hours=24)
FIXTURE_HORIZON = timedelta(hours=48)
# A listed game this close to a moved game's kick-off is that game; the league's games of other
# clusters kick off further away.
KICKOFF_TOLERANCE = timedelta(minutes=5)
# How far back a run looks for a window of a moved game that closed with no call.
MISSED_LOOKBACK = timedelta(hours=6)

# How often the plan is read again.
PLAN_INTERVAL = timedelta(minutes=10)
# The calls due this soon after the next reading are left to this one, which is still running.
PLAN_OVERLAP = timedelta(minutes=1)

# Longer than any pass whose calls and queries answer.
PASS_TIMEOUT = timedelta(minutes=15)

CALL_PREFIX = "odds_api_crowded_call:"
"""Prefix of the ``alert_history`` rows that record each call, by key."""
RESERVE_PREFIX = "odds_api_reserve:"
MISSED_PREFIX = "odds_api_crowded_missed:"


def _utc_now() -> datetime:
    return datetime.now(UTC)


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


@dataclass(frozen=True, slots=True, order=True)
class Fixture:
    """A scheduled game of a league some rule candidate decides."""

    kickoff: datetime
    sport_key: str
    event_id: int


@dataclass(frozen=True, slots=True)
class Move:
    """A league's games kicking off from ``first`` to ``last``, served by the Odds API."""

    sport_key: str
    first: datetime
    last: datetime

    def covers(self, sport_key: str, kickoff: datetime) -> bool:
        return sport_key == self.sport_key and self.first <= kickoff <= self.last


def clusters(fixtures: Iterable[Fixture]) -> list[list[Fixture]]:
    """Games grouped by kick-off: each cluster holds the games within ``CLUSTER_SPAN`` of its
    first game, and a gap longer than the span starts afresh.

    A cluster depends only on the games since the last such gap, so every run that reads them
    groups them alike.
    """
    found: list[list[Fixture]] = []
    for fixture in sorted(fixtures):
        if found and fixture.kickoff - found[-1][0].kickoff <= CLUSTER_SPAN:
            found[-1].append(fixture)
        else:
            found.append([fixture])
    return found


def assign(fixtures: Iterable[Fixture], movable: Collection[str]) -> tuple[Move, ...]:
    """The leagues' games each cluster moves to the Odds API.

    While more than ``ODDSPORTAL_CLUSTER_CAPACITY`` of a cluster's games remain on OddsPortal, the movable
    league with the most games in it moves all of them, ties broken by league key.
    ``NEVER_MOVED`` leagues stay whatever ``movable`` says.
    """
    moves: list[Move] = []
    for cluster in clusters(fixtures):
        counts = Counter(f.sport_key for f in cluster)
        remaining = len(cluster)
        candidates = sorted(
            (s for s in counts if s in movable and s not in NEVER_MOVED),
            key=lambda s: (-counts[s], s),
        )
        for sport_key in candidates:
            if remaining <= ODDSPORTAL_CLUSTER_CAPACITY:
                break
            kickoffs = [f.kickoff for f in cluster if f.sport_key == sport_key]
            moves.append(Move(sport_key, min(kickoffs), max(kickoffs)))
            remaining -= counts[sport_key]
    return tuple(moves)


@dataclass(frozen=True, slots=True)
class CrowdedPlan:
    """The moves of the fixtures read now; empty when the Odds API key has no spare units."""

    fixtures: tuple[Fixture, ...] = ()
    moves: tuple[Move, ...] = ()

    def moved(self, sport_key: str, kickoff: datetime) -> bool:
        return any(move.covers(sport_key, kickoff) for move in self.moves)

    def serves(self, sport_key: str, market: Market, kickoff: datetime) -> bool:
        """Whether the Odds API gives the candidates this market of the league's games then."""
        return market == SERVED_MARKET and self.moved(sport_key, kickoff)

    def moved_games(self, sport_key: str) -> list[Fixture]:
        return [
            f
            for f in self.fixtures
            if f.sport_key == sport_key and self.moved(sport_key, f.kickoff)
        ]


async def load_fixtures(leagues: Collection[str], now: datetime) -> list[Fixture]:
    """The leagues' games from ``FIXTURE_HISTORY`` before now to ``FIXTURE_HORIZON`` after, except
    postponed and cancelled ones."""
    async with async_session_maker() as session:
        rows = await session.execute(
            select(Event.commence_time, Event.sport_key, Event.id).where(
                Event.sport_key.in_(sorted(leagues)),
                Event.commence_time > now - FIXTURE_HISTORY,
                Event.commence_time <= now + FIXTURE_HORIZON,
                Event.status.not_in([EventStatus.POSTPONED, EventStatus.CANCELLED]),
            )
        )
        return [Fixture(kickoff, sport_key, event_id) for kickoff, sport_key, event_id in rows]


async def has_spare_units(sport_key: str) -> bool:
    """Whether the key ``sport_key`` spends had more than ``RESERVE_UNITS`` at its latest
    reading, alerting once when not. A key with no reading in a month has spare units."""
    api = get_settings().api
    index = api.key_index_for(sport_key)
    async with async_session_maker() as session:
        quota = (await OddsReader(session).get_latest_quota_by_key(api)).get(index)
    if quota is None or quota.remaining > RESERVE_UNITS:
        return True
    logger.warning(
        "odds_api_reserve_reached", sport=sport_key, key=index, remaining=quota.remaining
    )
    await send_recorded_alert(
        f"{RESERVE_PREFIX}key{index}",
        "warning",
        f"⚠️ Odds API key {index} has {quota.remaining} units left: crowded kick-offs go back to "
        f"OddsPortal until it resets",
        # A call recorded after the alert means the key was spared again.
        every=timedelta(days=31),
        reset_by=f"{CALL_PREFIX}key{index}",
    )
    return False


async def crowded_plan(leagues: Collection[str], now: datetime) -> CrowdedPlan:
    """Which of the leagues' games the Odds API serves, read from the fixture list now.

    ``leagues`` are the football leagues some rule candidate decides; the clusters count all of
    their games. A league whose key has no spare units moves none.
    """
    fixtures = await load_fixtures(leagues, now)
    moves = assign(fixtures, leagues)
    spared = {s: await has_spare_units(s) for s in {m.sport_key for m in moves}}
    return CrowdedPlan(tuple(fixtures), tuple(m for m in moves if spared[m.sport_key]))


@dataclass
class OddsApiUse:
    """What one run's calls for a league's moved games did, in types ``dataclasses.asdict``
    keeps."""

    calls: int = 0
    units: int = 0
    snapshots_stored: int = 0
    errors: list[str] = field(default_factory=list)
    # The key reached its reserve, so the games go back to OddsPortal.
    stopped: bool = False


async def _snapshot_times(event_ids: Collection[int], since: datetime) -> dict[int, list[datetime]]:
    times: defaultdict[int, list[datetime]] = defaultdict(list)
    if not event_ids:
        return times
    async with async_session_maker() as session:
        rows = await session.execute(
            select(OddsSnapshot.event_id, OddsSnapshot.snapshot_time).where(
                OddsSnapshot.event_id.in_(sorted(event_ids)),
                OddsSnapshot.source == Source.ODDS_API,
                OddsSnapshot.market == SERVED_MARKET,
                OddsSnapshot.snapshot_time >= since,
            )
        )
        for event_id, snapshot_time in rows:
            times[event_id].append(snapshot_time)
    return times


def _windows(
    games: Sequence[Fixture], points: Sequence[InputPoint]
) -> list[tuple[Fixture, Window]]:
    return [(game, point.window_for(game.kickoff)) for game in games for point in points]


async def serve_crowded_kickoffs(
    points: Mapping[SportKey, Sequence[InputPoint]],
    take_plan: Callable[[CrowdedPlan], None],
    *,
    clock: Callable[[], datetime] = _utc_now,
) -> None:
    """Every ``PLAN_INTERVAL``, read which games of the leagues of ``points`` the Odds API serves,
    hand that to ``take_plan`` and make the calls. Never returns.

    A game is left to the Odds API only while this works: a failure, a pass that hangs or a key at
    its reserve hands the games back to OddsPortal at once, until the next reading.
    """
    while True:
        started = clock()
        try:
            async with asyncio.timeout(PASS_TIMEOUT.total_seconds()):
                plan = await crowded_plan(points.keys(), started)
                take_plan(plan)
                ends = started + PLAN_INTERVAL + PLAN_OVERLAP
                async with asyncio.TaskGroup() as leagues:
                    for sport_key in sorted({m.sport_key for m in plan.moves}):
                        leagues.create_task(
                            _serve_league(
                                sport_key, plan, points[sport_key], ends, take_plan, clock
                            )
                        )
        except Exception:
            logger.error("crowded_kickoffs_failed", exc_info=True)
            take_plan(CrowdedPlan())
        await _sleep(max((started + PLAN_INTERVAL - clock()).total_seconds(), 0))


async def _serve_league(
    sport_key: SportKey,
    plan: CrowdedPlan,
    points: Sequence[InputPoint],
    ends: datetime,
    take_plan: Callable[[CrowdedPlan], None],
    clock: Callable[[], datetime],
) -> None:
    use = await serve_moved_games(sport_key, plan, points, ends, clock=clock)
    if use.stopped:
        # The football leagues spend one key, so none of them can be served now.
        take_plan(CrowdedPlan())


async def serve_moved_games(
    sport_key: str,
    plan: CrowdedPlan,
    points: Sequence[InputPoint],
    ends: datetime,
    *,
    clock: Callable[[], datetime] = _utc_now,
) -> OddsApiUse:
    """Call the Odds API for the league's moved games once in each group of their input points'
    windows that one snapshot serves, until ``ends``, storing only the moved games.

    Each call is made ``CALL_MARGIN`` before the earliest closing window still to serve, so it
    lands in as many later windows as it can. A window is served by an Odds API snapshot of the
    game in it, or by this run's call at a time in it, even one that failed, so a failing call is
    not repeated at once. Windows of the moved games that closed in
    ``MISSED_LOOKBACK`` with no snapshot, and calls that fail, alert. Never raises.
    """
    use = OddsApiUse()
    games = plan.moved_games(sport_key)
    points = [p for p in points if p.market == SERVED_MARKET]
    windows = _windows(games, points)
    if not windows:
        return use
    try:
        await _serve(sport_key, games, windows, ends, clock, use)
    except Exception as e:
        logger.error("odds_api_crowded_failed", sport=sport_key, exc_info=True)
        use.errors.append(f"{type(e).__name__}: {e}")
    if use.errors:
        await _alert_missed(sport_key, f"{len(use.errors)} calls failed; first: {use.errors[0]}")
    return use


async def _serve(
    sport_key: str,
    games: Sequence[Fixture],
    windows: Sequence[tuple[Fixture, Window]],
    ends: datetime,
    clock: Callable[[], datetime],
    use: OddsApiUse,
) -> None:
    now = clock()
    reach = max(now - w.opens for _, w in windows)
    stored = await _snapshot_times({g.event_id for g in games}, now - max(reach, MISSED_LOOKBACK))
    calls: list[datetime] = []

    def served(game: Fixture, window: Window) -> bool:
        return any(window.holds(t) for t in [*stored[game.event_id], *calls])

    missed = [
        (game, window)
        for game, window in windows
        if now - MISSED_LOOKBACK <= window.closes <= now and not served(game, window)
    ]
    if missed:
        game, window = min(missed, key=lambda m: m[1].closes)
        await _alert_missed(
            sport_key,
            f"{len(missed)} input windows of moved games closed with no Odds API snapshot; "
            f"first: event {game.event_id} at {window.closes:%Y-%m-%d %H:%M} UTC",
        )

    while True:
        now = clock()
        pending = [
            (game, window)
            for game, window in windows
            if window.closes - CALL_MARGIN > now and not served(game, window)
        ]
        if not pending:
            return
        call_at = min(window.closes - CALL_MARGIN for _, window in pending)
        if call_at >= ends:
            return
        if call_at > now:
            await _sleep((call_at - now).total_seconds())
        if not await has_spare_units(sport_key):
            use.stopped = True
            return
        calls.append(clock())
        try:
            await _call(sport_key, games, use, clock())
        except Exception as e:
            logger.error("odds_api_crowded_call_failed", sport=sport_key, exc_info=True)
            use.errors.append(f"{type(e).__name__}: {e}")
        stored = await _snapshot_times(
            {g.event_id for g in games}, clock() - max(reach, MISSED_LOOKBACK)
        )


async def _call(sport_key: str, games: Sequence[Fixture], use: OddsApiUse, now: datetime) -> None:
    """One ``h2h`` call for the league in ``REQUEST_REGIONS``, storing the moved games."""
    # Games under way are priced in play; their decisions have passed.
    kickoffs = {g.kickoff for g in games if g.kickoff > now}

    def keep(event: ApiEvent) -> bool:
        return any(abs(event.commence_time - k) <= KICKOFF_TOLERANCE for k in kickoffs)

    async with TheOddsAPIClient() as client:
        result = await OddsIngestionService(client).ingest_sport(
            sport_key, regions=REQUEST_REGIONS, markets=REQUEST_MARKETS, keep=keep
        )
        units = client.units_used
    use.calls += 1
    use.units += units or 0
    use.snapshots_stored += result.processed_events
    index = get_settings().api.key_index_for(sport_key)
    logger.info(
        "odds_api_crowded_call",
        sport=sport_key,
        units=units,
        games=result.processed_events,
        quota_remaining=result.quota_remaining,
    )
    await record_to_alert_history(
        f"{CALL_PREFIX}key{index}",
        "info",
        "Odds API call for crowded kick-offs",
        context={"sport": sport_key, "units": units, "games": result.processed_events},
    )
    for failure in result.failures:
        use.errors.append(f"{failure.odds_api_id}: {failure.error}")


async def _alert_missed(sport_key: str, problem: str) -> None:
    await send_recorded_alert(
        f"{MISSED_PREFIX}{sport_key}",
        "warning",
        f"⚠️ {sport_key}: crowded kick-off decisions missed their Odds API input: {problem}",
        every=stale_reminder_interval(),
    )
