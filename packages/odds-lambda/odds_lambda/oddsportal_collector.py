"""The OddsPortal collector: a service that sends every request this host makes to OddsPortal.

It waits for the pace, sends the most useful request (``oddsportal_schedule.next_request``),
stores the answer, and repeats. See docs/adr/0031-one-collector-per-rate-limited-site.md.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import structlog
from odds_core.alerts import record_to_alert_history
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.models import Event, EventExternalId, OddsSnapshot
from odds_core.sports import SportKey
from odds_core.time import season_start
from odds_core.vocabulary import Market, Source, TimeBasis
from sqlalchemy import and_, func, select

from odds_lambda.candidate_rules.snapshot import registry_snapshot
from odds_lambda.crowded_kickoffs import (
    SERVED_MARKET,
    CrowdedPlan,
    serve_crowded_kickoffs,
)
from odds_lambda.health_monitor import RUN_CANDIDATES_JOB
from odds_lambda.health_readers import HEARTBEAT_PREFIX
from odds_lambda.live_events import (
    DroppedGame,
    ListingWrites,
    LiveEventFinder,
    LiveListing,
    alert_dropped_games,
)
from odds_lambda.mlb_game_resolver import GameRow
from odds_lambda.oddsportal_adapter import convert_market
from odds_lambda.oddsportal_client import (
    BookmakerPrices,
    ListingEvent,
    OddsPortalClient,
    OddsPortalError,
    RequestRefused,
)
from odds_lambda.oddsportal_leagues import COLLECTOR, LEAGUE_SPECS, LeagueSpec
from odds_lambda.oddsportal_results import settle_page
from odds_lambda.oddsportal_schedule import (
    CollectorState,
    InputPoint,
    ListingRequest,
    NamesRequest,
    OddsRequest,
    RegionRequest,
    Request,
    ResultsRequest,
    input_points,
    next_request,
    results_owed,
)
from odds_lambda.pending_results import get_pending_events
from odds_lambda.storage.event_merge import EVENT_MATCH_WINDOW
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_payload

logger = structlog.get_logger()

# OddsPortal answers ``notFound`` to a client that asks for match feeds much faster than this.
PACE = timedelta(seconds=105)
MAX_SLOWDOWN = 4
MAX_RETRY_AFTER = timedelta(days=1)
# From this many different requests in vain since the last usable answer, the collector is unhealthy.
FAULTY_FROM = 3
IDLE_WAIT = timedelta(minutes=1)
HEARTBEAT_INTERVAL = timedelta(minutes=10)
# No input window is this long, so an older fetch serves nothing that is still wanted.
RESTORE_WINDOW = timedelta(days=2)

SERVED = "served"
RATE_LIMITED = "HTTP 429"
FAULT = "fault"


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class Pace:
    """When the next request may go out.

    A 429 doubles the wait, up to ``MAX_SLOWDOWN`` times, until a request is answered. A
    ``Retry-After`` longer than that is waited out.
    """

    next_at: datetime
    slowdown: int = 1

    def sent(self, at: datetime) -> None:
        self.next_at = at + PACE * self.slowdown

    def answered(self, sent_at: datetime) -> None:
        self.slowdown = 1
        self.sent(sent_at)

    def rate_limited(self, sent_at: datetime, now: datetime, retry_after: timedelta | None) -> None:
        self.slowdown = min(self.slowdown * 2, MAX_SLOWDOWN)
        self.sent(sent_at)
        if retry_after is not None:
            self.next_at = max(self.next_at, now + min(retry_after, MAX_RETRY_AFTER))


@dataclass(frozen=True, slots=True)
class _Look:
    """One look through a league's results pages: how far back it goes, and how far it got."""

    every: timedelta
    started: datetime
    oldest: datetime
    page: int = 1

    def still_for(self, every: timedelta, now: datetime) -> bool:
        return self.every == every and now - self.started < every


class OddsPortalCollector:
    def __init__(
        self,
        client: OddsPortalClient,
        specs: Sequence[LeagueSpec],
        points: Mapping[SportKey, Sequence[InputPoint]],
        *,
        now: Callable[[], datetime] = _utc_now,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client
        self._points = points
        self._now = now
        self._sleep = sleep
        self._state = CollectorState({spec.sport_key: spec for spec in specs})
        # The process before this one may have sent a request just now.
        self._pace = Pace(now() + PACE)
        self._last_beat = now()
        self._responses: Counter[str] = Counter()
        # What has been asked in vain since the last usable answer.
        self._in_vain: set[Request] = set()
        self._archive_paths: dict[SportKey, str] = {}
        self._looks: dict[SportKey, _Look] = {}
        self._dropped: dict[SportKey, dict[GameRow, DroppedGame]] = {}

    def take_plan(self, plan: CrowdedPlan) -> None:
        """Leave the games the Odds API serves to it."""
        self._state.served_elsewhere = plan.serves

    async def run(self) -> None:
        await self._restore()
        while True:
            await self._sleep(max((self._pace.next_at - self._now()).total_seconds(), 0))
            await self._read_awaiting()
            request = next_request(self._state, self._points, self._now())
            if request is None:
                await self._sleep(IDLE_WAIT.total_seconds())
            else:
                await self._handle(request)
            await self._beat()

    async def _restore(self) -> None:
        """Take the last fetch times from the stored snapshots, so a restart repeats none."""
        async with async_session_maker() as session:
            rows = await session.execute(
                select(
                    Event.sport_key,
                    EventExternalId.external_id,
                    OddsSnapshot.market,
                    func.max(OddsSnapshot.snapshot_time),
                )
                .join(Event, Event.id == OddsSnapshot.event_id)
                .join(
                    EventExternalId,
                    and_(
                        EventExternalId.event_id == Event.id,
                        EventExternalId.source == Source.ODDSPORTAL,
                    ),
                )
                .where(
                    OddsSnapshot.source == Source.ODDSPORTAL,
                    OddsSnapshot.snapshot_time > self._now() - RESTORE_WINDOW,
                )
                .group_by(Event.sport_key, EventExternalId.external_id, OddsSnapshot.market)
            )
            for sport_key, event_id, market, fetched_at in rows:
                self._state.done_at[OddsRequest(sport_key, event_id, market)] = fetched_at

    async def _read_awaiting(self) -> None:
        """Note the games whose result is owed; on a database fault, keep what was known."""
        now = self._now()
        try:
            async with async_session_maker() as session:
                for sport_key, spec in self._state.specs.items():
                    if spec.settled_here:
                        self._state.awaiting[sport_key] = await get_pending_events(
                            session, sport_key, since=season_start(now, sport_key)
                        )
        except Exception:
            logger.error("oddsportal_pending_events_unreadable", exc_info=True)

    async def _handle(self, request: Request) -> None:
        """Send ``request``, store its answer, and note how both went. No answer, however
        malformed, ends the loop."""
        sent_at = self._now()
        self._pace.sent(sent_at)
        outcome = SERVED
        usable = finished = False
        try:
            finished, usable = await self._fulfil(request)
        except RequestRefused as e:
            outcome = e.reason
            if e.rate_limited:
                self._pace.rate_limited(sent_at, self._now(), e.retry_after)
            logger.warning("oddsportal_request_refused", request=repr(request), reason=outcome)
        except Exception:
            outcome = FAULT
            logger.error("oddsportal_request_failed", request=repr(request), exc_info=True)
        if outcome in (SERVED, FAULT):
            self._pace.answered(sent_at)
        self._responses[outcome] += 1
        if outcome != SERVED:
            self._state.failed(request, self._now())
        else:
            self._state.succeeded(request, self._now() if finished else None)
            logger.info("oddsportal_request_served", request=repr(request))
        if not usable:
            self._in_vain.add(request)
        elif isinstance(request, OddsRequest):
            self._in_vain.clear()
        else:
            self._in_vain = {r for r in self._in_vain if isinstance(r, OddsRequest)}

    async def _fulfil(self, request: Request) -> tuple[bool, bool]:
        """Send exactly one HTTP request and store its answer.

        Returns whether the request is finished (results take one per page), and whether the
        answer was of use.
        """
        state = self._state
        match request:
            case RegionRequest():
                state.region = await self._client.fetch_region()
            case NamesRequest():
                state.names = await self._client.fetch_names()
            case ListingRequest(sport_key):
                events = await self._client.fetch_listing(state.specs[sport_key].listing_path)
                if not events and state.upcoming(sport_key, self._now()):
                    raise OddsPortalError("listing is empty with games still to come")
                state.heard_listing(sport_key, events)
                self._dropped.pop(sport_key, None)
            case OddsRequest():
                return True, await self._collect_odds(request)
            case ResultsRequest(sport_key):
                return await self._look_for_results(state.specs[sport_key]), True
        return True, True

    async def _collect_odds(self, request: OddsRequest) -> bool:
        """Whether any price is open: when every book of every game is pulled, the feed is at
        fault."""
        event = self._state.event(request)
        assert self._state.region is not None and self._state.names is not None
        prices = await self._client.fetch_odds(
            event, request.market, self._state.region, self._state.names
        )
        if not prices:
            # No book has posted odds.
            return False
        fetched_at = self._now()
        spec = self._state.specs[request.sport_key]
        listed = self._state.upcoming(spec.sport_key, fetched_at)
        writes = await store_odds(spec, event, request.market, prices, listed, fetched_at)
        if writes.errors:
            raise RuntimeError(writes.errors[0])
        if writes.dropped:
            dropped = self._dropped.setdefault(spec.sport_key, {})
            dropped.update(writes.dropped)
            await alert_dropped_games(f"{COLLECTOR}:{spec.sport_title}", list(dropped.values()))
        return any(not row.pulled for row in prices)

    async def _look_for_results(self, spec: LeagueSpec) -> bool:
        """Ask for the address of the league's results, once, or for their next page. Whether the
        look is over: it goes back to the oldest game that was owed a result when it began."""
        sport_key, now = spec.sport_key, self._now()
        archive_path = self._archive_paths.get(sport_key)
        if archive_path is None:
            self._archive_paths[sport_key] = await self._client.fetch_archive_path(
                spec.results_path
            )
            return False
        awaiting = self._state.awaiting[sport_key]
        owed, every = results_owed(awaiting, now)
        look = self._looks.get(sport_key)
        if look is None or not look.still_for(every, now):
            look = _Look(every, now, oldest=min(owed))
        try:
            page = await self._client.fetch_results_page(archive_path, look.page)
            waiting = await settle_page(sport_key, page, awaiting, now)
        except RequestRefused:
            raise
        except Exception:
            # The address may have changed.
            del self._archive_paths[sport_key]
            raise
        if (
            page.oldest_start is not None
            and page.oldest_start >= look.oldest - EVENT_MATCH_WINDOW
            and look.page < page.page_count
            and any(kickoff >= look.oldest for kickoff in results_owed(waiting, now)[0])
        ):
            self._looks[sport_key] = replace(look, page=look.page + 1)
            return False
        self._looks.pop(sport_key, None)
        return True

    def _is_healthy(self) -> bool:
        """A few requests in vain say nothing of the site, nor do games that have kicked off."""
        now = self._now()
        in_vain = [
            r
            for r in self._in_vain
            if not isinstance(r, OddsRequest)
            or any(e.event_id == r.event_id for e in self._state.upcoming(r.sport_key, now))
        ]
        return len(in_vain) < FAULTY_FROM

    async def _beat(self) -> None:
        """Record a heartbeat, with how the requests since the last one were answered."""
        now = self._now()
        if now - self._last_beat < HEARTBEAT_INTERVAL:
            return
        self._last_beat = now
        if not self._is_healthy():
            logger.error("oddsportal_no_usable_answers", responses=dict(self._responses))
            return
        try:
            await record_to_alert_history(
                f"{HEARTBEAT_PREFIX}{COLLECTOR}",
                "info",
                "OddsPortal collector is collecting",
                context=dict(self._responses),
            )
        except Exception:
            logger.warning("oddsportal_heartbeat_not_recorded", exc_info=True)
            return
        self._responses.clear()


async def store_odds(
    spec: LeagueSpec,
    event: ListingEvent,
    market: Market,
    prices: Sequence[BookmakerPrices],
    listed: Sequence[ListingEvent],
    fetched_at: datetime,
) -> ListingWrites:
    """Store one market of ``event``, in its own transaction.

    ``listed`` are the league's upcoming games: resolving them at once tells the games of a
    doubleheader apart.
    """
    envelope = convert_market(event, market, prices, fetched_at)
    finder = await LiveEventFinder.for_run(
        spec.sport_key, spec.sport_title, [_game(event), *map(_game, listed)]
    )
    async with async_session_maker() as session:
        payload_id = await store_payload(session, [envelope])
        writes = await finder.store_listings(
            session,
            [
                LiveListing(
                    game=_game(event),
                    external_id=event.event_id,
                    envelope=envelope,
                    snapshot_time=fetched_at,
                    label=f"{event.home_team} vs {event.away_team} ({market})",
                )
            ],
            SnapshotShape(Source.ODDSPORTAL, TimeBasis.OBSERVED, payload_id),
        )
        await session.commit()
    return writes


def _game(event: ListingEvent) -> GameRow:
    return GameRow(event.home_team, event.away_team, event.start_time)


def crowded_points(
    points: Mapping[SportKey, Sequence[InputPoint]], bootstrap_jobs: Sequence[str]
) -> dict[SportKey, Sequence[InputPoint]]:
    """The leagues whose crowded kick-offs the Odds API may serve, with their input points: none
    on a host that runs no candidates, since its units would buy inputs for no decision."""
    if RUN_CANDIDATES_JOB not in bootstrap_jobs:
        return {}
    return {
        sport_key: league_points
        for sport_key, league_points in points.items()
        if any(p.market == SERVED_MARKET for p in league_points)
    }


async def collect() -> None:
    """Collect the configured leagues until the process is stopped."""
    settings = get_settings()
    specs = [spec for spec in LEAGUE_SPECS if spec.sport_key in settings.data_collection.sports]
    try:
        candidates = registry_snapshot().candidates
    except ValueError as e:
        # The prices are still worth having, and run-candidates alerts on the registry.
        logger.error("candidate_registry_invalid", error=str(e))
        candidates = []
    points = {spec.sport_key: input_points(candidates, spec.sport_key) for spec in specs}
    for spec in specs:
        for market in {p.market for p in points[spec.sport_key]} - set(spec.markets):
            logger.error("oddsportal_no_feed_for_market", sport=spec.sport_key, market=market)
    async with OddsPortalClient() as client, asyncio.TaskGroup() as tasks:
        collector = OddsPortalCollector(client, specs, points)
        tasks.create_task(collector.run())
        if crowded := crowded_points(points, settings.scheduler.bootstrap_jobs):
            tasks.create_task(serve_crowded_kickoffs(crowded, collector.take_plan))
