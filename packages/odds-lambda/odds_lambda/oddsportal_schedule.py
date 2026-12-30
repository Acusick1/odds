"""Which OddsPortal request is the most useful one now.

OddsPortal serves about one match feed every 100 s, so the collector sends one request at a time
and asks ``next_request`` before each. The answer depends only on its arguments.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import NamedTuple

import structlog
from odds_core.candidates import Candidate, CandidateStatus, RuleCandidate
from odds_core.sports import SportKey
from odds_core.vocabulary import Market

from odds_lambda.candidate_rules.registry import live_refusal, resolve_rule
from odds_lambda.oddsportal_client import BookmakerNames, ListingEvent, Region
from odds_lambda.oddsportal_leagues import GAME_HORIZON, ODDS_CADENCE, LeagueSpec
from odds_lambda.pending_results import PendingEvent
from odds_lambda.tier_utils import calculate_tier

logger = structlog.get_logger()

LISTING_INTERVAL = timedelta(hours=3)
# A league with no game near changes slowly.
QUIET_LISTING_INTERVAL = timedelta(hours=12)
SITE_INTERVAL = timedelta(days=1)
RESULTS_INTERVAL = timedelta(hours=3)
# Only games that finished days ago lack a score: OddsPortal has probably nothing new on them.
OLD_RESULTS_INTERVAL = timedelta(days=1)
GAME_LENGTH = timedelta(hours=2, minutes=15)
RESULT_LATE = timedelta(days=1)

# OddsPortal refuses one request in four whatever is asked, so only a request that failed this many
# times in a row counts as broken itself.
PATIENCE = 3
# A broken request is left alone for this long, doubled by each further failure.
BROKEN_WAIT = timedelta(minutes=15)
MAX_BROKEN_WAIT = timedelta(hours=6)


@dataclass(frozen=True, slots=True)
class RegionRequest:
    """The caller's region and book set, which every odds address carries."""


@dataclass(frozen=True, slots=True)
class NamesRequest:
    """The name of each bookmaker id."""


@dataclass(frozen=True, slots=True)
class ListingRequest:
    sport_key: SportKey


@dataclass(frozen=True, slots=True)
class ResultsRequest:
    """The next page of a league's results, or first the page that gives their address."""

    sport_key: SportKey


@dataclass(frozen=True, slots=True)
class OddsRequest:
    sport_key: SportKey
    event_id: str
    market: Market


type Request = RegionRequest | NamesRequest | ListingRequest | ResultsRequest | OddsRequest

# Among requests that were never answered, those the others depend on go first.
_KIND_ORDER: tuple[type[Request], ...] = (
    RegionRequest,
    NamesRequest,
    ListingRequest,
    OddsRequest,
    ResultsRequest,
)


@dataclass(frozen=True, slots=True)
class Failures:
    count: int
    last: datetime

    @property
    def broken(self) -> bool:
        return self.count >= PATIENCE

    def held(self, now: datetime) -> bool:
        wait = min(BROKEN_WAIT * 2 ** min(self.count - PATIENCE, 10), MAX_BROKEN_WAIT)
        return self.broken and now < self.last + wait


@dataclass(slots=True)
class CollectorState:
    """What the collector knows. After a restart only the last fetch times of odds are restored."""

    specs: Mapping[SportKey, LeagueSpec]
    listed: dict[SportKey, list[ListingEvent]] = field(default_factory=dict)
    region: Region | None = None
    names: BookmakerNames | None = None
    done_at: dict[Request, datetime] = field(default_factory=dict)
    failures: dict[Request, Failures] = field(default_factory=dict)
    # The past games whose result is still owed, by league.
    awaiting: dict[SportKey, list[PendingEvent]] = field(default_factory=dict)
    # Whether another source gives the candidates a market of the league's games of a kick-off.
    served_elsewhere: Callable[[SportKey, Market, datetime], bool] = lambda *_: False

    def heard_listing(self, sport_key: SportKey, events: list[ListingEvent]) -> None:
        """Take a league's new listing, and forget the games that left it."""
        self.listed[sport_key] = events
        ids = {event.event_id for event in events}

        def keep(request: Request) -> bool:
            return (
                not isinstance(request, OddsRequest)
                or request.sport_key != sport_key
                or request.event_id in ids
            )

        self.done_at = {r: at for r, at in self.done_at.items() if keep(r)}
        self.failures = {r: f for r, f in self.failures.items() if keep(r)}

    def succeeded(self, request: Request, at: datetime | None) -> None:
        """Note an answer; ``at`` is ``None`` while the request has more pages to ask for."""
        self.failures.pop(request, None)
        if at is not None:
            self.done_at[request] = at

    def failed(self, request: Request, at: datetime) -> None:
        previous = self.failures.get(request)
        self.failures[request] = Failures(previous.count + 1 if previous else 1, at)

    def is_broken(self, request: Request) -> bool:
        failures = self.failures.get(request)
        return failures is not None and failures.broken

    def event(self, request: OddsRequest) -> ListingEvent:
        return next(e for e in self.listed[request.sport_key] if e.event_id == request.event_id)

    def upcoming(self, sport_key: SportKey, now: datetime) -> list[ListingEvent]:
        return [event for event in self.listed.get(sport_key, ()) if event.start_time > now]


class Window(NamedTuple):
    """The time in which a fetch gives a candidate a price fresh enough for its decision."""

    opens: datetime
    closes: datetime

    def holds(self, moment: datetime | None) -> bool:
        return moment is not None and self.opens <= moment <= self.closes


@dataclass(frozen=True, slots=True)
class InputPoint:
    """A time a rule candidate reads a market: ``before`` kick-off, from a snapshot at most
    ``max_age`` old."""

    market: Market
    before: timedelta
    max_age: timedelta

    def window_for(self, kickoff: datetime) -> Window:
        read_at = kickoff - self.before
        return Window(read_at - self.max_age, read_at)


class Decision(NamedTuple):
    """One decision of a candidate for each event: every point it needs an input at."""

    before: timedelta
    points: tuple[InputPoint, ...]


def decisions_of(candidates: Sequence[Candidate], sport: str) -> list[Decision]:
    """Each decision the active rule candidates betting in ``sport`` take for an event, with the
    decision time and lookback points of every market the rule reads.

    A candidate whose rule or params do not resolve, or whose rule the live runner refuses
    (``live_refusal``), is left out; the run-candidates job alerts on it.
    """
    found: list[Decision] = []
    for candidate in candidates:
        if (
            not isinstance(candidate, RuleCandidate)
            or sport not in candidate.leagues
            or candidate.status != CandidateStatus.ACTIVE
        ):
            continue
        try:
            spec, params = resolve_rule(candidate)
        except ValueError:
            continue
        if live_refusal(spec) is not None:
            continue
        for minutes in params.minutes_before_kickoff:
            reads = [(minutes, params.max_input_age_minutes)] + [
                (minutes + lookback.minutes_before_decision, lookback.max_input_age_minutes)
                for lookback in params.lookbacks
            ]
            points = tuple(
                InputPoint(market, timedelta(minutes=before), timedelta(minutes=max_age))
                for market in sorted({Market(candidate.market), *spec.also_markets})
                for before, max_age in reads
            )
            found.append(Decision(timedelta(minutes=minutes), points))
    return found


def input_points(candidates: Sequence[Candidate], sport: str) -> list[InputPoint]:
    """The distinct points of every decision (``decisions_of``), earliest first."""
    points = {point for decision in decisions_of(candidates, sport) for point in decision.points}
    return sorted(points, key=lambda p: (-p.before, p.market, p.max_age))


def next_request(
    state: CollectorState, points: Mapping[SportKey, Sequence[InputPoint]], now: datetime
) -> Request | None:
    """The most useful request at ``now``, or ``None`` when nothing is wanted yet.

    A candidate's input whose window is open goes first, the earliest deadline before the others.
    Then comes whatever is most overdue: the time since it was fetched, over how often it is
    wanted. One that just failed goes after the others, and a broken input after them all.

    A market served elsewhere is no input, and is not fetched while a window for it is open, so
    that no OddsPortal price replaces the other source's in a decision.
    """
    broken_input: OddsRequest | None = None
    if state.region is not None and state.names is not None:
        wanted = _next_input(state, points, now)
        if wanted is not None and not state.is_broken(wanted):
            return wanted
        broken_input = wanted
    due: list[tuple[tuple[bool, float, int, datetime], Request]] = []
    for want in _routine(state, points, now):
        overdue = _overdue(state, want, now)
        failures = state.failures.get(want.request)
        if overdue < 1 or (failures is not None and failures.held(now)):
            continue
        order = _KIND_ORDER.index(type(want.request))
        due.append(((failures is not None, -overdue, order, want.kickoff or now), want.request))
    return min(due, key=lambda item: item[0])[1] if due else broken_input


def _next_input(
    state: CollectorState, points: Mapping[SportKey, Sequence[InputPoint]], now: datetime
) -> OddsRequest | None:
    # Games of one kick-off keep their order from one point to the next, so the games served at a
    # lookback point are the ones served at its decision time.
    found: list[tuple[tuple[bool, datetime, datetime, str, Market], OddsRequest]] = []
    for sport_key, league_points in points.items():
        for event in state.upcoming(sport_key, now):
            for market in state.specs[sport_key].markets:
                if state.served_elsewhere(sport_key, market, event.start_time):
                    continue
                request = OddsRequest(sport_key, event.event_id, market)
                deadline = _open_deadline(
                    [p.window_for(event.start_time) for p in league_points if p.market == market],
                    now,
                    state.done_at.get(request),
                )
                if deadline is None:
                    continue
                key = (state.is_broken(request), deadline, event.start_time, event.event_id, market)
                found.append((key, request))
    return min(found, key=lambda item: item[0])[1] if found else None


def _open_deadline(
    windows: Sequence[Window], now: datetime, done_at: datetime | None
) -> datetime | None:
    """When the first open window that ``done_at`` does not serve closes.

    A window that holds another unserved one waits for it: a fetch there serves both.
    """
    unserved = [w for w in windows if w.closes > now and not w.holds(done_at)]
    return min(
        (
            w.closes
            for w in unserved
            if w.opens <= now
            and not any(
                inner != w and w.opens <= inner.opens and inner.closes <= w.closes
                for inner in unserved
            )
        ),
        default=None,
    )


def results_owed(
    awaiting: Sequence[PendingEvent], now: datetime
) -> tuple[list[datetime], timedelta]:
    """The kick-offs of the finished games to look for a result for, and how often.

    Games of the last ``RESULT_LATE`` are looked for alone, so one that never gets a result does
    not make every look read the whole season's pages.
    """
    finished = [e.commence_time for e in awaiting if e.commence_time + GAME_LENGTH <= now]
    fresh = [kickoff for kickoff in finished if kickoff > now - RESULT_LATE]
    return (fresh, RESULTS_INTERVAL) if fresh else (finished, OLD_RESULTS_INTERVAL)


class _Want(NamedTuple):
    request: Request
    every: timedelta
    kickoff: datetime | None = None


def _routine(
    state: CollectorState, points: Mapping[SportKey, Sequence[InputPoint]], now: datetime
) -> Iterator[_Want]:
    """Every request that needs no candidate, with how often it is wanted."""
    yield _Want(RegionRequest(), SITE_INTERVAL)
    yield _Want(NamesRequest(), SITE_INTERVAL)
    for sport_key, spec in state.specs.items():
        upcoming = state.upcoming(sport_key, now)
        near = [e for e in upcoming if e.start_time - now <= GAME_HORIZON]
        yield _Want(ListingRequest(sport_key), LISTING_INTERVAL if near else QUIET_LISTING_INTERVAL)
        owed, every = results_owed(state.awaiting.get(sport_key, ()), now)
        if spec.settled_here and owed:
            yield _Want(ResultsRequest(sport_key), every)
        if state.region is None or state.names is None:
            continue
        for event in near:
            if state.served_elsewhere(sport_key, spec.market, event.start_time) and any(
                p.market == spec.market and p.window_for(event.start_time).holds(now)
                for p in points.get(sport_key, ())
            ):
                continue
            hours = (event.start_time - now).total_seconds() / 3600
            yield _Want(
                OddsRequest(sport_key, event.event_id, spec.market),
                timedelta(hours=ODDS_CADENCE.interval_for(calculate_tier(hours))),
                event.start_time,
            )


def _overdue(state: CollectorState, want: _Want, now: datetime) -> float:
    done_at = state.done_at.get(want.request)
    return math.inf if done_at is None else (now - done_at) / want.every
