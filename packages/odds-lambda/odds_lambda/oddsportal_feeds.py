"""When each OddsPortal match feed is fetched: one queue per process, spent on decisions first.

OddsPortal answers ``notFound`` to a client that asks for match feeds faster than about one every
100 s, so every match feed request of the process waits here for a slot.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import IntEnum
from functools import lru_cache
from typing import NamedTuple

from odds_core.candidates import Candidate, CandidateStatus, RuleCandidate
from odds_core.vocabulary import Market
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from odds_lambda.candidate_rules.registry import live_refusal, resolve_rule

FETCHED_AT_RETENTION = timedelta(days=2)
# When every feed has failed for this long, over this many requests, OddsPortal has stopped
# serving them; a shorter run of failures is an ordinary refusal.
OUTAGE_AGE = timedelta(hours=1)
OUTAGE_FAILURES = 10

type FeedKey = tuple[str, str]
"""An OddsPortal event id and a ``FEED_MARKETS`` key."""

type Rank = tuple[float | str, ...]
"""The order requests are served in, lowest first; its first item is the ``FeedTier``."""


class FeedPaceSettings(BaseSettings):
    """Kept out of ``odds_core.config``, whose every edit changes the registered rules' hashes."""

    model_config = SettingsConfigDict(env_prefix="ODDSPORTAL_", env_file=".env", extra="ignore")

    feed_interval_seconds: float = Field(
        default=105.0, gt=0, description="Seconds between match feed requests, across all leagues"
    )


class FeedTier(IntEnum):
    DECISION = 0
    NBA = 1
    ROUTINE = 2


class WindowClosed(Exception):
    """A feed request got no slot before its window closed."""


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class Window:
    """The time in which a fetch is useful, and from when it is worth most (``opens`` unless
    ``best_from`` is given): until then the request comes after the others of its tier."""

    opens: datetime
    closes: datetime
    best_from: datetime | None = None

    def is_early(self, moment: datetime) -> bool:
        return self.best_from is not None and moment < self.best_from

    def holds(self, moment: datetime | None) -> bool:
        return moment is not None and self.opens <= moment <= self.closes


@dataclass(eq=False, slots=True)
class _Waiter:
    granted: asyncio.Future[None]
    rank: Rank
    window: Window


class FeedQueue:
    """Grants one feed request every ``interval`` to the lowest-ranked open request."""

    def __init__(self, interval: timedelta, clock: Callable[[], datetime] = _utc_now) -> None:
        self.interval = interval
        self.now = clock
        self.fetched_at: dict[FeedKey, datetime] = {}
        self._next_slot = datetime.min.replace(tzinfo=UTC)
        self._waiters: list[_Waiter] = []
        self._dispatcher: asyncio.Task[None] | None = None
        self._failures = 0
        self._failing_since: datetime | None = None

    async def slot(self, rank: Rank, window: Window) -> None:
        """Wait for a slot inside ``window``.

        Raises:
            WindowClosed: when the window closes first.
        """
        loop = asyncio.get_running_loop()
        waiter = _Waiter(loop.create_future(), rank, window)
        self._waiters.append(waiter)
        # Its window may open or close before the time the dispatcher is sleeping until.
        if self._dispatcher is not None and self._dispatcher.get_loop() is loop:
            self._dispatcher.cancel()
        self._dispatcher = loop.create_task(self._dispatch())
        try:
            await waiter.granted
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)

    async def _dispatch(self) -> None:
        while self._waiters:
            now = self.now()
            for waiter in [w for w in self._waiters if w.window.closes <= now]:
                self._waiters.remove(waiter)
                if not waiter.granted.done():
                    waiter.granted.set_exception(WindowClosed())
            self._waiters = [w for w in self._waiters if not w.granted.done()]
            if not self._waiters:
                return
            ready = [w for w in self._waiters if w.window.opens <= now]
            if ready and now >= self._next_slot:
                chosen = min(ready, key=lambda w: (w.rank[0], w.window.is_early(now), w.rank[1:]))
                self._waiters.remove(chosen)
                self._next_slot = now + self.interval
                chosen.granted.set_result(None)
                continue
            wake = min(
                max(self._next_slot, min(w.window.opens for w in self._waiters)),
                min(w.window.closes for w in self._waiters),
            )
            await _sleep(max((wake - now).total_seconds(), 0))

    def record_fetched(self, key: FeedKey, at: datetime | None = None) -> None:
        """Remember that ``key`` was fetched ``at``, now by default, and needs no other fetch for
        the points that serves."""
        now = self.now()
        self.fetched_at = {
            k: at for k, at in self.fetched_at.items() if now - at < FETCHED_AT_RETENTION
        } | {key: at or now}

    def record_response(self, *, served: bool) -> None:
        """Count one feed response towards the process's outage check (``outage``)."""
        if served:
            self._failures, self._failing_since = 0, None
        else:
            self._failures += 1
            self._failing_since = self._failing_since or self.now()

    def outage(self) -> str | None:
        """What is wrong when no feed has been served for ``OUTAGE_AGE``, else ``None``."""
        if self._failing_since is None or self._failures < OUTAGE_FAILURES:
            return None
        if self.now() - self._failing_since < OUTAGE_AGE:
            return None
        return f"{self._failures} match feed requests failed in a row since {self._failing_since}"


@lru_cache(maxsize=1)
def process_feed_queue() -> FeedQueue:
    """The process's one queue: OddsPortal sees every league's requests as one client's."""
    return FeedQueue(timedelta(seconds=FeedPaceSettings().feed_interval_seconds))


class Decision(NamedTuple):
    """One decision of a candidate for each event: every point it needs an input at."""

    candidate: str
    before: timedelta
    points: tuple[InputPoint, ...]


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
            found.append(Decision(candidate.name, timedelta(minutes=minutes), points))
    return found


def input_points(candidates: Sequence[Candidate], sport: str) -> list[InputPoint]:
    """The distinct points of every decision (``decisions_of``), earliest first."""
    points = {point for decision in decisions_of(candidates, sport) for point in decision.points}
    return sorted(points, key=lambda p: (-p.before, p.market, p.max_age))


def next_decision_window(
    points: Iterable[InputPoint],
    kickoff: datetime,
    now: datetime,
    fetched_at: datetime | None,
    min_shared: timedelta,
) -> Window | None:
    """The window of the next fetch that serves ``points`` still open and not served by the
    fetch at ``fetched_at``, or ``None``.

    It is the window of the point due first. When later points' windows share at least
    ``min_shared`` of it, one fetch in the shared part serves them all, so that part is best.
    """
    windows = sorted(
        (
            window
            for window in (point.window_for(kickoff) for point in points)
            if window.closes > now and not window.holds(fetched_at)
        ),
        key=lambda w: w.closes,
    )
    if not windows:
        return None
    first = shared = windows[0]
    for window in windows[1:]:
        opens = max(shared.opens, window.opens)
        if shared.closes - max(opens, now) < min_shared:
            break
        shared = Window(opens, shared.closes)
    return Window(first.opens, first.closes, best_from=shared.opens)
