"""The /perf page's readers: the statements that cost the database the most time, how long
each scheduled job's recent runs took against the time between them, and how many minutes of
each hour of the day each job family keeps busy.

The ``odds_web`` role reads the statements only through the functions ``odds_web.grants``
defines, which run as their owner and return every role's statements in the current database.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import groupby, pairwise
from statistics import median, quantiles

from odds_core.job_run_models import JobOutcome, JobRun
from odds_core.job_specs import JobFamily
from odds_lambda.scheduling.jobs import job_family
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from odds_web.status import ChipState

TOP = 20
# The runs of each job the durations and the sparkline are taken over.
RECENT_RUNS = 50
# A job whose p95 duration reaches these fractions of its interval is late (amber) or stale (red).
LATE_FRACTION = 0.5
STALE_FRACTION = 0.8
SPARK_WIDTH = 160
SPARK_HEIGHT = 24
FAMILY_LABELS: dict[JobFamily, str] = {
    JobFamily.BETFAIR: "Betfair",
    JobFamily.POLYMARKET: "Polymarket",
    JobFamily.OTHER: "Other",
}
# The days of runs the hourly load is averaged over.
LOAD_DAYS = 7
LOAD_BAR_WIDTH = 18
LOAD_BAR_STEP = 22
LOAD_HEIGHT = 120
# The load chart's y axis reaches at least the hour's 60 minutes, in steps of this many.
LOAD_TICK_MINUTES = 30


@dataclass(frozen=True)
class QueryStat:
    """One normalised statement as one role ran it, with its times in milliseconds."""

    query: str
    role: str
    calls: int
    total_ms: float
    mean_ms: float
    rows: int


@dataclass(frozen=True)
class QueryStats:
    by_total: list[QueryStat]
    by_mean: list[QueryStat]
    reset_at: datetime | None


def _top(order: str) -> str:
    return (
        "SELECT query, role, calls, total_exec_time, mean_exec_time, rows "
        f"FROM odds_web_query_stats() ORDER BY {order} DESC, queryid LIMIT :limit"
    )


async def load_query_stats(session: AsyncSession, limit: int = TOP) -> QueryStats:
    """The ``limit`` statements with the most total and the highest mean execution time, and when
    the statistics were last reset."""

    async def top(order: str) -> list[QueryStat]:
        rows = await session.execute(text(_top(order)), {"limit": limit})
        return [QueryStat(*row) for row in rows.tuples()]

    reset_at = await session.scalar(text("SELECT odds_web_query_stats_reset()"))
    return QueryStats(await top("total_exec_time"), await top("mean_exec_time"), reset_at)


@dataclass(frozen=True)
class RunPoint:
    started_at: datetime
    duration_ms: float
    outcome: JobOutcome

    @property
    def succeeded(self) -> bool:
        return self.outcome is JobOutcome.SUCCEEDED


@dataclass(frozen=True)
class JobDurations:
    """A job's recent runs, oldest first, and their durations against its interval, the median
    time between the starts of consecutive runs."""

    job_name: str
    runs: list[RunPoint]

    @property
    def latest_ms(self) -> float:
        return self.runs[-1].duration_ms

    @property
    def p50_ms(self) -> float:
        return median(r.duration_ms for r in self.runs)

    @property
    def p95_ms(self) -> float:
        durations = [r.duration_ms for r in self.runs]
        if len(durations) < 2:
            return durations[0]
        return quantiles(durations, n=20, method="inclusive")[-1]

    @property
    def interval_ms(self) -> float | None:
        gaps = [
            (b.started_at - a.started_at).total_seconds() * 1000 for a, b in pairwise(self.runs)
        ]
        return median(gaps) if gaps else None

    @property
    def p95_fraction(self) -> float | None:
        """The p95 duration as a fraction of the interval; None without an interval."""
        interval = self.interval_ms
        return self.p95_ms / interval if interval else None

    @property
    def state(self) -> ChipState:
        fraction = self.p95_fraction
        if fraction is None:
            return ChipState.UNKNOWN
        if fraction >= STALE_FRACTION:
            return ChipState.STALE
        if fraction >= LATE_FRACTION:
            return ChipState.LATE
        return ChipState.OK

    def spark_points(self) -> list[tuple[float, float, RunPoint]]:
        """Each run's (x, y) in a ``SPARK_WIDTH`` by ``SPARK_HEIGHT`` box, the longest at the top."""
        longest = max(r.duration_ms for r in self.runs) or 1.0
        step = SPARK_WIDTH / max(len(self.runs) - 1, 1)
        return [
            (round(i * step, 1), round(SPARK_HEIGHT * (1 - r.duration_ms / longest), 1), r)
            for i, r in enumerate(self.runs)
        ]


async def load_job_durations(session: AsyncSession, limit: int = RECENT_RUNS) -> list[JobDurations]:
    """The newest ``limit`` runs of every job with a recorded run, by job name."""
    recency = func.row_number().over(
        partition_by=JobRun.job_name, order_by=JobRun.started_at.desc()
    )
    recent = select(
        JobRun.job_name,
        JobRun.started_at,
        JobRun.finished_at,
        JobRun.outcome,
        recency.label("recency"),
    ).subquery()
    rows = await session.execute(
        select(recent.c.job_name, recent.c.started_at, recent.c.finished_at, recent.c.outcome)
        .where(recent.c.recency <= limit)
        .order_by(recent.c.job_name, recent.c.started_at)
    )
    return [
        JobDurations(
            name,
            [
                RunPoint(started, (finished - started).total_seconds() * 1000, JobOutcome(outcome))
                for _, started, finished, outcome in runs
            ],
        )
        for name, runs in groupby(rows.tuples(), key=lambda row: row[0])
    ]


@dataclass(frozen=True)
class HourLoad:
    """The minutes of one UTC hour of the day each job family kept busy, averaged over the days."""

    hour: int
    busy_minutes: dict[JobFamily, float]

    @property
    def total_minutes(self) -> float:
        return sum(self.busy_minutes.values())


@dataclass(frozen=True)
class LoadSegment:
    family: JobFamily
    y: float
    height: float


@dataclass(frozen=True)
class LoadBar:
    x: float
    hour: HourLoad
    segments: list[LoadSegment]


@dataclass(frozen=True)
class HourlyLoad:
    """Every hour of the day's load over the ``days`` before ``end``."""

    hours: list[HourLoad]
    end: datetime
    days: int

    @property
    def scale_minutes(self) -> int:
        """The top of the y axis: the hour's 60 minutes, or the busiest hour's total if higher."""
        busiest = max((h.total_minutes for h in self.hours), default=0.0)
        return max(60, math.ceil(busiest / LOAD_TICK_MINUTES) * LOAD_TICK_MINUTES)

    def y_of(self, minutes: float) -> float:
        return round(LOAD_HEIGHT * (1 - minutes / self.scale_minutes), 1)

    def ticks(self) -> list[tuple[int, float]]:
        """Each y-axis label's minutes and height."""
        return [(m, self.y_of(m)) for m in range(0, self.scale_minutes + 1, LOAD_TICK_MINUTES)]

    def bars(self) -> list[LoadBar]:
        """Each hour's x and its families' stacked segments, in ``FAMILY_LABELS`` order from the
        bottom, leaving out families with no busy time."""
        bars = []
        for hour in self.hours:
            segments: list[LoadSegment] = []
            stacked = 0.0
            for family in FAMILY_LABELS:
                minutes = hour.busy_minutes[family]
                if minutes <= 0:
                    continue
                top = self.y_of(stacked + minutes)
                segments.append(LoadSegment(family, top, round(self.y_of(stacked) - top, 1)))
                stacked += minutes
            bars.append(LoadBar(float(hour.hour * LOAD_BAR_STEP), hour, segments))
        return bars


def _merged(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    merged: list[tuple[datetime, datetime]] = []
    for start, finish in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], finish))
        else:
            merged.append((start, finish))
    return merged


def hourly_load(
    runs: Iterable[tuple[str, datetime, datetime]], end: datetime, days: int = LOAD_DAYS
) -> list[HourLoad]:
    """The minutes of each UTC hour of the day each family's runs kept busy in the ``days``
    before ``end``, averaged over the days. Runs are ``(job_name, started_at, finished_at)``;
    overlapping runs of one shared-source family count once, since they queue on that source,
    and ``OTHER`` jobs share none, so each of their runs counts."""
    end = end.astimezone(UTC)
    start = end - timedelta(days=days)
    by_family: dict[JobFamily, list[tuple[datetime, datetime]]] = {f: [] for f in FAMILY_LABELS}
    for job_name, started_at, finished_at in runs:
        clipped = (max(started_at.astimezone(UTC), start), min(finished_at.astimezone(UTC), end))
        family = job_family(job_name)
        # A retired job's family has no label.
        if family in by_family and clipped[0] < clipped[1]:
            by_family[family].append(clipped)

    seconds = {f: [0.0] * 24 for f in FAMILY_LABELS}
    for family, intervals in by_family.items():
        for busy_from, busy_to in intervals if family is JobFamily.OTHER else _merged(intervals):
            cursor = busy_from
            while cursor < busy_to:
                hour_end = cursor.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
                piece_end = min(hour_end, busy_to)
                seconds[family][cursor.hour] += (piece_end - cursor).total_seconds()
                cursor = piece_end
    return [
        HourLoad(hour, {f: seconds[f][hour] / 60 / days for f in FAMILY_LABELS})
        for hour in range(24)
    ]


async def load_hourly_load(
    session: AsyncSession, end: datetime, days: int = LOAD_DAYS
) -> HourlyLoad:
    """The hourly load of every recorded run that overlaps the ``days`` before ``end``."""
    start = end - timedelta(days=days)
    rows = await session.execute(
        select(JobRun.job_name, JobRun.started_at, JobRun.finished_at).where(
            JobRun.finished_at > start, JobRun.started_at < end
        )
    )
    return HourlyLoad(hourly_load(rows.tuples(), end, days), end, days)
