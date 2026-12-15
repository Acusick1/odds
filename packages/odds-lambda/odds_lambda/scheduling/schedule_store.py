"""Read the local scheduler's schedules straight from APScheduler's tables.

Starting a scheduler to ask it (``LocalSchedulerBackend.get_scheduled_jobs``) writes the data
store's metadata, so a reader that must not write reads the tables instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

BOOKED_AT = "booked_at"
"""Schedule metadata key holding when the booking was made (``booking_stamp``)."""


def booking_stamp(moment: datetime) -> str:
    """``moment`` as stored under ``BOOKED_AT``: a fixed-width UTC ISO string, so stamps sort in
    time order as strings, in Python and in SQL alike."""
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class StoredSchedule:
    """One job's schedule in the data store; ``running`` counts its jobs a worker has acquired."""

    job_name: str
    next_fire_time: datetime | None
    paused: bool
    running: int


async def read_schedules(session: AsyncSession) -> list[StoredSchedule]:
    """Each job's schedule, by job name, chosen as ``schedules_by_job`` chooses it; none when the
    scheduler has never booted on the database (APScheduler creates its tables on first start)."""
    if await session.scalar(text("SELECT to_regclass('schedules')")) is None:
        return []
    rows = await session.execute(
        text(
            "SELECT DISTINCT ON (s.task_id) s.task_id, s.next_fire_time, s.paused, "
            "(SELECT count(*) FROM jobs j "
            "WHERE j.task_id = s.task_id AND j.acquired_by IS NOT NULL) AS running "
            "FROM schedules s "
            "ORDER BY s.task_id, coalesce(s.metadata ->> :booked_at, '') DESC"
        ),
        {"booked_at": BOOKED_AT},
    )
    return [StoredSchedule(*row) for row in rows.all()]


async def read_outstanding_job_names(session: AsyncSession) -> set[str]:
    """Names of scheduled jobs with a run released but not finished (queued or running), as
    ``LocalSchedulerBackend.get_outstanding_job_names`` reports them."""
    if await session.scalar(text("SELECT to_regclass('jobs')")) is None:
        return set()
    rows = await session.scalars(
        text("SELECT DISTINCT task_id FROM jobs WHERE schedule_id IS NOT NULL")
    )
    return set(rows.all())
