"""A chain's next booking survives the scheduler releasing the run that fired it late (#1041)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from apscheduler import AsyncScheduler
from apscheduler._structures import ScheduleResult
from apscheduler.datastores.sqlalchemy import SQLAlchemyDataStore
from apscheduler.eventbrokers.local import LocalEventBroker
from apscheduler.triggers.date import DateTrigger
from odds_lambda.scheduling.backends.local import LocalSchedulerBackend
from odds_lambda.scheduling.jobs import JobContext
from odds_lambda.scheduling.schedule_store import BOOKED_AT, booking_stamp
from sqlalchemy.ext.asyncio import AsyncEngine

JOB = "fetch-betfair-exchange-epl"
SCHEDULER_ID = "scheduler"


async def _noop_job(ctx: JobContext) -> None:
    return None


@asynccontextmanager
async def running_store(engine: AsyncEngine) -> AsyncIterator[SQLAlchemyDataStore]:
    """The data store as the running scheduler sees it, driven by hand.

    Entered in the test body: its task group must exit in the task that entered it.
    """
    data_store = SQLAlchemyDataStore(engine, start_from_scratch=True)
    async with AsyncExitStack() as stack:
        logger = logging.getLogger(__name__)
        broker = LocalEventBroker()
        await broker.start(stack, logger)
        await data_store.start(stack, broker, logger)
        yield data_store


@pytest.fixture
def backend(pglite_async_engine: AsyncEngine) -> Iterator[LocalSchedulerBackend]:
    """A backend that books through short-lived schedulers on the same tables, as a job does."""

    def build(**kwargs: object) -> AsyncScheduler:
        return AsyncScheduler(data_store=SQLAlchemyDataStore(pglite_async_engine))

    with (
        patch("odds_lambda.scheduling.backends.local.build_scheduler", side_effect=build),
        patch("odds_lambda.scheduling.jobs.get_job_function", return_value=_noop_job),
    ):
        yield LocalSchedulerBackend()


@pytest.mark.usefixtures("pglite_async_session")
class TestLateRelease:
    async def test_booking_made_before_the_fired_run_is_released_survives(
        self, pglite_async_engine: AsyncEngine, backend: LocalSchedulerBackend
    ) -> None:
        now = datetime.now(UTC)
        next_run = now + timedelta(minutes=10)
        async with running_store(pglite_async_engine) as store:
            await backend.schedule_next_execution(JOB, now - timedelta(seconds=1))
            [fired] = await store.acquire_schedules(SCHEDULER_ID, timedelta(seconds=30), 10)

            await backend.schedule_next_execution(JOB, next_run)
            await store.release_schedules(
                SCHEDULER_ID,
                [
                    ScheduleResult(
                        schedule_id=fired.id,
                        task_id=fired.task_id,
                        trigger=fired.trigger,
                        last_fire_time=fired.next_fire_time,
                        next_fire_time=None,
                    )
                ],
            )
            await store.cleanup()

        assert await backend.get_one_off_run(JOB) == next_run
        status = await backend.get_job_status(JOB)
        assert status is not None and status.next_run_time == next_run


@pytest.mark.usefixtures("pglite_async_session")
class TestRebooking:
    async def test_a_new_booking_replaces_the_pending_one(
        self, pglite_async_engine: AsyncEngine, backend: LocalSchedulerBackend
    ) -> None:
        now = datetime.now(UTC)
        await backend.schedule_next_execution(JOB, now + timedelta(minutes=30))
        await backend.schedule_next_execution(JOB, now + timedelta(minutes=5))

        async with AsyncScheduler(data_store=SQLAlchemyDataStore(pglite_async_engine)) as sched:
            assert len(await sched.get_schedules()) == 1
        assert await backend.get_one_off_run(JOB) == now + timedelta(minutes=5)

    async def test_a_booking_made_after_this_one_is_kept(
        self, pglite_async_engine: AsyncEngine, backend: LocalSchedulerBackend
    ) -> None:
        """Two processes booking at once: each removes only earlier bookings, so the later wins."""
        now = datetime.now(UTC)
        later_run = now + timedelta(minutes=5)
        async with AsyncScheduler(data_store=SQLAlchemyDataStore(pglite_async_engine)) as sched:
            await sched.configure_task(JOB, func=_noop_job)
            await sched.add_schedule(
                JOB,
                trigger=DateTrigger(run_time=later_run),
                metadata={BOOKED_AT: booking_stamp(now + timedelta(hours=1))},
            )

        await backend.schedule_next_execution(JOB, now + timedelta(minutes=30))

        assert await backend.get_one_off_run(JOB) == later_run
