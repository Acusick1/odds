"""Local APScheduler 4 backend with Postgres-backed data store and event broker."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from types import TracebackType
from typing import TYPE_CHECKING

import structlog
from apscheduler import AsyncScheduler, Event, Schedule, SchedulerRole
from apscheduler.abc import Trigger
from apscheduler.datastores.sqlalchemy import SQLAlchemyDataStore
from apscheduler.eventbrokers.asyncpg import AsyncpgEventBroker
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

if TYPE_CHECKING:
    from odds_lambda.scheduling.jobs import JobContext

from odds_lambda.scheduling.backends.base import (
    BackendHealth,
    JobStatus,
    RetryConfig,
    ScheduledJob,
    SchedulerBackend,
    ValidationResult,
)
from odds_lambda.scheduling.exceptions import (
    BackendUnavailableError,
    CancellationFailedError,
    JobNotFoundError,
    SchedulingFailedError,
)
from odds_lambda.scheduling.schedule_store import BOOKED_AT, booking_stamp

logger = structlog.get_logger()


_shared_engine: AsyncEngine | None = None


def _get_shared_engine() -> AsyncEngine:
    """Return a module-level engine, created once on first use."""
    global _shared_engine
    if _shared_engine is None:
        from odds_core.config import get_settings

        settings = get_settings()
        _shared_engine = create_async_engine(settings.database.url)
    return _shared_engine


def build_scheduler(
    *,
    role: SchedulerRole = SchedulerRole.both,
    engine: AsyncEngine | None = None,
) -> AsyncScheduler:
    """Construct an ``AsyncScheduler`` backed by the project Postgres database."""
    if engine is None:
        engine = _get_shared_engine()

    data_store = SQLAlchemyDataStore(engine)
    event_broker = AsyncpgEventBroker.from_async_sqla_engine(engine)

    return AsyncScheduler(
        data_store=data_store,
        event_broker=event_broker,
        role=role,
    )


def utc_cron_trigger(cron_expr: str, *, now: datetime) -> CronTrigger:
    """A UTC ``CronTrigger`` whose fields are matched from ``now`` in UTC.

    APScheduler defaults ``start_time`` to the naive local time, and reads its
    fields as if they were in the trigger's time zone, so on a host in BST a
    UTC cron's first fire lands an hour late.
    """
    return CronTrigger.from_crontab(cron_expr, timezone=UTC, start_time=now.astimezone(UTC))


def _booked_at(schedule: Schedule) -> str:
    """The schedule's booking stamp; a schedule this backend did not book sorts first."""
    return str(schedule.metadata.get(BOOKED_AT, ""))


def schedules_by_job(schedules: Iterable[Schedule]) -> dict[str, Schedule]:
    """Each job's current schedule, by job name (the schedule's task id).

    Every booking is its own schedule, so a job briefly has more than one while a new booking
    replaces the old; the latest booking is the job's schedule.
    """
    by_job: dict[str, Schedule] = {}
    for schedule in sorted(schedules, key=_booked_at):
        by_job[schedule.task_id] = schedule
    return by_job


async def _job_schedules(scheduler: AsyncScheduler, job_name: str) -> list[Schedule]:
    return [s for s in await scheduler.get_schedules() if s.task_id == job_name]


class LocalSchedulerBackend(SchedulerBackend):
    """APScheduler 4 backend using Postgres-backed data store and event broker.

    Uses ``SQLAlchemyDataStore`` + ``AsyncpgEventBroker`` so that any process
    sharing the same Postgres database can add jobs that the scheduler picks up
    immediately via LISTEN/NOTIFY.

    Usage::

        async with LocalSchedulerBackend() as backend:
            # Bootstrap jobs, then run forever
            await asyncio.Event().wait()
    """

    def __init__(self, dry_run: bool = False, retry_config: RetryConfig | None = None) -> None:
        super().__init__(dry_run=dry_run, retry_config=retry_config)
        self._scheduler: AsyncScheduler | None = None
        self._configured_tasks: set[str] = set()
        logger.debug("local_scheduler_initialized", dry_run=self.dry_run)

    def validate_configuration(self) -> ValidationResult:
        from odds_lambda.scheduling.health_check import ValidationBuilder

        builder = ValidationBuilder()

        try:
            from apscheduler import AsyncScheduler  # noqa: F401
        except ImportError:
            builder.add_error("APScheduler 4 not installed")

        try:
            from odds_lambda.scheduling.jobs import list_available_jobs

            jobs = list_available_jobs()
            if not jobs:
                builder.add_warning("Job registry is empty")
        except ImportError as e:
            builder.add_warning(f"Job registry import warning: {e}")

        return builder.build()

    async def health_check(self) -> BackendHealth:
        from odds_lambda.scheduling.health_check import HealthCheckBuilder

        builder = HealthCheckBuilder(self.get_backend_name())

        validation = self.validate_configuration()
        builder.check_condition(
            validation.is_valid,
            "Configuration valid",
            f"Configuration invalid: {', '.join(validation.errors)}",
        )

        if self._scheduler is not None:
            builder.pass_check("Scheduler running")
            builder.add_detail("scheduler_state", "running")

            schedules = await self._scheduler.get_schedules()
            builder.add_detail("scheduled_jobs_count", len(schedules))
            builder.pass_check(f"{len(schedules)} schedules registered")
        else:
            builder.pass_check("Scheduler initialized (not started)")
            builder.add_detail("scheduler_state", "stopped")

        return builder.build()

    async def get_scheduled_jobs(self) -> list[ScheduledJob]:
        if self.dry_run:
            logger.info("dry_run_get_scheduled_jobs")
            return []

        if self._scheduler is not None:
            return await self._fetch_schedules(self._scheduler)

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            return await self._fetch_schedules(scheduler)

    @staticmethod
    async def _fetch_schedules(scheduler: AsyncScheduler) -> list[ScheduledJob]:
        schedules = schedules_by_job(await scheduler.get_schedules())
        return [
            ScheduledJob(
                job_name=job_name,
                next_run_time=sched.next_fire_time,
                status=JobStatus.SCHEDULED,
            )
            for job_name, sched in sorted(schedules.items())
        ]

    async def get_job_status(self, job_name: str) -> ScheduledJob | None:
        if self.dry_run:
            logger.info("dry_run_get_job_status", job=job_name)
            return None

        if self._scheduler is not None:
            return await self._fetch_schedule(self._scheduler, job_name)

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            return await self._fetch_schedule(scheduler, job_name)

    @staticmethod
    async def _fetch_schedule(scheduler: AsyncScheduler, job_name: str) -> ScheduledJob | None:
        sched = schedules_by_job(await _job_schedules(scheduler, job_name)).get(job_name)
        if sched is None:
            return None

        return ScheduledJob(
            job_name=job_name,
            next_run_time=sched.next_fire_time,
            status=JobStatus.SCHEDULED,
        )

    async def get_one_off_run(self, job_name: str) -> datetime | None:
        """Next fire time of the job's schedule when it is a one-off ``DateTrigger`` run."""
        from apscheduler import current_async_scheduler

        live = self._scheduler or current_async_scheduler.get(None)
        if live is not None:
            return await self._fetch_one_off_run(live, job_name)

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            return await self._fetch_one_off_run(scheduler, job_name)

    @staticmethod
    async def _fetch_one_off_run(scheduler: AsyncScheduler, job_name: str) -> datetime | None:
        sched = schedules_by_job(await _job_schedules(scheduler, job_name)).get(job_name)
        if sched is None or not isinstance(sched.trigger, DateTrigger):
            return None
        return sched.next_fire_time

    async def get_outstanding_job_names(self) -> set[str]:
        """Names of scheduled jobs with a run released but not finished (queued or running)."""
        from apscheduler import current_async_scheduler

        live = self._scheduler or current_async_scheduler.get(None)
        if live is not None:
            return await self._fetch_outstanding(live)

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            return await self._fetch_outstanding(scheduler)

    @staticmethod
    async def _fetch_outstanding(scheduler: AsyncScheduler) -> set[str]:
        return {job.task_id for job in await scheduler.get_jobs() if job.schedule_id}

    async def schedule_next_execution(
        self,
        job_name: str,
        next_time: datetime,
        payload: dict[str, object] | None = None,
    ) -> None:
        if self.dry_run:
            logger.info(
                "dry_run_schedule",
                job=job_name,
                next_time=next_time.isoformat(),
                backend="local_apscheduler",
            )
            return

        try:
            from odds_lambda.scheduling.jobs import (
                JobContext,
                get_job_cron,
                get_job_function,
                resolve_job_name,
            )

            base_name, resolved_sport = resolve_job_name(job_name)
            if get_job_cron(base_name) is not None:
                raise SchedulingFailedError(
                    f"{job_name} is a cron job; a one-off run would replace its cron schedule"
                )
            get_job_function(base_name)  # fail at booking, not when the run fires
            ctx_payload: dict[str, object] = {}
            if resolved_sport:
                ctx_payload["sport"] = resolved_sport
            if payload:
                ctx_payload.update(payload)
            ctx = JobContext.from_payload(ctx_payload)

            await self._add_schedule(job_name, next_time, ctx)

            logger.info(
                "local_job_scheduled",
                job=job_name,
                next_time=next_time.isoformat(),
            )

        except SchedulingFailedError:
            raise
        except KeyError as e:
            raise SchedulingFailedError(str(e)) from e
        except Exception as e:
            logger.error(
                "local_scheduling_failed",
                job=job_name,
                next_time=next_time.isoformat(),
                error=str(e),
                exc_info=True,
            )
            raise SchedulingFailedError(f"Failed to schedule {job_name}: {e}") from e

    async def schedule_cron(
        self,
        job_name: str,
        cron_expr: str,
        payload: dict[str, object] | None = None,
    ) -> None:
        """Register a recurring cron schedule for a job.

        Unlike ``schedule_next_execution`` (one-shot ``DateTrigger``), this
        installs a ``CronTrigger`` that fires on the expression indefinitely.
        Intended for fixed-schedule jobs (e.g. fetch-espn-games) whose fire time
        does not depend on game proximity.
        """
        if self.dry_run:
            logger.info(
                "dry_run_schedule_cron",
                job=job_name,
                cron=cron_expr,
                backend="local_apscheduler",
            )
            return

        try:
            from odds_lambda.scheduling.jobs import (
                JobContext,
                get_job_function,
                resolve_job_name,
            )

            base_name, resolved_sport = resolve_job_name(job_name)
            get_job_function(base_name)  # fail at booking, not when the run fires
            ctx_payload: dict[str, object] = {}
            if resolved_sport:
                ctx_payload["sport"] = resolved_sport
            if payload:
                ctx_payload.update(payload)
            ctx = JobContext.from_payload(ctx_payload)

            await self._add_cron_schedule(job_name, cron_expr, ctx)

            logger.info(
                "local_cron_scheduled",
                job=job_name,
                cron=cron_expr,
            )

        except KeyError as e:
            raise SchedulingFailedError(str(e)) from e
        except Exception as e:
            logger.error(
                "local_cron_scheduling_failed",
                job=job_name,
                cron=cron_expr,
                error=str(e),
                exc_info=True,
            )
            raise SchedulingFailedError(f"Failed to schedule {job_name}: {e}") from e

    async def _add_cron_schedule(
        self,
        job_name: str,
        cron_expr: str,
        ctx: JobContext,
    ) -> None:
        """Write a cron schedule to the data store, reusing a live scheduler if available."""
        from apscheduler import current_async_scheduler

        scheduler = self._scheduler or current_async_scheduler.get(None)
        if scheduler is not None:
            await self._write_cron_schedule(scheduler, job_name, cron_expr, ctx)
            return

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            await self._write_cron_schedule(scheduler, job_name, cron_expr, ctx)

    async def _configure_chain_task(self, scheduler: AsyncScheduler, job_name: str) -> None:
        """Give each job name its own task, so a hung run blocks only its own chain.

        APScheduler allows one running job per task by default, and a task is
        otherwise keyed by function, which every sport of a job shares.
        """
        from odds_lambda.scheduling.runner import run_scheduled_job

        if job_name not in self._configured_tasks:
            await scheduler.configure_task(job_name, func=run_scheduled_job, max_running_jobs=1)
            self._configured_tasks.add(job_name)

    async def _write_cron_schedule(
        self,
        scheduler: AsyncScheduler,
        job_name: str,
        cron_expr: str,
        ctx: JobContext,
    ) -> None:
        await self._book(
            scheduler, job_name, utc_cron_trigger(cron_expr, now=datetime.now(UTC)), ctx
        )

    async def _book(
        self, scheduler: AsyncScheduler, job_name: str, trigger: Trigger, ctx: JobContext
    ) -> None:
        """Add a schedule for the job, then remove the job's schedules booked before it.

        Each booking gets its own schedule id. A run that books its successor does so while
        the scheduler still holds the schedule that fired it, and releasing that schedule
        writes its exhausted trigger back by id; under a shared id it would erase the new
        booking. Removing only earlier bookings means two concurrent bookings leave the later.
        """
        await self._configure_chain_task(scheduler, job_name)
        booked_at = booking_stamp(datetime.now(UTC))
        schedule_id = await scheduler.add_schedule(
            job_name,
            trigger=trigger,
            args=[job_name, ctx],
            metadata={BOOKED_AT: booked_at},
        )
        for sched in await _job_schedules(scheduler, job_name):
            if sched.id != schedule_id and _booked_at(sched) < booked_at:
                await scheduler.remove_schedule(sched.id)

    async def _add_schedule(
        self,
        job_name: str,
        next_time: datetime,
        ctx: JobContext,
    ) -> None:
        """Write a schedule to the data store.

        Reuses a live scheduler when one is available — either this backend's
        own (when used as a context manager) or the one APScheduler sets in
        ``current_async_scheduler`` while a job is executing. Falls back to a
        short-lived scheduler that writes to the shared Postgres data store —
        the running scheduler process picks it up via LISTEN/NOTIFY.
        """
        from apscheduler import current_async_scheduler

        scheduler = self._scheduler or current_async_scheduler.get(None)
        if scheduler is not None:
            await self._write_schedule(scheduler, job_name, next_time, ctx)
            return

        async with build_scheduler(role=SchedulerRole.scheduler) as scheduler:
            await self._write_schedule(scheduler, job_name, next_time, ctx)

    async def _write_schedule(
        self,
        scheduler: AsyncScheduler,
        job_name: str,
        next_time: datetime,
        ctx: JobContext,
    ) -> None:
        await self._book(scheduler, job_name, DateTrigger(run_time=next_time), ctx)

    def subscribe(
        self,
        callback: Callable[[Event], object],
        event_types: type[Event] | Iterable[type[Event]] | None = None,
    ) -> None:
        """Subscribe a listener to scheduler events on the running scheduler."""
        if self._scheduler is None:
            raise BackendUnavailableError("Scheduler not started")
        self._scheduler.subscribe(callback, event_types)

    async def cancel_scheduled_execution(self, job_name: str) -> None:
        if self.dry_run:
            logger.info("dry_run_cancel", job=job_name, backend="local_apscheduler")
            return

        if self._scheduler is None:
            raise BackendUnavailableError("Scheduler not started")

        try:
            schedules = await _job_schedules(self._scheduler, job_name)
            if not schedules:
                raise JobNotFoundError(f"Job {job_name} not found")
            for sched in schedules:
                await self._scheduler.remove_schedule(sched.id)
            logger.info("local_job_cancelled", job=job_name)
        except (JobNotFoundError, BackendUnavailableError):
            raise
        except Exception as e:
            logger.error(
                "local_cancel_failed",
                job=job_name,
                error=str(e),
                exc_info=True,
            )
            raise CancellationFailedError(f"Failed to cancel {job_name}: {e}") from e

    def get_backend_name(self) -> str:
        return "local_apscheduler"

    async def __aenter__(self) -> LocalSchedulerBackend:
        self._scheduler = build_scheduler()
        await self._scheduler.__aenter__()
        await self._scheduler.start_in_background()
        logger.info("local_scheduler_started")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if self._scheduler is not None:
            await self._scheduler.__aexit__(exc_type, exc_val, exc_tb)
            self._scheduler = None
            self._configured_tasks.clear()
        logger.info("local_scheduler_shutdown")
        return False
