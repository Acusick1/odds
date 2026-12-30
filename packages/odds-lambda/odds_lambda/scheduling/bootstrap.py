"""Install one job's schedule when the local scheduler starts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from odds_core.sports import SportKey

from odds_lambda.scheduling.backends.local import LocalSchedulerBackend
from odds_lambda.scheduling.jobs import (
    JobContext,
    get_bootstrap_function,
    get_job_cron,
    make_compound_job_name,
)
from odds_lambda.scheduling.runner import run_chain_job

# Jobs whose run waits for a shared resource, for up to 15 minutes each. Running every league's
# here in turn would hold up the jobs after them. Named here and not in ``JobSpec``, because an
# edit of ``odds_core.job_specs`` changes every registered rule's hash.
_BOOKED_AT_START = frozenset({"fetch-oddsportal"})


class BootstrapAction(StrEnum):
    CRON_APPLIED = "cron_applied"
    PENDING_KEPT = "pending_kept"
    BOOTSTRAPPED = "bootstrapped"
    BOOKED = "booked"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    job_name: str
    action: BootstrapAction
    existing_run: datetime | None
    cron_expr: str | None = None
    error: str | None = None


async def bootstrap_job(
    backend: LocalSchedulerBackend, base_name: str, sport: SportKey | None
) -> BootstrapResult:
    """Install the schedule for a job, per sport when ``sport`` is set, on scheduler start.

    A cron job has its cron re-applied, so an edit to ``JobSpec.cron`` takes
    effect. A self-scheduling job keeps a pending one-off run, which it
    computed itself, untouched: the scheduler is already running, so re-booking
    it could fire the run twice. Without one, any other stored schedule (such
    as a cron left from before the job self-scheduled) is removed and the job's
    bootstrap function runs under the run timeout, or, for a job whose run may wait long, a run
    is booked for now.
    """
    job_name = make_compound_job_name(base_name, sport)
    cron_expr = get_job_cron(base_name)
    existing = await backend.get_job_status(job_name)
    existing_run = existing.next_run_time if existing is not None else None
    try:
        if cron_expr is not None:
            await backend.schedule_cron(job_name, cron_expr)
            return BootstrapResult(
                job_name, BootstrapAction.CRON_APPLIED, existing_run, cron_expr=cron_expr
            )
        one_off_run = await backend.get_one_off_run(job_name)
        if one_off_run is not None:
            return BootstrapResult(job_name, BootstrapAction.PENDING_KEPT, one_off_run)
        if existing is not None:
            await backend.cancel_scheduled_execution(job_name)
        if base_name in _BOOKED_AT_START:
            await backend.schedule_next_execution(job_name, datetime.now(UTC))
            return BootstrapResult(job_name, BootstrapAction.BOOKED, existing_run)
        bootstrap = get_bootstrap_function(base_name)
        await run_chain_job(backend, job_name, lambda: bootstrap(JobContext(sport=sport)))
        return BootstrapResult(job_name, BootstrapAction.BOOTSTRAPPED, existing_run)
    except Exception as e:
        return BootstrapResult(
            job_name, BootstrapAction.FAILED, existing_run, cron_expr=cron_expr, error=str(e)
        )
