"""Print the compound names of the scheduled jobs that run on a fixed cron, one per line."""

from __future__ import annotations

from odds_core.config import get_settings
from odds_lambda.scheduling.jobs import (
    expected_compound_job_names,
    get_job_cron,
    resolve_job_name,
)


def main() -> None:
    settings = get_settings()
    names = expected_compound_job_names(
        settings.scheduler.bootstrap_jobs, settings.data_collection.sports
    )
    for name in sorted(names):
        base_name, _ = resolve_job_name(name)
        if get_job_cron(base_name) is not None:
            print(name)


if __name__ == "__main__":
    main()
