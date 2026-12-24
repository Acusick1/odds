"""The committed schedule profiles, loaded through ``uv`` as the hosts load them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from odds_core.config import Settings
from odds_core.job_specs import default_bootstrap_jobs
from odds_lambda.scheduling.jobs import expected_compound_job_names, is_job_enabled

REPO_ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = "schedules/production.env"
AWS = f"{PRODUCTION} schedules/aws.env"

# The only settings a profile may hold. All are safe to publish.
SCHEDULE_SETTINGS = {"SPORTS", "SCHEDULER_BOOTSTRAP_JOBS", "BETFAIR_ENABLED"}

FOOTBALL = {"epl", "championship", "laliga", "seriea", "bundesliga", "ligue1"}
EVERY_LEAGUE = FOOTBALL | {"mlb", "nba"}

COLLECTION_JOBS = (
    {f"fetch-betfair-exchange-{league}" for league in EVERY_LEAGUE}
    | {f"fetch-espn-games-{league}" for league in FOOTBALL | {"nba"}}
    | {f"fetch-odds-{league}" for league in ("epl", "nba")}
    | {f"fetch-polymarket-odds-{league}" for league in ("epl", "nba")}
    | {
        "fetch-scores-epl",
        "fetch-injuries-nba",
        "fetch-mlb-probables-mlb",
        "fetch-mlb-results",
        "update-status",
        "check-health",
    }
)
PRODUCTION_ONLY_JOBS = (
    {f"fetch-oddsportal-{league}" for league in EVERY_LEAGUE}
    | {f"fetch-oddsportal-results-{league}" for league in FOOTBALL}
    | {f"run-candidates-{league}" for league in EVERY_LEAGUE}
    | {"backup-database"}
)


def uv_environment(env_files: str, **exported: str) -> dict[str, str]:
    """The environment ``uv run`` gives a command when ``UV_ENV_FILE`` names the files."""
    output = subprocess.run(
        ["uv", "run", "--no-project", "env", "-0"],
        cwd=REPO_ROOT,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "UV_ENV_FILE": env_files,
            **exported,
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    return dict(entry.split("=", 1) for entry in output.split("\0") if entry)


def load_settings(env_files: str, **exported: str) -> Settings:
    profile = uv_environment(env_files, **exported)
    host = {
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
        "BETFAIR_USERNAME": "user",
        "BETFAIR_PASSWORD": "password",
        "BETFAIR_APP_KEY": "key",
    }
    with patch.dict(os.environ, host | profile, clear=True):
        return Settings(_env_file=None)


def job_names(settings: Settings) -> set[str]:
    return expected_compound_job_names(
        settings.scheduler.bootstrap_jobs, settings.data_collection.sports
    )


class TestScheduleProfile:
    def test_production_schedules_every_job(self) -> None:
        assert job_names(load_settings(PRODUCTION)) == COLLECTION_JOBS | PRODUCTION_ONLY_JOBS

    def test_production_lists_every_job_bootstrapped_by_default(self) -> None:
        jobs = load_settings(PRODUCTION).scheduler.bootstrap_jobs

        assert sorted(jobs) == sorted(default_bootstrap_jobs())

    def test_aws_leaves_out_candidates_backup_and_oddsportal(self) -> None:
        assert job_names(load_settings(AWS)) == COLLECTION_JOBS

    def test_aws_starts_the_health_check_after_every_job_it_checks(self) -> None:
        assert load_settings(AWS).scheduler.bootstrap_jobs[-1] == "check-health"

    @pytest.mark.parametrize("env_files", [PRODUCTION, AWS])
    def test_no_scheduled_job_is_switched_off_by_a_setting(self, env_files: str) -> None:
        settings = load_settings(env_files)

        assert [
            job for job in settings.scheduler.bootstrap_jobs if not is_job_enabled(job, settings)
        ] == []

    def test_an_exported_variable_overrides_the_profile(self) -> None:
        settings = load_settings(PRODUCTION, SPORTS='["soccer_epl"]')

        assert settings.data_collection.sports == ["soccer_epl"]

    @pytest.mark.parametrize(
        "path", sorted((REPO_ROOT / "schedules").iterdir()), ids=lambda p: p.name
    )
    def test_a_profile_holds_only_schedule_settings(self, path: Path) -> None:
        lines = path.read_text().splitlines()
        settings = {line.split("=", 1)[0] for line in lines if line and not line.startswith("#")}

        assert settings
        assert settings <= SCHEDULE_SETTINGS
