"""Unit tests for scheduler CLI rendering helpers and the smoke command."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer
from odds_cli.commands.scheduler import _print_scheduled_jobs, run_once, smoke, start_local
from odds_lambda.scheduling.backends.base import JobStatus, ScheduledJob
from rich.console import Console
from typer.testing import CliRunner, Result

runner = CliRunner()


def _render(jobs: list[ScheduledJob]) -> str:
    console = Console(record=True, width=200)
    _print_scheduled_jobs(console, jobs)
    return console.export_text()


class TestPrintScheduledJobs:
    """The Schedule column appears only when a job carries a raw expression."""

    def test_schedule_column_shown_when_expression_present(self) -> None:
        jobs = [
            ScheduledJob(
                job_name="fetch-odds-epl",
                next_run_time=datetime(2026, 6, 1, 14, 0, tzinfo=UTC),
                status=JobStatus.SCHEDULED,
                schedule_expression="cron(0 14 1 6 ? 2026)",
            )
        ]
        out = _render(jobs)
        assert "Schedule" in out
        assert "cron(0 14 1 6 ? 2026)" in out

    def test_schedule_column_hidden_when_no_expression(self) -> None:
        jobs = [
            ScheduledJob(
                job_name="agent-run",
                next_run_time=datetime(2026, 6, 1, 14, 0, tzinfo=UTC),
                status=JobStatus.SCHEDULED,
            )
        ]
        out = _render(jobs)
        assert "Schedule" not in out

    def test_empty_jobs_message(self) -> None:
        out = _render([])
        assert "No jobs currently scheduled" in out


def _settings(
    bootstrap_jobs: list[str],
    sports: list[str],
    *,
    dry_run: bool = True,
    backend: str = "local",
) -> MagicMock:
    """Build a settings double controlling the job-set derivation inputs."""
    settings = MagicMock()
    settings.scheduler.bootstrap_jobs = bootstrap_jobs
    settings.scheduler.dry_run = dry_run
    settings.scheduler.backend = backend
    settings.data_collection.sports = sports
    return settings


class _JobRecorder:
    """Stand-in for ``get_job_function`` that records runs without touching the DB.

    Returns an async job that appends ``(base_name, ctx.sport)`` on execution and
    raises for any base name in ``fail_bases`` (to exercise failure exit codes).
    """

    def __init__(self, fail_bases: set[str] | None = None) -> None:
        self.fail_bases = fail_bases or set()
        self.ran: list[tuple[str, str | None]] = []

    def __call__(self, base_name: str):
        recorder = self

        async def _job(ctx) -> None:
            recorder.ran.append((base_name, ctx.sport))
            if base_name in recorder.fail_bases:
                raise RuntimeError(f"{base_name} boom")

        return _job

    @property
    def ran_bases(self) -> set[str]:
        return {base for base, _ in self.ran}


def _invoke_smoke(args: list[str], settings: MagicMock, recorder: _JobRecorder):
    """Invoke the smoke command in isolation with patched settings and job runner."""
    test_app = typer.Typer()
    test_app.command()(smoke)
    with (
        patch("odds_cli.commands.scheduler.get_settings", return_value=settings),
        patch("odds_lambda.scheduling.jobs.get_job_function", new=recorder),
    ):
        return runner.invoke(test_app, args)


class TestSmokeCommand:
    """Behaviour of ``odds scheduler smoke`` job selection and exit codes."""

    def test_default_run_skips_agent_run(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "agent-run"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke([], settings, recorder)

        assert result.exit_code == 0
        assert "fetch-betfair-exchange" in recorder.ran_bases
        assert "agent-run" not in recorder.ran_bases
        assert "SKIP" in result.output

    def test_include_agent_runs_agent(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "agent-run"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke(["--include-agent"], settings, recorder)

        assert result.exit_code == 0
        assert "agent-run" in recorder.ran_bases

    def test_run_candidates_needs_its_own_flag(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "run-candidates"], ["soccer_epl"])

        with_agent = _JobRecorder()
        _invoke_smoke(["--include-agent"], settings, with_agent)
        with_candidates = _JobRecorder()
        _invoke_smoke(["--include-candidates"], settings, with_candidates)

        assert "run-candidates" not in with_agent.ran_bases
        assert "run-candidates" in with_candidates.ran_bases

    def test_default_run_skips_jobs_that_spend_api_quota(self) -> None:
        settings = _settings(
            ["fetch-betfair-exchange", "fetch-odds", "fetch-scores"], ["soccer_epl"]
        )
        recorder = _JobRecorder()
        result = _invoke_smoke([], settings, recorder)

        assert result.exit_code == 0
        assert recorder.ran_bases == {"fetch-betfair-exchange"}
        assert "--include-paid-api" in result.output

    def test_include_paid_api_runs_quota_spending_jobs(self) -> None:
        settings = _settings(
            ["fetch-betfair-exchange", "fetch-odds", "fetch-scores"], ["soccer_epl"]
        )
        recorder = _JobRecorder()
        result = _invoke_smoke(["--include-paid-api"], settings, recorder)

        assert result.exit_code == 0
        assert recorder.ran_bases == {"fetch-betfair-exchange", "fetch-odds", "fetch-scores"}

    def test_only_by_base_name_matches_all_compounds(self) -> None:
        settings = _settings(
            ["fetch-betfair-exchange", "fetch-scores"], ["soccer_epl", "baseball_mlb"]
        )
        recorder = _JobRecorder()
        result = _invoke_smoke(["--only", "fetch-betfair-exchange"], settings, recorder)

        assert result.exit_code == 0
        # Jobs run in sorted compound-name order: -epl before -mlb.
        assert recorder.ran == [
            ("fetch-betfair-exchange", "soccer_epl"),
            ("fetch-betfair-exchange", "baseball_mlb"),
        ]

    def test_only_by_compound_name_matches_single(self) -> None:
        settings = _settings(
            ["fetch-betfair-exchange", "fetch-scores"], ["soccer_epl", "baseball_mlb"]
        )
        recorder = _JobRecorder()
        result = _invoke_smoke(["--only", "fetch-betfair-exchange-epl"], settings, recorder)

        assert result.exit_code == 0
        assert recorder.ran == [("fetch-betfair-exchange", "soccer_epl")]

    def test_exclude_removes_job(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "fetch-scores"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke(["--exclude", "fetch-scores"], settings, recorder)

        assert result.exit_code == 0
        assert "fetch-betfair-exchange" in recorder.ran_bases
        assert "fetch-scores" not in recorder.ran_bases

    def test_unknown_only_token_errors(self) -> None:
        settings = _settings(["fetch-betfair-exchange"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke(["--only", "no-such-job"], settings, recorder)

        assert result.exit_code != 0
        assert "Unknown job" in result.output
        assert recorder.ran == []

    def test_unknown_exclude_token_errors(self) -> None:
        settings = _settings(["fetch-betfair-exchange"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke(["--exclude", "no-such-job"], settings, recorder)

        assert result.exit_code != 0
        assert "Unknown job" in result.output
        assert recorder.ran == []

    def test_failing_job_yields_nonzero_exit(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "fetch-espn-games"], ["soccer_epl"])
        recorder = _JobRecorder(fail_bases={"fetch-espn-games"})
        result = _invoke_smoke([], settings, recorder)

        assert result.exit_code == 1
        assert "FAIL" in result.output

    def test_exit_code_counts_failures(self) -> None:
        settings = _settings(["fetch-betfair-exchange"], ["soccer_epl", "baseball_mlb"])
        recorder = _JobRecorder(fail_bases={"fetch-betfair-exchange"})
        result = _invoke_smoke([], settings, recorder)

        # Both per-sport expansions fail -> exit code equals the failure count.
        assert result.exit_code == 2

    def test_clean_run_exits_zero(self) -> None:
        settings = _settings(["fetch-betfair-exchange", "fetch-espn-games"], ["soccer_epl"])
        recorder = _JobRecorder()
        result = _invoke_smoke([], settings, recorder)

        assert result.exit_code == 0
        assert recorder.ran_bases == {"fetch-betfair-exchange", "fetch-espn-games"}

    def test_reports_the_duration_of_each_job_that_ran(self) -> None:
        settings = _settings(["agent-run", "fetch-espn-games", "check-health"], ["soccer_epl"])
        recorder = _JobRecorder(fail_bases={"fetch-espn-games"})
        # Each run reads the clock at its start and end: check-health first, then the failure.
        with patch(
            "odds_cli.commands.scheduler.perf_counter", side_effect=[10.0, 11.5, 20.0, 82.0]
        ):
            result = _invoke_smoke([], settings, recorder)

        rows = {
            cells[0]: cells[1:3]
            for line in result.output.splitlines()
            if len(cells := [cell.strip() for cell in line.strip("│").split("│")]) == 4
        }
        assert rows["check-health"] == ["PASS", "1.5s"]
        assert rows["fetch-espn-games-epl"] == ["FAIL", "62.0s"]
        assert rows["agent-run-epl"] == ["SKIP", ""]


class TestRunOnceCommand:
    """``odds scheduler run-once`` requires a sport for per-sport jobs."""

    @staticmethod
    def _invoke(job: str, recorder: _JobRecorder):
        test_app = typer.Typer()
        test_app.command()(run_once)
        with (
            patch("odds_cli.commands.scheduler.get_settings", return_value=_settings([], [])),
            patch("odds_lambda.scheduling.jobs.get_job_function", new=recorder),
        ):
            return runner.invoke(test_app, [job])

    def test_per_sport_job_without_sport_fails(self) -> None:
        recorder = _JobRecorder()
        result = self._invoke("fetch-odds", recorder)

        assert result.exit_code == 1
        assert "per-sport job" in result.output
        assert recorder.ran == []

    def test_per_sport_job_with_suffix_runs_for_that_sport(self) -> None:
        recorder = _JobRecorder()
        result = self._invoke("fetch-odds-epl", recorder)

        assert result.exit_code == 0
        assert recorder.ran == [("fetch-odds", "soccer_epl")]

    def test_global_job_runs_without_sport(self) -> None:
        recorder = _JobRecorder()
        result = self._invoke("update-status", recorder)

        assert result.exit_code == 0
        assert recorder.ran == [("update-status", None)]


def _invoke_start() -> Result:
    test_app = typer.Typer()
    test_app.command()(start_local)
    with patch("odds_cli.commands.scheduler.get_settings", return_value=_settings([], [])):
        return runner.invoke(test_app, [])


class TestStartPinsTheCandidateRunner:
    def test_start_imports_the_run_candidates_job_before_the_scheduler(
        self, registry: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import odds_lambda.jobs

        monkeypatch.delitem(sys.modules, "odds_lambda.jobs.run_candidates")
        monkeypatch.delattr(odds_lambda.jobs, "run_candidates")
        # An unimportable backend stops start right after the pin.
        monkeypatch.setitem(sys.modules, "odds_lambda.scheduling.backends.local", None)

        result = _invoke_start()

        assert result.exit_code == 1
        assert "Failed to import local backend" in result.output
        assert "odds_lambda.jobs.run_candidates" in sys.modules


class TestInvalidCandidateRegistry:
    """``start`` and ``smoke`` refuse a candidate registry that cannot be read."""

    @pytest.fixture(autouse=True)
    def broken_registry(self, registry: Path) -> None:
        (registry / "broken.yaml").write_text("name: [")

    def test_start_exits_before_starting_the_scheduler(self) -> None:
        backend = MagicMock()
        with patch("odds_lambda.scheduling.backends.local.LocalSchedulerBackend", backend):
            result = _invoke_start()

        assert result.exit_code == 1
        assert "invalid candidate registry" in result.output
        backend.assert_not_called()

    def test_smoke_fails_without_running_a_job(self) -> None:
        recorder = _JobRecorder()
        result = _invoke_smoke([], _settings(["fetch-betfair-exchange"], ["soccer_epl"]), recorder)

        assert result.exit_code == 1
        assert "invalid candidate registry" in result.output
        assert recorder.ran == []
