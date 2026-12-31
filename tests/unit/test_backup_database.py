"""The nightly pgBackRest job: which backup it takes, and how it reports failure."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from odds_core.config import AlertConfig
from odds_core.job_specs import JOB_SPECS
from odds_lambda.health_monitor import HealthMonitor
from odds_lambda.jobs import backup_database
from odds_lambda.jobs.backup_database import Backup, BackupType, next_type, parse_backups
from odds_lambda.scheduling.jobs import JobContext, get_job_cron

NOW = datetime.now(UTC)

# Stands in for `docker compose exec ... timeout N pgbackrest ...` over a JSON repository.
FAKE_DOCKER = """#!/usr/bin/env python3
import json, os, pathlib, sys, time
args = sys.argv[1:]
repo = pathlib.Path(os.environ["FAKE_REPO"])
backups = json.loads(repo.read_text())
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(" ".join(args) + "\\n")
if args[-1] == "info":
    unreadable = os.environ.get("FAKE_UNREADABLE")
    status = {"code": 99, "message": "other"} if unreadable else {"code": 0, "message": "ok"}
    repo_status = {"code": 99, "message": "HostConnectError"} if unreadable else status
    print(json.dumps([{
        "name": "odds", "backup": [] if unreadable else backups,
        "status": status, "repo": [{"status": repo_status}],
    }]))
    sys.exit()
if os.environ.get("FAKE_HANG"):
    time.sleep(60)
if os.environ.get("FAKE_FAIL"):
    sys.exit("ERROR: [050]: unable to acquire lock")
kind = next(a.split("=")[1] for a in args if a.startswith("--type="))
backups.append({
    "label": f"new-{kind}", "type": kind, "error": bool(os.environ.get("FAKE_CORRUPT")),
    "timestamp": {"start": int(time.time()), "stop": int(time.time())},
})
repo.write_text(json.dumps(backups))
"""


def _entry(label: str, kind: str, age: timedelta, *, error: bool = False) -> dict[str, object]:
    started = int((NOW - age).timestamp())
    return {
        "label": label,
        "type": kind,
        "error": error,
        "timestamp": {"start": started, "stop": started + 60},
    }


@pytest.fixture
def alerts() -> Iterator[SimpleNamespace]:
    with (
        patch("odds_core.alerts.send_job_failure", new_callable=AsyncMock) as failure,
        patch("odds_core.alerts.record_to_alert_history", new_callable=AsyncMock) as record,
    ):
        yield SimpleNamespace(failure=failure, record=record)


class Host:
    def __init__(self, root: Path, settings: SimpleNamespace, archiving: AsyncMock) -> None:
        self.root, self.settings, self.archiving = root, settings, archiving

    def store(self, *backups: dict[str, object]) -> None:
        (self.root / "repo.json").write_text(json.dumps(backups))

    def labels(self) -> list[str]:
        return [b["label"] for b in json.loads((self.root / "repo.json").read_text())]

    def calls(self) -> list[str]:
        log = self.root / "calls.log"
        return log.read_text().splitlines() if log.exists() else []


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Host:
    """An archiving server whose `docker` is a fake pgBackRest with an empty repository."""
    docker = tmp_path / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("FAKE_REPO", str(tmp_path / "repo.json"))
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls.log"))
    settings = SimpleNamespace(project_root=tmp_path, scheduler=SimpleNamespace(dry_run=False))
    archiving = AsyncMock(return_value=True)
    monkeypatch.setattr(backup_database, "get_settings", lambda: settings)
    monkeypatch.setattr(backup_database, "archiving_enabled", archiving)
    host = Host(tmp_path, settings, archiving)
    host.store()
    return host


class TestNextType:
    @pytest.mark.parametrize(
        ("days", "expected"),
        [(1, BackupType.INCREMENTAL), (6, BackupType.INCREMENTAL), (7, BackupType.FULL)],
    )
    def test_a_full_is_due_seven_days_after_the_last(self, days: int, expected: BackupType) -> None:
        # Started a minute later in the night than this run.
        started = NOW.replace(hour=5, minute=1) - timedelta(days=days)

        assert next_type([Backup("a", True, started)], NOW.date()) is expected

    def test_an_incremental_does_not_put_off_the_next_full(self) -> None:
        backups = [
            Backup("a", True, NOW - timedelta(days=8)),
            Backup("b", False, NOW - timedelta(days=1)),
        ]

        assert next_type(backups, NOW.date()) is BackupType.FULL

    def test_an_empty_repository_gets_a_full(self) -> None:
        assert next_type([], NOW.date()) is BackupType.FULL


class TestParseBackups:
    def test_leaves_out_a_backup_with_invalid_pages(self) -> None:
        good, bad = (
            _entry("a", "full", timedelta(days=2)),
            _entry("b", "full", timedelta(1), error=True),
        )

        assert [
            b.label
            for b in parse_backups(
                json.dumps([{"backup": [good, bad], "status": {"code": 0, "message": "ok"}}])
            )
        ] == ["a"]

    def test_a_repository_without_a_stanza_has_no_backups(self) -> None:
        assert parse_backups("[]") == []


class TestBackupJob:
    def test_runs_nightly_from_cron(self) -> None:
        assert get_job_cron("backup-database") is not None

    def test_the_container_stops_a_backup_before_the_job_times_out(self) -> None:
        timeout = JOB_SPECS["backup-database"].timeout

        assert timeout is not None
        assert backup_database.BACKUP_TIMEOUT < timeout

    async def test_takes_an_incremental_and_records_a_heartbeat(
        self, host: Host, alerts: SimpleNamespace
    ) -> None:
        host.store(_entry("old", "full", timedelta(days=1)))

        await backup_database.main(JobContext())

        assert host.labels() == ["old", "new-incr"]
        assert [c.kwargs["alert_type"] for c in alerts.record.call_args_list] == [
            "heartbeat:backup-database"
        ]
        alerts.failure.assert_not_called()

    async def test_takes_a_full_when_the_last_is_a_week_old(
        self, host: Host, alerts: SimpleNamespace
    ) -> None:
        host.store(_entry("old", "full", timedelta(days=7)))

        await backup_database.main(JobContext())

        assert host.labels() == ["old", "new-full"]

    async def test_a_failed_backup_alerts_and_writes_no_heartbeat(
        self, host: Host, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FAIL", "1")

        with pytest.raises(RuntimeError, match="unable to acquire lock"):
            await backup_database.main(JobContext())

        alerts.failure.assert_awaited_once()
        assert alerts.failure.call_args.args[0] == "backup-database"
        alerts.record.assert_not_called()

    async def test_a_backup_with_invalid_pages_alerts(
        self, host: Host, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CORRUPT", "1")

        with pytest.raises(RuntimeError, match="invalid page checksums"):
            await backup_database.main(JobContext())

        alerts.record.assert_not_called()

    async def test_an_unreadable_repository_is_an_error_not_an_empty_one(
        self, host: Host, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_UNREADABLE", "1")

        with pytest.raises(RuntimeError, match="HostConnectError"):
            await backup_database.main(JobContext())

        assert not any(call.endswith(" backup") for call in host.calls())
        alerts.failure.assert_awaited_once()

    async def test_cancelling_the_job_ends_its_command(
        self, host: Host, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HANG", "1")

        with pytest.raises(TimeoutError):
            async with asyncio.timeout(2):
                await backup_database.main(JobContext())

        assert host.labels() == []
        alerts.record.assert_not_called()

    async def test_a_server_that_does_not_archive_is_left_alone(
        self, host: Host, alerts: SimpleNamespace
    ) -> None:
        host.archiving.return_value = False

        await backup_database.main(JobContext())

        assert host.calls() == []
        alerts.record.assert_not_called()

    async def test_dry_run_takes_no_backup(self, host: Host, alerts: SimpleNamespace) -> None:
        host.settings.scheduler.dry_run = True

        await backup_database.main(JobContext())

        assert host.calls() == []
        alerts.record.assert_not_called()


class TestStaleBackup:
    async def test_health_check_reports_no_backup_in_the_last_day(self) -> None:
        beats = {"backup-database": datetime.now(UTC) - timedelta(hours=27)}
        settings = SimpleNamespace(
            alerts=AlertConfig(heartbeat_expectations={"backup-database": 26})
        )
        monitor = HealthMonitor(AsyncMock(), settings)  # type: ignore[arg-type]

        with (
            patch("odds_lambda.health_monitor.last_heartbeats", AsyncMock(return_value=beats)),
            patch.object(monitor, "_send_alert", new_callable=AsyncMock) as send,
        ):
            issues = await monitor.check_job_heartbeats()

        assert len(issues) == 1
        assert "backup-database" in issues[0]
        assert send.call_args.kwargs["alert_type"] == "missing_heartbeat:backup-database"

    def test_default_expectation_covers_one_nightly_run(self) -> None:
        assert 24 < AlertConfig().heartbeat_expectations["backup-database"] <= 26
