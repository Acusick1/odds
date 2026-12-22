"""The nightly off-host backup job: retention, upload, and failure reporting (#734)."""

from __future__ import annotations

import asyncio
import stat
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from odds_core import disk
from odds_core.config import AlertConfig, BackupConfig
from odds_lambda.health_monitor import HealthMonitor
from odds_lambda.jobs import backup_database
from odds_lambda.jobs.backup_database import NightlyDump, parse_nightly, select_kept
from odds_lambda.scheduling.jobs import JobContext, get_job_cron

START = datetime(2026, 11, 1, 5, 0, tzinfo=UTC)

# Stands in for scripts/backup-prod-db.sh: writes a dump named as the real script does.
FAKE_BACKUP_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
target="$ODDS_BACKUP_DIR/odds-$1-$FAKE_STAMP.dump"
echo dump >"$target"
echo "wrote $target" >&2
echo "$target"
"""

# Stands in for rclone with a local directory as the remote.
FAKE_RCLONE = """#!/usr/bin/env bash
set -euo pipefail
case "$1" in
    copyto)
        [[ -z "${FAKE_RCLONE_FAIL:-}" && ! "$2" =~ ${FAKE_RCLONE_FAIL_MATCH:-^$} ]] || { echo "upload refused" >&2; exit 1; }
        mkdir -p "$(dirname "$3")"; cp "$2" "$3" ;;
    lsf) [[ -d "$3" ]] || { echo "directory not found" >&2; exit 3; }; ls -p "$3" | grep -v /$ || true ;;
    deletefile) rm "$2" ;;
    *) exit 2 ;;
esac
"""


def _nightly(taken_at: datetime) -> NightlyDump:
    return NightlyDump(name=f"odds-nightly-{taken_at:%Y%m%dT%H%MZ}.dump", taken_at=taken_at)


def _executable(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestParseNightly:
    def test_reads_the_timestamp_of_a_nightly_dump(self) -> None:
        dump = parse_nightly("odds-nightly-20261101T0500Z.dump")

        assert dump == NightlyDump("odds-nightly-20261101T0500Z.dump", START)

    @pytest.mark.parametrize(
        "name",
        [
            "odds-pre-deploy-abc1234-20261101T0500Z.dump",
            "odds-nightly-20261101T0500Z.dump.partial",
            "odds-pre-712-20261029T1030Z.dump",
        ],
    )
    def test_ignores_every_other_file(self, name: str) -> None:
        assert parse_nightly(name) is None


class TestSelectKept:
    def test_keeps_the_newest_dump_of_each_recent_day(self) -> None:
        dumps = [_nightly(START - timedelta(days=n)) for n in range(20)]

        kept = select_kept(dumps, daily=14, weekly=0)

        assert kept == {d.name for d in dumps[:14]}

    def test_keeps_one_dump_per_day(self) -> None:
        early = _nightly(START)
        late = _nightly(START + timedelta(hours=3))

        assert select_kept([early, late], daily=14, weekly=8) == {late.name}

    def test_keeps_the_newest_dump_of_each_recent_week(self) -> None:
        dumps = [_nightly(START - timedelta(days=n)) for n in range(90)]

        kept = select_kept(dumps, daily=14, weekly=8)

        weekly = {d.name for d in dumps[14:] if d.name in kept}
        weeks = {d.taken_at.isocalendar()[:2] for d in dumps if d.name in kept}
        assert len(kept) == 14 + len(weekly)
        assert len(weeks) == 8
        # 2026-11-01 is a Sunday, so the newest dump of each earlier week is a Sunday too.
        assert all(d.taken_at.weekday() == 6 for d in dumps[14:] if d.name in weekly)

    def test_counts_only_days_that_have_a_dump(self) -> None:
        dumps = [_nightly(START - timedelta(days=30 + n)) for n in range(20)]

        kept = select_kept(dumps, daily=14, weekly=0)

        assert kept == {d.name for d in dumps[:14]}


@pytest.fixture
def alerts() -> Iterator[SimpleNamespace]:
    with (
        patch("odds_core.alerts.send_job_failure", new_callable=AsyncMock) as failure,
        patch("odds_core.alerts.record_to_alert_history", new_callable=AsyncMock) as record,
    ):
        yield SimpleNamespace(failure=failure, record=record)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A repo with a fake backup script, a fake rclone on PATH, and local and remote dirs."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    _executable(root / "scripts" / "backup-prod-db.sh", FAKE_BACKUP_SCRIPT)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(bin_dir / "rclone", FAKE_RCLONE)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")
    monkeypatch.setenv("FAKE_STAMP", f"{START:%Y%m%dT%H%MZ}")
    local = tmp_path / "backups"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    settings = SimpleNamespace(
        project_root=root,
        backup=BackupConfig(remote=str(remote), dir=local),
        scheduler=SimpleNamespace(dry_run=False),
        alerts=AlertConfig(),
    )
    monkeypatch.setattr(backup_database, "get_settings", lambda: settings)
    monkeypatch.setattr(backup_database, "_now", lambda: START)
    monkeypatch.setattr(disk, "free_bytes", lambda path: 500 * disk.GB)
    return SimpleNamespace(local=local, remote=remote, settings=settings)


def _labelled(taken_at: datetime, label: str = "pre-deploy-abc1234") -> str:
    return f"odds-{label}-{taken_at:%Y%m%dT%H%MZ}.dump"


def _files(path: Path) -> set[str]:
    return {p.name for p in path.iterdir()}


class TestBackupJob:
    def test_runs_nightly_from_cron(self) -> None:
        assert get_job_cron("backup-database") is not None

    async def test_uploads_the_dump_and_records_a_heartbeat(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        await backup_database.main(JobContext())

        dump = f"odds-nightly-{START:%Y%m%dT%H%MZ}.dump"
        assert _files(host.local) == {dump}
        assert _files(host.remote) == {dump}
        assert [c.kwargs["alert_type"] for c in alerts.record.call_args_list] == [
            "heartbeat:backup-database"
        ]
        alerts.failure.assert_not_called()

    async def test_remote_and_local_nightly_retention_apply_independently(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        old = [_nightly(START - timedelta(days=n)).name for n in range(1, 20)]
        for directory in (host.local, host.remote):
            for name in old:
                (directory / name).write_text("old")
        host.settings.backup = BackupConfig(
            remote=str(host.remote),
            dir=host.local,
            keep_daily=3,
            keep_weekly=0,
            keep_local_nightly=2,
        )

        await backup_database.main(JobContext())

        assert _files(host.remote) == {_nightly(START).name, *old[:2]}
        assert _files(host.local) == {_nightly(START).name, old[0]}

    async def test_keeps_a_local_nightly_dump_the_remote_lacks(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        stranded = _nightly(START - timedelta(days=5)).name
        (host.local / stranded).write_text("old")

        await backup_database.main(JobContext())

        assert stranded in _files(host.local)

    async def test_uploads_labelled_dumps_once_under_the_prefix(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        fresh = _labelled(START - timedelta(days=1))
        (host.local / fresh).write_text("x")

        await backup_database.main(JobContext())
        assert _files(host.remote / "manual") == {fresh}
        (host.remote / "manual" / fresh).write_text("marker")
        await backup_database.main(JobContext())

        assert (host.remote / "manual" / fresh).read_text() == "marker"
        assert fresh in _files(host.local)

    async def test_deletes_a_labelled_dump_locally_only_when_old_and_on_the_remote(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = _labelled(START - timedelta(days=8), "pre-712")
        fresh = _labelled(START - timedelta(days=6), "pre-713")
        for name in (old, fresh):
            (host.local / name).write_text("x")
        monkeypatch.setenv("FAKE_RCLONE_FAIL_MATCH", old)

        with pytest.raises(RuntimeError, match="upload refused"):
            await backup_database.main(JobContext())
        assert old in _files(host.local)

        monkeypatch.delenv("FAKE_RCLONE_FAIL_MATCH")
        await backup_database.main(JobContext())

        assert _files(host.local) == {_nightly(START).name, fresh}
        assert _files(host.remote / "manual") == {old, fresh}

    async def test_deletes_remote_labelled_dumps_past_their_age(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        stale = _labelled(START - timedelta(days=91))
        kept = _labelled(START - timedelta(days=89))
        (host.remote / "manual").mkdir()
        for name in (stale, kept):
            (host.remote / "manual" / name).write_text("x")

        await backup_database.main(JobContext())

        assert _files(host.remote / "manual") == {kept}

    async def test_leaves_files_that_are_not_dumps(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        others = {
            "odds-20260101T0000Z-pre-5.dump",
            "backup.log",
            ".env.bak",
            f"{_nightly(START - timedelta(days=30)).name}.partial",
            f"{_labelled(START - timedelta(days=30))}.partial",
        }
        for name in others:
            (host.local / name).write_text("x")

        await backup_database.main(JobContext())

        assert others <= _files(host.local)
        assert _files(host.remote) == {_nightly(START).name}

    async def test_failed_labelled_upload_keeps_the_file_and_alerts(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = _labelled(START - timedelta(days=30))
        (host.local / old).write_text("x")
        monkeypatch.setenv("FAKE_RCLONE_FAIL_MATCH", "pre-deploy")

        with pytest.raises(RuntimeError, match="upload refused"):
            await backup_database.main(JobContext())

        assert old in _files(host.local)
        alerts.failure.assert_awaited_once()
        alerts.record.assert_not_called()

    async def test_low_free_space_aborts_before_the_dump(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (host.local / _nightly(START - timedelta(days=1)).name).write_bytes(b"x" * 1000)
        host.settings.backup = BackupConfig(
            remote=str(host.remote), dir=host.local, free_space_floor_gb=5
        )
        monkeypatch.setattr(disk, "free_bytes", lambda path: 1 * disk.GB)

        with pytest.raises(RuntimeError, match=r"1\.0 GB free, 5\.0 GB needed"):
            await backup_database.main(JobContext())

        assert _files(host.local) == {_nightly(START - timedelta(days=1)).name}
        alerts.failure.assert_awaited_once()
        alerts.record.assert_not_called()

    async def test_a_low_watched_path_aborts_the_dump(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        host.settings.alerts = AlertConfig(disk_watch_paths="/mnt/c")
        monkeypatch.setattr(
            disk, "free_bytes", lambda path: 1 * disk.GB if str(path) == "/mnt/c" else 500 * disk.GB
        )

        with pytest.raises(RuntimeError, match="/mnt/c has 1.0 GB free"):
            await backup_database.main(JobContext())

        assert _files(host.local) == set()

    async def test_failed_upload_alerts_and_writes_no_heartbeat(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_RCLONE_FAIL", "1")

        with pytest.raises(RuntimeError, match="upload refused"):
            await backup_database.main(JobContext())

        alerts.failure.assert_awaited_once()
        assert alerts.failure.call_args.args[0] == "backup-database"
        alerts.record.assert_not_called()
        assert _files(host.remote) == set()

    async def test_failed_dump_alerts(
        self, host: SimpleNamespace, alerts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _executable(
            host.settings.project_root / "scripts" / "backup-prod-db.sh",
            "#!/usr/bin/env bash\necho 'pg_dump: connection refused' >&2\nexit 1\n",
        )

        with pytest.raises(RuntimeError, match="connection refused"):
            await backup_database.main(JobContext())

        alerts.failure.assert_awaited_once()
        alerts.record.assert_not_called()

    @pytest.mark.parametrize("trap", ["", "trap '' TERM\n"], ids=["terminated", "killed"])
    async def test_timeout_stops_the_dump_and_its_children(
        self,
        host: SimpleNamespace,
        alerts: SimpleNamespace,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        trap: str,
    ) -> None:
        monkeypatch.setattr(backup_database, "STOP_GRACE", timedelta(seconds=0.5))
        pid_file = tmp_path / "child.pid"
        _executable(
            host.settings.project_root / "scripts" / "backup-prod-db.sh",
            f"#!/usr/bin/env bash\n{trap}sleep 60 &\necho $! >{pid_file}\nwait\n",
        )

        with pytest.raises(TimeoutError):
            async with asyncio.timeout(1):
                await backup_database.main(JobContext())

        stat_file = Path("/proc") / pid_file.read_text().strip() / "stat"
        for _ in range(50):
            if not stat_file.exists() or stat_file.read_text().split()[2] == "Z":
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail("the dump's child process outlived the timeout")

    async def test_does_nothing_until_a_remote_is_configured(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        host.settings.backup = BackupConfig(dir=host.local)

        await backup_database.main(JobContext())

        assert _files(host.local) == set()
        alerts.record.assert_not_called()
        alerts.failure.assert_not_called()

    async def test_dry_run_takes_no_dump(
        self, host: SimpleNamespace, alerts: SimpleNamespace
    ) -> None:
        host.settings.scheduler.dry_run = True

        await backup_database.main(JobContext())

        assert _files(host.local) == set()
        alerts.record.assert_not_called()


class TestBackupScriptFreeSpace:
    def test_refuses_to_dump_when_a_watched_path_is_short_of_space(self, tmp_path: Path) -> None:
        import os
        import shutil
        import subprocess

        repo = Path(__file__).resolve().parents[2]
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _executable(bin_dir / "docker", "#!/usr/bin/env bash\necho dumped\n")
        backups = tmp_path / "backups"
        free_kb = shutil.disk_usage(tmp_path).free // 1024
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "ODDS_BACKUP_DIR": str(backups),
            "DISK_WATCH_PATHS": str(tmp_path),
            "BACKUP_FREE_SPACE_FLOOR_GB": str(free_kb // 1048576 + 100),
        }

        result = subprocess.run(
            [str(repo / "scripts" / "backup-prod-db.sh"), "pre-1"],
            env=env,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "not enough free space" in result.stderr
        assert list(backups.glob("*.dump*")) == []


class TestRemotePath:
    @pytest.mark.parametrize(
        ("remote", "expected"),
        [
            ("r2:odds-backups", "r2:odds-backups/f.dump"),
            ("r2:odds-backups/", "r2:odds-backups/f.dump"),
            ("local:", "local:f.dump"),
        ],
    )
    def test_joins_the_file_name(self, remote: str, expected: str) -> None:
        assert backup_database._remote_path(remote, "f.dump") == expected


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
