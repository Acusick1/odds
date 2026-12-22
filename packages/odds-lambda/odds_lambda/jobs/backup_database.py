"""Nightly backup of the production database, copied off the host with rclone (#734).

``scripts/backup-prod-db.sh nightly`` takes and checks the dump; this job uploads it to
``settings.backup.remote``, copies the labelled dumps (``pre-deploy-*`` and hand-run labels) to
a separate remote prefix, and prunes both classes on the remote and on the host. A file on the
host is deleted only when the remote listing shows its copy. Files that are not dumps are never
touched.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import structlog
from odds_core import disk
from odds_core.alerts import job_alert_context
from odds_core.config import AlertConfig, BackupConfig, get_settings

from odds_lambda.scheduling.jobs import JobContext

logger = structlog.get_logger()

JOB_NAME = "backup-database"
LABEL = "nightly"

# How long a cancelled command gets to exit on SIGTERM before it is killed.
STOP_GRACE = timedelta(seconds=10)

_DUMP_NAME = re.compile(r"^odds-(?P<label>.+)-(?P<stamp>\d{8}T\d{4}Z)\.dump$")

# rclone's exit code for a directory that does not exist, e.g. a prefix nothing was copied to.
_RCLONE_DIR_NOT_FOUND = 3


@dataclass(frozen=True)
class NightlyDump:
    name: str
    taken_at: datetime


@dataclass(frozen=True)
class LabelledDump:
    name: str
    label: str
    taken_at: datetime


class CommandFailed(RuntimeError):
    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


class InsufficientSpace(RuntimeError):
    """Not enough free space to take a dump safely."""


def _now() -> datetime:
    return datetime.now(UTC)


def _parse(name: str) -> tuple[str, datetime] | None:
    match = _DUMP_NAME.match(name)
    if match is None:
        return None
    taken_at = datetime.strptime(match.group("stamp"), "%Y%m%dT%H%MZ").replace(tzinfo=UTC)
    return match.group("label"), taken_at


def parse_nightly(name: str) -> NightlyDump | None:
    """The nightly dump a file name denotes, or ``None`` for any other file."""
    parsed = _parse(name)
    if parsed is None or parsed[0] != LABEL:
        return None
    return NightlyDump(name=name, taken_at=parsed[1])


def parse_labelled(name: str) -> LabelledDump | None:
    """The labelled dump a file name denotes, or ``None`` for nightly dumps and other files."""
    parsed = _parse(name)
    if parsed is None or parsed[0] == LABEL:
        return None
    return LabelledDump(name=name, label=parsed[0], taken_at=parsed[1])


def select_kept(dumps: Iterable[NightlyDump], *, daily: int, weekly: int) -> set[str]:
    """Names of the dumps the retention keeps: the newest dump of each of the ``daily`` most
    recent UTC days that have one, and of each of the ``weekly`` most recent ISO weeks.

    Periods are counted among those holding a dump, so a run of failed nights never prunes the
    last good dumps.
    """
    newest_first = sorted(dumps, key=lambda d: d.taken_at, reverse=True)
    kept: set[str] = set()
    for limit, period in (
        (daily, lambda d: d.taken_at.date()),
        (weekly, lambda d: d.taken_at.isocalendar()[:2]),
    ):
        seen: set[object] = set()
        for dump in newest_first:
            key = period(dump)
            if key in seen:
                continue
            if len(seen) == limit:
                break
            seen.add(key)
            kept.add(dump.name)
    return kept


def _nightly(names: Iterable[str]) -> list[NightlyDump]:
    return [dump for name in names if (dump := parse_nightly(name)) is not None]


def _labelled(names: Iterable[str]) -> list[LabelledDump]:
    return [dump for name in names if (dump := parse_labelled(name)) is not None]


def _remote_path(remote: str, name: str) -> str:
    return f"{remote}{name}" if remote.endswith(":") else f"{remote.rstrip('/')}/{name}"


async def _run(*args: str, env: dict[str, str] | None = None) -> str:
    """Run a command and return its stdout; raise with its stderr when it fails."""
    process = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        # The scheduler's run timeout cancels the job; stop the dump or upload with it,
        # including the script's pg_dump pipeline.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), STOP_GRACE.total_seconds())
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        raise
    if process.returncode != 0:
        raise CommandFailed(
            f"{Path(args[0]).name} {args[1]} exited {process.returncode}: "
            f"{stderr.decode().strip()[-500:]}",
            process.returncode,
        )
    return stdout.decode()


def required_free_bytes(config: BackupConfig) -> int:
    """Free space a dump needs: a multiple of the newest dump on the host, with a floor."""
    sizes = [
        (path.stat().st_mtime, path.stat().st_size)
        for path in config.dir.iterdir()
        if _parse(path.name) is not None
    ]
    newest = max(sizes)[1] if sizes else 0
    return int(max(config.free_space_factor * newest, config.free_space_floor_gb * disk.GB))


def check_free_space(config: BackupConfig, alerts: AlertConfig) -> None:
    """Raise unless the backup directory and every watched path have room for a dump."""
    config.dir.mkdir(parents=True, exist_ok=True)
    needed = required_free_bytes(config)
    for path in [config.dir, *alerts.disk_watch_path_list]:
        free = disk.free_bytes(path)
        if free < needed:
            raise InsufficientSpace(
                f"not enough free space to dump: {path} has {free / disk.GB:.1f} GB free, "
                f"{needed / disk.GB:.1f} GB needed"
            )


async def take_dump(script: Path, config: BackupConfig) -> Path:
    """Run the backup script and return the dump it wrote."""
    env = {**os.environ, "ODDS_BACKUP_DIR": str(config.dir)}
    stdout = await _run(str(script), LABEL, env=env)
    return Path(stdout.strip().splitlines()[-1])


async def upload(dump: Path, remote: str) -> None:
    await _run("rclone", "copyto", str(dump), _remote_path(remote, dump.name))


async def list_remote(location: str) -> list[str]:
    """File names under ``location``; empty when nothing was ever copied there."""
    try:
        listing = await _run("rclone", "lsf", "--files-only", location)
    except CommandFailed as error:
        if error.returncode == _RCLONE_DIR_NOT_FOUND:
            return []
        raise
    return listing.splitlines()


async def sweep_labelled(dir_: Path, remote: str, prefix: str) -> tuple[list[str], set[str]]:
    """Copy every labelled dump the remote prefix lacks. Returns the names uploaded and the
    names now on the remote."""
    on_remote = set(await list_remote(_remote_path(remote, prefix)))
    uploaded: list[str] = []
    for dump in sorted(_labelled(path.name for path in dir_.iterdir()), key=lambda d: d.taken_at):
        if dump.name in on_remote:
            continue
        await _run(
            "rclone", "copyto", str(dir_ / dump.name), _remote_path(remote, prefix + dump.name)
        )
        uploaded.append(dump.name)
    return uploaded, on_remote | set(uploaded)


async def prune_remote_nightly(remote: str, config: BackupConfig) -> tuple[list[str], set[str]]:
    """Delete nightly dumps beyond the remote retention. Returns the names deleted and the
    nightly names the remote listed before it, which are all on the remote at some point and so
    safe to drop from the host."""
    names = await list_remote(remote)
    dumps = _nightly(names)
    kept = select_kept(dumps, daily=config.keep_daily, weekly=config.keep_weekly)
    pruned = [dump.name for dump in dumps if dump.name not in kept]
    for name in pruned:
        await _run("rclone", "deletefile", _remote_path(remote, name))
    return pruned, {dump.name for dump in dumps}


async def prune_remote_labelled(
    remote: str, config: BackupConfig, on_remote: set[str], now: datetime
) -> list[str]:
    """Delete labelled dumps older than the remote age. Returns the names deleted."""
    cutoff = now - timedelta(days=config.remote_labelled_days)
    pruned = sorted(d.name for d in _labelled(on_remote) if d.taken_at < cutoff)
    for name in pruned:
        await _run("rclone", "deletefile", _remote_path(remote, config.labelled_prefix + name))
    return pruned


def prune_local_nightly(config: BackupConfig, on_remote: set[str]) -> list[str]:
    """Delete nightly dumps beyond the newest ``keep_local_nightly`` that are on the remote."""
    dumps = sorted(
        _nightly(path.name for path in config.dir.iterdir()),
        key=lambda d: d.taken_at,
        reverse=True,
    )
    pruned = [dump.name for dump in dumps[config.keep_local_nightly :] if dump.name in on_remote]
    for name in pruned:
        (config.dir / name).unlink()
    return pruned


def prune_local_labelled(config: BackupConfig, on_remote: set[str], now: datetime) -> list[str]:
    """Delete labelled dumps past the local age that are on the remote."""
    cutoff = now - timedelta(days=config.local_labelled_days)
    dumps = _labelled(path.name for path in config.dir.iterdir())
    pruned = [d.name for d in dumps if d.taken_at < cutoff and d.name in on_remote]
    for name in pruned:
        (config.dir / name).unlink()
    return pruned


async def main(ctx: JobContext) -> None:
    settings = get_settings()
    config = settings.backup
    if config.remote is None:
        logger.warning("backup_remote_not_configured", job=JOB_NAME)
        return
    if settings.scheduler.dry_run:
        logger.info("backup_dry_run_skipped", remote=config.remote)
        return

    async with job_alert_context(JOB_NAME):
        now = _now()
        check_free_space(config, settings.alerts)
        dump = await take_dump(settings.project_root / "scripts" / "backup-prod-db.sh", config)
        await upload(dump, config.remote)
        uploaded_labelled, labelled_on_remote = await sweep_labelled(
            config.dir, config.remote, config.labelled_prefix
        )
        pruned_remote_nightly, nightly_on_remote = await prune_remote_nightly(config.remote, config)
        pruned_remote_labelled = await prune_remote_labelled(
            config.remote, config, labelled_on_remote, now
        )
        pruned_local_nightly = prune_local_nightly(config, nightly_on_remote)
        pruned_local_labelled = prune_local_labelled(config, labelled_on_remote, now)
        logger.info(
            "backup_completed",
            dump=str(dump),
            remote=config.remote,
            uploaded_labelled=uploaded_labelled,
            pruned_remote_nightly=pruned_remote_nightly,
            pruned_remote_labelled=pruned_remote_labelled,
            pruned_local_nightly=pruned_local_nightly,
            pruned_local_labelled=pruned_local_labelled,
        )


if __name__ == "__main__":
    asyncio.run(main(JobContext()))
