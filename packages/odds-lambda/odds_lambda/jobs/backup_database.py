"""Nightly pgBackRest backup of the production database (ADR-0032).

pgBackRest runs inside the compose ``postgres`` container, stores the backup in the off-host
object store and expires old ones by the retention in ``deployment/postgres/pgbackrest.conf``.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import structlog
from odds_core.alerts import job_alert_context
from odds_core.config import get_settings
from odds_core.database import async_session_maker

from odds_lambda.health_readers import archiving_enabled
from odds_lambda.scheduling.jobs import JobContext

logger = structlog.get_logger()

JOB_NAME = "backup-database"
STANZA = "odds"
# The oldest the full backup under an incremental may be before the next run takes a full.
FULL_EVERY = timedelta(days=7)
# Cancelling the job stops only the local client, so the container stops an overlong backup
# itself, before the job's own timeout.
BACKUP_TIMEOUT = timedelta(minutes=115)


# The status codes of a stanza that was read: ok, and no valid backups.
READABLE = frozenset({0, 2})


class BackupType(StrEnum):
    FULL = "full"
    INCREMENTAL = "incr"


@dataclass(frozen=True, slots=True)
class Backup:
    label: str
    full: bool
    started_at: datetime


def parse_backups(info: str) -> list[Backup]:
    """The stanza's backups, oldest first, from ``pgbackrest info --output=json``.

    A backup that found invalid page checksums is left out: it is not one to rely on.
    pgBackRest exits 0 when it cannot read the repository, so its status is checked here.
    """
    stanzas: list[dict[str, Any]] = json.loads(info)
    states = [state["status"] for s in stanzas for state in (s, *s.get("repo", []))]
    if any(status["code"] not in READABLE for status in states):
        messages = dict.fromkeys(status["message"] for status in states)
        raise RuntimeError(f"pgbackrest info: {'; '.join(messages)}")
    return [
        Backup(
            label=backup["label"],
            full=backup["type"] == BackupType.FULL,
            started_at=datetime.fromtimestamp(backup["timestamp"]["start"], UTC),
        )
        for stanza in stanzas
        for backup in stanza["backup"]
        if not backup.get("error")
    ]


def next_type(backups: list[Backup], today: date) -> BackupType:
    """A full when the newest is a week old or missing. Whole days, so that a run a moment earlier
    in the night than last week's does not wait another day."""
    fulls = [backup.started_at.date() for backup in backups if backup.full]
    if not fulls or today - max(fulls) >= FULL_EVERY:
        return BackupType.FULL
    return BackupType.INCREMENTAL


async def pgbackrest(root: Path, *args: str) -> str:
    """Run pgBackRest in the compose ``postgres`` container and return its stdout."""
    process = await asyncio.create_subprocess_exec(
        *("docker", "compose", "exec", "-T", "-u", "postgres", "postgres"),
        *("timeout", str(int(BACKUP_TIMEOUT.total_seconds()))),
        *("pgbackrest", f"--stanza={STANZA}", "--log-level-console=off"),
        *("--log-level-stderr=warn", *args),
        cwd=root,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        process.kill()
        await process.wait()
        raise
    if process.returncode != 0:
        raise RuntimeError(
            f"pgbackrest {args[-1]} exited {process.returncode}: {stderr.decode().strip()[-500:]}"
        )
    return stdout.decode()


async def list_backups(root: Path) -> list[Backup]:
    return parse_backups(await pgbackrest(root, "--output=json", "info"))


async def main(ctx: JobContext) -> None:
    settings = get_settings()
    if settings.scheduler.dry_run:
        logger.info("backup_dry_run_skipped")
        return
    async with async_session_maker() as session:
        if not await archiving_enabled(session):
            logger.info("backup_skipped_no_archiving")
            return

    async with job_alert_context(JOB_NAME):
        root = settings.project_root
        before = await list_backups(root)
        backup_type = next_type(before, datetime.now(UTC).date())
        await pgbackrest(root, f"--type={backup_type}", "backup")
        known = {backup.label for backup in before}
        new = [backup for backup in await list_backups(root) if backup.label not in known]
        if not new:
            raise RuntimeError("pgbackrest stored no usable backup: invalid page checksums")
        logger.info("backup_completed", label=new[-1].label, type=backup_type)


if __name__ == "__main__":
    asyncio.run(main(JobContext()))
