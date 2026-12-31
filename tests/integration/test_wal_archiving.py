"""The health check's view of WAL archiving to the backup repository."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from odds_core.config import get_settings
from odds_lambda import health_monitor
from odds_lambda.health_monitor import WAL_ARCHIVING_ALERT_TYPE, HealthMonitor
from odds_lambda.health_readers import WAL_ARCHIVE_MAX_AGE, WalArchiving, read_wal_archiving
from sqlalchemy.ext.asyncio import AsyncSession

NOW = datetime.now(UTC)
WAL = "000000010000002D0000008A"


def _archiving(archived: timedelta, failed: timedelta | None = None) -> WalArchiving:
    return WalArchiving(
        last_archived=NOW - archived,
        waiting_since=NOW - archived,
        last_failed=NOW - failed if failed is not None else None,
        failed_wal=WAL if failed is not None else None,
    )


class TestProblem:
    @pytest.mark.parametrize(
        "archiving",
        [_archiving(timedelta(minutes=5)), _archiving(timedelta(minutes=5), timedelta(hours=1))],
        ids=["never-failed", "recovered"],
    )
    def test_none_while_wal_is_archived(self, archiving: WalArchiving) -> None:
        assert archiving.problem(NOW) is None

    def test_a_failure_since_the_last_success(self) -> None:
        problem = _archiving(timedelta(minutes=5), timedelta(minutes=1)).problem(NOW)

        assert problem is not None
        assert f"failing on {WAL}" in problem

    def test_a_failure_before_anything_was_archived(self) -> None:
        archiving = WalArchiving(None, NOW, last_failed=NOW, failed_wal=WAL)

        assert "failing" in (archiving.problem(NOW) or "")

    def test_time_the_server_was_down_does_not_count(self) -> None:
        archiving = WalArchiving(NOW - timedelta(days=1), NOW - timedelta(minutes=2), None, None)

        assert archiving.problem(NOW) is None

    def test_nothing_archived_for_too_long(self) -> None:
        problem = _archiving(WAL_ARCHIVE_MAX_AGE + timedelta(minutes=1)).problem(NOW)

        assert problem is not None
        assert "no WAL archived" in problem


class TestHealthCheck:
    async def test_a_server_that_does_not_archive_has_no_state(
        self, test_session: AsyncSession
    ) -> None:
        assert await read_wal_archiving(test_session) is None

    async def test_a_problem_is_reported_and_alerted(self, test_session: AsyncSession) -> None:
        monitor = HealthMonitor(test_session, get_settings())
        stuck = _archiving(timedelta(hours=2))

        with (
            patch.object(health_monitor, "read_wal_archiving", AsyncMock(return_value=stuck)),
            patch.object(monitor, "_send_alert", AsyncMock(return_value=True)) as send,
        ):
            status = await monitor.check_system_health(NOW)

        assert not status.overall_healthy
        assert any("no WAL archived" in issue for issue in status.issues_detected)
        sent = {c.kwargs["alert_type"]: c.kwargs["severity"] for c in send.call_args_list}
        assert sent[WAL_ARCHIVING_ALERT_TYPE] == "critical"
