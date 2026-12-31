"""What the health check asks of the database: which queries, how often and for how long."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from odds_core.config import Settings, get_settings
from odds_core.models import DataQualityLog, Event, EventStatus, FetchLog
from odds_lambda import health_monitor
from odds_lambda.health_monitor import HealthMonitor, HealthStatus
from odds_lambda.jobs import check_health
from odds_lambda.scheduling.jobs import JobContext
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker


@pytest.fixture
def settings() -> Settings:
    found = get_settings().model_copy(deep=True)
    found.alerts.alert_enabled = True
    found.scheduler.dry_run = False
    return found


@pytest.fixture
def sent_alerts(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    monkeypatch.setattr("odds_core.alerts.alert_manager.enabled", True)
    with patch("odds_core.alerts.alert_manager.alert", new_callable=AsyncMock) as send:
        yield send


@contextmanager
def recorded_statements(engine: AsyncEngine) -> Iterator[list[str]]:
    statements: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)


async def _store_low_quota_and_errors(session: AsyncSession) -> None:
    """A key with 25 of 500 credits left, and 12 data-quality errors in the last day."""
    now = datetime.now(UTC)
    session.add(
        Event(
            id=1,
            sport_key="basketball_nba",
            sport_title="NBA",
            commence_time=now,
            home_team="Team A",
            away_team="Team B",
            status=EventStatus.SCHEDULED,
        )
    )
    await session.flush()
    session.add(
        FetchLog(
            fetch_time=now - timedelta(minutes=30),
            sport_key="basketball_nba",
            events_count=1,
            bookmakers_count=1,
            success=True,
            api_quota_remaining=25,
            api_quota_used=475,
        )
    )
    session.add_all(
        DataQualityLog(
            event_id=1,
            severity="error",
            issue_type="suspicious_odds",
            description=f"error {i}",
            created_at=now - timedelta(hours=i),
        )
        for i in range(12)
    )
    await session.commit()


def _empty_schedules() -> MagicMock:
    return MagicMock(
        get_scheduled_jobs=AsyncMock(return_value=[]),
        get_outstanding_job_names=AsyncMock(return_value=set()),
    )


class TestHealthCheckQueries:
    async def _run_job_check(
        self, engine: AsyncEngine, settings: Settings, schedules: MagicMock | None = None
    ) -> HealthStatus:
        """The scheduled job's check, on its own session of the test database."""
        maker = async_sessionmaker(engine, expire_on_commit=False)
        schedules = schedules or _empty_schedules()
        with (
            patch(
                "odds_lambda.scheduling.backends.local.LocalSchedulerBackend",
                return_value=schedules,
            ),
            patch.object(health_monitor, "async_session_maker", maker),
            patch.object(health_monitor, "get_settings", return_value=settings),
        ):
            return await health_monitor.check_system_health()

    @pytest.mark.asyncio
    async def test_looks_for_ended_job_chains(
        self, test_engine: AsyncEngine, settings: Settings, sent_alerts: AsyncMock
    ) -> None:
        schedules = _empty_schedules()

        await self._run_job_check(test_engine, settings, schedules)

        schedules.get_scheduled_jobs.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reads_no_table_totals_and_each_reported_number_once(
        self,
        test_engine: AsyncEngine,
        test_session: AsyncSession,
        settings: Settings,
        sent_alerts: AsyncMock,
    ) -> None:
        await _store_low_quota_and_errors(test_session)

        with recorded_statements(test_engine) as statements:
            status = await self._run_job_check(test_engine, settings)

        assert status.metrics.api_quota_by_key == {1: 25}
        assert status.metrics.data_quality_errors_24h == 12
        assert any("25 of 500 requests" in issue for issue in status.issues_detected)
        assert any("12 errors in 24h" in issue for issue in status.issues_detected)
        assert [s for s in statements if "count(" in s and " WHERE " not in s] == []
        assert len([s for s in statements if "FROM fetch_logs" in s]) == 1
        # One read of the errors and one of the criticals.
        severity_reads = [s for s in statements if "data_quality_logs.severity = " in s]
        assert len(severity_reads) == 2

    @pytest.mark.asyncio
    async def test_job_logs_the_numbers_the_checks_judged(
        self,
        test_engine: AsyncEngine,
        test_session: AsyncSession,
        settings: Settings,
        sent_alerts: AsyncMock,
    ) -> None:
        await _store_low_quota_and_errors(test_session)
        status = await self._run_job_check(test_engine, settings)
        backend = MagicMock(schedule_next_execution=AsyncMock())

        with (
            patch.object(check_health, "check_system_health", AsyncMock(return_value=status)),
            patch.object(check_health, "get_settings", return_value=settings),
            patch.object(check_health, "get_scheduler_backend", return_value=backend),
            patch("odds_core.alerts.record_to_alert_history", new_callable=AsyncMock),
            patch("odds_core.alerts.ping_dead_mans_switch", new_callable=AsyncMock),
            patch.object(check_health, "logger") as logger,
        ):
            await check_health.main(JobContext())

        logged = {call.args[0]: call.kwargs for call in logger.info.call_args_list}
        assert logged["health_check_results"]["quota_by_key"] == {1: 25}
        assert logged["health_check_results"]["data_quality_errors_24h"] == 12

    @pytest.mark.asyncio
    async def test_statement_timeout_covers_every_transaction_of_the_check_only(
        self,
        test_engine: AsyncEngine,
        test_session: AsyncSession,
        settings: Settings,
        sent_alerts: AsyncMock,
    ) -> None:
        await _store_low_quota_and_errors(test_session)
        seen: dict[str, str] = {}

        def probe(name: str) -> Any:
            async def check(monitor: HealthMonitor, *_: Any) -> list[Any]:
                shown = await monitor.session.execute(text("SHOW statement_timeout"))
                seen[name] = shown.scalar_one()
                return []

            return check

        # The quota and quality alerts sent between the two probes each commit.
        with (
            patch.object(HealthMonitor, "check_stale_sources", probe("before alerts")),
            patch.object(HealthMonitor, "check_candidate_registry", probe("after alerts")),
        ):
            await self._run_job_check(test_engine, settings)

        assert sent_alerts.await_count >= 2
        assert seen == {"before alerts": "1min", "after alerts": "1min"}
        async with AsyncSession(test_engine) as later:
            assert (await later.execute(text("SHOW statement_timeout"))).scalar_one() == "0"

    @pytest.mark.asyncio
    async def test_database_error_in_a_check_sends_the_failure_alert_once(
        self,
        test_engine: AsyncEngine,
        test_session: AsyncSession,
        settings: Settings,
        sent_alerts: AsyncMock,
    ) -> None:
        """The failed statement aborts the transaction the alert's dedup read would use."""

        async def failing(monitor: HealthMonitor, *_: Any) -> list[Any]:
            await monitor.session.execute(text("SELECT 1 / 0"))
            return []

        with patch.object(HealthMonitor, "check_stale_sources", failing):
            status = await self._run_job_check(test_engine, settings)
            # The condition persists into the next hourly run, inside the reminder interval.
            await self._run_job_check(test_engine, settings)

        assert status.overall_healthy is False
        messages = [call.args[0] for call in sent_alerts.await_args_list]
        assert len(messages) == 1
        assert messages[0].startswith("🚨 Health check failed")
        assert "division by zero" in messages[0]
