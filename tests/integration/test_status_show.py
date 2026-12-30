"""Integration tests for `odds status show`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from io import StringIO
from unittest.mock import patch

import pytest
from odds_cli.commands import status
from odds_core.models import Event, EventStatus, FetchLog
from rich.console import Console
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import make_tagged_snapshot, store_tagged, three_way_bookmaker


async def _show(session: AsyncSession) -> tuple[dict[str, str], str]:
    """The metrics ``odds status show --verbose`` prints, value by label, and its whole output."""

    @asynccontextmanager
    async def maker() -> AsyncIterator[AsyncSession]:
        yield session

    buffer = StringIO()
    with (
        patch.object(status, "async_session_maker", maker),
        patch.object(status, "console", Console(file=buffer, width=120)),
    ):
        await status._show_status(verbose=True)
    output = buffer.getvalue()
    rows = (line.strip().split("  ", 1) for line in output.splitlines() if "  " in line.strip())
    return {label: value.strip() for label, value in rows}, output


async def _store(session: AsyncSession) -> None:
    """Two scheduled events and one final; one scheduled event has two snapshots of three prices."""
    now = datetime.now(UTC)
    for id_, event_status in (
        (1, EventStatus.SCHEDULED),
        (2, EventStatus.SCHEDULED),
        (3, EventStatus.FINAL),
    ):
        session.add(
            Event(
                id=id_,
                sport_key="soccer_epl",
                sport_title="EPL",
                commence_time=now + timedelta(days=id_),
                home_team="Arsenal",
                away_team="Chelsea",
                status=event_status,
            )
        )
    await session.flush()
    for minutes_ago in (10, 20):
        await store_tagged(
            session,
            make_tagged_snapshot(
                1,
                now - timedelta(minutes=minutes_ago),
                [three_way_bookmaker("bet365", (2.0, 3.4, 3.6))],
                "oddsportal_live",
            ),
        )
    session.add(
        FetchLog(
            fetch_time=now - timedelta(minutes=5),
            sport_key="soccer_epl",
            events_count=3,
            bookmakers_count=1,
            success=True,
            api_quota_remaining=400,
            api_quota_used=100,
        )
    )
    await session.commit()


class TestStatusShow:
    @pytest.mark.asyncio
    async def test_shows_exact_event_counts_and_quota_and_estimated_rows(
        self, pglite_async_session: AsyncSession
    ) -> None:
        await _store(pglite_async_session)
        await pglite_async_session.execute(text("ANALYZE prices, odds_snapshots"))

        shown, output = await _show(pglite_async_session)

        assert shown["Events (Scheduled)"] == "2"
        assert shown["Events (Total)"] == "3"
        assert shown["Price Rows"] == "≈ 6"
        assert shown["Snapshot Rows"] == "≈ 2"
        quota = next(value for label, value in shown.items() if label.startswith("API Quota"))
        assert quota == "400 / 500 (80.0%)"
        assert "│ Scheduled │     2 │" in output

    @pytest.mark.asyncio
    async def test_never_analyzed_tables_have_unknown_row_counts(
        self, pglite_async_session: AsyncSession
    ) -> None:
        await _store(pglite_async_session)

        shown, _ = await _show(pglite_async_session)

        assert shown["Price Rows"] == "unknown"
        assert shown["Snapshot Rows"] == "unknown"
