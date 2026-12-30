from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from odds_core.config import get_settings
from odds_core.models import Event, EventStatus
from odds_lambda.health_monitor import UNSETTLED_ALERT_MINUTES, HealthMonitor

from tests.test_helpers import make_epl_event

NOW = datetime(2026, 10, 20, 12, 0, tzinfo=UTC)


def _event(
    event_id: int,
    kickoff: datetime,
    status: EventStatus = EventStatus.SCHEDULED,
    sport_key: str = "soccer_epl",
) -> Event:
    event = make_epl_event(event_id, kickoff, home_team=f"Team {event_id}", status=status)
    event.sport_key = sport_key
    return event


async def _check(
    session, now: datetime = NOW, sports: tuple[str, ...] = ("soccer_epl", "baseball_mlb")
) -> tuple[list[str], AsyncMock]:
    settings = get_settings().model_copy(deep=True)
    settings.data_collection.sports = list(sports)
    monitor = HealthMonitor(session, settings)
    with patch.object(monitor, "_send_alert", new=AsyncMock(return_value=True)) as send:
        return await monitor.check_unsettled_events(now), send


class TestUnsettledEvents:
    @pytest.mark.asyncio
    async def test_alerts_naming_each_event_once_a_day(self, pglite_async_session) -> None:
        session = pglite_async_session
        session.add_all(
            [
                _event(1, NOW - timedelta(days=44)),
                _event(2, NOW - timedelta(days=2), EventStatus.LIVE),
            ]
        )
        await session.flush()

        issues, send = await _check(session)

        assert len(issues) == 1
        assert "1, 2" in issues[0]
        send.assert_awaited_once()
        kwargs = send.await_args.kwargs
        assert kwargs["alert_type"] == "unsettled_events:soccer_epl"
        assert kwargs["severity"] == "warning"
        assert kwargs["every"] == timedelta(minutes=UNSETTLED_ALERT_MINUTES) == timedelta(hours=24)
        assert kwargs["context"]["event_ids"] == [1, 2]

    @pytest.mark.asyncio
    async def test_ignores_a_league_whose_results_this_host_does_not_collect(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        session.add_all(
            [
                _event(1, NOW - timedelta(days=2)),
                _event(2, NOW - timedelta(days=2), sport_key="soccer_spain_la_liga"),
                _event(3, NOW - timedelta(days=2), sport_key="basketball_nba"),
            ]
        )
        await session.flush()
        settings = get_settings().model_copy(deep=True)
        settings.scheduler.bootstrap_jobs = ["fetch-scores", "fetch-espn-games"]
        monitor = HealthMonitor(session, settings)

        with patch.object(monitor, "_send_alert", new=AsyncMock(return_value=True)):
            issues = await monitor.check_unsettled_events(NOW)

        assert len(issues) == 2
        assert not any("soccer_spain_la_liga" in issue for issue in issues)

    @pytest.mark.asyncio
    async def test_ignores_settled_recent_other_season_and_unchecked_sport_events(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        session.add_all(
            [
                _event(3, NOW - timedelta(days=3), EventStatus.FINAL),
                _event(4, NOW - timedelta(days=3), EventStatus.POSTPONED),
                _event(5, NOW - timedelta(days=3), EventStatus.CANCELLED),
                _event(6, NOW - timedelta(hours=3)),
                _event(7, NOW - timedelta(days=200)),
                _event(8, NOW - timedelta(days=3), sport_key="americanfootball_nfl"),
            ]
        )
        await session.flush()

        issues, send = await _check(session)

        assert issues == []
        send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_alerts_on_a_stuck_nba_event_of_the_current_season(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        session.add(_event(8, NOW - timedelta(days=3), sport_key="basketball_nba"))
        await session.flush()

        issues, send = await _check(session)

        assert len(issues) == 1 and "basketball_nba" in issues[0]
        send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_alerts_on_stuck_mlb_events_of_the_calendar_year(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        stuck = _event(9, datetime(2026, 4, 10, 23, 5, tzinfo=UTC), EventStatus.LIVE)
        stuck.sport_key = "baseball_mlb"
        last_year = _event(10, datetime(2025, 9, 10, 23, 5, tzinfo=UTC))
        last_year.sport_key = "baseball_mlb"
        session.add_all([stuck, last_year])
        await session.flush()

        issues, send = await _check(session)

        assert len(issues) == 1 and "9" in issues[0]
        assert send.await_args.kwargs["alert_type"] == "unsettled_events:baseball_mlb"
        assert send.await_args.kwargs["context"]["event_ids"] == [9]

    @pytest.mark.asyncio
    async def test_ignores_unmatched_and_postponed_mlb_events(self, pglite_async_session) -> None:
        session = pglite_async_session
        unassignable = _event(
            11,
            NOW - timedelta(days=150),
            EventStatus.UNMATCHED,
        )
        unassignable.sport_key = "baseball_mlb"
        postponed = _event(12, NOW - timedelta(days=3), EventStatus.POSTPONED)
        postponed.sport_key = "baseball_mlb"
        session.add_all([unassignable, postponed])
        await session.flush()

        issues, send = await _check(session)

        assert issues == []
        send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_alerts_per_football_league(self, pglite_async_session) -> None:
        session = pglite_async_session
        session.add_all(
            [
                _event(13, NOW - timedelta(days=3), sport_key="soccer_spain_la_liga"),
                _event(14, NOW - timedelta(days=3), sport_key="soccer_efl_champ"),
            ]
        )
        await session.flush()

        issues, send = await _check(session, sports=("soccer_spain_la_liga", "soccer_efl_champ"))

        assert len(issues) == 2
        assert sorted(call.kwargs["alert_type"] for call in send.await_args_list) == [
            "unsettled_events:soccer_efl_champ",
            "unsettled_events:soccer_spain_la_liga",
        ]


class TestCheckedSports:
    def test_every_football_league_is_checked_for_unsettled_events_and_betfair_closes(
        self,
    ) -> None:
        from odds_core.close import BACKFILL_FOOTBALL_LEAGUES
        from odds_lambda.health_monitor import BETFAIR_CLOSE_SPORTS, SETTLING_JOBS
        from odds_lambda.oddsportal_leagues import LEAGUE_SPECS

        football = {
            "soccer_epl",
            "soccer_efl_champ",
            "soccer_spain_la_liga",
            "soccer_italy_serie_a",
            "soccer_germany_bundesliga",
            "soccer_france_ligue_one",
        }
        assert set(BETFAIR_CLOSE_SPORTS) == football | set(BACKFILL_FOOTBALL_LEAGUES)
        settled_by_the_collector = {spec.sport_key for spec in LEAGUE_SPECS if spec.settled_here}
        assert settled_by_the_collector == football
        assert set(SETTLING_JOBS) == {"baseball_mlb", "basketball_nba"}
