"""Which events are owed a result."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from odds_core.models import Event, EventStatus
from odds_lambda.pending_results import get_pending_events

KICKOFF = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(days=3)


def _make_event(
    *,
    event_id: int = 1,
    home_team: str = "Arsenal",
    away_team: str = "Chelsea",
    commence_time: datetime = KICKOFF,
    status: EventStatus = EventStatus.SCHEDULED,
    scores: tuple[int, int] | None = None,
    sport_key: str = "soccer_epl",
) -> Event:
    home_score, away_score = scores if scores is not None else (None, None)
    return Event(
        id=event_id,
        sport_key=sport_key,
        sport_title="EPL",
        commence_time=commence_time,
        home_team=home_team,
        away_team=away_team,
        status=status,
        home_score=home_score,
        away_score=away_score,
    )


class TestGetPendingEvents:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [EventStatus.SCHEDULED, EventStatus.LIVE])
    async def test_includes_unsettled_events(self, test_session, status: EventStatus) -> None:
        event = _make_event(status=status)
        test_session.add(event)
        await test_session.commit()

        result = await get_pending_events(test_session, "soccer_epl")
        assert [p.id for p in result] == [event.id]

    @pytest.mark.asyncio
    async def test_includes_final_events_without_scores(self, test_session) -> None:
        event = _make_event(status=EventStatus.FINAL)
        test_session.add(event)
        await test_session.commit()

        result = await get_pending_events(test_session, "soccer_epl")
        assert [p.id for p in result] == [event.id]

    @pytest.mark.asyncio
    async def test_excludes_final_events_with_scores(self, test_session) -> None:
        test_session.add(_make_event(status=EventStatus.FINAL, scores=(1, 0)))
        await test_session.commit()

        assert await get_pending_events(test_session, "soccer_epl") == []

    @pytest.mark.asyncio
    async def test_excludes_future_events(self, test_session) -> None:
        test_session.add(_make_event(commence_time=datetime.now(UTC) + timedelta(days=30)))
        await test_session.commit()

        assert await get_pending_events(test_session, "soccer_epl") == []

    @pytest.mark.asyncio
    async def test_excludes_other_sports(self, test_session) -> None:
        test_session.add(_make_event(sport_key="baseball_mlb"))
        await test_session.commit()

        assert await get_pending_events(test_session, sport_key="soccer_epl") == []
