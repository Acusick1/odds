"""Settling events from a page of OddsPortal's results."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from odds_core.models import Event, EventStatus
from odds_core.sports import SportKey
from odds_lambda import oddsportal_results
from odds_lambda.oddsportal_client import (
    CancelledMatch,
    FinishedMatch,
    OddsPortalError,
    ResultsPage,
)
from odds_lambda.oddsportal_results import settle_page
from odds_lambda.pending_results import get_pending_events
from odds_lambda.storage.writers import OddsWriter
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

NOW = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
KICKOFF = NOW - timedelta(days=3)


def event(
    event_id: int = 1,
    home: str = "Arsenal",
    away: str = "Chelsea",
    *,
    status: EventStatus = EventStatus.SCHEDULED,
    sport: SportKey = "soccer_epl",
) -> Event:
    return Event(
        id=event_id,
        sport_key=sport,
        sport_title="t",
        commence_time=KICKOFF,
        home_team=home,
        away_team=away,
        status=status,
    )


def finished(
    home: str = "Arsenal", away: str = "Chelsea", start: datetime = KICKOFF
) -> FinishedMatch:
    return FinishedMatch(home, away, start, 2, 1)


def cancelled(home: str = "Arsenal", away: str = "Chelsea") -> CancelledMatch:
    return CancelledMatch(home, away, KICKOFF)


@pytest.fixture
def session(test_session: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> AsyncSession:
    class Shared:
        async def __aenter__(self) -> AsyncSession:
            return test_session

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(oddsportal_results, "async_session_maker", Shared)
    return test_session


async def settle(
    session: AsyncSession,
    *events: Event,
    listed: list[FinishedMatch | CancelledMatch],
    rows_seen: int = 5,
    sport: SportKey = "soccer_epl",
) -> dict[int, tuple[EventStatus, int | None]]:
    """Each event's status and home score after settling a page of ``listed``."""
    session.add_all(events)
    await session.commit()
    ids = [e.id for e in events]
    page = ResultsPage(
        matches=[m for m in listed if isinstance(m, FinishedMatch)],
        cancelled=[m for m in listed if isinstance(m, CancelledMatch)],
        rows_seen=rows_seen,
        oldest_start=KICKOFF,
        page_count=1,
    )
    pending = await get_pending_events(session, sport)
    waiting = {p.id for p in await settle_page(sport, page, pending, NOW)}
    stored = {i: await session.get_one(Event, i, populate_existing=True) for i in ids}
    settled = {i for i, e in stored.items() if e.status is EventStatus.CANCELLED or e.home_score}
    assert waiting == {p.id for p in pending} - settled
    return {i: (e.status, e.home_score) for i, e in stored.items()}


class TestSettlePage:
    async def test_finished_and_cancelled_matches_settle_their_events_alone(
        self, session: AsyncSession
    ) -> None:
        stored = await settle(
            session,
            event(1),
            event(2, "Fulham", "Burnley"),
            event(3, "Leeds", "Everton", status=EventStatus.FINAL),
            event(4, "Liverpool", "Brentford"),
            listed=[finished(), finished("Leeds", "Everton"), cancelled("Liverpool", "Brentford")],
        )

        assert stored == {
            1: (EventStatus.FINAL, 2),
            2: (EventStatus.SCHEDULED, None),
            3: (EventStatus.FINAL, 2),
            4: (EventStatus.CANCELLED, None),
        }

    async def test_a_postponed_event_that_was_played_reaches_final(
        self, session: AsyncSession
    ) -> None:
        stored = await settle(session, event(status=EventStatus.POSTPONED), listed=[finished()])

        assert stored == {1: (EventStatus.FINAL, 2)}

    async def test_a_cancelled_match_leaves_a_final_event_final(
        self, session: AsyncSession
    ) -> None:
        stored = await settle(session, event(status=EventStatus.FINAL), listed=[cancelled()])

        assert stored == {1: (EventStatus.FINAL, None)}

    async def test_names_are_the_leagues_canonical_ones(self, session: AsyncSession) -> None:
        stored = await settle(
            session,
            event(1, "Borussia Monchengladbach", "Schalke", sport="soccer_germany_bundesliga"),
            listed=[finished("B. Monchengladbach", "Schalke")],
            sport="soccer_germany_bundesliga",
        )

        assert stored == {1: (EventStatus.FINAL, 2)}

    async def test_an_unknown_team_is_logged_and_settles_nothing(
        self, session: AsyncSession
    ) -> None:
        with capture_logs() as logs:
            stored = await settle(session, event(), listed=[finished("Arsenal FC")])

        assert stored == {1: (EventStatus.SCHEDULED, None)}
        assert [log["event"] for log in logs if log["log_level"] == "error"] == [
            "result_team_refused"
        ]

    async def test_a_result_hours_from_the_kick_off_is_not_applied(
        self, session: AsyncSession
    ) -> None:
        stored = await settle(
            session, event(), listed=[finished(start=KICKOFF + timedelta(hours=5))]
        )

        assert stored == {1: (EventStatus.SCHEDULED, None)}

    async def test_a_failed_update_does_not_stop_the_others(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        update = OddsWriter.update_event_status

        async def flaky(self: OddsWriter, event_id: int, **kwargs: object) -> None:
            if event_id == 1:
                raise RuntimeError("simulated update failure")
            await update(self, event_id, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(OddsWriter, "update_event_status", flaky)

        stored = await settle(
            session,
            event(1),
            event(2, "Fulham", "Burnley"),
            listed=[finished(), finished("Fulham", "Burnley")],
        )

        assert stored == {1: (EventStatus.SCHEDULED, None), 2: (EventStatus.FINAL, 2)}

    async def test_rows_with_no_result_while_old_events_wait_mean_the_page_changed(
        self, session: AsyncSession
    ) -> None:
        with pytest.raises(OddsPortalError, match="page format may have changed"):
            await settle(session, event(), listed=[])

    async def test_an_empty_page_is_no_fault(self, session: AsyncSession) -> None:
        stored = await settle(session, event(), listed=[], rows_seen=0)

        assert stored == {1: (EventStatus.SCHEDULED, None)}
