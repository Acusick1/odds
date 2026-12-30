"""Settle football events from a page of OddsPortal's results.

A finished match sets its event FINAL with the score, a cancelled one sets it CANCELLED. MLB is
settled from the MLB Stats API (``odds_lambda.jobs.fetch_mlb_results``) and NBA from ESPN.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

import structlog
from odds_core.database import async_session_maker
from odds_core.league_teams import UnknownTeam, league_team
from odds_core.models import EventStatus
from odds_core.sports import SportKey

from odds_lambda.oddsportal_client import (
    CancelledMatch,
    FinishedMatch,
    OddsPortalError,
    ResultsPage,
)
from odds_lambda.pending_results import STALE_AFTER, PendingEvent
from odds_lambda.storage.event_merge import find_match_id
from odds_lambda.storage.writers import OddsWriter

logger = structlog.get_logger()


async def settle_page(
    sport_key: SportKey, page: ResultsPage, pending: Sequence[PendingEvent], now: datetime
) -> list[PendingEvent]:
    """Settle the ``pending`` events the page holds, each in its own transaction, and return those
    it does not.

    Raises:
        OddsPortalError: when the page has matches but none is finished or cancelled while old
            events wait, which means the page can no longer be read.
    """
    if (
        page.rows_seen
        and not page.matches
        and not page.cancelled
        and any(event.commence_time < now - STALE_AFTER for event in pending)
    ):
        raise OddsPortalError(
            f"results page has {page.rows_seen} rows but no finished or cancelled match; "
            "page format may have changed"
        )
    waiting = {event.id: event for event in pending}
    async with async_session_maker() as session:
        writer = OddsWriter(session)
        for listed in sorted((*page.matches, *page.cancelled), key=lambda m: m.start_time):
            match = _canonical(sport_key, listed)
            if match is None:
                continue
            event_id = await find_match_id(
                session, match.home_team, match.away_team, match.start_time, sport_key
            )
            event = waiting.get(event_id) if event_id is not None else None
            if event is None:
                continue
            if isinstance(match, CancelledMatch) and not event.status.can_become(
                EventStatus.CANCELLED
            ):
                continue
            try:
                if isinstance(match, FinishedMatch):
                    await writer.update_event_status(
                        event_id=event.id,
                        status=EventStatus.FINAL,
                        home_score=match.home_score,
                        away_score=match.away_score,
                    )
                else:
                    await writer.update_event_status(
                        event_id=event.id, status=EventStatus.CANCELLED
                    )
                await session.commit()
            except Exception:
                logger.error("result_not_stored", event_id=event.id, exc_info=True)
                await session.rollback()
                continue
            del waiting[event.id]
    logger.info(
        "results_page_settled",
        sport=sport_key,
        settled=len(pending) - len(waiting),
        still_waiting=len(waiting),
    )
    return list(waiting.values())


def _canonical[M: (FinishedMatch, CancelledMatch)](sport_key: SportKey, match: M) -> M | None:
    """The match with the league's canonical team names; ``None``, logged, for an unknown team."""
    try:
        return replace(
            match,
            home_team=league_team(sport_key, match.home_team),
            away_team=league_team(sport_key, match.away_team),
        )
    except UnknownTeam as e:
        logger.error("result_team_refused", error=str(e))
        return None
