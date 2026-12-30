"""Which events are owed a result, for whatever settles them."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from odds_core.models import Event, EventExternalId, EventStatus
from odds_core.sports import SportKey
from odds_core.vocabulary import Source
from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

STALE_AFTER = timedelta(hours=24)


@dataclass
class PendingEvent:
    """Plain-data snapshot of a pending event, decoupled from any DB session.

    Reading them out lets the DB session close before a network fetch begins.
    """

    id: int
    commence_time: datetime
    status: EventStatus
    game_pk: int | None = None


def awaiting_result(now: datetime) -> ColumnElement[bool]:
    """Events past kick-off at ``now`` that are SCHEDULED, LIVE, POSTPONED, or FINAL without
    both scores: the events whose result is still owed."""
    return and_(
        Event.commence_time < now,
        or_(
            Event.status.in_([EventStatus.SCHEDULED, EventStatus.LIVE, EventStatus.POSTPONED]),
            and_(
                Event.status == EventStatus.FINAL,
                or_(Event.home_score.is_(None), Event.away_score.is_(None)),
            ),
        ),
    )


async def get_pending_events(
    session: AsyncSession, sport_key: SportKey, since: datetime | None = None
) -> list[PendingEvent]:
    """Events of the sport awaiting a result (``awaiting_result``), not before ``since``."""
    conditions = [Event.sport_key == sport_key, awaiting_result(datetime.now(UTC))]
    if since is not None:
        conditions.append(Event.commence_time >= since)
    result = await session.execute(
        select(Event.id, Event.commence_time, Event.status, EventExternalId.external_id)
        .outerjoin(
            EventExternalId,
            and_(
                EventExternalId.event_id == Event.id,  # type: ignore[arg-type]
                EventExternalId.source == Source.MLB_STATS_API,
            ),
        )
        .where(and_(*conditions))
    )
    return [
        PendingEvent(
            id=row.id,
            commence_time=row.commence_time,
            status=row.status,
            game_pk=None if row.external_id is None else int(row.external_id),
        )
        for row in result.all()
    ]
