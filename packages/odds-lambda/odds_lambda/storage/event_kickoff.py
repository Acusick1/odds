"""The one way an event's ``commence_time`` moves: on the word of its sport's schedule authority."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import structlog
from odds_core.models import (
    Event,
    EventExternalId,
    EventPostponement,
    EventStatus,
    OddsSnapshot,
)
from odds_core.sports import SportKey
from odds_core.time import ensure_utc
from odds_core.vocabulary import Source
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()

_FOOTBALL_ORDER = (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK)
# The leagues whose events ESPN's scoreboard creates (``odds_lambda.espn_football_schedule``).
# ESPN ranks last: its kick-offs equalled OddsPortal's and Betfair's when probed, so it adds a
# source for a postponement only it reports (accepted after kick-off from any source in the order).
_ESPN_SCHEDULED_FOOTBALL_ORDER = (*_FOOTBALL_ORDER, Source.ESPN)
# The leagues loaded only from the Odds API's historical backfill and football-data.co.uk, with
# no OddsPortal or ESPN feed.
_BACKFILL_FOOTBALL_ORDER = (Source.ODDS_API, Source.FOOTBALL_DATA_UK)

# Per sport, the sources whose kick-off times an event follows, best first. A source moves an
# event only when no source ranked above it holds an id on the event. An empty order means no
# source moves that sport's events.
KICKOFF_AUTHORITY: Mapping[SportKey, tuple[Source, ...]] = MappingProxyType(
    {
        "baseball_mlb": (Source.MLB_STATS_API,),
        "soccer_epl": _FOOTBALL_ORDER,
        "soccer_efl_champ": _ESPN_SCHEDULED_FOOTBALL_ORDER,
        "soccer_spain_la_liga": _ESPN_SCHEDULED_FOOTBALL_ORDER,
        "soccer_italy_serie_a": _ESPN_SCHEDULED_FOOTBALL_ORDER,
        "soccer_germany_bundesliga": _ESPN_SCHEDULED_FOOTBALL_ORDER,
        "soccer_france_ligue_one": _ESPN_SCHEDULED_FOOTBALL_ORDER,
        "soccer_england_league1": _BACKFILL_FOOTBALL_ORDER,
        "soccer_england_league2": _BACKFILL_FOOTBALL_ORDER,
        "soccer_spl": _BACKFILL_FOOTBALL_ORDER,
        "soccer_germany_bundesliga2": _BACKFILL_FOOTBALL_ORDER,
        "soccer_italy_serie_b": _BACKFILL_FOOTBALL_ORDER,
        "soccer_spain_segunda_division": _BACKFILL_FOOTBALL_ORDER,
        "soccer_france_ligue_two": _BACKFILL_FOOTBALL_ORDER,
        "soccer_netherlands_eredivisie": _BACKFILL_FOOTBALL_ORDER,
        "soccer_belgium_first_div": _BACKFILL_FOOTBALL_ORDER,
        "soccer_portugal_primeira_liga": _BACKFILL_FOOTBALL_ORDER,
        "soccer_turkey_super_league": _BACKFILL_FOOTBALL_ORDER,
        "soccer_greece_super_league": _BACKFILL_FOOTBALL_ORDER,
        "basketball_nba": (Source.ESPN, Source.ODDSPORTAL, Source.ODDS_API),
    }
)

# Sources whose schedule dates a game by when it was played, so they may move an event to a start
# in the past. Every other source is held to the after-kick-off guard in move_kickoff.
PLAYED_START_SOURCES: frozenset[Source] = frozenset({Source.MLB_STATS_API, Source.FOOTBALL_DATA_UK})

# Sources that list a game already under way at the time it actually started, so their start at or
# before now is never the schedule.
IN_PLAY_START_SOURCES: frozenset[Source] = frozenset({Source.ODDS_API})

# Once the stored kick-off has passed, a later start is a postponement only this far past it. A
# start sooner is a late listing (the Odds API lists NBA games 10 minutes after the schedule) or a
# delayed start, and does not move the event.
POSTPONEMENT_MIN_DELAY = timedelta(hours=1)


async def _outranked(session: AsyncSession, event: Event, above: tuple[Source, ...]) -> bool:
    if not above:
        return False
    held = await session.execute(
        select(EventExternalId.source).where(
            EventExternalId.event_id == event.id,
            EventExternalId.source.in_(above),  # type: ignore[attr-defined]
        )
    )
    return held.first() is not None


async def _observed_by_another(session: AsyncSession, event: Event, source: Source) -> bool:
    """Whether a snapshot of the event came from a source other than ``source``."""
    result = await session.execute(
        select(OddsSnapshot.id)
        .where(OddsSnapshot.event_id == event.id, OddsSnapshot.source != source)
        .limit(1)
    )
    return result.first() is not None


async def move_kickoff(
    session: AsyncSession, event: Event, source: Source, start: datetime | None, *, now: datetime
) -> bool:
    """Move ``event`` to ``start`` as reported by ``source`` when that source is the event's
    schedule authority. A postponed event becomes scheduled, and so does a live one moved to a
    start after ``now``.

    Returns whether the event moved: never for a source outside its sport's authority order, a
    ``None`` start or an unchanged one. Before the stored kick-off (``now`` earlier) a source
    outranked by one holding an id on the event does not move it. Once the stored kick-off has
    passed, a start at or before ``now`` (an in-play "actual start") or less than
    ``POSTPONEMENT_MIN_DELAY`` after the stored kick-off is refused, and a later start still ahead
    is accepted from any source in the order, so a postponement the top source stopped listing is
    still followed. A source in ``IN_PLAY_START_SOURCES`` never moves an event to a
    start at or before ``now``, before the stored kick-off too. An event with a recorded postponement (``EventPostponement``, set when a move after the stored kick-off passed, or of a POSTPONED event, puts the start in the future) refuses a start at or before ``now`` from any source outside ``PLAYED_START_SOURCES``, the reverse of the postponement rule: a stale listing of the original time must not undo it. An event with none is corrected freely. A source in ``PLAYED_START_SOURCES`` skips the
    after-kick-off rule: it dates a postponed game by when it was played, which is in the past.
    Such a source that the order ranks below another moves only an event no other source has
    observed (``_observed_by_another``), since ids alone do not show which sources saw the event.
    """
    order = KICKOFF_AUTHORITY.get(event.sport_key, ())  # type: ignore[call-overload]
    if source not in order or start is None:
        return False
    if ensure_utc(event.commence_time) == ensure_utc(start):
        return False
    if source in IN_PLAY_START_SOURCES and ensure_utc(start) <= ensure_utc(now):
        return False
    if (
        source not in PLAYED_START_SOURCES
        and ensure_utc(start) <= ensure_utc(now)
        and await session.get(EventPostponement, event.id) is not None
    ):
        return False
    if source not in PLAYED_START_SOURCES and ensure_utc(now) >= ensure_utc(event.commence_time):
        if (
            ensure_utc(start) <= ensure_utc(now)
            or ensure_utc(start) - ensure_utc(event.commence_time) < POSTPONEMENT_MIN_DELAY
        ):
            return False
    elif await _outranked(session, event, order[: order.index(source)]):
        return False
    if (
        source in PLAYED_START_SOURCES
        and source is not order[0]
        and await _observed_by_another(session, event, source)
    ):
        return False
    return await _move(session, event, source, start, now)


async def _move(
    session: AsyncSession, event: Event, source: Source, start: datetime, now: datetime
) -> bool:
    event_id = event.id
    moved_from = ensure_utc(event.commence_time)
    postponement = ensure_utc(start) > ensure_utc(now) and (
        ensure_utc(now) >= moved_from or event.status == EventStatus.POSTPONED
    )
    if postponement and await session.get(EventPostponement, event_id) is None:
        session.add(EventPostponement(event_id=event_id, postponed_from=moved_from))
    event.commence_time = start
    event.updated_at = datetime.now(UTC)
    if event.status == EventStatus.POSTPONED or (
        event.status == EventStatus.LIVE and ensure_utc(start) > ensure_utc(now)
    ):
        event.status = EventStatus.SCHEDULED
    logger.info(
        "event_rescheduled",
        event_id=event_id,
        source=source.value,
        commence_time=moved_from.isoformat(),
        scheduled_start=ensure_utc(start).isoformat(),
    )
    return True
