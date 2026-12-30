"""How many candidate decisions had their inputs from OddsPortal or the Odds API, how OddsPortal
answered, and what the Odds API calls for crowded kick-offs spent."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from odds_core.candidates import Candidate
from odds_core.models import AlertHistory, Event, EventStatus, OddsSnapshot
from odds_core.vocabulary import Source
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from odds_lambda.crowded_kickoffs import CALL_PREFIX
from odds_lambda.health_readers import HEARTBEAT_PREFIX
from odds_lambda.oddsportal_leagues import COLLECTOR, LEAGUE_SPECS
from odds_lambda.oddsportal_schedule import Decision, decisions_of

COVERED_SOURCES: tuple[Source, ...] = (Source.ODDSPORTAL, Source.ODDS_API)


@dataclass(slots=True)
class DayCoverage:
    """One UTC day: the decisions that fell due in it, the responses recorded in it and the
    Odds API units its crowded kick-off calls spent."""

    day: date
    decisions_due: int = 0
    # Served by either source; each source's count needs it alone at every point.
    decisions_served: int = 0
    served_by: Counter[Source] = field(default_factory=Counter)
    responses: Counter[str] = field(default_factory=Counter)
    odds_api_units: int = 0


def _served(
    decision: Decision,
    kickoff: datetime,
    stamped: Mapping[str, Sequence[tuple[datetime, Source]]],
    sources: Collection[Source],
) -> bool:
    """Whether a snapshot from ``sources`` lies in the window of each of the decision's points."""
    return all(
        any(
            point.window_for(kickoff).holds(t) and source in sources
            for t, source in stamped[point.market]
        )
        for point in decision.points
    )


async def daily_coverage(
    session: AsyncSession, candidates: Sequence[Candidate], since: datetime, until: datetime
) -> list[DayCoverage]:
    """Coverage of each day from ``since`` to ``until``, oldest first.

    A decision, one per candidate, event and decision time, is served when an OddsPortal or Odds
    API snapshot of the market lies in the window of each of its points, so the count holds
    whichever run or host fetched it. Decisions come from ``candidates`` as they are now.
    """
    days: defaultdict[date, DayCoverage] = defaultdict(lambda: DayCoverage(date.min))

    def on(moment: datetime) -> DayCoverage:
        day = moment.astimezone(UTC).date()
        days[day].day = day
        return days[day]

    for spec in LEAGUE_SPECS:
        due = decisions_of(candidates, spec.sport_key)
        if not due:
            continue
        longest = max(decision.before for decision in due)
        events = (
            await session.execute(
                select(Event.id, Event.commence_time).where(
                    Event.sport_key == spec.sport_key,
                    Event.commence_time > since,
                    Event.commence_time <= until + longest,
                    Event.status.not_in([EventStatus.POSTPONED, EventStatus.CANCELLED]),
                )
            )
        ).all()
        times: defaultdict[tuple[int, str], list[tuple[datetime, Source]]] = defaultdict(list)
        snapshots = await session.execute(
            select(
                OddsSnapshot.event_id,
                OddsSnapshot.market,
                OddsSnapshot.snapshot_time,
                OddsSnapshot.source,
            ).where(
                OddsSnapshot.event_id.in_([event_id for event_id, _ in events]),
                OddsSnapshot.source.in_(COVERED_SOURCES),
            )
        )
        for event_id, market, snapshot_time, source in snapshots:
            times[(event_id, market)].append((snapshot_time, source))
        for event_id, kickoff in events:
            for decision in due:
                decided_at = kickoff - decision.before
                if not since < decided_at <= until:
                    continue
                day = on(decided_at)
                day.decisions_due += 1
                stamped = {p.market: times[(event_id, p.market)] for p in decision.points}
                day.decisions_served += _served(decision, kickoff, stamped, COVERED_SOURCES)
                day.served_by.update(
                    s for s in COVERED_SOURCES if _served(decision, kickoff, stamped, (s,))
                )

    rows = await session.execute(
        select(AlertHistory.sent_at, AlertHistory.context).where(
            AlertHistory.alert_type == f"{HEARTBEAT_PREFIX}{COLLECTOR}",
            AlertHistory.sent_at > since,
            AlertHistory.sent_at <= until,
        )
    )
    for sent_at, context in rows:
        on(sent_at).responses.update(context or {})
    calls = await session.execute(
        select(AlertHistory.sent_at, AlertHistory.context).where(
            AlertHistory.alert_type.startswith(CALL_PREFIX),
            AlertHistory.sent_at > since,
            AlertHistory.sent_at <= until,
        )
    )
    for sent_at, context in calls:
        on(sent_at).odds_api_units += int((context or {}).get("units") or 0)
    return [days[day] for day in sorted(days)]


def coverage_window(days: int, now: datetime) -> tuple[datetime, datetime]:
    """From the start of the UTC day ``days - 1`` days ago to ``now``."""
    today = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return today - timedelta(days=days - 1), now
