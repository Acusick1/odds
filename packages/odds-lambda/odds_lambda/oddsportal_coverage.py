"""How many candidate decisions had their OddsPortal inputs, and how its feeds answered."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from odds_core.candidates import Candidate
from odds_core.models import AlertHistory, Event, EventStatus, OddsSnapshot
from odds_core.vocabulary import Source
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from odds_lambda.jobs.fetch_oddsportal import FEED_RESPONSES_PREFIX, LEAGUE_SPECS
from odds_lambda.oddsportal_feeds import decisions_of


@dataclass(slots=True)
class DayCoverage:
    """One UTC day: the decisions that fell due in it, and the feed responses recorded in it."""

    day: date
    decisions_due: int = 0
    decisions_served: int = 0
    responses: Counter[str] = field(default_factory=Counter)


async def daily_coverage(
    session: AsyncSession, candidates: Sequence[Candidate], since: datetime, until: datetime
) -> list[DayCoverage]:
    """Coverage of each day from ``since`` to ``until``, oldest first.

    A decision, one per candidate, event and decision time, is served when an OddsPortal snapshot
    of the market lies in the window of each of its points, so the count holds whichever run or
    host fetched it. Decisions come from ``candidates`` as they are now.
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
        times: defaultdict[tuple[int, str], list[datetime]] = defaultdict(list)
        snapshots = await session.execute(
            select(OddsSnapshot.event_id, OddsSnapshot.market, OddsSnapshot.snapshot_time).where(
                OddsSnapshot.event_id.in_([event_id for event_id, _ in events]),
                OddsSnapshot.source == Source.ODDSPORTAL,
            )
        )
        for event_id, market, snapshot_time in snapshots:
            times[(event_id, market)].append(snapshot_time)
        for event_id, kickoff in events:
            for decision in due:
                decided_at = kickoff - decision.before
                if not since < decided_at <= until:
                    continue
                day = on(decided_at)
                day.decisions_due += 1
                day.decisions_served += all(
                    any(point.window_for(kickoff).holds(t) for t in times[(event_id, point.market)])
                    for point in decision.points
                )

    rows = await session.execute(
        select(AlertHistory.sent_at, AlertHistory.context).where(
            AlertHistory.alert_type.startswith(FEED_RESPONSES_PREFIX),
            AlertHistory.sent_at > since,
            AlertHistory.sent_at <= until,
        )
    )
    for sent_at, context in rows:
        on(sent_at).responses.update(context or {})
    return [days[day] for day in sorted(days)]


def coverage_window(days: int, now: datetime) -> tuple[datetime, datetime]:
    """From the start of the UTC day ``days - 1`` days ago to ``now``."""
    today = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return today - timedelta(days=days - 1), now
