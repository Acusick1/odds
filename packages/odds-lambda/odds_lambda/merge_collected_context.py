"""Merge the context tables another host collected, for ``odds_lambda.merge_collected``.

Each function adds the source's rows the target lacks and returns what it added and changed. The
caller owns the target's transaction. ``event_ids`` maps a merged source event to its target
event, or to None in a dry run that would create it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum

from odds_core.epl_data_models import EspnGame
from odds_core.injury_models import InjuryReport
from odds_core.mlb_data_models import MlbProbablePitchers
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute


class Added(StrEnum):
    EVENTS = "Events"
    EXTERNAL_IDS = "External ids"
    SNAPSHOTS = "Snapshots"
    PRICES = "Prices"
    QUARANTINED_PRICES = "Quarantined prices"
    PAYLOADS = "Payloads"
    RESULTS = "Results"
    INJURY_REPORTS = "Injury reports"
    PROBABLE_PITCHERS = "Probable pitchers"
    ESPN_GAMES = "ESPN games"


class Changed(StrEnum):
    KICKOFFS = "Kick-offs moved"
    STATUSES = "Other statuses"
    INJURY_LINKS = "Injury reports linked to an event"
    ESPN_GAMES = "ESPN games brought up to date"


ContextMerge = tuple[Counter[Added], Counter[Changed]]

# How far an ESPN game has got. Its rows carry no update time, so the version further on is the
# one collected later.
_ESPN_PROGRESS = {None: 0, "pre": 1, "in": 2, "post": 3}


async def _rows_of_both[T: (InjuryReport, MlbProbablePitchers, EspnGame)](
    source: AsyncSession,
    target: AsyncSession,
    model: type[T],
    time: InstrumentedAttribute[datetime],
) -> tuple[list[T], list[T]]:
    """The source's rows, and the target's of the same period, locked against its own jobs."""
    collected = list((await source.execute(select(model).order_by(model.id))).scalars())
    times = [getattr(row, time.key) for row in collected]
    if not times:
        return [], []
    stored = await target.execute(
        select(model).where(time.between(min(times), max(times))).with_for_update()
    )
    return collected, list(stored.scalars())


async def merge_injuries(
    source: AsyncSession, target: AsyncSession, event_ids: Mapping[int, int | None]
) -> ContextMerge:
    """Also links a stored report that names no event to the one the collected report names."""

    def key(row: InjuryReport) -> tuple[object, ...]:
        return row.report_time, row.team, row.player_name, row.game_date

    collected, rows = await _rows_of_both(source, target, InjuryReport, InjuryReport.report_time)  # type: ignore[arg-type]
    stored = {key(row): row for row in rows}
    added: Counter[Added] = Counter()
    changed: Counter[Changed] = Counter()
    for report in collected:
        merged = report.event_id is not None and report.event_id in event_ids
        event_id = event_ids[report.event_id] if merged else None  # type: ignore[index]
        held = stored.get(key(report))
        if held is None:
            target.add(
                InjuryReport(**report.model_dump(exclude={"id", "event_id"}), event_id=event_id)
            )
            added[Added.INJURY_REPORTS] += 1
        elif held.event_id is None and merged:
            held.event_id = event_id
            changed[Changed.INJURY_LINKS] += 1
    return added, changed


async def merge_pitchers(
    source: AsyncSession, target: AsyncSession, event_ids: Mapping[int, int | None]
) -> ContextMerge:
    collected, rows = await _rows_of_both(
        source,
        target,
        MlbProbablePitchers,
        MlbProbablePitchers.fetched_at,  # type: ignore[arg-type]
    )
    stored = {(row.game_pk, row.fetched_at) for row in rows}
    missing = [row for row in collected if (row.game_pk, row.fetched_at) not in stored]
    target.add_all(MlbProbablePitchers(**row.model_dump(exclude={"id"})) for row in missing)
    return Counter({Added.PROBABLE_PITCHERS: len(missing)}), Counter()


async def merge_espn_games(
    source: AsyncSession, target: AsyncSession, event_ids: Mapping[int, int | None]
) -> ContextMerge:
    """Also updates a stored game when the collected version is further on."""

    def key(row: EspnGame) -> tuple[object, ...]:
        return row.date, row.team, row.competition

    collected, rows = await _rows_of_both(source, target, EspnGame, EspnGame.date)  # type: ignore[arg-type]
    stored = {key(row): row for row in rows}
    added: Counter[Added] = Counter()
    changed: Counter[Changed] = Counter()
    for game in collected:
        held = stored.get(key(game))
        if held is None:
            target.add(EspnGame(**game.model_dump(exclude={"id"})))
            added[Added.ESPN_GAMES] += 1
        elif _ESPN_PROGRESS.get(game.state, 0) > _ESPN_PROGRESS.get(held.state, 0):
            for name, value in game.model_dump(exclude={"id", "created_at"}).items():
                setattr(held, name, value)
            changed[Changed.ESPN_GAMES] += 1
    return added, changed
