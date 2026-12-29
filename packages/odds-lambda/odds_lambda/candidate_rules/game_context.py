"""What the stored events say about the other games around a game at a decision time: each team's
previous result and previous kick-off, and the kick-offs near the game's own. Read-only input to a rule, loaded by
the one query pair the runner, the replay backtest and the parity check share."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from odds_core.as_of import RESULT_LAG
from odds_core.market_prices import Outcome
from odds_core.models import Event, EventStatus
from odds_core.time import season_start
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

# Kick-offs at most this far from a game's own are concurrent with it, the boundary included.
CONCURRENT_WINDOW = timedelta(minutes=10)
# A result stored later than this after kick-off is overdue: the daily results jobs (08:00 UTC,
# heartbeat expected within 26 hours) have had a run to store it, with margin (inferred).
RESULT_STORE_LAG = timedelta(hours=36)
# Events that are not a game to be played, or that was played, as far as their status says.
NOT_A_GAME: tuple[EventStatus, ...] = (
    EventStatus.CANCELLED,
    EventStatus.POSTPONED,
    EventStatus.UNMATCHED,
)


class GameInput(StrEnum):
    """A game input a rule reads."""

    PREVIOUS_RESULT = "previous_result"
    PREVIOUS_KICKOFF = "previous_kickoff"
    CONCURRENT_KICKOFFS = "concurrent_kickoffs"


class TeamResult(StrEnum):
    WIN = "win"
    DRAW = "draw"
    LOSS = "loss"


@dataclass(frozen=True)
class PreviousResult:
    """A team's previous league game, from the team's side."""

    event_id: int
    kickoff: datetime
    goals_for: int
    goals_against: int

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against

    @property
    def result(self) -> TeamResult:
        if self.goal_difference > 0:
            return TeamResult.WIN
        return TeamResult.LOSS if self.goal_difference < 0 else TeamResult.DRAW


@dataclass(frozen=True)
class GameContext:
    """The game inputs a rule declared; what it did not declare stays empty or ``None``.

    ``previous`` holds, for the home and the away team (``Outcome.HOME``, ``Outcome.AWAY``),
    the previous league game of the game's season, or ``None`` for a team with no earlier
    game that season. A team whose previous game exists but has no result known at the
    decision time is in ``pending_results`` when the game kicked off less than
    ``RESULT_STORE_LAG`` before it, and in ``overdue_results`` otherwise; a decision with
    either has no inputs. ``previous_kickoff`` holds, per side, the kick-off of that same
    previous game whether or not its result is known, or ``None`` for a team with none.
    ``concurrent_kickoffs`` counts the game itself and every other
    kick-off within ``CONCURRENT_WINDOW`` of its own. ``event_ids`` are the events read, the
    game's own excluded, in id order.
    """

    previous: Mapping[Outcome, PreviousResult | None] = field(
        default_factory=lambda: MappingProxyType({})
    )
    previous_kickoff: Mapping[Outcome, datetime | None] = field(
        default_factory=lambda: MappingProxyType({})
    )
    pending_results: tuple[Outcome, ...] = ()
    overdue_results: tuple[Outcome, ...] = ()
    concurrent_kickoffs: int | None = None
    event_ids: tuple[int, ...] = ()

    @property
    def unknown_results(self) -> tuple[Outcome, ...]:
        return self.pending_results + self.overdue_results

    def to_record(self) -> dict[str, Any] | None:
        """The values a decision consumed, as JSON; ``None`` when none were declared."""
        record: dict[str, Any] = {}
        if self.previous:
            record["previous"] = {
                side.value: None
                if previous is None
                else {
                    "event_id": previous.event_id,
                    "kickoff": previous.kickoff.isoformat(),
                    "goals_for": previous.goals_for,
                    "goals_against": previous.goals_against,
                }
                for side, previous in self.previous.items()
            }
        if self.previous_kickoff:
            record["previous_kickoff"] = {
                side.value: None if kickoff is None else kickoff.isoformat()
                for side, kickoff in self.previous_kickoff.items()
            }
        if self.concurrent_kickoffs is not None:
            record["concurrent_kickoffs"] = self.concurrent_kickoffs
        return record or None

    @classmethod
    def from_record(
        cls, record: Mapping[str, Any] | None, event_ids: Collection[int] = ()
    ) -> GameContext:
        """The context ``to_record`` recorded; an empty one for ``None``."""
        record = record or {}
        previous: dict[Outcome, PreviousResult | None] = {}
        for side, values in record.get("previous", {}).items():
            previous[Outcome(side)] = (
                None
                if values is None
                else PreviousResult(
                    values["event_id"],
                    datetime.fromisoformat(values["kickoff"]),
                    values["goals_for"],
                    values["goals_against"],
                )
            )
        previous_kickoff = {
            Outcome(side): None if kickoff is None else datetime.fromisoformat(kickoff)
            for side, kickoff in record.get("previous_kickoff", {}).items()
        }
        return cls(
            previous=MappingProxyType(previous),
            previous_kickoff=MappingProxyType(previous_kickoff),
            concurrent_kickoffs=record.get("concurrent_kickoffs"),
            event_ids=tuple(sorted(event_ids)),
        )


def _stored(known_at: datetime | None) -> list[object]:
    """The conditions on which events count: a game, stored by ``known_at``."""
    conditions: list[object] = [col(Event.status).not_in(NOT_A_GAME)]
    if known_at is not None:
        conditions.append(col(Event.created_at) <= known_at)
    return conditions


def _known_result(
    previous: Event, team: str, decision_time: datetime, known_at: datetime | None
) -> PreviousResult | None:
    """``previous``'s result for ``team`` when it was known at the decision time: the event is
    FINAL with both scores and kicked off at least ``RESULT_LAG`` before it, and, when
    ``known_at`` is given, was completed (``completed_at``) by the decision time and by
    ``known_at``.

    ``completed_at`` is when the database learnt the result, which bounds what a run knew; a
    replay has no ``known_at`` because backfilled results were stored long after their games,
    so it sees a score corrected after the decision as known at full time.
    """
    if (
        previous.id is None
        or previous.status != EventStatus.FINAL
        or previous.home_score is None
        or previous.away_score is None
        or previous.commence_time + RESULT_LAG > decision_time
    ):
        return None
    if known_at is not None and (
        previous.completed_at is None or previous.completed_at > min(decision_time, known_at)
    ):
        return None
    home = previous.home_team == team
    return PreviousResult(
        previous.id,
        previous.commence_time,
        previous.home_score if home else previous.away_score,
        previous.away_score if home else previous.home_score,
    )


async def _previous_game(
    session: AsyncSession, event: Event, team: str, kickoff: datetime, known_at: datetime | None
) -> Event | None:
    """``team``'s latest game of ``event``'s league before ``kickoff`` in its season."""
    return (
        await session.execute(
            select(Event)
            .where(
                col(Event.sport_key) == event.sport_key,
                col(Event.id) != event.id,
                or_(col(Event.home_team) == team, col(Event.away_team) == team),
                col(Event.commence_time) >= season_start(kickoff, event.sport_key),
                col(Event.commence_time) < kickoff,
                *_stored(known_at),
            )
            .order_by(col(Event.commence_time).desc(), col(Event.id).desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def load_game_context(
    session: AsyncSession,
    event: Event,
    kickoff: datetime,
    decision_time: datetime,
    inputs: frozenset[GameInput],
    leagues: Collection[str],
    known_at: datetime | None = None,
) -> GameContext:
    """The game inputs ``inputs`` names, for ``event`` kicking off at ``kickoff``, as known
    at ``decision_time``.

    The previous game of a team is its latest earlier game of ``event``'s league in the
    season of ``kickoff``, whatever its status but a game not played (``NOT_A_GAME``); a
    team with none has ``None``, and one whose game has no result known then (``_known_result``)
    is pending or overdue, never replaced by an older game. Its kick-off needs no result. The
    concurrent count is the
    events of ``leagues`` kicking off within ``CONCURRENT_WINDOW`` of ``kickoff`` plus the game
    itself. With ``known_at``, an event stored (``created_at``) after it does not count.
    Kick-offs are the events' stored ones; an event keeps no history of them.
    """
    previous: dict[Outcome, PreviousResult | None] = {}
    pending: list[Outcome] = []
    overdue: list[Outcome] = []
    ids: set[int] = set()
    previous_kickoff: dict[Outcome, datetime | None] = {}
    wants_result = GameInput.PREVIOUS_RESULT in inputs
    wants_kickoff = GameInput.PREVIOUS_KICKOFF in inputs
    if wants_result or wants_kickoff:
        for side, team in ((Outcome.HOME, event.home_team), (Outcome.AWAY, event.away_team)):
            found = await _previous_game(session, event, team, kickoff, known_at)
            if found is not None:
                assert found.id is not None  # noqa: S101
                ids.add(found.id)
            if wants_kickoff:
                previous_kickoff[side] = None if found is None else found.commence_time
            if not wants_result:
                continue
            if found is None:
                previous[side] = None
                continue
            result = _known_result(found, team, decision_time, known_at)
            previous[side] = result
            if result is None:
                recent = found.commence_time + RESULT_STORE_LAG > decision_time
                (pending if recent else overdue).append(side)
    concurrent: int | None = None
    if GameInput.CONCURRENT_KICKOFFS in inputs:
        near = (
            (
                await session.execute(
                    select(col(Event.id)).where(
                        col(Event.sport_key).in_(sorted(leagues)),
                        col(Event.id) != event.id,
                        col(Event.commence_time) >= kickoff - CONCURRENT_WINDOW,
                        col(Event.commence_time) <= kickoff + CONCURRENT_WINDOW,
                        *_stored(known_at),
                    )
                )
            )
            .scalars()
            .all()
        )
        ids.update(i for i in near if i is not None)
        concurrent = len(near) + 1
    return GameContext(
        previous=MappingProxyType(previous),
        previous_kickoff=MappingProxyType(previous_kickoff),
        pending_results=tuple(pending),
        overdue_results=tuple(overdue),
        concurrent_kickoffs=concurrent,
        event_ids=tuple(sorted(ids)),
    )
