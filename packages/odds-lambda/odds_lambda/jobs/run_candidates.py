"""Run the active rule candidates that bet in one sport at their decision times, on that
sport's events.

Each run takes every decision that is due, then settles bets, and books the next
run at the earliest future decision time (at most ``MAX_WAIT`` away, to pick up new
games). A candidate version bets each selection of a game at most once,
at the first of its decision times that qualifies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from enum import StrEnum

import structlog
from odds_core.alerts import job_alert_context, send_recorded_alert, stale_reminder_interval
from odds_core.bet_models import Bet, CandidateDecision
from odds_core.bookmakers import BOOK_SETS
from odds_core.candidates import CandidateStatus, RuleCandidate
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.market_prices import Outcome
from odds_core.models import Event, EventStatus
from odds_core.sports import SportKey
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from odds_lambda.betting import place_bet, settle_bets
from odds_lambda.candidate_registry_checks import (
    candidates_alert_type,
    describe,
    is_failed,
    record_registry_check,
)
from odds_lambda.candidate_rules import (
    ModelRuleSpec,
    RuleParams,
    RuleSpec,
    Selection,
    SharpInput,
    candidate_leagues,
    decision_times,
    run_rule,
)
from odds_lambda.candidate_rules.registry import RULES
from odds_lambda.candidate_rules.snapshot import registry_snapshot
from odds_lambda.scheduling.helpers import self_schedule
from odds_lambda.scheduling.jobs import JobContext, make_compound_job_name, require_sport

logger = structlog.get_logger()

# A decision taken later than this after its time would use a market the bet could not have
# been placed in, so it is recorded as missed instead.
MAX_LATENESS = timedelta(minutes=10)
MAX_WAIT = timedelta(minutes=30)
# Events that kicked off without a decision are recorded as missed for this long.
MISSED_LOOKBACK = timedelta(days=7)
# A run with a failed decision is repeated this soon, to retry within MAX_LATENESS.
RETRY_DELAY = timedelta(minutes=2)


@dataclass(frozen=True)
class RunnableCandidate:
    candidate: RuleCandidate
    spec: RuleSpec
    params: RuleParams


class MissReason(StrEnum):
    LATE = "late"
    NO_INPUT = "no_input"
    GAME_CONTEXT = "game_context"
    GAME_PENDING = "game_pending"


@dataclass
class RunSummary:
    placed: int = 0
    skipped_zero_bet: int = 0
    missed: int = 0
    already_decided: int = 0
    failed: int = 0


@dataclass(frozen=True)
class CandidateSelection:
    """The candidates a run decides for, and those it skips as invalid with the reason, by
    name; ``registry_error`` is set when the registry could not be read at all."""

    runnable: list[RunnableCandidate]
    invalid: dict[str, str]
    registry_error: str | None = None


def select_candidates(sport: SportKey, today: datetime) -> CandidateSelection:
    """Active rule candidates that bet in ``sport``, have started and validate, from the
    process's ``registry_snapshot``.

    An invalid candidate, one whose rule needs a fitted model (which only a replay fits), or one
    whose rule reads the exchange lay (whose live source is not chosen yet), is skipped and
    listed in ``invalid``; an unreadable registry skips them all.
    """
    try:
        snapshot = registry_snapshot()
    except ValueError as exc:
        logger.error("candidate_registry_invalid", error=str(exc))
        return CandidateSelection([], {}, registry_error=str(exc))

    runnable: list[RunnableCandidate] = []
    invalid: dict[str, str] = {}
    for candidate in snapshot.candidates:
        if (
            not isinstance(candidate, RuleCandidate)
            or sport not in candidate.leagues
            or candidate.status != CandidateStatus.ACTIVE
            or candidate.start_date > today.date()
        ):
            continue
        spec = RULES.get(candidate.rule)
        error: ValueError | None
        if isinstance(spec, ModelRuleSpec):
            error = ValueError(
                f"candidate {candidate.name!r}: rule {candidate.rule!r} needs a fitted model, "
                "which only the replay backtest fits; the live runner does not run it"
            )
        elif spec is not None and SharpInput.EXCHANGE_LAY in spec.sharp_inputs:
            error = ValueError(
                f"candidate {candidate.name!r}: rule {candidate.rule!r} reads the Betfair "
                "Exchange lay, whose live source is not chosen yet; the live runner does not run it"
            )
        else:
            error = snapshot.invalid.get(candidate.name)
        if error is not None:
            logger.error("candidate_invalid", candidate=candidate.name, error=str(error))
            invalid[candidate.name] = str(error)
            continue
        assert isinstance(spec, RuleSpec)  # noqa: S101
        params = spec.params_model.model_validate(candidate.params)
        runnable.append(RunnableCandidate(candidate, spec, params))
    return CandidateSelection(runnable, invalid)


async def record_selection(
    session: AsyncSession, sport: SportKey, selection: CandidateSelection, now: datetime
) -> None:
    """Store the selection's failures as ``sport``'s registry check and commit, then send one
    alert naming every failed candidate, at most once per ``stale_reminder_interval``."""
    check = await record_registry_check(
        session, sport, now, selection.invalid, selection.registry_error
    )
    await session.commit()
    if is_failed(check):
        await send_recorded_alert(
            candidates_alert_type(check),
            "warning",
            f"⚠️ {describe(check)}",
            every=stale_reminder_interval(),
        )


async def candidate_events(session: AsyncSession, sport: SportKey, now: datetime) -> list[Event]:
    """Events to decide: scheduled ones yet to kick off, and those kicked off within
    ``MISSED_LOOKBACK``.
    """
    result = await session.execute(
        select(Event).where(
            Event.sport_key == sport,
            Event.commence_time > now - MISSED_LOOKBACK,
            (Event.commence_time <= now) | (Event.status == EventStatus.SCHEDULED),
        )
    )
    return list(result.scalars().all())


# An event id and the minutes before kick-off of one of the candidate's decision times.
DecisionKey = tuple[int, int]


def due_decisions(
    item: RunnableCandidate, events: Sequence[Event], now: datetime
) -> list[DecisionKey]:
    """Decisions whose time is at or before ``now`` and not before the candidate's start,
    earliest first."""
    start = datetime.combine(item.candidate.start_date, time.min, tzinfo=UTC)
    due = [
        (t, event.id, minutes)
        for event in events
        for minutes, t in decision_times(event.commence_time, item.params)
        if start <= t <= now
    ]
    return [(event_id, minutes) for _, event_id, minutes in sorted(due)]


def next_decision_wakeup(
    runnable: Sequence[RunnableCandidate], events: Sequence[Event], now: datetime
) -> datetime:
    """The earliest decision time after ``now``, at most ``MAX_WAIT`` away."""
    times = [
        t
        for item in runnable
        for event in events
        for _, t in decision_times(event.commence_time, item.params)
        if t > now
    ]
    return min([now + MAX_WAIT, *times])


async def _alert_no_input(decision: CandidateDecision) -> None:
    # Keyed per decision lead: a collection gap before one decision time would otherwise
    # be silenced by an alert for another.
    lead = decision.minutes_before_kickoff
    await send_recorded_alert(
        f"candidate_no_input:{decision.candidate_name}:{lead}",
        "warning",
        f"⚠️ Candidate {decision.candidate_name} missed the decision on {decision.event_id} at "
        f"{decision.decision_time:%Y-%m-%d %H:%M} UTC ({lead} minutes before kick-off): no "
        f"snapshot with UK retail and Betfair Exchange prices within its maximum input age",
        every=stale_reminder_interval(),
    )


async def _alert_no_game_context(decision: CandidateDecision) -> None:
    lead = decision.minutes_before_kickoff
    await send_recorded_alert(
        f"candidate_no_game_context:{decision.candidate_name}:{lead}",
        "warning",
        f"⚠️ Candidate {decision.candidate_name} missed the decision on {decision.event_id} at "
        f"{decision.decision_time:%Y-%m-%d %H:%M} UTC ({lead} minutes before kick-off): a "
        f"team's previous game has no stored result long after it was played",
        every=stale_reminder_interval(),
    )


async def _bet_selections(
    session: AsyncSession, candidate: RuleCandidate, event_id: int
) -> frozenset[Selection]:
    """Selections the candidate version has already bet on the event at a decision."""
    rows = await session.execute(
        select(Bet.selection, Bet.line).where(
            Bet.candidate_name == candidate.name,
            Bet.candidate_version == candidate.version,
            Bet.event_id == event_id,
            Bet.decision_id.is_not(None),  # type: ignore[union-attr]
        )
    )
    return frozenset((Outcome(selection), line) for selection, line in rows.tuples())


async def _decide(
    session: AsyncSession, item: RunnableCandidate, event: Event, minutes: int, now: datetime
) -> tuple[CandidateDecision, MissReason | None]:
    candidate = item.candidate
    t = event.commence_time - timedelta(minutes=minutes)
    decision = CandidateDecision(
        candidate_name=candidate.name,
        candidate_version=candidate.version,
        leagues=list(candidate.leagues),
        event_id=event.id,
        minutes_before_kickoff=minutes,
        decision_time=t,
        kickoff_at_decision=event.commence_time,
        known_at=now,
        missed=now - t > MAX_LATENESS or event.commence_time <= now,
    )
    session.add(decision)
    await session.flush()
    if decision.missed:
        _log_missed(decision, MissReason.LATE, now)
        return decision, MissReason.LATE

    state, intents = await run_rule(
        session,
        item.spec,
        item.params,
        event,
        candidate.market,
        t,
        known_at=now,
        books=BOOK_SETS[candidate.books],
        bet_selections=await _bet_selections(session, candidate, event.id),
        game_leagues=candidate_leagues(candidate),
    )
    if state.missing_game:
        decision.missed = True
        reason = MissReason.GAME_CONTEXT if state.game_overdue else MissReason.GAME_PENDING
        _log_missed(decision, reason, now)
        return decision, reason
    if not state.has_input:
        decision.missed = True
        _log_missed(decision, MissReason.NO_INPUT, now)
        return decision, MissReason.NO_INPUT
    for intent in intents:
        await place_bet(
            session,
            event_id=event.id,
            market=state.market,
            selection=intent.outcome.value,
            line=intent.line,
            bookmaker=intent.bookmaker,
            price_decimal=intent.price_decimal,
            stake=intent.stake,
            bankroll=None,
            candidate_name=candidate.name,
            candidate_version=candidate.version,
            decision_id=decision.id,
            estimated_ev=intent.estimated_ev,
        )
    decision.bets_placed = len(intents)
    decision.input_snapshot_ids = state.input_snapshot_ids
    decision.input_event_ids = state.input_event_ids
    decision.input_fixture = state.game.to_record()
    return decision, None


def _log_missed(decision: CandidateDecision, reason: MissReason, now: datetime) -> None:
    logger.warning(
        "candidate_decision_missed",
        candidate=decision.candidate_name,
        event_id=decision.event_id,
        minutes_before_kickoff=decision.minutes_before_kickoff,
        decision_time=decision.decision_time.isoformat(),
        now=now.isoformat(),
        reason=reason.value,
    )


async def _is_decided(session: AsyncSession, item: RunnableCandidate, key: DecisionKey) -> bool:
    """Whether another run committed the decision, which is what a unique violation on the
    decision row means; one from a bet of this decision is a failure."""
    event_id, minutes = key
    found = await session.execute(
        select(CandidateDecision.id).where(
            CandidateDecision.candidate_name == item.candidate.name,
            CandidateDecision.candidate_version == item.candidate.version,
            CandidateDecision.event_id == event_id,
            CandidateDecision.minutes_before_kickoff == minutes,
        )
    )
    return found.first() is not None


async def run_decisions(
    session: AsyncSession,
    runnable: Sequence[RunnableCandidate],
    events: Sequence[Event],
    now: datetime,
) -> RunSummary:
    """Take every decision due at ``now`` that has no record yet, earliest first so a
    game's earlier decisions are taken before its later ones; each commits on its own."""
    summary = RunSummary()
    # Ids are read up front: a rollback after a failed decision expires every loaded instance.
    plan = [(item, due_decisions(item, events, now)) for item in runnable]
    for item, due in plan:
        candidate = item.candidate
        if not due:
            continue
        decided = set(
            (
                await session.execute(
                    select(
                        CandidateDecision.event_id, CandidateDecision.minutes_before_kickoff
                    ).where(
                        CandidateDecision.candidate_name == candidate.name,
                        CandidateDecision.candidate_version == candidate.version,
                        CandidateDecision.event_id.in_({event_id for event_id, _ in due}),  # type: ignore[attr-defined]
                    )
                )
            )
            .tuples()
            .all()
        )
        # A failed decision leaves the event's later decisions to the retry, so each outcome is
        # still bet at the first time it qualifies.
        failed: set[int] = set()
        for key in due:
            event_id, minutes = key
            if key in decided or event_id in failed:
                continue
            try:
                event = await session.get(Event, event_id, populate_existing=True)
                assert event is not None  # noqa: S101
                decision, miss = await _decide(session, item, event, minutes, now)
                await session.commit()
            except IntegrityError:
                await session.rollback()
                if await _is_decided(session, item, key):
                    logger.info(
                        "candidate_decision_already_taken",
                        candidate=candidate.name,
                        event_id=event_id,
                        minutes_before_kickoff=minutes,
                    )
                    summary.already_decided += 1
                    continue
                logger.error(
                    "candidate_decision_failed",
                    candidate=candidate.name,
                    event_id=event_id,
                    minutes_before_kickoff=minutes,
                    exc_info=True,
                )
                summary.failed += 1
                failed.add(event_id)
                continue
            except Exception:
                await session.rollback()
                logger.error(
                    "candidate_decision_failed",
                    candidate=candidate.name,
                    event_id=event_id,
                    minutes_before_kickoff=minutes,
                    exc_info=True,
                )
                summary.failed += 1
                failed.add(event_id)
                continue
            if miss is MissReason.NO_INPUT:
                await _alert_no_input(decision)
            elif miss is MissReason.GAME_CONTEXT:
                await _alert_no_game_context(decision)
            if decision.missed:
                summary.missed += 1
            elif decision.bets_placed:
                summary.placed += decision.bets_placed
            else:
                summary.skipped_zero_bet += 1
    return summary


async def _settle(sport: SportKey) -> int:
    """Settle bets in a session of its own; a failure is logged and alerted, never raised."""
    try:
        async with async_session_maker() as session:
            settled = await settle_bets(session)
            await session.commit()
        return len(settled)
    except Exception as exc:
        logger.error("candidate_settlement_failed", sport=sport, exc_info=True)
        await send_recorded_alert(
            f"candidate_settlement_failed:{sport}",
            "critical",
            f"Bet settlement failed in run-candidates for {sport}: {exc}",
            every=stale_reminder_interval(),
        )
        return 0


async def main(ctx: JobContext) -> None:
    sport = require_sport(ctx, "run-candidates")
    settings = get_settings()
    job_name = make_compound_job_name("run-candidates", sport)
    now = datetime.now(UTC)

    async def book(next_time: datetime, reason: str) -> None:
        await self_schedule(
            job_name=job_name,
            next_time=next_time,
            dry_run=settings.scheduler.dry_run,
            sport=sport,
            reason=reason,
        )

    # A failure in these two steps, or in booking, ends the run before anything is booked;
    # the scheduler runner then re-books the chain.
    async with async_session_maker() as session:
        selection = select_candidates(sport, now)
        await record_selection(session, sport, selection, now)
        runnable = selection.runnable
        events = await candidate_events(session, sport, now)

    # Booked before the work so a crash leaves the chain intact.
    next_time = next_decision_wakeup(runnable, events, now)
    await book(next_time, "pre-schedule: earliest decision time")

    async with job_alert_context(job_name):
        async with async_session_maker() as session:
            summary = await run_decisions(session, runnable, events, now)
        settled = await _settle(sport)
        logger.info(
            "run_candidates_complete",
            sport=sport,
            candidates=len(runnable),
            settled=settled,
            **vars(summary),
        )
        if summary.failed:
            await book(min(next_time, now + RETRY_DELAY), "retry: failed decision")
            raise RuntimeError(f"{summary.failed} candidate decision(s) failed for {sport}")
