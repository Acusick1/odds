"""Add the data another host collected to a database, replacing nothing already there.

The source is a collector's dump restored into a scratch database; the target is usually
production. Event ids are numbered per database, so every reference is remapped.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import structlog
from odds_core.models import (
    Event,
    EventExternalId,
    EventPostponement,
    EventStatus,
    OddsSnapshot,
    Price,
    SnapshotPayload,
)
from odds_core.quarantined_price_models import QuarantinedPrice
from odds_core.vocabulary import Market, Source
from sqlalchemy import (
    Column,
    MetaData,
    String,
    Table,
    Text,
    cast,
    func,
    insert,
    select,
    tuple_,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from odds_lambda.merge_collected_context import (
    Added,
    Changed,
    merge_espn_games,
    merge_injuries,
    merge_pitchers,
)
from odds_lambda.mlb_game_resolver import MLB_SPORT_KEY, ResolutionRule, ResolvedGame, mlb_date
from odds_lambda.storage.event_kickoff import (
    KICKOFF_AUTHORITY,
    POSTPONEMENT_MIN_DELAY,
    move_kickoff,
)
from odds_lambda.storage.event_merge import EVENT_MATCH_WINDOW, EventMerger
from odds_lambda.storage.event_resolver import (
    IdDecision,
    ListedGame,
    check_external_id,
    find_event,
    lock_game,
    record_external_id,
    record_game_pk,
)
from odds_lambda.storage.writers import OddsWriter

logger = structlog.get_logger()

_ALEMBIC_VERSION = Table("alembic_version", MetaData(), Column("version_num", String))
_QUERY_CHUNK = 10_000

PayloadKey = tuple[datetime, str]
SnapshotKey = tuple[Source | None, Market | None, datetime]


class MergeRefused(ValueError):
    """A source event that is not certainly one target event; nothing of it is merged."""


@dataclass
class MergeReport:
    """What a merge did; a dry run reports what a real one would."""

    added: Counter[Added] = field(default_factory=Counter)
    changed: Counter[Changed] = field(default_factory=Counter)
    events_matched: int = 0
    # Ids the target event refused because it holds another from that source.
    refused_ids: list[str] = field(default_factory=list)
    moved_kickoffs: list[str] = field(default_factory=list)
    # Finished games whose collected kick-off differs by less than an hour from the stored one.
    kept_kickoffs: list[str] = field(default_factory=list)
    # The problems below each need the operator.
    refused_events: list[str] = field(default_factory=list)
    conflicting_results: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def has_problems(self) -> bool:
        return bool(self.refused_events or self.conflicting_results or self.failures)


@dataclass(frozen=True)
class _CollectedEvent:
    """A source event with everything stored for it."""

    event: Event
    external_ids: Sequence[EventExternalId]
    postponement: EventPostponement | None
    sibling_starts: tuple[datetime, ...]
    snapshots: Sequence[OddsSnapshot]
    prices: dict[int, list[Price]]
    quarantined: dict[int, list[QuarantinedPrice]]
    # The payloads of its snapshots that the target is not known to store.
    payloads: Sequence[SnapshotPayload]

    @property
    def game_pk(self) -> str | None:
        return next(
            (r.external_id for r in self.external_ids if r.source is Source.MLB_STATS_API), None
        )

    def __str__(self) -> str:
        e = self.event
        return (
            f"{e.sport_key} {e.home_team} v {e.away_team} "
            f"{e.commence_time:%Y-%m-%d %H:%M} (source event {e.id})"
        )


@dataclass
class _EventOutcome:
    """What merging one event did, kept apart until its transaction ends."""

    target_id: int = 0
    created: bool = False
    added: Counter[Added] = field(default_factory=Counter)
    changed: Counter[Changed] = field(default_factory=Counter)
    payload_ids: dict[int, int] = field(default_factory=dict)
    refused_ids: list[str] = field(default_factory=list)
    kept_kickoff: str | None = None
    conflicting_result: str | None = None
    # A stored event's kick-off before and after the merge.
    kickoffs: tuple[datetime, ...] = ()


class CollectedDataMerger:
    """Merges the source database's events, prices and context rows into the target's.

    Each event is one transaction in the target, and so is each context table. A dry run does the
    same work and rolls each transaction back, so its counts are the real run's.
    """

    def __init__(
        self,
        source: async_sessionmaker[AsyncSession],
        target: async_sessionmaker[AsyncSession],
        *,
        dry_run: bool = False,
    ) -> None:
        self._source = source
        self._target = target
        self._dry_run = dry_run
        self._report = MergeReport()
        # Source event id to target event id, for merged events. A dry run's created events keep
        # no row, so theirs is None.
        self._event_ids: dict[int, int | None] = {}
        self._claimed: dict[int, int] = {}
        # The kick-offs, before and after, of each pair's matched events. A dry run undoes a move,
        # so matching the next event against both is what keeps it equal to the real run.
        self._claimed_kickoffs: dict[tuple[str, str, str], list[datetime]] = defaultdict(list)
        # Source payload id to target payload id. One payload can hold several events' prices.
        self._payload_ids: dict[int, int] = {}
        self._new_payloads: set[int] = set()

    async def merge(self) -> MergeReport:
        """Merge everything in scope and report it.

        Raises:
            ValueError: when the databases are at different migrations; nothing is written.
        """
        await self._require_same_migration()
        await self._find_stored_payloads()
        twins = await self._source_twins()
        async with self._source() as source:
            source_ids = (
                await source.execute(select(Event.id).order_by(Event.commence_time, Event.id))
            ).scalars()
        for source_id in source_ids:
            await self._merge_event(source_id, twins.get(source_id))
        self._report.added[Added.PAYLOADS] = len(self._new_payloads)
        for merge_table in (merge_injuries, merge_pitchers, merge_espn_games):
            try:
                async with self._source() as source, self._target() as target:
                    added, changed = await merge_table(source, target, self._event_ids)
                    await self._finish(target)
            except Exception as error:
                logger.exception("merge_table_failed", table=merge_table.__name__)
                self._report.failures.append(f"{merge_table.__name__}: {error}")
            else:
                self._report.added += added
                self._report.changed += changed
        return self._report

    async def _require_same_migration(self) -> None:
        versions: list[list[str]] = []
        for maker in (self._source, self._target):
            async with maker() as session:
                rows = await session.execute(select(_ALEMBIC_VERSION.c.version_num))
                versions.append(sorted(rows.scalars()))
        source, target = versions
        if source != target or not source:
            raise ValueError(
                f"the databases are at different migrations: source {source}, target {target}; "
                "migrate the scratch database to the target's, or deploy the target first"
            )

    async def _find_stored_payloads(self) -> None:
        """Map the source payloads an earlier merge already stored."""
        digest = func.md5(cast(SnapshotPayload.payload, Text))
        columns = select(SnapshotPayload.id, SnapshotPayload.received_at, digest)
        async with self._source() as source:
            wanted: dict[int, PayloadKey] = {
                row[0]: (row[1], row[2]) for row in (await source.execute(columns)).all()
            }
        times = sorted({received_at for received_at, _ in wanted.values()})
        stored: dict[PayloadKey, int] = {}
        async with self._target() as target:
            for start in range(0, len(times), _QUERY_CHUNK):
                chunk = times[start : start + _QUERY_CHUNK]
                rows = await target.execute(
                    columns.where(SnapshotPayload.received_at.in_(chunk))  # type: ignore[attr-defined]
                )
                stored |= {(row[1], row[2]): row[0] for row in rows.all()}
        self._payload_ids = {
            source_id: stored[key] for source_id, key in wanted.items() if key in stored
        }

    async def _source_twins(self) -> dict[int, list[int]]:
        """The source events stored more than once, each with its group's ids."""
        async with self._source() as source:
            groups = await EventMerger(source).find_twin_groups()
        ids = [[event.id for event in group if event.id is not None] for group in groups]
        return {event_id: group for group in ids for event_id in group}

    async def _merge_event(self, source_id: int, twins: list[int] | None) -> None:
        label = f"source event {source_id}"
        try:
            collected = await self._read(source_id)
            label = str(collected)
            if twins is not None:
                raise MergeRefused(f"the source stores the game as events {twins}")
            async with self._target() as target:
                outcome = await self._write_event(target, collected)
                await self._finish(target)
        except MergeRefused as refusal:
            self._report.refused_events.append(f"{label}: {refusal}")
            return
        except Exception as error:
            logger.exception("merge_event_failed", source_event_id=source_id)
            self._report.failures.append(f"{label}: {error}")
            return
        kept = not (outcome.created and self._dry_run)
        self._event_ids[source_id] = outcome.target_id if kept else None
        if kept:
            self._claimed[outcome.target_id] = source_id
        self._new_payloads |= outcome.payload_ids.keys()
        if not self._dry_run:
            self._payload_ids |= outcome.payload_ids
        self._report.added += outcome.added
        self._report.changed += outcome.changed
        self._report.events_matched += not outcome.created
        self._report.refused_ids += outcome.refused_ids
        self._claimed_kickoffs[_pair(collected.event)] += outcome.kickoffs
        if outcome.changed[Changed.KICKOFFS]:
            before, after = outcome.kickoffs
            self._report.moved_kickoffs.append(
                f"{collected}: target event {outcome.target_id} from {before:%Y-%m-%d %H:%M} "
                f"to {after:%Y-%m-%d %H:%M}"
            )
        if outcome.kept_kickoff is not None:
            self._report.kept_kickoffs.append(outcome.kept_kickoff)
        if outcome.conflicting_result is not None:
            self._report.conflicting_results.append(outcome.conflicting_result)

    async def _finish(self, target: AsyncSession) -> None:
        await target.flush()
        if self._dry_run:
            await target.rollback()
        else:
            await target.commit()

    async def _read(self, source_id: int) -> _CollectedEvent:
        async with self._source() as source:
            event = (await source.execute(select(Event).where(Event.id == source_id))).scalar_one()
            external_ids = (
                await source.execute(
                    select(EventExternalId)
                    .where(EventExternalId.event_id == source_id)
                    .order_by(EventExternalId.source)
                )
            ).scalars()
            snapshots = list(
                (
                    await source.execute(
                        select(OddsSnapshot)
                        .where(OddsSnapshot.event_id == source_id)
                        .order_by(OddsSnapshot.id)
                    )
                ).scalars()
            )
            payload_ids = {s.payload_id for s in snapshots if s.payload_id is not None}
            payloads = (
                await source.execute(
                    select(SnapshotPayload)
                    .where(SnapshotPayload.id.in_(payload_ids - self._payload_ids.keys()))  # type: ignore[union-attr]
                    .order_by(SnapshotPayload.id)
                )
            ).scalars()
            prices: dict[int, list[Price]] = defaultdict(list)
            quarantined: dict[int, list[QuarantinedPrice]] = defaultdict(list)
            for model, by_snapshot in ((Price, prices), (QuarantinedPrice, quarantined)):
                rows = await source.execute(
                    select(model)
                    .join(OddsSnapshot, model.snapshot_id == OddsSnapshot.id)  # type: ignore[arg-type]
                    .where(OddsSnapshot.event_id == source_id)
                    .order_by(model.id)
                )
                for row in rows.scalars():
                    by_snapshot[row.snapshot_id].append(row)
            return _CollectedEvent(
                event=event,
                external_ids=list(external_ids),
                postponement=await source.get(EventPostponement, source_id),
                sibling_starts=await _sibling_starts(source, event),
                snapshots=snapshots,
                prices=prices,
                quarantined=quarantined,
                payloads=list(payloads),
            )

    async def _write_event(self, target: AsyncSession, collected: _CollectedEvent) -> _EventOutcome:
        outcome = _EventOutcome()
        await lock_game(target, collected.event)
        event = await self._find(target, collected)
        if event is None:
            event = await _create(target, collected, outcome)
        else:
            # Other jobs settle and move this event while the merge runs.
            await target.refresh(event, with_for_update=True)
            stored_kickoff = event.commence_time
            await _record_ids(target, event, collected, outcome)
            await _update_event(target, event, collected, outcome)
            outcome.kickoffs = (stored_kickoff, event.commence_time)
        assert event.id is not None
        outcome.target_id = event.id
        await self._add_snapshots(target, event.id, collected, outcome)
        return outcome

    async def _find(self, target: AsyncSession, collected: _CollectedEvent) -> Event | None:
        """The target event the collected one is, by the resolver's rules: an external id (an MLB
        ``gamePk`` among them), else league, teams and kick-off window."""
        ids = [(row.source, row.external_id) for row in collected.external_ids]
        holders: set[int] = set()
        if ids:
            rows = await target.execute(
                select(EventExternalId.event_id).where(
                    tuple_(EventExternalId.source, EventExternalId.external_id).in_(ids)
                )
            )
            holders = set(rows.scalars())
        if len(holders) > 1:
            raise MergeRefused(
                f"its external ids are held by target events {sorted(holders)}; "
                "merge them first if they are one game"
            )
        if holders:
            event = await target.get(Event, holders.pop())
        else:
            start = collected.event.commence_time
            if collected.event.sport_key != MLB_SPORT_KEY and any(
                abs(kickoff - start) <= EVENT_MATCH_WINDOW
                for kickoff in self._claimed_kickoffs[_pair(collected.event)]
            ):
                raise MergeRefused("its target event is already matched by another source event")
            found = await find_event(target, _listed(collected))
            event = found.event if found is not None else None
        if event is None:
            return None
        assert event.id is not None
        if (claimed_by := self._claimed.get(event.id)) is not None:
            raise MergeRefused(
                f"target event {event.id} is already matched by source event {claimed_by}"
            )
        if collected.game_pk is not None:
            check = await check_external_id(target, event, Source.MLB_STATS_API, collected.game_pk)
            if check.refused:
                raise MergeRefused(
                    f"target event {event.id} is gamePk {check.other}, not {collected.game_pk}"
                )
        return event

    async def _add_snapshots(
        self,
        target: AsyncSession,
        event_id: int,
        collected: _CollectedEvent,
        outcome: _EventOutcome,
    ) -> None:
        """Add the snapshots whose key the event lacks, with their prices and payloads."""
        rows = await target.execute(
            select(OddsSnapshot.source, OddsSnapshot.market, OddsSnapshot.snapshot_time).where(
                OddsSnapshot.event_id == event_id
            )
        )
        stored: set[SnapshotKey] = {(row[0], row[1], row[2]) for row in rows.all()}
        missing = [
            snapshot
            for snapshot in collected.snapshots
            if (snapshot.source, snapshot.market, snapshot.snapshot_time) not in stored
        ]
        if not missing:
            return
        outcome.payload_ids = await _add_payloads(target, collected, missing)
        known = self._payload_ids | outcome.payload_ids
        added = [
            OddsSnapshot(
                **snapshot.model_dump(exclude={"id", "event_id", "payload_id"}),
                event_id=event_id,
                payload_id=None if snapshot.payload_id is None else known[snapshot.payload_id],
            )
            for snapshot in missing
        ]
        target.add_all(added)
        await target.flush()
        outcome.added[Added.SNAPSHOTS] = len(added)
        outcome.added[Added.PRICES] = await _add_prices(
            target, Price, missing, added, collected.prices
        )
        outcome.added[Added.QUARANTINED_PRICES] = await _add_prices(
            target, QuarantinedPrice, missing, added, collected.quarantined
        )


def _pair(event: Event) -> tuple[str, str, str]:
    return event.sport_key, event.home_team, event.away_team


async def _sibling_starts(source: AsyncSession, event: Event) -> tuple[datetime, ...]:
    """The starts of the pair's other games that MLB day, which tell a doubleheader's apart."""
    if event.sport_key != MLB_SPORT_KEY:
        return ()
    starts = await source.execute(
        select(Event.commence_time).where(
            Event.sport_key == event.sport_key,
            Event.home_team == event.home_team,
            Event.away_team == event.away_team,
            Event.id != event.id,
        )
    )
    day = mlb_date(event.commence_time)
    return tuple(start for start in starts.scalars() if mlb_date(start) == day)


def _listed(collected: _CollectedEvent) -> ListedGame:
    event = collected.event
    mlb_game: ResolvedGame | None = None
    if event.sport_key == MLB_SPORT_KEY:
        if collected.game_pk is None:
            raise MergeRefused("it is an MLB event with no gamePk, and no target event holds an id")
        mlb_game = ResolvedGame(
            int(collected.game_pk),
            ResolutionRule.SCHEDULE,
            event.commence_time,
            collected.sibling_starts,
        )
    return ListedGame(
        source=_schedule_source(collected) or Source.ODDS_API,
        sport_key=event.sport_key,
        sport_title=event.sport_title,
        home_team=event.home_team,
        away_team=event.away_team,
        commence_time=event.commence_time,
        mlb_game=mlb_game,
    )


def _schedule_source(collected: _CollectedEvent) -> Source | None:
    """The source the collected kick-off follows: the best its league ranks that holds an id on
    the event."""
    held = {row.source for row in collected.external_ids}
    order = KICKOFF_AUTHORITY.get(collected.event.sport_key, ())  # type: ignore[call-overload]
    return next((source for source in order if source in held), None)


async def _create(
    target: AsyncSession, collected: _CollectedEvent, outcome: _EventOutcome
) -> Event:
    event = Event(**collected.event.model_dump(exclude={"id"}))
    target.add(event)
    await target.flush()
    assert event.id is not None
    target.add_all(
        EventExternalId(**row.model_dump(exclude={"event_id"}), event_id=event.id)
        for row in collected.external_ids
    )
    if collected.postponement is not None:
        target.add(_postponement(collected.postponement, event.id))
    await target.flush()
    outcome.created = True
    outcome.added[Added.EVENTS] = 1
    outcome.added[Added.EXTERNAL_IDS] = len(collected.external_ids)
    return event


def _postponement(row: EventPostponement, event_id: int) -> EventPostponement:
    return EventPostponement(
        event_id=event_id, postponed_from=row.postponed_from, recorded_at=row.recorded_at
    )


async def _record_ids(
    target: AsyncSession, event: Event, collected: _CollectedEvent, outcome: _EventOutcome
) -> None:
    """Record the collected ids on a stored event, noting the ones it refuses."""
    for row in collected.external_ids:
        check = await check_external_id(target, event, row.source, row.external_id)
        if check.decision is IdDecision.HELD:
            continue
        if check.decision is IdDecision.REPLACES:
            current = await target.get(EventExternalId, (row.source, check.other))
            if current is not None and current.created_at >= row.created_at:
                continue
        if row.source is Source.MLB_STATS_API:
            recorded = await record_game_pk(target, event, int(row.external_id))
        else:
            recorded = await record_external_id(target, event, row.source, row.external_id)
        if not recorded:
            outcome.refused_ids.append(
                f"{collected}: {row.source.value} id {row.external_id}; "
                f"target event {event.id} holds {check.other}"
            )
            continue
        stored = await target.get(EventExternalId, (row.source, row.external_id))
        assert stored is not None
        stored.created_at = row.created_at
        outcome.added[Added.EXTERNAL_IDS] += 1


async def _update_event(
    target: AsyncSession, event: Event, collected: _CollectedEvent, outcome: _EventOutcome
) -> None:
    """Apply the collected kick-off, then its status or result, to a stored event."""
    found = collected.event
    assert event.id is not None
    if _has_result(found):
        outcome.conflicting_result = _result_conflict(event, collected)
        if outcome.conflicting_result is None:
            await _add_result(target, event, collected, outcome)
        return
    if event.status is EventStatus.FINAL or found.status is EventStatus.FINAL:
        return
    # A target that is collecting corrects its own upcoming events, so any update of the event since
    # the collector learned its kick-off keeps the stored one.
    learned_at = _learned_at(collected)
    if (
        learned_at > event.updated_at
        and not await _heard_since(target, event, learned_at)
        and await _move(target, event, collected, now=learned_at)
    ):
        outcome.changed[Changed.KICKOFFS] = 1
    # A status describes a game at one kick-off. SCHEDULED is no news: only a kick-off move returns
    # an event to it. UNMATCHED is the operator's word about an event of one database.
    if (
        found.status not in (EventStatus.SCHEDULED, EventStatus.UNMATCHED, event.status)
        and event.commence_time == found.commence_time
        and event.status.can_become(found.status)
    ):
        await OddsWriter(target).update_event_status(event.id, found.status)
        outcome.changed[Changed.STATUSES] = 1


async def _add_result(
    target: AsyncSession, event: Event, collected: _CollectedEvent, outcome: _EventOutcome
) -> None:
    """Give a stored event the collected result, and the kick-off it was played at when the stored
    one is out of date. A result alone does not date a game, since a results job may settle an
    event hours from its real start, so only a later kick-off that nothing in the target
    contradicts is taken; an hour's difference left over withholds the result."""
    found = collected.event
    assert event.id is not None
    later_by = found.commence_time - event.commence_time
    # A small gap on a settled event may be one an earlier merge kept, on evidence the result has
    # since overwritten (``_heard_since``).
    smallest = POSTPONEMENT_MIN_DELAY if _has_result(event) else timedelta(microseconds=1)
    if later_by >= smallest and not await _heard_since(target, event, _learned_at(collected)):
        # Refused as of when it was learned, a game that did not take place at its stored kick-off
        # is a postponement, which any ranked source may report.
        for now in (_learned_at(collected), event.commence_time):
            if await _move(target, event, collected, now=now):
                outcome.changed[Changed.KICKOFFS] = 1
                break
    difference = abs(event.commence_time - found.commence_time)
    if difference:
        line = f"{collected}: target event {event.id} has {event.commence_time:%Y-%m-%d %H:%M}"
        if difference >= POSTPONEMENT_MIN_DELAY:
            settled = event.status is EventStatus.FINAL
            outcome.conflicting_result = line + ("" if settled else ", result not added")
            return
        outcome.kept_kickoff = line
    if not _has_result(event):
        await OddsWriter(target).update_event_status(
            event.id, EventStatus.FINAL, found.home_score, found.away_score
        )
        event.completed_at = found.completed_at
        outcome.added[Added.RESULTS] = 1


def _has_result(event: Event) -> bool:
    return (
        event.status is EventStatus.FINAL
        and event.home_score is not None
        and event.away_score is not None
    )


def _result_conflict(event: Event, collected: _CollectedEvent) -> str | None:
    """Why the stored event cannot take the collected result, if it cannot."""
    found = collected.event
    if _has_result(event):
        if (event.home_score, event.away_score) == (found.home_score, found.away_score):
            return None
        return (
            f"{collected}: collected {found.home_score}-{found.away_score}, "
            f"target event {event.id} keeps {event.home_score}-{event.away_score}"
        )
    if not event.status.can_become(EventStatus.FINAL):
        return f"{collected}: target event {event.id} is {event.status.value}, result not added"
    return None


async def _move(
    target: AsyncSession, event: Event, collected: _CollectedEvent, *, now: datetime
) -> bool:
    """Offer the collected kick-off to ``move_kickoff`` as its source reported it at ``now``."""
    source = _schedule_source(collected)
    if source is None:
        return False
    postponement = collected.postponement
    already_postponed = await target.get(EventPostponement, event.id) is not None
    if not await move_kickoff(target, event, source, collected.event.commence_time, now=now):
        return False
    await target.flush()
    if already_postponed:
        return True
    assert event.id is not None
    if postponement is not None:
        await target.merge(_postponement(postponement, event.id))
    elif collected.event.status is EventStatus.FINAL:
        # The collector saw this game rescheduled before it kicked off, not postponed.
        recorded = await target.get(EventPostponement, event.id)
        if recorded is not None:
            await target.delete(recorded)
    return True


def _learned_at(collected: _CollectedEvent) -> datetime:
    """A time by which the collector knew the kick-off. An update that leaves an event SCHEDULED
    is its creation or a move; any other may be a status change, which says nothing of it."""
    if collected.postponement is not None:
        return collected.postponement.recorded_at
    event = collected.event
    return event.updated_at if event.status is EventStatus.SCHEDULED else event.created_at


async def _heard_since(target: AsyncSession, event: Event, when: datetime) -> bool:
    """Whether the target certainly learned the event's kick-off after ``when``. The last update of
    an event that is not SCHEDULED may be a status change, so it shows nothing."""
    if event.status is EventStatus.SCHEDULED and event.updated_at > when:
        return True
    listed_at = await _last_listed(target, event)
    return listed_at is not None and listed_at > when


async def _last_listed(target: AsyncSession, event: Event) -> datetime | None:
    """When the target last stored a snapshot of the event from a source that ranks for its
    kick-off."""
    order = KICKOFF_AUTHORITY.get(event.sport_key, ())  # type: ignore[call-overload]
    return await target.scalar(
        select(func.max(OddsSnapshot.created_at)).where(
            OddsSnapshot.event_id == event.id,
            OddsSnapshot.source.in_(order),  # type: ignore[union-attr]
        )
    )


async def _add_payloads(
    target: AsyncSession, collected: _CollectedEvent, snapshots: Sequence[OddsSnapshot]
) -> dict[int, int]:
    """Add the payloads of ``snapshots`` that the target lacks; their target ids by source id."""
    wanted = {snapshot.payload_id for snapshot in snapshots}
    payloads = [row for row in collected.payloads if row.id in wanted]
    added = [SnapshotPayload(payload=row.payload, received_at=row.received_at) for row in payloads]
    target.add_all(added)
    await target.flush()
    return {
        old.id: new.id
        for old, new in zip(payloads, added, strict=True)
        if old.id is not None and new.id is not None
    }


async def _add_prices[P: (Price, QuarantinedPrice)](
    target: AsyncSession,
    model: type[P],
    collected: Sequence[OddsSnapshot],
    added: Sequence[OddsSnapshot],
    prices: dict[int, list[P]],
) -> int:
    rows = [
        price.model_dump(exclude={"id", "snapshot_id"}) | {"snapshot_id": new.id}
        for old, new in zip(collected, added, strict=True)
        for price in prices.get(old.id or 0, ())
    ]
    if rows:
        await target.execute(insert(model), rows)
    return len(rows)


async def merge_collected(source_url: str, target_url: str, *, dry_run: bool) -> MergeReport:
    """Merge the database at ``source_url`` into the one at ``target_url``.

    Raises:
        ValueError: when both URLs are the same, or the databases are at different migrations.
    """
    if source_url == target_url:
        raise ValueError("the source and the target are the same database")
    source_engine = create_async_engine(
        source_url, connect_args={"server_settings": {"default_transaction_read_only": "on"}}
    )
    target_engine = create_async_engine(target_url)
    try:
        return await CollectedDataMerger(
            async_sessionmaker(source_engine, expire_on_commit=False),
            async_sessionmaker(target_engine, expire_on_commit=False),
            dry_run=dry_run,
        ).merge()
    finally:
        await source_engine.dispose()
        await target_engine.dispose()
