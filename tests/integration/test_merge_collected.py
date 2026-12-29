"""Integration tests for merging a collector's database into another."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from click.testing import Result
from odds_cli.commands import merge_collected as merge_cli
from odds_core.bet_models import Bet, CandidateDecision
from odds_core.epl_data_models import EspnGame
from odds_core.injury_models import InjuryReport, InjuryStatus
from odds_core.mlb_data_models import MlbProbablePitchers
from odds_core.models import (
    Event,
    EventExternalId,
    EventPostponement,
    EventStatus,
    FetchLog,
    OddsSnapshot,
    Price,
    SnapshotPayload,
)
from odds_core.quarantined_price_models import QuarantinedPrice, QuarantineReason
from odds_core.vocabulary import Market, PriceOutcome, Side, Source, TimeBasis
from odds_lambda import merge_collected as merge_module
from odds_lambda.betting import settle_bets
from odds_lambda.merge_collected import CollectedDataMerger, MergeReport
from odds_lambda.merge_collected_context import Added, Changed
from py_pglite.config import PGliteConfig
from py_pglite.manager import PGliteManager
from py_pglite.sqlalchemy.manager_async import SQLAlchemyAsyncPGliteManager
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlmodel import SQLModel
from typer.testing import CliRunner

from tests.test_helpers import make_epl_event, make_nba_event

KICKOFF = datetime(2026, 8, 22, 15, 0, tzinfo=UTC)
# When the target last heard about its events, before the collector started.
STORED = KICKOFF - timedelta(days=10)
COLLECTED = KICKOFF - timedelta(days=2)
SessionMaker = async_sessionmaker[AsyncSession]


async def _set_migration(engine: AsyncEngine, version: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
        await conn.execute(text("CREATE TABLE alembic_version (version_num text)"))
        await conn.execute(text(f"INSERT INTO alembic_version VALUES ('{version}')"))


@pytest.fixture(scope="module")
async def source_engine(
    pglite_config: PGliteConfig, start_pglite_manager: Callable[[PGliteManager], None]
) -> AsyncGenerator[AsyncEngine]:
    manager = SQLAlchemyAsyncPGliteManager(replace(pglite_config))
    try:
        start_pglite_manager(manager)
        assert await manager.wait_for_ready()
        engine = manager.get_engine()
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        await _set_migration(engine, "abc")
        yield engine
    finally:
        await manager.stop()


@pytest.fixture
async def source(
    source_engine: AsyncEngine,
    pglite_async_engine: AsyncEngine,
    pglite_async_session: AsyncSession,
) -> AsyncGenerator[SessionMaker]:
    tables = ", ".join(f'"{table.name}"' for table in SQLModel.metadata.sorted_tables)
    async with source_engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    await _set_migration(pglite_async_engine, "abc")
    yield async_sessionmaker(source_engine, expire_on_commit=False)
    async with pglite_async_engine.begin() as conn:
        await conn.execute(text("DROP TABLE alembic_version"))


@pytest.fixture
def target(pglite_async_engine: AsyncEngine, pglite_async_session: AsyncSession) -> SessionMaker:
    return async_sessionmaker(pglite_async_engine, expire_on_commit=False)


async def _add(maker: SessionMaker, *rows: SQLModel) -> None:
    async with maker() as session:
        for row in rows:
            session.add(row)
            await session.flush()
        await session.commit()


async def _all[T: SQLModel](maker: SessionMaker, model: type[T]) -> list[T]:
    async with maker() as session:
        return list((await session.execute(select(model).order_by(model.id))).scalars())  # type: ignore[attr-defined]


async def _event(maker: SessionMaker, event_id: int) -> Event:
    async with maker() as session:
        return (await session.execute(select(Event).where(Event.id == event_id))).scalar_one()


async def _merge(source: SessionMaker, target: SessionMaker, dry_run: bool = False) -> MergeReport:
    return await CollectedDataMerger(source, target, dry_run=dry_run).merge()


def _id(event_id: int, external_id: str, source: Source = Source.ODDSPORTAL) -> EventExternalId:
    return EventExternalId(
        source=source, external_id=external_id, event_id=event_id, created_at=COLLECTED
    )


def _event_row(event_id: int, at: datetime = STORED, **fields: object) -> Event:
    return make_epl_event(
        event_id, **{"commence_time": KICKOFF, "created_at": at, "updated_at": at} | fields
    )


def _snapshot(
    snapshot_id: int,
    event_id: int,
    hours_before: float = 1,
    market: Market = Market.ONE_X_TWO,
    payload_id: int | None = None,
    source: Source = Source.ODDSPORTAL,
) -> OddsSnapshot:
    at = KICKOFF - timedelta(hours=hours_before)
    return OddsSnapshot(
        id=snapshot_id,
        event_id=event_id,
        snapshot_time=at,
        created_at=at + timedelta(seconds=5),
        source=source,
        market=market,
        time_basis=TimeBasis.OBSERVED,
        payload_id=payload_id,
    )


def _price(snapshot_id: int, price: str = "2.5") -> Price:
    return Price(
        snapshot_id=snapshot_id,
        bookmaker="bet365",
        outcome=PriceOutcome.HOME,
        side=Side.BACK,
        price=Decimal(price),
    )


def _payload(payload_id: int) -> SnapshotPayload:
    return SnapshotPayload(
        id=payload_id,
        payload={"b": payload_id, "a": 1},
        received_at=COLLECTED + timedelta(microseconds=payload_id),
    )


async def _state(maker: SessionMaker) -> dict[str, list[dict[str, object]]]:
    """Every row of the merged tables."""
    models = (Event, OddsSnapshot, Price, QuarantinedPrice, SnapshotPayload, EspnGame, InjuryReport)
    rows = {m.__name__: [r.model_dump() for r in await _all(maker, m)] for m in models}
    async with maker() as session:
        ids = (await session.execute(select(EventExternalId))).scalars()
        rows["ids"] = sorted((r.model_dump() for r in ids), key=str)
    return rows


class TestEventMatching:
    async def test_matches_by_external_id_under_different_event_ids(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1, home_team="Everton", away_team="Fulham"))
        await _add(target, _event_row(7), _id(7, "op1"))
        await _add(source, _event_row(1), _id(1, "op1"), _snapshot(1, 1), _price(1))

        report = await _merge(source, target)

        assert (report.events_matched, report.added[Added.EVENTS]) == (1, 0)
        assert [s.event_id for s in await _all(target, OddsSnapshot)] == [7]

    async def test_matches_by_teams_and_kickoff_and_records_the_id(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(7))
        await _add(source, _event_row(1), _id(1, "op1"))

        report = await _merge(source, target)

        assert report.added[Added.EXTERNAL_IDS] == 1
        async with target() as session:
            row = await session.get(EventExternalId, (Source.ODDSPORTAL, "op1"))
        assert row is not None
        assert (row.event_id, row.created_at) == (7, COLLECTED)

    async def test_creates_an_event_the_target_lacks(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        final = _event_row(
            4,
            COLLECTED,
            status=EventStatus.FINAL,
            home_score=2,
            away_score=1,
            completed_at=KICKOFF + timedelta(hours=2),
        )
        postponed = EventPostponement(
            event_id=4, postponed_from=KICKOFF - timedelta(days=1), recorded_at=COLLECTED
        )
        await _add(source, final, postponed, _id(4, "op1"), _snapshot(1, 4))

        report = await _merge(source, target)

        assert report.added[Added.EVENTS] == 1
        (event,) = await _all(target, Event)
        assert event.model_dump(exclude={"id"}) == final.model_dump(exclude={"id"})
        async with target() as session:
            row = await session.get(EventPostponement, event.id)
        assert row is not None
        assert row.recorded_at == COLLECTED

    async def test_refuses_an_event_whose_ids_two_target_events_hold(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1), _id(1, "op1"))
        await _add(target, _event_row(2), _id(2, "bf1", Source.BETFAIR))
        await _add(source, _event_row(1), _id(1, "op1"), _id(1, "bf1", Source.BETFAIR))
        await _add(source, _snapshot(1, 1))
        await _add(source, _event_row(2, home_team="Everton"), _snapshot(2, 2))

        report = await _merge(source, target)

        assert report.has_problems
        assert "[1, 2]" in report.refused_events[0]
        assert report.added[Added.EVENTS] == 1
        assert len(await _all(target, OddsSnapshot)) == 1

    async def test_refuses_a_game_the_source_stores_twice(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(source, _event_row(1), _event_row(2))

        report = await _merge(source, target)

        assert len(report.refused_events) == 2
        assert await _all(target, Event) == []

    async def test_refuses_a_second_source_event_for_one_target_event(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1))
        early, late = KICKOFF - timedelta(minutes=90), KICKOFF + timedelta(minutes=90)
        await _add(source, _event_row(1, commence_time=early), _event_row(2, commence_time=late))

        report = await _merge(source, target)

        assert report.events_matched == 1
        assert "already matched by" in report.refused_events[0]

    async def test_doubleheader_games_stay_apart(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        def game(event_id: int, start: datetime) -> Event:
            return Event(
                id=event_id,
                sport_key="baseball_mlb",
                sport_title="MLB",
                commence_time=start,
                home_team="New York Yankees",
                away_team="Boston Red Sox",
            )

        second = KICKOFF + timedelta(hours=1, minutes=50)
        await _add(target, game(1, KICKOFF), _id(1, "100", Source.MLB_STATS_API))
        await _add(source, game(1, second), _id(1, "200", Source.MLB_STATS_API))

        report = await _merge(source, target)

        assert report.added[Added.EVENTS] == 1
        assert len(await _all(target, Event)) == 2

    async def test_keeps_the_stored_id_when_a_source_issued_two(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1), _id(1, "op1"))
        await _add(source, _event_row(1), _id(1, "op2"), _snapshot(1, 1))

        report = await _merge(source, target)

        assert len(report.refused_ids) == 1
        assert report.added[Added.SNAPSHOTS] == 1
        async with target() as session:
            ids = (await session.execute(select(EventExternalId.external_id))).scalars().all()
        assert ids == ["op1"]

    async def test_an_older_odds_api_id_does_not_replace_a_newer_one(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        newer = _id(1, "new", Source.ODDS_API)
        newer.created_at = COLLECTED + timedelta(days=1)
        await _add(target, _event_row(1), newer)
        await _add(source, _event_row(1), _id(1, "old", Source.ODDS_API))

        await _merge(source, target)

        async with target() as session:
            ids = (await session.execute(select(EventExternalId.external_id))).scalars().all()
        assert ids == ["new"]

    async def test_a_newer_odds_api_id_replaces_an_older_one(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        older = _id(1, "old", Source.ODDS_API)
        older.created_at = STORED
        await _add(target, _event_row(1), older)
        await _add(source, _event_row(1), _id(1, "new", Source.ODDS_API))

        await _merge(source, target)

        async with target() as session:
            ids = (await session.execute(select(EventExternalId.external_id))).scalars().all()
        assert ids == ["new"]


class TestSnapshots:
    async def test_adds_only_the_missing_snapshots_and_leaves_the_stored_ones(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(7), _id(7, "op1"))
        await _add(target, _snapshot(90, 7, 3), _price(90, "9.0"), _snapshot(91, 7, 2), _price(91))
        await _add(source, _event_row(1), _id(1, "op1"))
        await _add(source, _snapshot(1, 1, 3), _price(1, "2.0"), _snapshot(2, 1, 1), _price(2))
        stored = _snapshot(90, 7, 3).model_dump()

        report = await _merge(source, target)

        assert (report.added[Added.SNAPSHOTS], report.added[Added.PRICES]) == (1, 1)
        snapshots = {s.id: s for s in await _all(target, OddsSnapshot)}
        assert len(snapshots) == 3
        assert snapshots[90].model_dump() == stored
        assert {p.price for p in await _all(target, Price) if p.snapshot_id == 90} == {
            Decimal("9.0")
        }

    async def test_keeps_times_quarantined_prices_and_payloads(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        pulled = QuarantinedPrice(
            **_price(1).model_dump(exclude={"id"}),
            reason=QuarantineReason.PULLED,
            quarantined_at=COLLECTED,
        )
        await _add(source, _event_row(1), _payload(5), _snapshot(1, 1, payload_id=5), pulled)

        await _merge(source, target)

        (snapshot,) = await _all(target, OddsSnapshot)
        assert snapshot.snapshot_time == KICKOFF - timedelta(hours=1)
        assert snapshot.created_at == snapshot.snapshot_time + timedelta(seconds=5)
        (quarantined,) = await _all(target, QuarantinedPrice)
        assert (quarantined.snapshot_id, quarantined.reason) == (
            snapshot.id,
            QuarantineReason.PULLED,
        )
        assert quarantined.quarantined_at == COLLECTED
        (payload,) = await _all(target, SnapshotPayload)
        assert (snapshot.payload_id, payload.payload) == (payload.id, {"b": 5, "a": 1})
        assert payload.received_at == _payload(5).received_at

    async def test_a_payload_shared_between_events_stays_shared(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(source, _payload(5), _event_row(1), _event_row(2, home_team="Everton"))
        await _add(source, _snapshot(1, 1, payload_id=5), _snapshot(2, 2, payload_id=5))
        dry = await _merge(source, target, dry_run=True)

        report = await _merge(source, target)

        assert report.added[Added.PAYLOADS] == dry.added[Added.PAYLOADS] == 1
        (payload,) = await _all(target, SnapshotPayload)
        assert {s.payload_id for s in await _all(target, OddsSnapshot)} == {payload.id}

    async def test_a_later_merge_reuses_a_payload_already_stored(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(source, _payload(5), _event_row(1), _snapshot(1, 1, payload_id=5))
        await _merge(source, target)
        await _add(source, _snapshot(2, 1, market=Market.TOTALS, payload_id=5))

        report = await _merge(source, target)

        assert (report.added[Added.SNAPSHOTS], report.added[Added.PAYLOADS]) == (1, 0)
        assert len(await _all(target, SnapshotPayload)) == 1


def _final(event_id: int, home: int = 2, away: int = 1, **fields: object) -> Event:
    ended = KICKOFF + timedelta(hours=2)
    return _event_row(
        event_id,
        COLLECTED,
        **{
            "status": EventStatus.FINAL,
            "home_score": home,
            "away_score": away,
            "completed_at": ended,
            "updated_at": ended,
        }
        | fields,
    )


class TestResults:
    async def test_a_result_reaches_a_stored_event_and_its_open_bet_settles(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        bet = Bet(
            event_id=1,
            market="1x2",
            selection="home",
            bookmaker="bet365",
            price_decimal=2.5,
            stake=10.0,
            bankroll_before=100.0,
        )
        await _add(target, _event_row(1, status=EventStatus.LIVE), bet)
        await _add(source, _final(5))

        report = await _merge(source, target)

        event = await _event(target, 1)
        assert (event.status, event.home_score, event.away_score) == (EventStatus.FINAL, 2, 1)
        assert event.completed_at == KICKOFF + timedelta(hours=2)
        assert report.added[Added.RESULTS] == 1
        (open_bet,) = await _all(target, Bet)
        assert open_bet.settled_at is None
        async with target() as session:
            assert len(await settle_bets(session)) == 1
            assert await session.scalar(select(func.count()).select_from(CandidateDecision)) == 0

    async def test_a_stored_result_is_kept_and_the_conflict_reported(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _final(1, 0, 0))
        await _add(source, _final(5, 2, 1), _snapshot(1, 5))

        report = await _merge(source, target)

        assert "collected 2-1, target event 1 keeps 0-0" in report.conflicting_results[0]
        assert report.has_problems
        assert report.added[Added.SNAPSHOTS] == 1
        event = await _event(target, 1)
        assert (event.home_score, event.away_score) == (0, 0)

    @pytest.mark.parametrize(
        ("stored", "collected", "expected"),
        [
            (EventStatus.SCHEDULED, EventStatus.POSTPONED, EventStatus.POSTPONED),
            (EventStatus.SCHEDULED, EventStatus.CANCELLED, EventStatus.CANCELLED),
            (EventStatus.LIVE, EventStatus.SCHEDULED, EventStatus.LIVE),
            (EventStatus.CANCELLED, EventStatus.LIVE, EventStatus.CANCELLED),
            (EventStatus.SCHEDULED, EventStatus.UNMATCHED, EventStatus.SCHEDULED),
        ],
    )
    async def test_other_statuses_follow_the_allowed_moves(
        self,
        source: SessionMaker,
        target: SessionMaker,
        stored: EventStatus,
        collected: EventStatus,
        expected: EventStatus,
    ) -> None:
        await _add(target, _event_row(1, status=stored))
        await _add(source, _event_row(5, COLLECTED, status=collected))

        await _merge(source, target)

        assert (await _event(target, 1)).status is expected


class TestKickoffs:
    @pytest.fixture
    async def moved(self, source: SessionMaker, target: SessionMaker) -> datetime:
        """The collector learned of a new start for a stored event."""
        start = KICKOFF + timedelta(days=1)
        await _add(target, _event_row(1), _id(1, "op1"))
        await _add(source, _event_row(5, COLLECTED, commence_time=start), _id(5, "op1"))
        return start

    async def test_a_newer_kickoff_from_the_schedule_source_moves_the_event(
        self, source: SessionMaker, target: SessionMaker, moved: datetime
    ) -> None:
        report = await _merge(source, target)

        assert report.changed[Changed.KICKOFFS] == 1
        assert (await _event(target, 1)).commence_time == moved

    async def test_a_target_that_moved_the_event_since_keeps_its_kickoff(
        self, source: SessionMaker, target: SessionMaker, moved: datetime
    ) -> None:
        async with target() as session:
            event = (await session.execute(select(Event))).scalar_one()
            event.updated_at = COLLECTED + timedelta(hours=1)
            await session.commit()

        report = await _merge(source, target)

        assert report.changed[Changed.KICKOFFS] == 0

    async def test_a_target_the_schedule_source_listed_since_keeps_its_kickoff(
        self, source: SessionMaker, target: SessionMaker, moved: datetime
    ) -> None:
        await _add(target, _snapshot(1, 1, hours_before=2))

        report = await _merge(source, target)

        assert report.changed[Changed.KICKOFFS] == 0

    async def test_a_lower_source_does_not_move_a_better_sources_kickoff(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1), _id(1, "op1"), _id(1, "oa1", Source.ODDS_API))
        start = KICKOFF + timedelta(hours=1)
        await _add(source, _event_row(5, COLLECTED, commence_time=start))
        await _add(source, _id(5, "oa1", Source.ODDS_API))

        report = await _merge(source, target)

        assert report.changed[Changed.KICKOFFS] == 0

    async def test_a_postponement_after_kickoff_keeps_its_record_and_the_result(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        start, learned = KICKOFF + timedelta(days=2), KICKOFF + timedelta(hours=3)
        await _add(target, _event_row(1, status=EventStatus.LIVE), _id(1, "op1"))
        await _add(source, _final(5, commence_time=start), _id(5, "op1"))
        await _add(
            source, EventPostponement(event_id=5, postponed_from=KICKOFF, recorded_at=learned)
        )

        report = await _merge(source, target)

        assert (report.changed[Changed.KICKOFFS], report.added[Added.RESULTS]) == (1, 1)
        event = await _event(target, 1)
        assert (event.commence_time, event.status) == (start, EventStatus.FINAL)
        async with target() as session:
            row = await session.get(EventPostponement, 1)
        assert row is not None
        assert (row.postponed_from, row.recorded_at) == (KICKOFF, learned)

    async def test_a_finished_games_kickoff_wins_over_a_better_sources_stale_one(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        played = KICKOFF + timedelta(hours=26)
        # The target's own status job set the event LIVE at the kick-off it still had.
        stored = _event_row(1, status=EventStatus.LIVE, updated_at=KICKOFF)
        await _add(target, stored, _id(1, "op1"), _id(1, "oa1", Source.ODDS_API))
        ended = played + timedelta(hours=2)
        final = _final(5, commence_time=played, completed_at=ended, updated_at=ended)
        await _add(source, final, _id(5, "oa1", Source.ODDS_API))

        report = await _merge(source, target)

        assert not report.has_problems
        assert len(report.moved_kickoffs) == 1
        event = await _event(target, 1)
        assert (event.commence_time, event.status) == (played, EventStatus.FINAL)
        async with target() as session:
            assert await session.get(EventPostponement, 1) is None

    async def test_a_result_is_withheld_when_the_target_has_the_game_still_to_come(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        later = KICKOFF + timedelta(days=21)
        await _add(target, _event_row(1, commence_time=later), _id(1, "op1"))
        await _add(source, _final(5), _id(5, "op1"))

        report = await _merge(source, target)

        assert "result not added" in report.conflicting_results[0]
        event = await _event(target, 1)
        assert (event.commence_time, event.status) == (later, EventStatus.SCHEDULED)

    @pytest.mark.parametrize("minutes", [45, 90])
    @pytest.mark.parametrize("stored", [EventStatus.SCHEDULED, EventStatus.LIVE])
    async def test_a_result_does_not_undo_a_move_the_collector_missed(
        self, source: SessionMaker, target: SessionMaker, stored: EventStatus, minutes: int
    ) -> None:
        start = KICKOFF + timedelta(minutes=minutes)
        event = _event_row(
            1, commence_time=start, status=stored, updated_at=COLLECTED + timedelta(hours=1)
        )
        await _add(target, event, _id(1, "op1"))
        await _add(source, _final(5), _id(5, "op1"))

        report = await _merge(source, target)

        assert (await _event(target, 1)).commence_time == start
        withheld = minutes >= 60
        assert len(report.conflicting_results) == withheld
        assert len(report.kept_kickoffs) == (not withheld)
        assert report.added[Added.RESULTS] == (not withheld)

    async def test_an_event_already_settled_at_a_stale_kickoff_is_moved(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        played = KICKOFF + timedelta(days=1)
        await _add(target, _final(1, updated_at=KICKOFF + timedelta(days=5)), _id(1, "op1"))
        await _add(source, _final(5, commence_time=played), _id(5, "op1"))

        report = await _merge(source, target)

        event = await _event(target, 1)
        assert (event.commence_time, event.status) == (played, EventStatus.FINAL)
        assert (report.changed[Changed.KICKOFFS], report.added[Added.RESULTS]) == (1, 0)

    async def test_a_kickoff_kept_once_is_kept_by_a_second_merge(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1, updated_at=COLLECTED + timedelta(hours=1)), _id(1, "op1"))
        await _add(source, _final(5, commence_time=KICKOFF + timedelta(minutes=30)), _id(5, "op1"))
        first = await _merge(source, target)
        assert first.added[Added.RESULTS] == 1

        again = await _merge(source, target)

        assert (await _event(target, 1)).commence_time == KICKOFF
        assert again.kept_kickoffs == first.kept_kickoffs

    async def test_an_event_settled_later_than_the_collected_kickoff_is_reported(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _final(1, commence_time=KICKOFF + timedelta(days=1)), _id(1, "op1"))
        await _add(source, _final(5), _id(5, "op1"))

        report = await _merge(source, target)

        assert len(report.conflicting_results) == 1

    async def test_a_move_does_not_free_the_event_for_a_second_match(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _event_row(1))
        starts = (KICKOFF - timedelta(minutes=90), KICKOFF + timedelta(minutes=90))
        for event_id, start in enumerate(starts, 1):
            await _add(source, _event_row(event_id, COLLECTED, commence_time=start))
        await _add(source, _id(1, "op1"))
        dry = await _merge(source, target, dry_run=True)

        report = await _merge(source, target)

        assert report == dry
        assert report.changed[Changed.KICKOFFS] == len(report.refused_events) == 1

    @pytest.mark.parametrize("stored", [EventStatus.SCHEDULED, EventStatus.LIVE])
    async def test_a_status_change_at_the_collector_is_not_news_of_the_kickoff(
        self, source: SessionMaker, target: SessionMaker, stored: EventStatus
    ) -> None:
        """The target moved the event after the collector first saw it; the collector then set it
        LIVE at the old kick-off."""
        moved_at = COLLECTED + timedelta(hours=1)
        start = KICKOFF + timedelta(minutes=90)
        event = _event_row(1, commence_time=start, status=stored, updated_at=moved_at)
        await _add(target, event, _id(1, "op1"))
        live = _event_row(5, COLLECTED, status=EventStatus.LIVE, updated_at=KICKOFF)
        await _add(source, live, _id(5, "op1"))

        report = await _merge(source, target)

        assert not report.changed
        kept = await _event(target, 1)
        assert (kept.commence_time, kept.status) == (start, stored)


def _injury(player: str, event_id: int | None) -> InjuryReport:
    return InjuryReport(
        report_time=COLLECTED,
        game_date=date(2026, 8, 22),
        game_time_et="07:00 PM ET",
        matchup="LAL@BOS",
        team="Boston Celtics",
        player_name=player,
        status=InjuryStatus.OUT,
        reason="Knee",
        event_id=event_id,
        created_at=COLLECTED,
    )


def _espn(opponent: str, state: str, status: str) -> EspnGame:
    return EspnGame(
        date=KICKOFF,
        team=f"v {opponent}",
        opponent=opponent,
        competition="Premier League",
        home_away="home",
        status=status,
        state=state,
        season="2026-27",
        created_at=COLLECTED,
    )


class TestContextTables:
    async def test_injuries_are_added_and_linked_to_the_target_event(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, make_nba_event(9, KICKOFF), _injury("Known, A", None))
        await _add(source, make_nba_event(1, KICKOFF))
        await _add(source, _injury("Known, A", 1), _injury("New, B", 1))

        report = await _merge(source, target)

        assert (report.added[Added.INJURY_REPORTS], report.changed[Changed.INJURY_LINKS]) == (1, 1)
        rows = await _all(target, InjuryReport)
        assert [(r.player_name, r.event_id) for r in rows] == [("Known, A", 9), ("New, B", 9)]
        assert rows[1].created_at == COLLECTED

    async def test_probable_pitchers_are_added_once(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        def row(fetched_at: datetime) -> MlbProbablePitchers:
            return MlbProbablePitchers(
                game_pk=1,
                commence_time=KICKOFF,
                fetched_at=fetched_at,
                home_team="New York Yankees",
                away_team="Boston Red Sox",
            )

        await _add(target, row(COLLECTED))
        await _add(source, row(COLLECTED), row(COLLECTED + timedelta(hours=1)))

        assert (await _merge(source, target)).added[Added.PROBABLE_PITCHERS] == 1
        assert len(await _all(target, MlbProbablePitchers)) == 2

    async def test_the_espn_version_further_on_wins(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(target, _espn("Ahead", "post", "Full Time"), _espn("Behind", "pre", "Scheduled"))
        await _add(source, _espn("Ahead", "pre", "Scheduled"), _espn("Behind", "post", "Full Time"))
        await _add(source, _espn("New", "pre", "Scheduled"))

        report = await _merge(source, target)

        assert (report.added[Added.ESPN_GAMES], report.changed[Changed.ESPN_GAMES]) == (1, 1)
        assert [g.status for g in await _all(target, EspnGame)] == [
            "Full Time",
            "Full Time",
            "Scheduled",
        ]

    async def test_fetch_logs_are_not_merged(
        self, source: SessionMaker, target: SessionMaker
    ) -> None:
        await _add(
            source, FetchLog(sport_key="s", events_count=1, bookmakers_count=1, success=True)
        )

        await _merge(source, target)

        assert await _all(target, FetchLog) == []


class TestRuns:
    @pytest.fixture
    async def mixed(self, source: SessionMaker, target: SessionMaker) -> None:
        """A stored event to extend, settle and move, new events, and context rows."""
        await _add(target, _event_row(7), _id(7, "op1"), _snapshot(90, 7, 72), _price(90))
        await _add(source, _payload(5))
        await _add(source, _final(1, commence_time=KICKOFF + timedelta(minutes=30)), _id(1, "op1"))
        await _add(source, _snapshot(1, 1, 72), _price(1), _snapshot(2, 1, payload_id=5), _price(2))
        await _add(source, _event_row(2, home_team="Everton"), _id(2, "op2"))
        await _add(source, _snapshot(3, 2, payload_id=5), _price(3, "7.77"))
        await _add(source, make_nba_event(3, KICKOFF), _injury("New, B", 3))
        await _add(source, _espn("New", "pre", "Scheduled"))

    async def test_a_dry_run_writes_nothing_and_counts_what_the_merge_does(
        self, source: SessionMaker, target: SessionMaker, mixed: None
    ) -> None:
        before = await _state(target)

        dry = await _merge(source, target, dry_run=True)

        assert await _state(target) == before
        real = await _merge(source, target)
        assert real == dry
        assert real.added[Added.SNAPSHOTS] == 2
        assert (
            real.added[Added.RESULTS],
            real.changed[Changed.KICKOFFS],
            real.added[Added.PAYLOADS],
        ) == (1, 1, 1)

    async def test_a_second_run_changes_nothing(
        self, source: SessionMaker, target: SessionMaker, mixed: None
    ) -> None:
        await _merge(source, target)
        before = await _state(target)

        again = await _merge(source, target)

        assert again.events_matched == 3
        again.events_matched = 0
        assert again == MergeReport()
        assert await _state(target) == before

    async def test_a_failed_event_is_rolled_back_and_the_others_merge(
        self,
        source: SessionMaker,
        target: SessionMaker,
        mixed: None,
        pglite_async_engine: AsyncEngine,
    ) -> None:
        async with pglite_async_engine.begin() as conn:
            await conn.execute(
                text("ALTER TABLE prices ADD CONSTRAINT refuse CHECK (price <> 7.77)")
            )

        report = await _merge(source, target)

        assert len(report.failures) == 1
        assert "Everton" in report.failures[0]
        assert report.events_matched == 1
        assert "Everton" not in {e.home_team for e in await _all(target, Event)}
        async with pglite_async_engine.begin() as conn:
            await conn.execute(text("ALTER TABLE prices DROP CONSTRAINT refuse"))
        again = await _merge(source, target)
        assert not again.has_problems
        assert "Everton" in {e.home_team for e in await _all(target, Event)}
        assert len(await _all(target, SnapshotPayload)) == 1

    async def test_databases_at_different_migrations_are_refused(
        self,
        source: SessionMaker,
        target: SessionMaker,
        mixed: None,
        pglite_async_engine: AsyncEngine,
    ) -> None:
        await _set_migration(pglite_async_engine, "xyz")
        before = await _state(target)

        with pytest.raises(ValueError, match="different migrations"):
            await _merge(source, target)

        assert await _state(target) == before


class TestCommand:
    @pytest.fixture
    def run(self, monkeypatch: pytest.MonkeyPatch) -> Callable[[MergeReport], Result]:
        def invoke(report: MergeReport) -> Result:
            async def merge(source: str, target: str, *, dry_run: bool) -> MergeReport:
                return report

            monkeypatch.setattr(merge_cli, "merge_collected", merge)
            return CliRunner().invoke(
                merge_cli.app,
                ["collected", "--source", "postgresql://u:pw@h/a", "--target", "postgresql://h/b"],
            )

        return invoke

    def test_a_clean_merge_exits_0_and_hides_the_password(
        self, run: Callable[[MergeReport], Result]
    ) -> None:
        result = run(MergeReport())

        assert result.exit_code == 0
        assert "pw" not in result.output

    @pytest.mark.parametrize("problem", ["refused_events", "conflicting_results", "failures"])
    def test_a_problem_is_listed_and_exits_1(
        self, run: Callable[[MergeReport], Result], problem: str
    ) -> None:
        result = run(MergeReport(**{problem: ["Arsenal v Chelsea"]}))

        assert result.exit_code == 1
        assert "Arsenal v Chelsea" in result.output

    def test_the_target_must_be_named(self) -> None:
        result = CliRunner().invoke(merge_cli.app, ["collected", "--source", "postgresql://h/a"])

        assert result.exit_code == 2

    async def test_one_database_cannot_be_both(self) -> None:
        with pytest.raises(ValueError, match="same database"):
            await merge_module.merge_collected("postgresql://h/a", "postgresql://h/a", dry_run=True)
