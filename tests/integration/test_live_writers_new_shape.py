"""OddsPortal live and Betfair write snapshots, prices and payloads in the new shape (#672)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from odds_core.close import close_quotes, event_close
from odds_core.models import (
    DataQualityLog,
    Event,
    EventExternalId,
    OddsSnapshot,
    Price,
    SnapshotPayload,
)
from odds_core.vocabulary import Market, MarketStatus, PriceOutcome, Source, TimeBasis
from odds_lambda.betfair.client import BetfairBook, BetfairRunner
from odds_lambda.betfair.constants import SPORT_CONFIG
from odds_lambda.jobs import fetch_betfair_exchange
from odds_lambda.live_events import ListingWrites
from odds_lambda.oddsportal_client import BookmakerPrices
from odds_lambda.storage.writers import OddsWriter
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import FakeBetfairClient, listed_game, store_oddsportal

EPL = "soccer_epl"
HOME, AWAY = "Arsenal", "Chelsea"
KICKOFF = (datetime.now(UTC) + timedelta(days=2)).replace(
    hour=15, minute=0, second=0, microsecond=0
)


def _books(*rows: tuple[str, tuple[float, ...]]) -> list[BookmakerPrices]:
    return [BookmakerPrices(name, prices, None, None) for name, prices in rows]


async def _collect(fetched_at: datetime, start: datetime = KICKOFF) -> ListingWrites:
    """One game's 1x2 and totals."""
    game = listed_game(HOME, AWAY, start, "Kl1AOZN9")
    exchange = BookmakerPrices("Betfair Exchange", (2.1, 3.4, 3.6), (5117, 16, 900), None)
    return await store_oddsportal(
        EPL,
        (game, Market.ONE_X_TWO, [exchange, *_books(("bet365", (2.0, 3.3, 3.5)))]),
        (game, Market.TOTALS, _books(("bet365", (1.9, 1.95)))),
        fetched_at=fetched_at,
    )


async def _all(session: AsyncSession, model: type) -> list[Any]:
    return list((await session.execute(select(model))).scalars().all())


async def _count(session: AsyncSession, model: type) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


async def _external_ids(session: AsyncSession) -> set[tuple[str, str]]:
    return {(row.source.value, row.external_id) for row in await _all(session, EventExternalId)}


class TestOddsPortalLive:
    async def test_writes_each_market_snapshot_with_its_prices_and_payload(
        self, job_session: AsyncSession
    ) -> None:
        scraped = datetime.now(UTC).replace(microsecond=0)

        stats = await _collect(scraped)

        assert (stats.events_created, stats.events_matched, stats.snapshots_stored) == (1, 1, 2)
        snapshots = sorted(await _all(job_session, OddsSnapshot), key=lambda s: s.market)
        assert [(s.source, s.market, s.time_basis) for s in snapshots] == [
            (Source.ODDSPORTAL, Market.ONE_X_TWO, TimeBasis.OBSERVED),
            (Source.ODDSPORTAL, Market.TOTALS, TimeBasis.OBSERVED),
        ]
        payloads = {p.id: p.payload for p in await _all(job_session, SnapshotPayload)}
        assert len({s.payload_id for s in snapshots}) == len(payloads) == 2
        for snapshot in snapshots:
            [envelope] = payloads[snapshot.payload_id]
            assert envelope["source"] == "oddsportal_live"
            assert envelope["oddsportal_event_id"] == "Kl1AOZN9"

        prices = await _all(job_session, Price)
        rows = {
            (p.snapshot_id, p.bookmaker, p.outcome.value, p.line, p.side.value): (
                p.price,
                p.matched,
            )
            for p in prices
        }
        assert len(rows) == 8
        assert rows[(snapshots[0].id, "betfair_exchange", "home", None, "back")] == (
            Decimal("2.1"),
            Decimal("5117"),
        )
        assert rows[(snapshots[0].id, "bet365", "draw", None, "back")] == (Decimal("3.3"), None)
        assert rows[(snapshots[1].id, "bet365", "over", Decimal("2.5"), "back")] == (
            Decimal("1.9"),
            None,
        )

    async def test_records_the_oddsportal_event_id(self, job_session: AsyncSession) -> None:
        await _collect(datetime.now(UTC))

        [event] = await _all(job_session, Event)
        [external] = await _all(job_session, EventExternalId)
        assert (external.source.value, external.external_id) == ("oddsportal", "Kl1AOZN9")
        assert external.event_id == event.id

    async def test_a_repeated_scrape_at_the_same_time_writes_nothing_twice(
        self, job_session: AsyncSession
    ) -> None:
        scraped = datetime.now(UTC)
        await _collect(scraped)

        stats = await _collect(scraped)

        assert stats.errors == []
        assert await _count(job_session, OddsSnapshot) == 2
        assert await _count(job_session, Price) == 8

    async def test_a_moved_future_start_moves_the_event(self, job_session: AsyncSession) -> None:
        await _collect(datetime.now(UTC))

        moved = KICKOFF + timedelta(minutes=90)
        await _collect(datetime.now(UTC), start=moved)

        [event] = await _all(job_session, Event)
        assert event.commence_time == moved

    async def test_alias_collision_keeps_the_first_book_and_logs_the_second(
        self, job_session: AsyncSession
    ) -> None:
        game = listed_game(HOME, AWAY, KICKOFF)
        books = _books(("7bet", (2.1, 3.4, 3.6)), ("7betuk", (2.2, 3.5, 3.7)))

        await store_oddsportal(EPL, (game, Market.ONE_X_TWO, books))

        prices = await _all(job_session, Price)
        assert {(p.bookmaker, p.price) for p in prices if p.outcome.value == "home"} == {
            ("7bet", Decimal("2.1"))
        }
        [log] = [
            row
            for row in await _all(job_session, DataQualityLog)
            if row.issue_type == "bookmaker_alias_collision"
        ]
        assert log.raw_data["dropped_key"] == "7betuk"


def _betfair_book(
    start: datetime, *, status: str = "OPEN", inplay: bool = False, event_id: str = "35001"
) -> BetfairBook:
    return BetfairBook(
        market_id="1.234",
        market_type="MATCH_ODDS",
        betfair_event_id=event_id,
        betfair_event_name=f"{HOME} v {AWAY}",
        market_start_time=start,
        market_status=status,
        inplay=inplay,
        total_matched=385702.5,
        runners=[
            BetfairRunner(1, HOME, 2.1, 2.12, 292.0, 314.0, 2.1),
            BetfairRunner(2, AWAY, 3.6, 3.7, 50.0, 40.0, None),
            BetfairRunner(3, "The Draw", 3.4, 3.45, 80.0, 70.0, 3.4),
        ],
    )


async def _ingest_betfair(*books: BetfairBook, snapshot_time: datetime) -> Any:
    return await fetch_betfair_exchange.ingest_sport(
        SPORT_CONFIG[EPL],
        client=FakeBetfairClient(list(books)),  # type: ignore[arg-type]
        lookahead_hours=72,
        snapshot_time=snapshot_time,
    )


class TestBetfair:
    async def test_writes_back_lay_and_traded_rows_and_market_metadata(
        self, job_session: AsyncSession
    ) -> None:
        now = datetime.now(UTC)

        stats = await _ingest_betfair(_betfair_book(KICKOFF), snapshot_time=now)

        assert (stats.events_created, stats.snapshots_stored) == (1, 1)
        [snapshot] = await _all(job_session, OddsSnapshot)
        assert (snapshot.source, snapshot.market, snapshot.time_basis) == (
            Source.BETFAIR,
            Market.ONE_X_TWO,
            TimeBasis.OBSERVED,
        )
        assert snapshot.in_play is False
        assert snapshot.market_status is MarketStatus.OPEN
        assert snapshot.total_matched == Decimal("385702.5")
        assert snapshot.market_start_time == KICKOFF
        [payload] = await _all(job_session, SnapshotPayload)
        assert snapshot.payload_id == payload.id
        [envelope] = payload.payload
        assert envelope["bookmakers"][0]["betfair_meta"]["market_status"] == "OPEN"

        rows = {
            (p.outcome.value, p.side.value): (p.price, p.size)
            for p in await _all(job_session, Price)
        }
        assert rows == {
            ("home", "back"): (Decimal("2.1"), Decimal("292.0")),
            ("home", "lay"): (Decimal("2.12"), Decimal("314.0")),
            ("home", "traded"): (Decimal("2.1"), None),
            ("away", "back"): (Decimal("3.6"), Decimal("50.0")),
            ("away", "lay"): (Decimal("3.7"), Decimal("40.0")),
            ("draw", "back"): (Decimal("3.4"), Decimal("80.0")),
            ("draw", "lay"): (Decimal("3.45"), Decimal("70.0")),
            ("draw", "traded"): (Decimal("3.4"), None),
        }
        assert await _external_ids(job_session) == {("betfair", "35001")}

    async def test_betfair_and_oddsportal_land_on_one_event_with_both_ids(
        self, job_session: AsyncSession
    ) -> None:
        await _collect(datetime.now(UTC))

        await _ingest_betfair(
            _betfair_book(KICKOFF + timedelta(minutes=30)), snapshot_time=datetime.now(UTC)
        )

        [event] = await _all(job_session, Event)
        assert event.commence_time == KICKOFF
        assert await _external_ids(job_session) == {
            ("oddsportal", "Kl1AOZN9"),
            ("betfair", "35001"),
        }

    async def test_suspended_market_status_is_lower_cased(self, job_session: AsyncSession) -> None:
        await _ingest_betfair(
            _betfair_book(KICKOFF, status="SUSPENDED"), snapshot_time=datetime.now(UTC)
        )

        [snapshot] = await _all(job_session, OddsSnapshot)
        assert snapshot.market_status is MarketStatus.SUSPENDED

    async def test_invalid_lay_price_is_logged_and_not_stored(
        self, job_session: AsyncSession
    ) -> None:
        book = _betfair_book(KICKOFF)
        book.runners[0] = BetfairRunner(1, HOME, 2.1, 1.0, 292.0, 314.0, 2.1)

        await _ingest_betfair(book, snapshot_time=datetime.now(UTC))

        sides = {(p.outcome.value, p.side.value) for p in await _all(job_session, Price)}
        assert ("home", "back") in sides
        assert ("home", "lay") not in sides
        assert "invalid_price" in {r.issue_type for r in await _all(job_session, DataQualityLog)}

    async def test_a_failing_book_rolls_back_alone(
        self, job_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = OddsWriter.store_envelope

        async def failing(
            self: OddsWriter, event_id: int, envelope: dict, *args: Any, **kwargs: Any
        ) -> Any:
            result = await store(self, event_id, envelope, *args, **kwargs)
            if envelope["betfair_event_id"] == "35002":
                raise RuntimeError("failed after writing")
            return result

        monkeypatch.setattr(OddsWriter, "store_envelope", failing)
        base = _betfair_book(KICKOFF, event_id="35002")
        second = replace(
            base,
            betfair_event_name="Liverpool v Everton",
            runners=[
                BetfairRunner(1, "Liverpool", 2.1, 2.12, 292.0, 314.0, 2.1),
                BetfairRunner(2, "Everton", 3.6, 3.7, 50.0, 40.0, None),
                base.runners[2],
            ],
        )

        stats = await _ingest_betfair(
            _betfair_book(KICKOFF), second, snapshot_time=datetime.now(UTC)
        )

        job_session.expire_all()
        assert len(stats.errors) == 1
        assert [e.home_team for e in await _all(job_session, Event)] == [HOME]
        assert await _count(job_session, OddsSnapshot) == 1
        assert await _external_ids(job_session) == {("betfair", "35001")}


def _totals_book(
    start: datetime, *, over: float | None = 2.04, under: float = 1.9, inplay: bool = False
) -> BetfairBook:
    return BetfairBook(
        market_id="1.235",
        market_type="OVER_UNDER_25",
        betfair_event_id="35001",
        betfair_event_name=f"{HOME} v {AWAY}",
        market_start_time=start,
        market_status="OPEN",
        inplay=inplay,
        total_matched=120500.0,
        runners=[
            BetfairRunner(47972, "Under 2.5 Goals", under, 1.92, 500.0, 300.0, 1.91),
            BetfairRunner(47973, "Over 2.5 Goals", over, 2.06, 450.0, 200.0, None),
        ],
    )


class TestBetfairTotals:
    async def test_over_under_2_5_is_a_totals_snapshot_on_line_2_5(
        self, job_session: AsyncSession
    ) -> None:
        stats = await _ingest_betfair(
            _betfair_book(KICKOFF), _totals_book(KICKOFF), snapshot_time=datetime.now(UTC)
        )

        assert (stats.events_created, stats.snapshots_stored) == (1, 2)
        by_market = {s.market: s for s in await _all(job_session, OddsSnapshot)}
        assert set(by_market) == {Market.ONE_X_TWO, Market.TOTALS}
        totals = by_market[Market.TOTALS]
        assert totals.total_matched == Decimal("120500.0")
        assert totals.market_status is MarketStatus.OPEN
        [payload] = await _all(job_session, SnapshotPayload)
        assert totals.payload_id == payload.id
        [envelope] = payload.payload
        assert "1.235" in {b["betfair_meta"]["market_id"] for b in envelope["bookmakers"]}
        rows = {
            (p.outcome.value, p.line, p.side.value): (p.price, p.size)
            for p in await _all(job_session, Price)
            if p.snapshot_id == totals.id
        }
        assert rows == {
            ("under", Decimal("2.5"), "back"): (Decimal("1.9"), Decimal("500.0")),
            ("under", Decimal("2.5"), "lay"): (Decimal("1.92"), Decimal("300.0")),
            ("under", Decimal("2.5"), "traded"): (Decimal("1.91"), None),
            ("over", Decimal("2.5"), "back"): (Decimal("2.04"), Decimal("450.0")),
            ("over", Decimal("2.5"), "lay"): (Decimal("2.06"), Decimal("200.0")),
        }

    async def test_the_stored_rows_give_a_totals_close_on_line_2_5(
        self, job_session: AsyncSession
    ) -> None:
        kickoff = datetime.now(UTC) + timedelta(minutes=10)
        await _ingest_betfair(
            _betfair_book(kickoff),
            _totals_book(kickoff, over=2.0, under=2.0),
            snapshot_time=datetime.now(UTC),
        )
        [event] = await _all(job_session, Event)

        quoted = (await close_quotes(job_session, [event], "totals"))[event.id]
        close = event_close(quoted, event.commence_time, event.sport_key, "totals", line=2.5)

        assert close is not None
        assert close.source is Source.BETFAIR
        assert close.fair[PriceOutcome.OVER] == pytest.approx(0.5)
        assert event_close(quoted, event.commence_time, event.sport_key, "totals", line=3.5) is None

    async def test_totals_ride_only_with_stored_match_odds(self, job_session: AsyncSession) -> None:
        stats = await _ingest_betfair(
            _betfair_book(KICKOFF, inplay=True),
            _totals_book(KICKOFF),
            snapshot_time=datetime.now(UTC),
        )

        assert stats.snapshots_stored == 0
        assert await _count(job_session, OddsSnapshot) == 0

    async def test_an_unpriced_totals_book_leaves_the_match_odds_alone(
        self, job_session: AsyncSession
    ) -> None:
        await _ingest_betfair(
            _betfair_book(KICKOFF),
            _totals_book(KICKOFF, over=None),
            snapshot_time=datetime.now(UTC),
        )

        assert [s.market for s in await _all(job_session, OddsSnapshot)] == [Market.ONE_X_TWO]
