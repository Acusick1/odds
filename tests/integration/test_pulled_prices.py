"""An OddsPortal price the site shows struck through is quarantined as pulled when stored, and no
reader of prices sees it (#350)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from odds_core.bookmakers import UK_RETAIL_BOOKMAKERS
from odds_core.models import Event, Price
from odds_core.quarantined_price_models import QuarantinedPrice, QuarantineReason
from odds_core.quotes import quotes
from odds_core.vocabulary import Market, PriceOutcome, Source, TimeBasis
from odds_lambda.candidate_rules import SharpInput, load_market_state
from odds_lambda.oddsportal_adapter import convert_market
from odds_lambda.oddsportal_client import (
    FEED_MARKETS,
    BookmakerPrices,
    ListingEvent,
    decrypt_payload,
    extract_market,
)
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_shaped_snapshot
from odds_lambda.storage.snapshot_store import SnapshotWriteOutcome
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import make_epl_event

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "oddsportal"
KICKOFF = datetime(2026, 11, 7, 15, 0, tzinfo=UTC)
T = KICKOFF - timedelta(hours=1)
SNAPSHOT_TIME = T - timedelta(minutes=5)
SHAPE = SnapshotShape(Source.ODDSPORTAL, TimeBasis.OBSERVED, None)


def _recorded_books() -> list[BookmakerPrices]:
    """The recorded EPL 1x2 feed, in which 10bet's row is struck through (``act`` false)."""
    names = decrypt_payload((FIXTURES / "providers.enc").read_text())["d"]["providersNames"]
    feed = decrypt_payload((FIXTURES / "feed_epl_1x2.enc").read_text())
    return extract_market(feed, FEED_MARKETS["1x2"], names)


def _envelope(event: Event, books: list[BookmakerPrices]) -> dict[str, Any]:
    listing = ListingEvent(
        event_id="2wo3m634",
        sport_id=1,
        home_team=event.home_team,
        away_team=event.away_team,
        start_time=KICKOFF,
        url="https://www.oddsportal.com/football/h2h/x/y/#2wo3m634",
    )
    match = convert_market(listing, "1x2", books, SNAPSHOT_TIME)
    assert match is not None
    return match.envelope


async def _store(session: AsyncSession, event: Event, books: list[BookmakerPrices]) -> Any:
    return await store_shaped_snapshot(
        session, event, _envelope(event, books), SNAPSHOT_TIME, SHAPE
    )


@pytest.fixture
async def event(pglite_async_session: AsyncSession) -> Event:
    event = make_epl_event(1, KICKOFF)
    pglite_async_session.add(event)
    await pglite_async_session.flush()
    await _store(pglite_async_session, event, _recorded_books())
    await pglite_async_session.commit()
    return event


class TestPulledOnWrite:
    async def test_the_struck_through_book_is_stored_apart_as_pulled(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        rows = (await pglite_async_session.execute(select(QuarantinedPrice))).scalars().all()

        assert {(r.bookmaker, r.outcome, r.price, r.reason) for r in rows} == {
            ("10bet", PriceOutcome.HOME, Decimal("2.66"), QuarantineReason.PULLED),
            ("10bet", PriceOutcome.DRAW, Decimal("3.35"), QuarantineReason.PULLED),
            ("10bet", PriceOutcome.AWAY, Decimal("2.52"), QuarantineReason.PULLED),
        }

    async def test_the_live_books_are_stored_in_prices(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        books = {p.bookmaker for p in (await pglite_async_session.execute(select(Price))).scalars()}

        assert "10bet" not in books
        assert {"bet365", "betfair_exchange"} <= books

    async def test_storing_the_same_scrape_again_is_identical(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        write = await _store(pglite_async_session, event, _recorded_books())

        assert write.first.outcome is SnapshotWriteOutcome.IDENTICAL

    async def test_the_same_prices_live_conflict_with_the_pulled_ones(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        live = [replace(b, pulled=False) for b in _recorded_books()]

        write = await _store(pglite_async_session, event, live)

        assert write.first.outcome is SnapshotWriteOutcome.CONFLICTING


class TestReadersSkipPulledPrices:
    async def test_decision_time_quotes_omit_them(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        read = await quotes(pglite_async_session, [event.id], Market.ONE_X_TWO, until=T)

        assert read
        assert "10bet" not in {q.bookmaker for q in read}

    async def test_market_state_omits_them(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        state = await load_market_state(
            pglite_async_session,
            event,
            Market.ONE_X_TWO,
            T,
            timedelta(minutes=15),
            frozenset({SharpInput.EXCHANGE}),
            UK_RETAIL_BOOKMAKERS,
        )

        assert state.has_input
        assert "10bet" not in state.retail[None]
        assert "bet365" in state.retail[None]


class TestAMarketWithEveryBookPulled:
    async def test_is_stored_with_only_quarantined_prices(
        self, pglite_async_session: AsyncSession
    ) -> None:
        event = make_epl_event(1, KICKOFF)
        pglite_async_session.add(event)
        await pglite_async_session.flush()
        pulled = [replace(b, pulled=True) for b in _recorded_books()]

        write = await _store(pglite_async_session, event, pulled)

        assert write.first.outcome is SnapshotWriteOutcome.INSERTED
        assert (await pglite_async_session.execute(select(Price))).scalars().all() == []
        reasons = {
            r.reason
            for r in (await pglite_async_session.execute(select(QuarantinedPrice))).scalars()
        }
        assert reasons == {QuarantineReason.PULLED}
        assert await quotes(pglite_async_session, [event.id], Market.ONE_X_TWO, until=T) == []
