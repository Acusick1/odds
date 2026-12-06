"""The backfill audit's database reads against stored Odds API payloads."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from odds_core.models import Event, EventExternalId, OddsSnapshot, SnapshotPayload
from odds_core.vocabulary import Market, Source, TimeBasis
from sqlalchemy.ext.asyncio import AsyncSession

from scripts import audit_backfill as audit
from tests.test_helpers import make_epl_event

KICKOFF = datetime(2026, 10, 3, 14, 0, tzinfo=UTC)
SNAPSHOT_TIME = datetime(2026, 10, 3, 12, 55, tzinfo=UTC)


def listing(external_id: str, home: str, away: str) -> dict[str, Any]:
    return {
        "id": external_id,
        "home_team": home,
        "away_team": away,
        "commence_time": "2026-10-03T14:00:00Z",
    }


async def store_payload(
    session: AsyncSession,
    event: Event,
    market: Market | None,
    payload: dict[str, Any] | list[Any],
    snapshot_time: datetime = SNAPSHOT_TIME,
) -> None:
    row = SnapshotPayload(payload=payload)
    session.add(row)
    await session.flush()
    session.add(
        OddsSnapshot(
            event_id=event.id,
            snapshot_time=snapshot_time,
            source=Source.ODDS_API,
            market=market,
            time_basis=TimeBasis.SOURCE_STAMPED,
            payload_id=row.id,
        )
    )
    await session.flush()


@pytest.fixture
async def event(pglite_async_session: AsyncSession) -> Event:
    event = make_epl_event(1, KICKOFF)
    pglite_async_session.add(event)
    await pglite_async_session.flush()
    pglite_async_session.add(
        EventExternalId(source=Source.ODDS_API, external_id="api1", event_id=1)
    )
    await pglite_async_session.flush()
    return event


class TestLoadUnmatchedListings:
    async def test_a_listing_that_attached_to_no_event_is_reported(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        await store_payload(
            pglite_async_session,
            event,
            Market.ONE_X_TWO,
            [listing("api1", "Arsenal", "Chelsea"), listing("api2", "Fulham", "Everton")],
        )

        rows = await audit.load_unmatched_listings(pglite_async_session, [1])

        assert rows == [("Fulham", "Everton", "2026-10-03T14:00:00Z", 1)]

    async def test_object_payloads_are_not_read(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        """Exchange totals store a single event object, which has no elements to list."""
        await store_payload(
            pglite_async_session,
            event,
            Market.ONE_X_TWO,
            [listing("api1", "Arsenal", "Chelsea"), listing("api2", "Fulham", "Everton")],
        )
        await store_payload(
            pglite_async_session,
            event,
            Market.TOTALS,
            {"timestamp": "2026-10-03T12:55:38Z", "data": listing("api1", "Arsenal", "Chelsea")},
        )

        rows = await audit.load_unmatched_listings(pglite_async_session, [1])

        assert rows == [("Fulham", "Everton", "2026-10-03T14:00:00Z", 1)]

    async def test_a_list_payload_of_a_snapshot_with_no_market_is_read(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        await store_payload(
            pglite_async_session, event, None, [listing("api2", "Fulham", "Everton")]
        )

        rows = await audit.load_unmatched_listings(pglite_async_session, [1])

        assert rows == [("Fulham", "Everton", "2026-10-03T14:00:00Z", 1)]


class TestLoadStoredTimes:
    async def test_exchange_totals_snapshot_times_are_not_counted(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        """Exchange totals are event-odds calls outside the manifest; their responses are
        single event objects, where historical-odds responses are lists."""
        await store_payload(
            pglite_async_session, event, Market.ONE_X_TWO, [listing("api1", "Arsenal", "Chelsea")]
        )
        await store_payload(
            pglite_async_session,
            event,
            Market.TOTALS,
            {"timestamp": "2026-10-03T13:05:38Z", "data": listing("api1", "Arsenal", "Chelsea")},
            snapshot_time=datetime(2026, 10, 3, 13, 5, 38, tzinfo=UTC),
        )

        times = await audit.load_stored_times(pglite_async_session, [1])

        assert times == [SNAPSHOT_TIME]

    async def test_a_historical_snapshot_with_no_market_is_counted(
        self, pglite_async_session: AsyncSession, event: Event
    ) -> None:
        await store_payload(
            pglite_async_session, event, None, [listing("api1", "Arsenal", "Chelsea")]
        )

        times = await audit.load_stored_times(pglite_async_session, [1])

        assert times == [SNAPSHOT_TIME]
