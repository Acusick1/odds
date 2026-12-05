"""A two-way h2h that quotes a Draw stores no rows for that book and is logged (#999)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from odds_core.models import DataQualityLog, Event, Price
from odds_core.vocabulary import Source, TimeBasis
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_shaped_snapshot
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import make_nba_event

pytestmark = pytest.mark.integration

TIPOFF = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
SNAPSHOT_TIME = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
SHAPE = SnapshotShape(Source.ODDS_API, TimeBasis.OBSERVED, None)


def _book(key: str, event: Event, *, draw: bool) -> dict[str, Any]:
    names = [event.home_team, event.away_team]
    if draw:
        names.insert(1, "Draw")
    return {
        "key": key,
        "markets": [{"key": "h2h", "outcomes": [{"name": n, "price": 150} for n in names]}],
    }


class TestThreeWayH2h:
    async def test_the_refused_book_has_no_rows_and_the_refusal_is_logged(
        self, pglite_async_session: AsyncSession
    ) -> None:
        session = pglite_async_session
        event = make_nba_event(1, TIPOFF)
        session.add(event)
        await session.flush()
        envelope = {
            "bookmakers": [_book("betclic", event, draw=True), _book("fanduel", event, draw=False)]
        }

        await store_shaped_snapshot(session, event, envelope, SNAPSHOT_TIME, SHAPE)
        await session.commit()

        books = set((await session.execute(select(Price.bookmaker))).scalars())
        assert books == {"fanduel"}
        [log] = (await session.execute(select(DataQualityLog))).scalars().all()
        assert log.issue_type == "three_way_h2h"
        assert log.event_id == event.id
