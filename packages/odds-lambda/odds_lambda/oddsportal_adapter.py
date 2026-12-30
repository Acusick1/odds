"""Convert OddsPortal feed prices to the envelope shape the writers store.

Pure conversion module: no database access, no network calls.
Produces envelopes for ``OddsWriter.store_envelope``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from odds_core.odds_math import PRICE_DECIMAL_KEY
from odds_core.vocabulary import Market

from odds_lambda.oddsportal_client import (
    FEED_MARKETS,
    BookmakerPrices,
    ListingEvent,
)
from odds_lambda.oddsportal_common import (
    DRAW_OUTCOME,
    normalize_bookmaker_key,
)
from odds_lambda.price_rows import PULLED_KEY


def convert_market(
    event: ListingEvent,
    market: Market,
    bookmakers: Sequence[BookmakerPrices],
    fetched_at: datetime,
) -> dict[str, Any]:
    """The envelope of one event's prices for ``market``, as fetched at ``fetched_at``.

    A pulled price's market element carries ``pulled: true``.
    """
    return {
        "bookmakers": [_bookmaker(event, market, row, fetched_at) for row in bookmakers],
        "source": "oddsportal_live",
        "oddsportal_event_id": event.event_id,
    }


def _bookmaker(
    event: ListingEvent, market: Market, row: BookmakerPrices, fetched_at: datetime
) -> dict[str, Any]:
    spec = FEED_MARKETS[market]
    names = {
        "home": event.home_team,
        "away": event.away_team,
        "draw": DRAW_OUTCOME,
        "over": "Over",
        "under": "Under",
    }
    outcomes: list[dict[str, Any]] = [
        {"name": names[label], PRICE_DECIMAL_KEY: price}
        | ({} if spec.point is None else {"point": spec.point})
        for label, price in zip(spec.outcomes, row.prices, strict=True)
    ]
    element: dict[str, Any] = {"key": market.value, "outcomes": outcomes}
    if row.pulled:
        element[PULLED_KEY] = True
    # The bookmaker's own change time is its update time; the validator rejects future
    # timestamps, so cap it at the fetch time.
    updated = min(row.last_change, fetched_at) if row.last_change else fetched_at
    entry: dict[str, Any] = {
        "key": normalize_bookmaker_key(row.name),
        "title": row.name,
        "last_update": updated.isoformat().replace("+00:00", "Z"),
        "markets": [element],
    }
    if row.volumes is not None:
        entry["betfair_matched"] = dict(zip(spec.outcomes, row.volumes, strict=True))
    return entry
