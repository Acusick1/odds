"""Betfair Exchange totals at every line, bought per game from the Odds API's historical
event-odds endpoint and stored through the writer as Odds API totals snapshots."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import aiohttp
import structlog
from odds_core.bookmakers import canonical_bookmaker
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.models import Event, EventExternalId, EventStatus, OddsSnapshot, Price
from odds_core.time import parse_api_datetime, utc_isoformat
from odds_core.vocabulary import Market, Source, TimeBasis
from odds_lambda.data_fetcher import TheOddsAPIClient
from odds_lambda.price_rows import ODDS_API_EXCHANGE_TOTALS
from odds_lambda.storage.shaped_snapshots import SnapshotShape, discard_payload, store_payload
from odds_lambda.storage.writers import OddsWriter
from sqlalchemy import select

from odds_analytics.backfill_executor import RATE_LIMIT_ATTEMPTS

logger = structlog.get_logger()

EXCHANGE_BOOK = "betfair_ex_uk"
MARKET_KEYS: tuple[str, ...] = tuple(ODDS_API_EXCHANGE_TOTALS)
UNITS_PER_MARKET = 10
# The most a call bills: both markets returned.
MAX_UNITS_PER_CALL = UNITS_PER_MARKET * len(MARKET_KEYS)
# The leagues whose exchange quotes these markets; the Championship's quotes none.
BIG_FIVE: tuple[str, ...] = (
    "soccer_epl",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
)
# The earliest snapshot probed with these markets; 2026-08-22 had none.
FIRST_SNAPSHOT = datetime(2026, 8, 25, 13, 55, tzinfo=UTC)
# Minutes before kick-off, in the order a capped run buys them: the candidates' decision times
# (60 and 30), the close (5), the other decision times (120, 360, 40, 50), then a day out.
DEFAULT_LEADS_MINUTES: tuple[int, ...] = (60, 30, 5, 120, 360, 40, 50, 1440)
# The provider's snapshot interval: a call returns a snapshot at most this far before its date
# unless the provider has a gap there.
SNAPSHOT_STEP = timedelta(minutes=5)
# Responses for a game or time the API does not hold.
NO_DATA_STATUSES = frozenset({404, 422})


@dataclass(frozen=True)
class TotalsGame:
    sport: str
    event_id: int
    odds_api_id: str
    kickoff: datetime


@dataclass(frozen=True)
class TotalsCall:
    game: TotalsGame
    lead_minutes: int

    @property
    def date(self) -> datetime:
        return self.game.kickoff - timedelta(minutes=self.lead_minutes)


@dataclass
class TotalsResult:
    calls_made: int = 0
    calls_skipped: int = 0
    would_fetch: int = 0
    no_data: int = 0
    snapshots_stored: int = 0
    units_used: int = 0
    quota_remaining: int | None = None


class TotalsStopped(Exception):
    """A guard ended the run; ``result`` is what it did before."""

    def __init__(self, reason: str, result: TotalsResult) -> None:
        super().__init__(reason)
        self.result = result


def plan_calls(
    games: Sequence[TotalsGame],
    leads_minutes: Sequence[int] = DEFAULT_LEADS_MINUTES,
    first: datetime = FIRST_SNAPSHOT,
    until: datetime | None = None,
) -> list[TotalsCall]:
    """One call per game and lead, leads outermost in the order given so a capped run buys
    whole leads, earliest kick-off first. A call is dropped when its date is before ``first``
    or after ``until``."""
    ordered = sorted(games, key=lambda g: (g.kickoff, g.event_id))
    calls = [TotalsCall(game, lead) for lead in leads_minutes for game in ordered]
    return [c for c in calls if c.date >= first and (until is None or c.date <= until)]


async def load_games(
    sports: Sequence[str],
    start: datetime,
    end: datetime,
    session_factory: Callable[[], Any] = async_session_maker,
) -> list[TotalsGame]:
    """FINAL stored events of ``sports`` kicking off in ``[start, end)`` that have an Odds API
    id."""
    async with session_factory() as session:
        rows = await session.execute(
            select(Event.sport_key, Event.id, EventExternalId.external_id, Event.commence_time)
            .join(EventExternalId, EventExternalId.event_id == Event.id)
            .where(
                EventExternalId.source == Source.ODDS_API,
                Event.sport_key.in_(sports),  # type: ignore[attr-defined]
                Event.status == EventStatus.FINAL,
                Event.commence_time >= start,
                Event.commence_time < end,
            )
        )
        return [TotalsGame(*row) for row in rows.all()]


class ExchangeTotalsRunner:
    """Makes planned calls on the acquisition key and stores each response's totals."""

    def __init__(
        self,
        client: TheOddsAPIClient | None = None,
        session_factory: Callable[[], Any] | None = None,
        dry_run: bool = False,
        max_units: int | None = None,
        max_consecutive_empty: int = 10,
        pause_seconds: float = 0.0,
    ) -> None:
        if max_consecutive_empty < 1:
            raise ValueError(
                f"max_consecutive_empty must be at least 1, got {max_consecutive_empty}"
            )
        self._client = client
        self._owns_client = client is None
        self._session_factory = session_factory or async_session_maker
        self.dry_run = dry_run
        self.max_units = max_units
        self.max_consecutive_empty = max_consecutive_empty
        self.pause_seconds = pause_seconds

    async def __aenter__(self) -> ExchangeTotalsRunner:
        if self._owns_client and not self.dry_run:
            self._client = TheOddsAPIClient(
                api_key=get_settings().api.acquisition_key(),
                rate_limit_attempts=RATE_LIMIT_ATTEMPTS,
            )
            await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._owns_client and self._client:
            await self._client.__aexit__(*exc)

    async def run(
        self, calls: Sequence[TotalsCall], report: Callable[[str], None] = lambda _: None
    ) -> TotalsResult:
        """Run ``calls`` in order, skipping those whose game already has a stored exchange
        totals snapshot in the step before the call's date. Stops at the first error that is not
        a no-data response, when the next call could pass ``max_units``, after a response
        stamped later than its date (once stored), and after ``max_consecutive_empty``
        responses holding neither market."""
        result = TotalsResult()
        empty_streak = 0
        for call in calls:
            if await self._stored(call):
                result.calls_skipped += 1
                continue
            if self.dry_run:
                result.would_fetch += 1
                continue
            if self.max_units is not None and (
                result.units_used + MAX_UNITS_PER_CALL > self.max_units
            ):
                raise TotalsStopped(
                    f"the next call could pass --max-units {self.max_units} "
                    f"({result.units_used} billed)",
                    result,
                )
            assert self._client is not None
            date = utc_isoformat(call.date)
            try:
                response = await self._client.get_historical_event_odds(
                    call.game.sport,
                    call.game.odds_api_id,
                    date,
                    list(MARKET_KEYS),
                    [EXCHANGE_BOOK],
                )
            except aiohttp.ClientResponseError as e:
                if e.status not in NO_DATA_STATUSES:
                    raise
                body: dict[str, Any] | None = None
                units = self._client.units_used or 0
                quota = self._client.quota_remaining
                status: int | None = e.status
            else:
                body = response.body
                units = response.units_used or 0
                quota = response.quota_remaining
                status = None
            result.calls_made += 1
            result.units_used += units
            result.quota_remaining = quota if quota is not None else result.quota_remaining
            if body is None:
                result.no_data += 1
            held = _returned_markets(body)
            stored, snapshot_time = await self._store(call, body) if held else (0, None)
            result.snapshots_stored += stored
            logger.info(
                "exchange_totals_call",
                sport=call.game.sport,
                event_id=call.game.event_id,
                date=date,
                snapshot_time=utc_isoformat(snapshot_time) if snapshot_time else None,
                units_used=units,
                quota_remaining=quota,
                markets=sorted(held),
                error_status=status,
            )
            report(
                f"{call.game.sport} event {call.game.event_id} at {date}: {units} units, "
                f"quota {quota}, markets {', '.join(sorted(held)) or 'none'}"
                + (f", HTTP {status}" if status else "")
            )
            if snapshot_time is not None and snapshot_time > call.date:
                raise TotalsStopped(
                    f"the call for {date} returned a snapshot at {utc_isoformat(snapshot_time)}",
                    result,
                )
            empty_streak = 0 if held else empty_streak + 1
            if empty_streak >= self.max_consecutive_empty:
                raise TotalsStopped(
                    f"{empty_streak} consecutive responses with neither market", result
                )
            if self.pause_seconds:
                await asyncio.sleep(self.pause_seconds)
        return result

    async def _stored(self, call: TotalsCall) -> bool:
        """Whether the game holds a historical Odds API totals snapshot with an exchange price
        in the step at or before the call's date, which the call would return."""
        async with self._session_factory() as session:
            found = await session.execute(
                select(OddsSnapshot.id)
                .join(Price, Price.snapshot_id == OddsSnapshot.id)
                .where(
                    OddsSnapshot.event_id == call.game.event_id,
                    OddsSnapshot.source == Source.ODDS_API,
                    OddsSnapshot.market == Market.TOTALS,
                    OddsSnapshot.time_basis == TimeBasis.SOURCE_STAMPED,
                    OddsSnapshot.snapshot_time > call.date - SNAPSHOT_STEP,
                    OddsSnapshot.snapshot_time <= call.date,
                    Price.bookmaker == canonical_bookmaker(Source.ODDS_API, EXCHANGE_BOOK),
                )
                .limit(1)
            )
            return found.first() is not None

    async def _store(self, call: TotalsCall, body: dict[str, Any]) -> tuple[int, datetime]:
        """Store the response's event as snapshots at its own timestamp, with the response as
        their payload, kept only when a snapshot is written; returns the snapshots written and
        that timestamp."""
        snapshot_time = parse_api_datetime(body["timestamp"])
        async with self._session_factory() as session:
            payload_id = await store_payload(session, body)
            stored = await OddsWriter(session).store_envelope(
                event_id=call.game.event_id,
                envelope=body["data"],
                snapshot_time=snapshot_time,
                shape=SnapshotShape(Source.ODDS_API, TimeBasis.SOURCE_STAMPED, payload_id),
            )
            if not stored.inserted:
                await discard_payload(session, payload_id)
            await session.commit()
        return stored.snapshots_written, snapshot_time


def _returned_markets(body: dict[str, Any] | None) -> set[str]:
    data = body.get("data") if body else None
    if not isinstance(data, dict):
        return set()
    return {
        market["key"]
        for book in data.get("bookmakers") or []
        for market in book.get("markets") or []
        if market.get("key") in MARKET_KEYS
    }
