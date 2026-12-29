"""Shared service for ingesting odds data into the database."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import structlog
from odds_core.api_models import ApiEvent
from odds_core.config import Settings, get_settings
from odds_core.database import async_session_maker
from odds_core.models import FetchLog
from odds_core.vocabulary import Source, TimeBasis
from sqlalchemy.ext.asyncio import AsyncSession

from odds_lambda.data_fetcher import OddsResponse, TheOddsAPIClient
from odds_lambda.live_events import DroppedGame
from odds_lambda.odds_api_events import odds_api_finder, resolve_odds_api_event
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_payload
from odds_lambda.storage.writers import OddsWriter

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class EventIngestionFailure:
    """A listed game that failed to ingest, by The Odds API's id for it."""

    odds_api_id: str
    error: str


@dataclass(slots=True)
class SportIngestionResult:
    """Outcome of ingesting odds for a single sport."""

    sport_key: str
    total_events: int
    processed_events: int
    quota_remaining: int | None
    response_time_ms: int
    failures: list[EventIngestionFailure] = field(default_factory=list)
    dropped_games: list[DroppedGame] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Return True when no failures occurred."""
        return not self.failures and self.processed_events + len(self.dropped_games) == (
            self.total_events
        )

    @property
    def error_count(self) -> int:
        """Number of failed events."""
        return len(self.failures)


@dataclass(slots=True)
class IngestionResult:
    """Aggregate result for a batch of sports."""

    sport_results: list[SportIngestionResult]

    @property
    def total_sports(self) -> int:
        """Number of sports processed."""
        return len(self.sport_results)

    @property
    def total_events(self) -> int:
        """Total events encountered across all sports."""
        return sum(result.total_events for result in self.sport_results)

    @property
    def total_processed(self) -> int:
        """Total successfully processed events."""
        return sum(result.processed_events for result in self.sport_results)

    @property
    def total_failures(self) -> int:
        """Total number of failed events."""
        return sum(result.error_count for result in self.sport_results)

    def by_sport(self, sport_key: str) -> SportIngestionResult | None:
        """Find result for a specific sport if present."""
        for result in self.sport_results:
            if result.sport_key == sport_key:
                return result
        return None


@dataclass(slots=True)
class OddsIngestionCallbacks:
    """Optional callbacks for instrumentation during ingestion."""

    on_fetch_complete: Callable[[OddsResponse], None] | None = None
    on_event_processed: Callable[[str], None] | None = None
    on_event_failed: Callable[[str, Exception], None] | None = None


class OddsIngestionService:
    """Service responsible for fetching odds and persisting them."""

    def __init__(
        self,
        client: TheOddsAPIClient,
        *,
        settings: Settings | None = None,
        session_factory: Callable[[], AsyncSession] = async_session_maker,
    ) -> None:
        self._client = client
        self._settings = settings or get_settings()
        self._session_factory = session_factory

    async def ingest_sport(
        self,
        sport_key: str,
        *,
        validate: bool | None = None,
        callbacks: OddsIngestionCallbacks | None = None,
        regions: list[str] | None = None,
        markets: list[str] | None = None,
        keep: Callable[[ApiEvent], bool] | None = None,
    ) -> SportIngestionResult:
        """Fetch and persist odds for a single sport.

        Args:
            regions: Request every book of these regions instead of the sport's configured
                bookmakers.
            markets: The markets to request; the configured ones by default.
            keep: Store only the listed games it accepts; the others are not resolved or counted.
        """
        validation_enabled = (
            self._settings.data_quality.enable_validation if validate is None else validate
        )
        callback_bundle = callbacks or OddsIngestionCallbacks()

        collection = self._settings.data_collection
        response = await self._client.get_odds(
            sport=sport_key,
            regions=regions or collection.regions,
            markets=markets or collection.markets,
            bookmakers=[] if regions else collection.bookmakers_for(sport_key),
        )

        if callback_bundle.on_fetch_complete:
            callback_bundle.on_fetch_complete(response)

        failures: list[EventIngestionFailure] = []
        processed = 0

        dropped_games: list[DroppedGame] = []

        listed = [
            (event, event_data)
            for event, event_data in zip(response.events, response.raw_events_data, strict=True)
            if keep is None or keep(event)
        ]
        finder = await odds_api_finder(sport_key, [event for event, _ in listed])
        # The run's payload is written with the first event that stores a snapshot
        payload_id: int | None = None

        for event, event_data in listed:
            payload_written = False
            try:
                async with self._session_factory() as session:
                    writer = OddsWriter(session)
                    found = await resolve_odds_api_event(
                        finder, session, event, observed_at=response.timestamp
                    )
                    if isinstance(found, DroppedGame):
                        dropped_games.append(found)
                        logger.info(
                            "odds_api_game_dropped",
                            odds_api_id=event.odds_api_id,
                            game=found.describe(),
                        )
                        continue
                    if payload_id is None:
                        payload_id = await store_payload(session, response.raw_events_data)
                        payload_written = True
                    await writer.store_envelope(
                        event_id=found.event.id,
                        envelope=event_data,
                        snapshot_time=response.timestamp,
                        validate=validation_enabled,
                        shape=SnapshotShape(Source.ODDS_API, TimeBasis.OBSERVED, payload_id),
                    )
                    await session.commit()

                processed += 1
                if callback_bundle.on_event_processed:
                    callback_bundle.on_event_processed(event.odds_api_id)

            except Exception as exc:  # pragma: no cover - defensive logging
                if payload_written:
                    payload_id = None
                logger.warning(
                    "ingestion_event_failed",
                    sport=sport_key,
                    odds_api_id=event.odds_api_id,
                    error=str(exc),
                )
                failures.append(
                    EventIngestionFailure(odds_api_id=event.odds_api_id, error=str(exc))
                )
                if callback_bundle.on_event_failed:
                    callback_bundle.on_event_failed(event.odds_api_id, exc)

        async with self._session_factory() as session:
            writer = OddsWriter(session)
            fetch_log = FetchLog(
                sport_key=sport_key,
                events_count=len(response.events),
                bookmakers_count=len(
                    {
                        b["key"]
                        for event_data in response.raw_events_data
                        for b in event_data.get("bookmakers", [])
                    }
                ),
                success=len(failures) == 0,
                error_message="; ".join(f"{f.odds_api_id}: {f.error}" for f in failures) or None,
                api_quota_remaining=response.quota_remaining,
                api_quota_used=response.quota_used,
                response_time_ms=response.response_time_ms,
            )
            await writer.log_fetch(fetch_log)
            await session.commit()

        logger.info(
            "sport_ingested",
            sport=sport_key,
            processed_events=processed,
            total_events=len(listed),
            failures=len(failures),
            quota_remaining=response.quota_remaining,
        )

        return SportIngestionResult(
            sport_key=sport_key,
            total_events=len(listed),
            processed_events=processed,
            quota_remaining=response.quota_remaining,
            response_time_ms=response.response_time_ms,
            failures=failures,
            dropped_games=dropped_games,
        )

    async def ingest_sports(
        self,
        sports: Iterable[str],
        *,
        validate: bool | None = None,
        callbacks_factory: Callable[[str], OddsIngestionCallbacks] | None = None,
    ) -> IngestionResult:
        """Ingest odds for multiple sports, returning aggregated results."""
        results: list[SportIngestionResult] = []

        for sport in sports:
            callbacks = callbacks_factory(sport) if callbacks_factory else None
            result = await self.ingest_sport(
                sport,
                validate=validate,
                callbacks=callbacks,
            )
            results.append(result)

        return IngestionResult(sport_results=results)
