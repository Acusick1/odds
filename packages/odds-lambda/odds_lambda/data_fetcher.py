"""The Odds API client for fetching odds and scores data."""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

import aiohttp
import structlog
from odds_core.api_models import (
    EventsResponse,
    HistoricalOddsResponse,
    OddsResponse,
    ScoresResponse,
    parse_api_event,
)
from odds_core.bookmakers import (
    ODDS_API_BOOKMAKER_KEY_MAP,
    require_distinct_odds_api_region_keys,
)
from odds_core.config import get_settings
from odds_core.time import parse_api_datetime
from odds_core.utils import relabel_three_way_markets
from tenacity import (
    AsyncRetrying,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    wait_random_exponential,
)

logger = structlog.get_logger()


def canonicalize_bookmaker_keys(raw_events_data: list[dict[str, Any]]) -> None:
    for event in raw_events_data:
        for bookmaker in event.get("bookmakers", []):
            bookmaker["key"] = ODDS_API_BOOKMAKER_KEY_MAP.get(bookmaker["key"], bookmaker["key"])


TOO_MANY_REQUESTS = 429
# Jittered so parallel processes rate-limited together do not retry together.
RATE_LIMIT_WAIT = wait_random_exponential(multiplier=1, max=30)


def _is_transient_error(exc: BaseException) -> bool:
    """Connection failures, timeouts and 5xx are worth retrying; other HTTP errors are not.

    401, 429 and other 4xx responses cannot succeed on an immediate retry.
    """
    if isinstance(exc, aiohttp.ClientResponseError):
        return exc.status >= 500
    return isinstance(exc, aiohttp.ClientError | TimeoutError)


def _is_rate_limited(exc: BaseException) -> bool:
    return isinstance(exc, aiohttp.ClientResponseError) and exc.status == TOO_MANY_REQUESTS


def _header_int(headers: Mapping[str, str], name: str) -> int | None:
    """A numeric quota header of this response, None when the response lacks it."""
    return int(float(headers[name])) if name in headers else None


def _optional_datetime(value: str | None) -> datetime | None:
    return parse_api_datetime(value) if value else None


@dataclass(slots=True)
class NoHistoricalSnapshot:
    """Response from get_historical_odds() to a date earlier than any snapshot the provider
    holds: a null ``timestamp`` and no games. ``next_snapshot_time`` is the API's
    ``next_timestamp``, the first snapshot it holds, None when it gives none."""

    response_time_ms: int
    quota_remaining: int | None
    quota_used: int | None
    units_used: int | None
    next_snapshot_time: datetime | None


@dataclass(slots=True)
class HistoricalEventOddsResponse:
    """Response from get_historical_event_odds(): ``body`` is the API's JSON as received
    (``timestamp``, ``previous_timestamp``, ``next_timestamp`` and the event's ``data``);
    ``units_used`` is the call's cost from ``x-requests-last``."""

    body: dict[str, Any]
    response_time_ms: int
    quota_remaining: int | None
    quota_used: int | None
    units_used: int | None


class TheOddsAPIClient:
    """Client for interacting with The Odds API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        rate_limit_attempts: int = 1,
    ):
        """
        Initialize API client.

        Args:
            api_key: API key for every sport (defaults to the sport's key in settings)
            base_url: Base URL (defaults to settings)
            rate_limit_attempts: Attempts at a request the API answers with 429, waiting a
                jittered exponential backoff (``RATE_LIMIT_WAIT``) between them; 1 never
                retries a 429
        """
        if rate_limit_attempts < 1:
            raise ValueError(f"rate_limit_attempts must be at least 1, got {rate_limit_attempts}")
        app_settings = get_settings()
        self._explicit_key = api_key
        self._api = app_settings.api
        if not api_key and not self._api.key_list:
            raise ValueError("No Odds API key configured: set ODDS_API_KEYS or ODDS_API_KEY")

        self.base_url = base_url or app_settings.api.base_url
        self.rate_limit_attempts = rate_limit_attempts
        self.session: aiohttp.ClientSession | None = None
        self._quota_remaining: int | None = None
        self._quota_used: int | None = None
        self._units_used: int | None = None

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Async context manager exit."""
        if self.session:
            await self.session.close()

    @property
    def quota_remaining(self) -> int | None:
        """Get remaining API quota from last request."""
        return self._quota_remaining

    @property
    def quota_used(self) -> int | None:
        """Credits used since the last quota reset, from the last ``x-requests-used`` header."""
        return self._quota_used

    @property
    def units_used(self) -> int | None:
        """Units the last request cost, from its ``x-requests-last`` header."""
        return self._units_used

    async def _make_request(
        self, endpoint: str, sport: str, params: dict | None = None
    ) -> tuple[dict | list, int]:
        """
        Make an HTTP request with the key ``sport`` spends.

        Args:
            endpoint: API endpoint path
            sport: Sport key whose configured key pays for the call
            params: Query parameters

        Returns:
            Tuple of (response data, response time in ms)

        Raises:
            aiohttp.ClientResponseError: On a non-retryable HTTP error, or a 429 after
                ``rate_limit_attempts`` (neither is retried on another key: each sport spends
                its own)
            aiohttp.ClientError, TimeoutError: On transient failures that outlast the retries
        """
        api_key = self._explicit_key or self._api.key_for(sport)
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_rate_limited),
                stop=stop_after_attempt(self.rate_limit_attempts),
                wait=RATE_LIMIT_WAIT,
                before_sleep=lambda state: logger.warning(
                    "api_rate_limited", endpoint=endpoint, attempt=state.attempt_number
                ),
                reraise=True,
            ):
                with attempt:
                    return await self._send(endpoint, {**(params or {}), "apiKey": api_key})
            raise AssertionError("unreachable: the retry loop returns or raises")
        except aiohttp.ClientResponseError as e:
            logger.error(
                "api_request_failed",
                endpoint=endpoint,
                status=e.status,
                message=str(e),
            )
            raise
        except Exception as e:
            logger.error("api_request_error", endpoint=endpoint, error=str(e))
            raise

    @retry(
        retry=retry_if_exception(_is_transient_error),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _send(self, endpoint: str, params: dict) -> tuple[dict | list, int]:
        """Send one request, retrying only transient failures."""
        if not self.session:
            self.session = aiohttp.ClientSession()

        url = f"{self.base_url}/{endpoint}"
        start_time = time.time()
        timeout = aiohttp.ClientTimeout(total=30)
        async with self.session.get(url, params=params, timeout=timeout) as response:
            self._quota_remaining = _header_int(response.headers, "x-requests-remaining")
            self._quota_used = _header_int(response.headers, "x-requests-used")
            self._units_used = _header_int(response.headers, "x-requests-last")

            response.raise_for_status()

            data = await response.json()
            elapsed_ms = int((time.time() - start_time) * 1000)

            logger.info(
                "api_request_success",
                endpoint=endpoint,
                status=response.status,
                elapsed_ms=elapsed_ms,
                quota_remaining=self._quota_remaining,
            )

            return data, elapsed_ms

    async def get_odds(
        self,
        sport: str,
        regions: list[str] | None = None,
        markets: list[str] | None = None,
        odds_format: str = "american",
        bookmakers: list[str] | None = None,
    ) -> OddsResponse:
        """
        Fetch current odds for a sport.

        Args:
            sport: Sport key (e.g., 'basketball_nba')
            regions: List of regions (defaults to settings)
            markets: List of markets (defaults to settings)
            odds_format: Odds format ('american', 'decimal', 'fractional')
            bookmakers: Bookmakers to request (defaults to the sport's configured ones); none
                requests every book of ``regions``

        Returns:
            OddsResponse with the listed games and raw data

        Example:
            async with TheOddsAPIClient() as client:
                response = await client.get_odds('basketball_nba')
                for event in response.events:
                    print(f"{event.home_team} vs {event.away_team}")
        """
        app_settings = get_settings()
        regions = regions or app_settings.data_collection.regions
        markets = markets or app_settings.data_collection.markets
        if bookmakers is None:
            bookmakers = app_settings.data_collection.bookmakers_for(sport)

        params = {
            "regions": ",".join(regions),
            "markets": ",".join(markets),
            "oddsFormat": odds_format,
        }
        if bookmakers:
            params["bookmakers"] = ",".join(bookmakers)
        else:
            require_distinct_odds_api_region_keys(regions)

        data, response_time = await self._make_request(f"sports/{sport}/odds", sport, params=params)

        # Ensure data is a list
        raw_events_data = [
            relabel_three_way_markets(event_dict, sport)
            for event_dict in (data if isinstance(data, list) else [data] if data else [])
        ]
        canonicalize_bookmaker_keys(raw_events_data)

        events = [parse_api_event(event_dict) for event_dict in raw_events_data]

        logger.info(
            "odds_fetched",
            sport=sport,
            events_count=len(events),
            response_time_ms=response_time,
        )

        return OddsResponse(
            events=events,
            raw_events_data=raw_events_data,
            response_time_ms=response_time,
            quota_remaining=self._quota_remaining,
            quota_used=self._quota_used,
            timestamp=datetime.now(UTC),
        )

    async def get_events(self, sport: str) -> EventsResponse:
        """
        Fetch upcoming events for a sport using the free events endpoint.

        Args:
            sport: Sport key (e.g., 'basketball_nba')

        Returns:
            EventsResponse with the listed games (no odds data)

        Note:
            This endpoint costs 0 quota units. Use it for event discovery
            instead of get_odds() which costs 3+ units.
        """
        data, response_time = await self._make_request(f"sports/{sport}/events", sport)

        raw_events_data = data if isinstance(data, list) else [data] if data else []
        events = [parse_api_event(event_dict) for event_dict in raw_events_data]

        logger.info(
            "events_fetched",
            sport=sport,
            events_count=len(events),
            response_time_ms=response_time,
        )

        return EventsResponse(
            events=events,
            response_time_ms=response_time,
            quota_remaining=self._quota_remaining,
            quota_used=self._quota_used,
            timestamp=datetime.now(UTC),
        )

    async def get_scores(self, sport: str, days_from: int = 1) -> ScoresResponse:
        """
        Fetch scores for completed games.

        Args:
            sport: Sport key (e.g., 'basketball_nba')
            days_from: Number of days from present to fetch scores

        Returns:
            ScoresResponse with scores data

        Note:
            Scores are kept as dicts since only the scores are extracted
        """
        params = {"daysFrom": days_from}

        data, response_time = await self._make_request(
            f"sports/{sport}/scores", sport, params=params
        )

        scores_data = data if isinstance(data, list) else [data] if data else []

        logger.info(
            "scores_fetched",
            sport=sport,
            events_count=len(scores_data),
            response_time_ms=response_time,
        )

        return ScoresResponse(
            scores_data=scores_data,
            response_time_ms=response_time,
            quota_remaining=self._quota_remaining,
            quota_used=self._quota_used,
            timestamp=datetime.now(UTC),
        )

    async def get_historical_odds(
        self,
        sport: str,
        date: str,
        markets: list[str],
        regions: list[str] | None = None,
        bookmakers: list[str] | None = None,
        odds_format: str = "american",
    ) -> HistoricalOddsResponse | NoHistoricalSnapshot:
        """
        Fetch the latest historical snapshot at or before ``date``.

        Args:
            sport: Sport key (e.g., 'basketball_nba')
            date: ISO date string (e.g., '2024-10-15T12:00:00Z')
            markets: Markets to request
            regions: Regions to request; give this or ``bookmakers``, not both
            bookmakers: Bookmakers to request; give this or ``regions``, not both
            odds_format: Odds format ('american', 'decimal', 'fractional')

        Returns:
            HistoricalOddsResponse with the listed games, raw data and the snapshot's own time;
            NoHistoricalSnapshot when the provider holds no snapshot at or before ``date``
            (a null ``timestamp``)

        Raises:
            ValueError: If both or neither of ``regions`` and ``bookmakers`` are given, two
                regions name books by a shared key, or the response lists events with a null
                ``timestamp``
        """
        if bool(regions) == bool(bookmakers):
            raise ValueError("give exactly one of regions or bookmakers")
        if regions:
            require_distinct_odds_api_region_keys(regions)

        params = {
            "markets": ",".join(markets),
            "oddsFormat": odds_format,
            "date": date,
        }
        if regions:
            params["regions"] = ",".join(regions)
        else:
            params["bookmakers"] = ",".join(bookmakers or [])

        data, response_time = await self._make_request(
            f"historical/sports/{sport}/odds", sport, params=params
        )
        if not isinstance(data, dict):
            raise ValueError(f"historical odds response is not an object: {type(data).__name__}")

        response_data = data.get("data", [])
        raw_events_data = [
            relabel_three_way_markets(event_dict, sport)
            for event_dict in (response_data if isinstance(response_data, list) else [])
        ]
        canonicalize_bookmaker_keys(raw_events_data)

        events = [parse_api_event(event_dict) for event_dict in raw_events_data]
        snapshot_time = _optional_datetime(data["timestamp"])
        if snapshot_time is None and events:
            raise ValueError("historical odds response lists events but has a null timestamp")

        logger.info(
            "historical_odds_fetched",
            sport=sport,
            date=date,
            snapshot_time=snapshot_time.isoformat() if snapshot_time else None,
            events_count=len(events),
            units_used=self._units_used,
            response_time_ms=response_time,
        )

        if snapshot_time is None:
            return NoHistoricalSnapshot(
                response_time_ms=response_time,
                quota_remaining=self._quota_remaining,
                quota_used=self._quota_used,
                units_used=self._units_used,
                next_snapshot_time=_optional_datetime(data.get("next_timestamp")),
            )

        return HistoricalOddsResponse(
            events=events,
            raw_events_data=raw_events_data,
            response_time_ms=response_time,
            quota_remaining=self._quota_remaining,
            quota_used=self._quota_used,
            snapshot_time=snapshot_time,
            units_used=self._units_used,
            previous_snapshot_time=_optional_datetime(data.get("previous_timestamp")),
            next_snapshot_time=_optional_datetime(data.get("next_timestamp")),
        )

    async def get_historical_event_odds(
        self,
        sport: str,
        event_id: str,
        date: str,
        markets: list[str],
        bookmakers: list[str],
    ) -> HistoricalEventOddsResponse:
        """
        Fetch one event's latest historical snapshot at or before ``date``, for any market the
        provider lists for it (``historical/sports/{sport}/events/{event_id}/odds``). The call
        bills 10 units per market returned per region. Prices are American, as the writer reads
        an Odds API ``price``; the body is otherwise returned as received, no market or book key
        rewritten.

        Args:
            sport: Sport key
            event_id: The Odds API's id for the event
            date: ISO date string (e.g., '2026-10-15T12:00:00Z')
            markets: Market keys to request, which the response omits when the books have none
            bookmakers: Bookmakers to request
        """
        params = {
            "markets": ",".join(markets),
            "oddsFormat": "american",
            "date": date,
            "bookmakers": ",".join(bookmakers),
        }
        data, response_time = await self._make_request(
            f"historical/sports/{sport}/events/{event_id}/odds", sport, params=params
        )
        if not isinstance(data, dict):
            raise ValueError(f"historical event odds response is not an object: {type(data)}")
        return HistoricalEventOddsResponse(
            body=data,
            response_time_ms=response_time,
            quota_remaining=self._quota_remaining,
            quota_used=self._quota_used,
            units_used=self._units_used,
        )

    async def get_historical_events(
        self,
        sport: str,
        date: str,
    ) -> dict:
        """
        Fetch list of events at a specific historical date.

        Args:
            sport: Sport key (e.g., 'basketball_nba')
            date: ISO date string (e.g., '2024-10-15T12:00:00Z')

        Returns:
            API response with event list (no odds, just event metadata)

        Note:
            This costs 1 request vs get_historical_odds which costs 10x per region per market.
            Use this to discover which games were happening at a given time.
        """
        params = {"date": date}

        data, response_time = await self._make_request(
            f"historical/sports/{sport}/events", sport, params=params
        )

        logger.info(
            "historical_events_fetched",
            sport=sport,
            date=date,
            events_count=len(data) if isinstance(data, list) else 0,
            response_time_ms=response_time,
        )

        return {
            "data": data,
            "response_time_ms": response_time,
            "quota_remaining": self._quota_remaining,
            "quota_used": self._quota_used,
            "timestamp": datetime.now(UTC),
        }
