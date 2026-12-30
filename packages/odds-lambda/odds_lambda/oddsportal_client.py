"""HTTP client for OddsPortal's listing pages and encrypted odds feed.

No browser is involved: event listings come from the React Server Components
payload embedded in the listing HTML, and odds come from the JSON feed the
site's own pages call. See docs/adr/0009-oddsportal-feed-client.md.
"""

from __future__ import annotations

import base64
import functools
import gzip
import hashlib
import json
import math
import re
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any
from urllib.parse import urldefrag

import aiohttp
import structlog
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from odds_core.vocabulary import Market

logger = structlog.get_logger()

BASE_URL = "https://www.oddsportal.com"

# Constants from the site's JS bundle; see docs/adr/0009-oddsportal-feed-client.md.
_PASSWORD = base64.b64decode("Sio4c1EhcCQ3YURfZlIyeVdAZ0huKjNiVnAjc0FkTGRfaw==")
_SALT = base64.b64decode("NWI5YThmMmMzZTZkMWE0YjdjOGU5ZDBmMWEyYjNjNGQ=")
_PBKDF2_ITERATIONS = 1000

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)
_BASE_HEADERS = {"User-Agent": _USER_AGENT, "Accept-Language": "en-GB"}
_PAGE_HEADERS = {**_BASE_HEADERS, "Accept": "text/html,application/xhtml+xml"}
_XHR_HEADERS = {
    **_BASE_HEADERS,
    "X-Requested-With": "XMLHttpRequest",
    "x-client-platform": "next-op",
    "x-language": "en",
    "Accept": "*/*",
}

_REQUEST_TIMEOUT_SECONDS = 30
# The CDN caches a match feed for up to 5 h; a candidate reads prices at most 10 minutes old.
MAX_FEED_AGE_SECONDS = 120

_PUSH_RE = re.compile(r"self\.__next_f\.push\((\[.*?\])\)</script>", re.DOTALL)
_EVENT_KEYS = ("encodeEventId", "home-name", "away-name", "date-start-timestamp", "url", "sport-id")
_ARCHIVE_URL_RE = re.compile(
    r'"url":"' + re.escape(BASE_URL) + r'/(ajax-sport-country-tournament-archive_/[^"]+)"'
)
_PROXY_ERROR_RE = re.compile(r"\AURL:\S+ Status: (\d{3})\s*\Z")
# Between seasons a league's page redirects to its finished season, such as /baseball/usa/mlb-2026/.
_FINISHED_SEASON_RE = re.compile(r"NEXT_REDIRECT;replace;([^;]*-\d{4}(?:-\d{4})?/);")
_STATUS_FINISHED = 3
_STATUS_CANCELED = 5


class OddsPortalError(Exception):
    """Raised when OddsPortal returns something the client cannot use."""


class RequestRefused(OddsPortalError):
    """The site gave no answer this time; a later request for the same thing may get one."""

    def __init__(
        self, reason: str, *, rate_limited: bool = False, retry_after: timedelta | None = None
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.rate_limited = rate_limited
        self.retry_after = retry_after


@dataclass(frozen=True)
class _Response:
    status: int
    text: str
    age: float | None = None
    retry_after: str | None = None


def _age_seconds(raw: str | None) -> float | None:
    """The ``Age`` header in seconds; an unreadable one counts as too old."""
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return math.inf


@dataclass(frozen=True)
class ListingEvent:
    event_id: str
    sport_id: int
    home_team: str
    away_team: str
    start_time: datetime
    url: str


@dataclass(frozen=True)
class FinishedMatch:
    home_team: str
    away_team: str
    start_time: datetime
    home_score: int
    away_score: int


@dataclass(frozen=True)
class CancelledMatch:
    home_team: str
    away_team: str
    start_time: datetime


@dataclass(frozen=True)
class ResultsPage:
    matches: list[FinishedMatch]
    cancelled: list[CancelledMatch]
    rows_seen: int
    oldest_start: datetime | None
    page_count: int


@dataclass(frozen=True)
class Region:
    """Where OddsPortal places the caller, and the book set it shows there."""

    geo: str
    hashed_bookmakers: str


type BookmakerNames = Mapping[str, str]
"""Each bookmaker id's name."""


@dataclass(frozen=True)
class FeedMarketSpec:
    """One market's feed coordinates.

    ``handicap`` is the string as it appears in the feed key. ``outcomes`` are labels in feed
    order: home, draw, away, over, under.
    """

    betting_type: int
    scope: int
    handicap: str
    outcomes: tuple[str, ...]
    point: float | None = None


@dataclass(frozen=True)
class BookmakerPrices:
    name: str
    prices: tuple[float, ...]
    volumes: tuple[int, ...] | None
    last_change: datetime | None
    # The site shows the price struck through (the feed's ``act`` false).
    pulled: bool = False


FEED_MARKETS: dict[Market, FeedMarketSpec] = {
    Market.ONE_X_TWO: FeedMarketSpec(
        betting_type=1, scope=2, handicap="0", outcomes=("home", "draw", "away")
    ),
    Market.TOTALS: FeedMarketSpec(
        betting_type=2, scope=2, handicap="2.5", outcomes=("over", "under"), point=2.5
    ),
    Market.H2H: FeedMarketSpec(betting_type=3, scope=1, handicap="0", outcomes=("home", "away")),
}


@functools.cache
def _key() -> bytes:
    return hashlib.pbkdf2_hmac("sha256", _PASSWORD, _SALT, _PBKDF2_ITERATIONS, 32)


def decrypt_payload(body: str) -> Any:
    """Decrypt a feed response body and parse it as JSON.

    Bodies that are already plain JSON pass through. Raises ``OddsPortalError``
    for an empty body or any decoding failure.
    """
    stripped = body.strip()
    if not stripped:
        raise OddsPortalError("empty response body")
    try:
        if stripped[0] in "{[":
            return json.loads(stripped)
        outer = base64.b64decode(stripped).decode("latin1")
        ciphertext_b64, iv_hex = outer.rsplit(":", 1)
        decryptor = Cipher(algorithms.AES(_key()), modes.CBC(bytes.fromhex(iv_hex))).decryptor()
        padded = decryptor.update(base64.b64decode(ciphertext_b64)) + decryptor.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        data = unpadder.update(padded) + unpadder.finalize()
        for _ in range(3):
            if data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
        return json.loads(data.decode())
    except OddsPortalError:
        raise
    except Exception as e:
        raise OddsPortalError(
            f"could not decrypt payload ({type(e).__name__}: {e}); "
            "the site's encryption constants may have changed"
        ) from e


def _iter_dicts(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _iter_dicts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_dicts(value)


def _rsc_payload(html: str) -> str:
    chunks: list[str] = []
    for match in _PUSH_RE.finditer(html):
        try:
            item = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if len(item) >= 2 and item[0] == 1 and isinstance(item[1], str):
            chunks.append(item[1])
    return "".join(chunks)


def parse_listing(html: str) -> list[ListingEvent]:
    """Extract upcoming events from a listing page's RSC payload."""
    payload = _rsc_payload(html)
    events: dict[str, ListingEvent] = {}
    for line in payload.split("\n"):
        _, sep, rest = line.partition(":")
        if not sep:
            continue
        try:
            parsed = json.loads(rest)
        except json.JSONDecodeError:
            continue
        for node in _iter_dicts(parsed):
            if not all(key in node for key in _EVENT_KEYS):
                continue
            event_id = str(node["encodeEventId"])
            if event_id in events:
                continue
            events[event_id] = ListingEvent(
                event_id=event_id,
                sport_id=int(node["sport-id"]),
                home_team=str(node["home-name"]),
                away_team=str(node["away-name"]),
                start_time=datetime.fromtimestamp(int(node["date-start-timestamp"]), tz=UTC),
                url=BASE_URL + str(node["url"]),
            )

    if not events:
        finished_season = _FINISHED_SEASON_RE.search(payload)
        if finished_season is not None:
            logger.info("oddsportal_season_finished", season=finished_season.group(1))
            return []
        error_match = re.search(r'"productErrorType"\s*:\s*"([^"]*)"', payload)
        if error_match is None:
            raise OddsPortalError(
                "listing has no events and no empty-state marker; page format may have changed"
            )
        logger.warning("oddsportal_listing_empty", product_error_type=error_match.group(1))
    return list(events.values())


def parse_archive_path(html: str) -> str:
    """The proxy path of a results page's paginated archive feed, without a page suffix."""
    match = _ARCHIVE_URL_RE.search(_rsc_payload(html))
    if match is None:
        raise OddsPortalError("results page has no archive feed URL; page format may have changed")
    return f"/proxy/{match.group(1)}"


def parse_results_page(feed: Any) -> ResultsPage:
    """Finished and cancelled matches of one archive feed page, with the page's oldest kick-off."""
    data = feed.get("d") if isinstance(feed, dict) else None
    if not isinstance(data, dict):
        raise OddsPortalError("unexpected archive feed shape")
    try:
        rows = data["rows"]
        page_count = math.ceil(int(data["total"]) / int(data["onePage"]))
        starts = [datetime.fromtimestamp(int(row["date-start-timestamp"]), tz=UTC) for row in rows]
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise OddsPortalError(f"unexpected archive feed shape: {e!r}") from e

    matches: list[FinishedMatch] = []
    cancelled: list[CancelledMatch] = []
    for row, start in zip(rows, starts, strict=True):
        if row.get("status-id") == _STATUS_CANCELED:
            cancelled.append(
                CancelledMatch(
                    home_team=str(row["home-name"]),
                    away_team=str(row["away-name"]),
                    start_time=start,
                )
            )
            continue
        home, away = str(row.get("homeResult", "")), str(row.get("awayResult", ""))
        if row.get("status-id") != _STATUS_FINISHED or not (home.isdigit() and away.isdigit()):
            continue
        matches.append(
            FinishedMatch(
                home_team=str(row["home-name"]),
                away_team=str(row["away-name"]),
                start_time=start,
                home_score=int(home),
                away_score=int(away),
            )
        )
    return ResultsPage(
        matches=matches,
        cancelled=cancelled,
        rows_seen=len(rows),
        oldest_start=min(starts, default=None),
        page_count=page_count,
    )


def _outcome_values(raw: Any, count: int) -> list[Any] | None:
    """Normalise a per-outcome list or index-keyed dict to a list of ``count`` items."""
    if isinstance(raw, list):
        return raw if len(raw) == count else None
    if isinstance(raw, dict):
        if set(raw) != {str(i) for i in range(count)}:
            return None
        return [raw[str(i)] for i in range(count)]
    return None


def _decimal_prices(raw: Any, count: int) -> tuple[float, ...] | None:
    values = _outcome_values(raw, count)
    if values is None:
        return None
    try:
        prices = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        return None
    return prices if all(p > 1.0 for p in prices) else None


def _volumes(raw: Any, count: int) -> tuple[int, ...] | None:
    values = _outcome_values(raw, count)
    if values is None:
        return None
    try:
        return tuple(int(float(v)) for v in values)
    except (TypeError, ValueError):
        return None


def _last_change(raw: Any) -> datetime | None:
    if isinstance(raw, dict):
        raw = list(raw.values())
    if not isinstance(raw, list):
        return None
    try:
        stamps = [int(v) for v in raw if v]
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(max(stamps), tz=UTC) if stamps else None


def extract_market(
    feed: dict[str, Any], spec: FeedMarketSpec, names: BookmakerNames
) -> list[BookmakerPrices]:
    """Read per-bookmaker prices for one market from a decrypted feed.

    A bookmaker whose ``act`` flag is false, a price the site shows struck through, is
    returned with ``pulled`` set. Skips unknown bookmaker ids and rows
    with missing, wrongly sized or non-decimal (at or below 1.0) prices.
    """
    data = feed.get("d")
    if not isinstance(data, dict):
        raise OddsPortalError("unexpected feed shape: 'd' is not an object")
    # The site encodes an empty map as [] (or omits it) before any odds are posted.
    oddsdata = data.get("oddsdata")
    if oddsdata in (None, []):
        return []
    if not isinstance(oddsdata, dict):
        raise OddsPortalError("unexpected feed shape: 'd.oddsdata' is not an object")
    back = oddsdata.get("back")
    if back in (None, []):
        return []
    if not isinstance(back, dict):
        raise OddsPortalError("unexpected feed shape: 'd.oddsdata.back' is not an object")
    market = back.get(f"E-{spec.betting_type}-{spec.scope}-0-{spec.handicap}-0")
    return _market_prices(market, spec, names) if isinstance(market, dict) else []


def _market_prices(
    market: dict[str, Any], spec: FeedMarketSpec, names: BookmakerNames
) -> list[BookmakerPrices]:
    odds, active, volume, change_time = (
        v if isinstance(v, dict) else {}
        for v in (market.get(f) for f in ("odds", "act", "volume", "changeTime"))
    )

    result: list[BookmakerPrices] = []
    for bookmaker_id, raw_prices in odds.items():
        bookmaker_id = str(bookmaker_id)
        name = names.get(bookmaker_id)
        if name is None:
            logger.debug("oddsportal_unknown_bookmaker", bookmaker_id=bookmaker_id)
            continue
        prices = _decimal_prices(raw_prices, len(spec.outcomes))
        if prices is None:
            continue
        raw_volume = volume.get(bookmaker_id)
        result.append(
            BookmakerPrices(
                name=name,
                prices=prices,
                volumes=_volumes(raw_volume, len(spec.outcomes)) if raw_volume else None,
                last_change=_last_change(change_time.get(bookmaker_id)),
                pulled=active.get(bookmaker_id) is False,
            )
        )
    return result


def _checked(response: _Response, url: str) -> _Response:
    """The response when its status, or the one its proxy wrapped, is good."""
    status = response.status
    wrapped = _PROXY_ERROR_RE.match(response.text) if status == 200 else None
    if wrapped is not None:
        status = int(wrapped.group(1))
    if status == 429:
        raise RequestRefused(
            "HTTP 429", rate_limited=True, retry_after=_retry_after(response.retry_after)
        )
    if status >= 500:
        raise RequestRefused(f"HTTP {status}")
    if status != 200 or wrapped is not None:
        raise OddsPortalError(f"HTTP {status} for {url}")
    return response


def _retry_after(raw: str | None) -> timedelta | None:
    """The ``Retry-After`` header, in either of its forms: seconds or a date."""
    if raw is None:
        return None
    try:
        return timedelta(seconds=max(int(raw), 0))
    except (ValueError, OverflowError):
        pass
    try:
        return max(parsedate_to_datetime(raw) - datetime.now(UTC), timedelta(0))
    except (ValueError, TypeError):
        logger.warning("oddsportal_retry_after_unreadable", value=raw)
        return None


class OddsPortalClient:
    """Async client owning one HTTP session. Use as ``async with``.

    Each method sends exactly one request and never retries: the caller keeps the pace.
    """

    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> OddsPortalClient:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_SECONDS)
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _fetch(self, url: str, headers: Mapping[str, str]) -> _Response:
        if self._session is None:
            raise RuntimeError("OddsPortalClient must be used as an async context manager")
        async with self._session.get(url, headers=headers) as response:
            return _Response(
                response.status,
                await response.text(),
                _age_seconds(response.headers.get("Age")),
                response.headers.get("Retry-After"),
            )

    async def _get(self, url: str, headers: Mapping[str, str]) -> _Response:
        try:
            return _checked(await self._fetch(url, headers), url)
        except (TimeoutError, aiohttp.ClientError) as e:
            raise RequestRefused(type(e).__name__) from e

    async def _get_page(self, path: str) -> str:
        return (await self._get(BASE_URL + path, _PAGE_HEADERS)).text

    async def _get_json(self, path: str) -> Any:
        return _decrypt(await self._get(BASE_URL + path, _XHR_HEADERS), path)

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        return parse_listing(await self._get_page(path))

    async def fetch_archive_path(self, results_path: str) -> str:
        return parse_archive_path(await self._get_page(results_path))

    async def fetch_results_page(self, archive_path: str, page: int) -> ResultsPage:
        """One page of a league's finished and cancelled matches, the newest on page 1."""
        return parse_results_page(await self._get_json(f"{archive_path}/page/{page}/"))

    async def fetch_region(self) -> Region:
        home = await self._get_json("/proxy/api/home-data")
        try:
            return Region(str(home["geoIPcode"]), str(home["userData"]["hashedBookmakers"]))
        except (KeyError, TypeError) as e:
            raise OddsPortalError(f"unexpected region shape: {e!r}") from e

    async def fetch_names(self) -> BookmakerNames:
        providers = await self._get_json("/proxy/ajax-providers-bonus-data/0/?logged=0")
        try:
            return {str(k): str(v) for k, v in providers["d"]["providersNames"].items()}
        except (KeyError, TypeError, AttributeError) as e:
            raise OddsPortalError(f"unexpected bookmaker names shape: {e!r}") from e

    async def fetch_odds(
        self, event: ListingEvent, market: Market, region: Region, names: BookmakerNames
    ) -> list[BookmakerPrices]:
        """Every bookmaker's prices for one market of one match, past the CDN cache."""
        spec = FEED_MARKETS[market]
        # The CDN keys its cache on every query param except ``_``.
        url = (
            f"{BASE_URL}/proxy/match-event/1-{event.sport_id}-{event.event_id}-"
            f"{spec.betting_type}-{spec.scope}-{region.hashed_bookmakers}.dat"
            f"?geo={region.geo}&lang=en&cb={uuid.uuid4().hex}"
        )
        response = await self._get(url, {**_XHR_HEADERS, "Referer": urldefrag(event.url).url})
        if response.age is not None and response.age > MAX_FEED_AGE_SECONDS:
            raise RequestRefused("stale")
        feed = _decrypt(response, url)
        data = feed.get("d") if isinstance(feed, dict) else None
        if not isinstance(data, dict):
            raise OddsPortalError(f"unexpected feed shape for {url}")
        if "E" in data:
            raise RequestRefused(str(data["E"]))
        return extract_market(feed, spec, names)


def _decrypt(response: _Response, url: str) -> Any:
    try:
        return decrypt_payload(response.text)
    except OddsPortalError as e:
        raise OddsPortalError(f"{e} (url={url})") from e
