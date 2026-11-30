"""HTTP client for OddsPortal's listing pages and encrypted odds feed.

No browser is involved: event listings come from the React Server Components
payload embedded in the listing HTML, and odds come from the JSON feed the
site's own pages call. See docs/adr/0009-oddsportal-feed-client.md.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import gzip
import hashlib
import json
import math
import re
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Any
from urllib.parse import urldefrag

import aiohttp
import structlog
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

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
_XHR_HEADERS = {
    **_BASE_HEADERS,
    "X-Requested-With": "XMLHttpRequest",
    "x-client-platform": "next-op",
    "x-language": "en",
    "Accept": "*/*",
}

_REQUEST_TIMEOUT_SECONDS = 30
_RETRY_ATTEMPTS = 3
_FEED_ERROR_MAX_RETRIES = 2
_FEED_ERROR_DEFAULT_REFRESH_SECONDS = 20
_FEED_ERROR_MAX_REFRESH_SECONDS = 30
# The CDN caches a match feed for up to 5 h; a candidate reads prices at most 10 minutes old.
MAX_FEED_AGE_SECONDS = 120
_STALE_FEED_RETRIES = 1

_PUSH_RE = re.compile(r"self\.__next_f\.push\((\[.*?\])\)</script>", re.DOTALL)
_EVENT_KEYS = ("encodeEventId", "home-name", "away-name", "date-start-timestamp", "url", "sport-id")
_ARCHIVE_URL_RE = re.compile(
    r'"url":"' + re.escape(BASE_URL) + r'/(ajax-sport-country-tournament-archive_/[^"]+)"'
)
_PROXY_ERROR_RE = re.compile(r"\AURL:\S+ Status: (\d{3})\s*\Z")
_STATUS_FINISHED = 3
_STATUS_CANCELED = 5


class OddsPortalError(Exception):
    """Raised when OddsPortal returns something the client cannot use."""


class _TransientError(Exception):
    """Retryable HTTP status (429 or 5xx), possibly wrapped in a proxy error body."""


@dataclass(frozen=True)
class _Response:
    status: int
    text: str
    age: float | None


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
class FetchedResults:
    matches: list[FinishedMatch]
    rows_seen: int
    complete: bool
    cancelled: list[CancelledMatch] = field(default_factory=list)


@dataclass(frozen=True)
class BookmakerContext:
    hashed_bookmakers: str
    geo: str
    names: dict[str, str]


@dataclass(frozen=True)
class FeedMarketSpec:
    """One market's feed coordinates and its pipeline representation.

    ``handicap`` is the string as it appears in the feed key. ``outcomes`` are
    labels in feed order: home, draw, away, over, under. A ``ladder`` market has no
    fixed line: the feed returns every line the books quote, and the line is data.
    ``scopes`` are the feed scopes to request; bookmakers are split across them, so the
    market is their union. ``mirror_line`` says a ladder's feed line is the home side's
    and the away outcome takes its negative (spreads). ``line_window`` is how far, in
    points, from the main line a ladder keeps lines.
    """

    betting_type: int
    scopes: tuple[int, ...]
    handicap: str
    pipeline_key: str
    outcomes: tuple[str, ...]
    point: float | None = None
    ladder: bool = False
    mirror_line: bool = False
    line_window: float = 2.0


@dataclass(frozen=True)
class BookmakerPrices:
    bookmaker_id: str
    name: str
    prices: tuple[float, ...]
    volumes: tuple[int, ...] | None
    last_change: datetime | None
    line: float | None = None
    # The site shows the price struck through (the feed's ``act`` false).
    pulled: bool = False


# Keys are the LeagueSpec market keys.
FEED_MARKETS: dict[str, FeedMarketSpec] = {
    "1x2": FeedMarketSpec(
        betting_type=1,
        scopes=(2,),
        handicap="0",
        pipeline_key="1x2",
        outcomes=("home", "draw", "away"),
    ),
    "over_under_2_5": FeedMarketSpec(
        betting_type=2,
        scopes=(2,),
        handicap="2.5",
        pipeline_key="totals",
        outcomes=("over", "under"),
        point=2.5,
    ),
    "home_away": FeedMarketSpec(
        betting_type=3,
        scopes=(1,),
        handicap="0",
        pipeline_key="h2h",
        outcomes=("home", "away"),
    ),
    # Basketball over/under and Asian handicap: the whole ladder comes in one request per
    # scope, and bookmakers are split between scopes 1 and 2 (all UK books are in one or
    # the other). The site labels scope 1 "FT including OT" and scope 2 "Full Time", but in
    # three live games scope 2's books quoted the same main lines and the same de-vigged
    # P(over) within about 1pp of scope 1's, where a regulation-only market would sit 2-3pp
    # lower, so both are overtime-inclusive and are read as one market.
    "totals_ladder": FeedMarketSpec(
        betting_type=2,
        scopes=(1, 2),
        handicap="",
        pipeline_key="totals",
        outcomes=("over", "under"),
        ladder=True,
    ),
    "spreads_ladder": FeedMarketSpec(
        betting_type=5,
        scopes=(1, 2),
        handicap="",
        pipeline_key="spreads",
        outcomes=("home", "away"),
        ladder=True,
        mirror_line=True,
    ),
}

# The key's line is lossy (the site strips trailing zeros: ``E-5-1-0-1-0`` is handicap 10),
# so it only filters type and scope; the line is the market's ``handicapValue``.
_LADDER_KEY = re.compile(r"^E-(\d+)-(\d+)-0-.+-0$")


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
    feed: dict[str, Any],
    spec: FeedMarketSpec,
    names: dict[str, str],
    scope: int | None = None,
) -> list[BookmakerPrices]:
    """Read per-bookmaker prices for one market from a decrypted feed.

    A bookmaker whose ``act`` flag is false, a price the site shows struck through, is
    returned with ``pulled`` set. Skips unknown bookmaker ids and rows
    with missing, wrongly sized or non-decimal (at or below 1.0) prices. A ladder
    market returns one row per bookmaker and line, each carrying its ``line``; a fixed
    market carries the spec's ``point``. ``scope`` defaults to the spec's first.
    """
    scope = spec.scopes[0] if scope is None else scope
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
    if spec.ladder:
        markets = [
            (_handicap_value(market), market)
            for raw_key, market in back.items()
            if (match := _LADDER_KEY.match(raw_key))
            and (int(match.group(1)), int(match.group(2))) == (spec.betting_type, scope)
            and isinstance(market, dict)
        ]
    else:
        markets = [(spec.point, back.get(f"E-{spec.betting_type}-{scope}-0-{spec.handicap}-0"))]

    result: list[BookmakerPrices] = []
    for line, market in markets:
        if not isinstance(market, dict):
            continue
        if spec.ladder and line is None:
            logger.warning("oddsportal_ladder_line_missing", market=spec.pipeline_key)
            continue
        result.extend(_market_prices(market, spec, names, line))
    return result


def _handicap_value(market: dict[str, Any]) -> float | None:
    try:
        value = float(market["handicapValue"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _market_prices(
    market: dict[str, Any], spec: FeedMarketSpec, names: dict[str, str], line: float | None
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
                bookmaker_id=bookmaker_id,
                name=name,
                prices=prices,
                volumes=_volumes(raw_volume, len(spec.outcomes)) if raw_volume else None,
                last_change=_last_change(change_time.get(bookmaker_id)),
                line=line,
                pulled=active.get(bookmaker_id) is False,
            )
        )
    return result


def select_main_line_window(prices: list[BookmakerPrices], window: float) -> list[BookmakerPrices]:
    """Keep the lines within ``window`` points of the main line of a ladder.

    The main line is the one quoted by the most bookmakers (OddsPortal's own marker),
    and among equals the one whose two prices are closest in implied probability,
    taking the median across bookmakers; pulled prices do not count. No line, or no
    two-way price that is not pulled, selects nothing.
    """
    by_line: dict[float, list[BookmakerPrices]] = {}
    for row in prices:
        if row.line is not None and len(row.prices) == 2:
            by_line.setdefault(row.line, []).append(row)
    live = {line for line, rows in by_line.items() if any(not r.pulled for r in rows)}
    if not live:
        return []

    def rank(line: float) -> tuple[int, float]:
        rows = [r for r in by_line[line] if not r.pulled]
        gaps = sorted(abs(1 / r.prices[0] - 1 / r.prices[1]) for r in rows)
        return (-len({r.bookmaker_id for r in rows}), gaps[len(gaps) // 2])

    main = min(live, key=lambda line: (rank(line), abs(line)))
    return [r for line in sorted(by_line) if abs(line - main) <= window for r in by_line[line]]


def _decrypt(response: _Response, url: str) -> Any:
    try:
        return decrypt_payload(response.text)
    except OddsPortalError as e:
        raise OddsPortalError(f"{e} (url={url})") from e


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


@dataclass
class _Waiter:
    granted: asyncio.Future[None]
    spacing: float


class RequestPacer:
    """Spaces the starts of the requests of every client that shares it.

    Each request starts at least the previous request's ``spacing`` after it. While requests
    wait, a priority request takes the next slot before any other, and requests of one level
    keep their order.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._next_slot = -math.inf
        self._priority: deque[_Waiter] = deque()
        self._normal: deque[_Waiter] = deque()
        self._dispatcher: asyncio.Task[None] | None = None

    async def wait(self, spacing: float, priority: bool = False) -> None:
        """Wait for a slot, then hold the next ``spacing`` seconds."""
        now = self._clock()
        if not self._priority and not self._normal and now >= self._next_slot:
            self._next_slot = now + spacing
            return
        loop = asyncio.get_running_loop()
        waiter = _Waiter(loop.create_future(), spacing)
        (self._priority if priority else self._normal).append(waiter)
        if (
            self._dispatcher is None
            or self._dispatcher.done()
            or self._dispatcher.get_loop() is not loop
        ):
            self._dispatcher = loop.create_task(self._dispatch())
        await waiter.granted

    async def _dispatch(self) -> None:
        while self._has_waiters():
            delay = self._next_slot - self._clock()
            if delay > 0:
                await _sleep(delay)
            # Chosen after the wait, so a priority request that arrived during it goes first.
            waiter = self._take_waiter()
            if waiter is None:
                return
            self._next_slot = self._clock() + waiter.spacing
            waiter.granted.set_result(None)
            # Let the granted request start before the next wait begins.
            await asyncio.sleep(0)

    def _has_waiters(self) -> bool:
        for queue in (self._priority, self._normal):
            # A cancelled request gives up its place.
            while queue and queue[0].granted.done():
                queue.popleft()
        return bool(self._priority or self._normal)

    def _take_waiter(self) -> _Waiter | None:
        if not self._has_waiters():
            return None
        return (self._priority or self._normal).popleft()


# One pacer per process: the scheduler scrapes several leagues concurrently, and OddsPortal sees
# them all as one caller.
_PROCESS_PACER = RequestPacer()


class OddsPortalClient:
    """Async client owning one HTTP session. Use as ``async with``.

    Each request starts at least ``request_delay`` seconds after the previous request of any
    client sharing ``pacer`` (by default every client in the process). After ``prioritise``,
    its requests are served before the others' waiting requests.
    """

    def __init__(self, request_delay: float = 1.0, pacer: RequestPacer | None = None) -> None:
        self._request_delay = request_delay
        self._pacer = pacer if pacer is not None else _PROCESS_PACER
        self._priority = False
        self._session: aiohttp.ClientSession | None = None

    def prioritise(self) -> None:
        """Serve this client's later requests before other clients' waiting requests."""
        self._priority = True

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

    async def _fetch(self, url: str, headers: dict[str, str]) -> _Response:
        if self._session is None:
            raise RuntimeError("OddsPortalClient must be used as an async context manager")
        async with self._session.get(url, headers=headers) as response:
            return _Response(
                response.status, await response.text(), _age_seconds(response.headers.get("Age"))
            )

    async def _get(self, url: str, headers: dict[str, str], bust_cache: bool = False) -> _Response:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(_RETRY_ATTEMPTS),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(
                (aiohttp.ClientError, asyncio.TimeoutError, _TransientError)
            ),
            sleep=_sleep,
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    await self._pacer.wait(self._request_delay, priority=self._priority)
                    # The CDN keys its cache on every query param except ``_``.
                    request_url = f"{url}&cb={uuid.uuid4().hex}" if bust_cache else url
                    response = await self._fetch(request_url, headers)
                    status = response.status
                    if status == 429 or status >= 500:
                        raise _TransientError(f"HTTP {status}")
                    if status != 200:
                        raise OddsPortalError(f"HTTP {status} for {url}")
                    wrapped = _PROXY_ERROR_RE.match(response.text)
                    if wrapped is not None:
                        upstream = int(wrapped.group(1))
                        if upstream == 429 or upstream >= 500:
                            raise _TransientError(f"upstream status {upstream}")
                        raise OddsPortalError(f"upstream status {upstream} for {url}")
                    return response
        except OddsPortalError:
            raise
        except (TimeoutError, aiohttp.ClientError, _TransientError) as e:
            raise OddsPortalError(
                f"request failed after {_RETRY_ATTEMPTS} attempts for {url}: "
                f"{type(e).__name__}: {e}"
            ) from e
        raise AssertionError("unreachable")  # pragma: no cover

    async def _get_json(self, url: str, headers: dict[str, str]) -> Any:
        return _decrypt(await self._get(url, headers), url)

    async def _get_fresh_json(self, url: str, headers: dict[str, str]) -> Any:
        """GET ``url`` past the CDN cache, refusing a response cached over ``MAX_FEED_AGE_SECONDS``."""
        for attempt in range(_STALE_FEED_RETRIES + 1):
            response = await self._get(url, headers, bust_cache=True)
            if response.age is None or response.age <= MAX_FEED_AGE_SECONDS:
                return _decrypt(response, url)
            logger.warning("oddsportal_feed_stale", url=url, age=response.age, attempt=attempt + 1)
        raise OddsPortalError(
            f"feed still {response.age} s old in the CDN cache after "
            f"{_STALE_FEED_RETRIES} retry for {url}"
        )

    async def fetch_listing(self, path: str) -> list[ListingEvent]:
        response = await self._get(
            BASE_URL + path, {**_BASE_HEADERS, "Accept": "text/html,application/xhtml+xml"}
        )
        return parse_listing(response.text)

    async def fetch_results(self, path: str, since: datetime) -> FetchedResults:
        """Finished and cancelled matches on a results page, newest first, back to the page holding ``since``.

        A page that fails after the first keeps the earlier pages and marks the result
        incomplete; a failure on the first page raises.
        """
        response = await self._get(
            BASE_URL + path, {**_BASE_HEADERS, "Accept": "text/html,application/xhtml+xml"}
        )
        archive = parse_archive_path(response.text)
        matches: list[FinishedMatch] = []
        cancelled: list[CancelledMatch] = []
        rows_seen = 0
        page = 1
        while True:
            try:
                feed = await self._get_json(f"{BASE_URL}{archive}/page/{page}/", _XHR_HEADERS)
                results = parse_results_page(feed)
            except OddsPortalError as e:
                if page == 1:
                    raise
                logger.error("oddsportal_results_page_failed", page=page, error=str(e))
                return FetchedResults(matches, rows_seen, complete=False, cancelled=cancelled)
            matches.extend(results.matches)
            cancelled.extend(results.cancelled)
            rows_seen += results.rows_seen
            if (
                results.oldest_start is None
                or results.oldest_start < since
                or page >= results.page_count
            ):
                return FetchedResults(matches, rows_seen, complete=True, cancelled=cancelled)
            page += 1

    async def fetch_bookmaker_context(self) -> BookmakerContext:
        home = await self._get_json(f"{BASE_URL}/proxy/api/home-data", _XHR_HEADERS)
        providers = await self._get_json(
            f"{BASE_URL}/proxy/ajax-providers-bonus-data/0/?logged=0", _XHR_HEADERS
        )
        try:
            return BookmakerContext(
                hashed_bookmakers=str(home["userData"]["hashedBookmakers"]),
                geo=str(home["geoIPcode"]),
                names={str(k): str(v) for k, v in providers["d"]["providersNames"].items()},
            )
        except (KeyError, TypeError, AttributeError) as e:
            raise OddsPortalError(f"unexpected bookmaker context shape: {e!r}") from e

    async def fetch_market(
        self, event: ListingEvent, market_key: str, context: BookmakerContext
    ) -> list[BookmakerPrices]:
        spec = FEED_MARKETS.get(market_key)
        if spec is None:
            raise OddsPortalError(f"unsupported market '{market_key}'")
        headers = {**_XHR_HEADERS, "Referer": urldefrag(event.url).url}
        by_book_line: dict[tuple[str, float | None], BookmakerPrices] = {}
        for scope in spec.scopes:
            url = (
                f"{BASE_URL}/proxy/match-event/1-{event.sport_id}-{event.event_id}-"
                f"{spec.betting_type}-{scope}-{context.hashed_bookmakers}.dat"
                f"?geo={context.geo}&lang=en"
            )
            feed = await self._fetch_feed(url, headers, event, market_key)
            for row in extract_market(feed, spec, context.names, scope):
                # A bookmaker quoted in two scopes keeps its first scope's price that is not
                # pulled, else its first scope's.
                held = by_book_line.get((row.bookmaker_id, row.line))
                if held is None or (held.pulled and not row.pulled):
                    by_book_line[(row.bookmaker_id, row.line)] = row
        prices = list(by_book_line.values())
        return select_main_line_window(prices, spec.line_window) if spec.ladder else prices

    async def _fetch_feed(
        self, url: str, headers: dict[str, str], event: ListingEvent, market_key: str
    ) -> dict[str, Any]:
        for attempt in range(_FEED_ERROR_MAX_RETRIES + 1):
            feed = await self._get_fresh_json(url, headers)
            data = feed.get("d") if isinstance(feed, dict) else None
            if not isinstance(data, dict):
                raise OddsPortalError(f"unexpected feed shape for {url}")
            if "E" not in data:
                return feed
            refresh = feed.get("refresh", _FEED_ERROR_DEFAULT_REFRESH_SECONDS)
            delay = min(
                refresh
                if isinstance(refresh, int | float)
                else _FEED_ERROR_DEFAULT_REFRESH_SECONDS,
                _FEED_ERROR_MAX_REFRESH_SECONDS,
            )
            logger.warning(
                "oddsportal_feed_error",
                event_id=event.event_id,
                market=market_key,
                error=data["E"],
                attempt=attempt + 1,
            )
            if attempt < _FEED_ERROR_MAX_RETRIES:
                await _sleep(delay)
        raise OddsPortalError(
            f"feed error '{data['E']}' persisted after {_FEED_ERROR_MAX_RETRIES} retries for {url}"
        )
