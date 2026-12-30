"""Tests for the OddsPortal HTTP client, using captured fixtures and synthetic feeds."""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from odds_core.vocabulary import Market
from odds_lambda.oddsportal_client import (
    FEED_MARKETS,
    MAX_FEED_AGE_SECONDS,
    BookmakerPrices,
    ListingEvent,
    OddsPortalClient,
    OddsPortalError,
    Region,
    RequestRefused,
    _age_seconds,
    _Response,
    decrypt_payload,
    extract_market,
    parse_archive_path,
    parse_listing,
    parse_results_page,
)
from structlog.testing import capture_logs

Encrypt = Callable[..., str]

NAMES = {"16": "bet365", "44": "Betfair Exchange", "417": "Betway"}
REGION = Region(geo="GB", hashed_bookmakers="a" * 32)
EVENT = ListingEvent(
    event_id="2wo3m634",
    sport_id=1,
    home_team="Everton",
    away_team="Chelsea",
    start_time=datetime(2026, 10, 17, 11, 30, tzinfo=UTC),
    url="https://www.oddsportal.com/football/h2h/chelsea-x/everton-y/#2wo3m634",
)
KEY_1X2 = "E-1-2-0-0-0"
EMPTY_LISTING = (
    '<script>self.__next_f.push([1,"1:{\\"productErrorType\\":\\"no_data_now\\"}\\n"])</script>'
)


def _feed(market: dict[str, Any], key: str = KEY_1X2) -> dict[str, Any]:
    return {"s": 1, "d": {"oddsdata": {"back": {key: market}, "lay": {}}}}


def _read(fixtures: Path, name: str) -> str:
    return (fixtures / name).read_text()


class TestDecryptPayload:
    def test_round_trip(self, encrypt_payload: Encrypt) -> None:
        assert decrypt_payload(encrypt_payload({"a": [1, 2]})) == {"a": [1, 2]}

    def test_gzipped_round_trip(self, encrypt_payload: Encrypt) -> None:
        assert decrypt_payload(encrypt_payload({"a": 1}, gzipped=True)) == {"a": 1}

    def test_plain_json_passes_through(self) -> None:
        assert decrypt_payload('{"a": 1}') == {"a": 1}
        assert decrypt_payload("[1]") == [1]

    @pytest.mark.parametrize("body", ["", "   \n"])
    def test_empty_body_raises(self, body: str) -> None:
        with pytest.raises(OddsPortalError, match="empty"):
            decrypt_payload(body)

    def test_garbage_raises(self) -> None:
        with pytest.raises(OddsPortalError, match="could not decrypt"):
            decrypt_payload(base64.b64encode(b"not:valid").decode())


class TestFixtures:
    def test_home_data(self, oddsportal_fixtures: Path) -> None:
        home = decrypt_payload(_read(oddsportal_fixtures, "home_data.enc"))

        assert home["userData"]["hashedBookmakers"] == "2f97c08752e51a3424ea2efa16c1cc0e"
        assert home["geoIPcode"] == "GB"

    def test_providers(self, oddsportal_fixtures: Path) -> None:
        names = decrypt_payload(_read(oddsportal_fixtures, "providers.enc"))["d"]["providersNames"]

        assert names["16"] == "bet365"
        assert names["44"] == "Betfair Exchange"

    @pytest.mark.parametrize(
        ("fixture", "market", "outcomes"),
        [
            ("feed_epl_1x2.enc", Market.ONE_X_TWO, 3),
            ("feed_epl_over_under.enc", Market.TOTALS, 2),
            ("feed_mlb_home_away.enc", Market.H2H, 2),
        ],
    )
    def test_feed_extraction(
        self, oddsportal_fixtures: Path, fixture: str, market: Market, outcomes: int
    ) -> None:
        names = decrypt_payload(_read(oddsportal_fixtures, "providers.enc"))["d"]["providersNames"]
        feed = decrypt_payload(_read(oddsportal_fixtures, fixture))

        bookmakers = extract_market(feed, FEED_MARKETS[market], names)

        assert bookmakers
        for bk in bookmakers:
            assert len(bk.prices) == outcomes
            assert all(p > 1.0 for p in bk.prices)

    def test_recorded_struck_through_book_is_pulled(self, oddsportal_fixtures: Path) -> None:
        # In this recorded feed 10bet (id 14) is the one book with ``act`` false, the row the
        # match page shows struck through.
        names = decrypt_payload(_read(oddsportal_fixtures, "providers.enc"))["d"]["providersNames"]
        feed = decrypt_payload(_read(oddsportal_fixtures, "feed_epl_1x2.enc"))

        bookmakers = extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], names)

        pulled = [(b.name, b.prices) for b in bookmakers if b.pulled]
        assert pulled == [("10bet", (2.66, 3.35, 2.52))]
        assert len([b for b in bookmakers if not b.pulled]) > 10

    def test_epl_listing(self, oddsportal_fixtures: Path) -> None:
        events = parse_listing(_read(oddsportal_fixtures, "epl_listing.html"))

        assert len(events) == 5
        assert {e.sport_id for e in events} == {1}
        first = events[0]
        assert first.home_team == "Everton"
        assert first.away_team == "Chelsea"
        assert first.start_time.tzinfo is not None
        assert first.url.startswith("https://www.oddsportal.com/football/h2h/")
        assert first.url.endswith(f"#{first.event_id}")

    def test_mlb_listing(self, oddsportal_fixtures: Path) -> None:
        events = parse_listing(_read(oddsportal_fixtures, "mlb_listing.html"))

        assert len(events) == 2
        assert {e.sport_id for e in events} == {6}

    def test_no_data_listing_is_empty_and_warns(self, oddsportal_fixtures: Path) -> None:
        with capture_logs() as logs:
            events = parse_listing(_read(oddsportal_fixtures, "listing_no_data.html"))

        assert events == []
        assert any(
            log["event"] == "oddsportal_listing_empty"
            and log["product_error_type"] == "no_data_now"
            for log in logs
        )

    @pytest.mark.parametrize(
        "html",
        [
            "<html><body>no push scripts</body></html>",
            '<script>self.__next_f.push([1,"1:{\\"foo\\":1}\\n"])</script>',
        ],
    )
    def test_listing_without_events_or_marker_raises(self, html: str) -> None:
        with pytest.raises(OddsPortalError, match="page format may have changed"):
            parse_listing(html)

    @pytest.mark.parametrize("season", ["mlb-2026", "nba-2025-2026"])
    def test_a_redirect_to_the_finished_season_is_empty(self, season: str) -> None:
        payload = json.dumps(f'26:E{{"digest":"NEXT_REDIRECT;replace;/x/usa/{season}/;308;"}}\n')

        assert parse_listing(f"<script>self.__next_f.push([1,{payload}])</script>") == []

    def test_listing_events_are_unique(self, oddsportal_fixtures: Path) -> None:
        events = parse_listing(_read(oddsportal_fixtures, "epl_listing.html"))

        assert len({e.event_id for e in events}) == len(events)


class TestExtractMarket:
    def test_dict_and_list_price_shapes(self) -> None:
        feed = _feed(
            {
                "odds": {"16": [2.0, 3.0, 4.0], "417": {"0": 2.1, "1": 3.1, "2": 4.1}},
                "act": {"16": True, "417": True},
            }
        )

        result = extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES)

        assert {b.name: b.prices for b in result} == {
            "bet365": (2.0, 3.0, 4.0),
            "Betway": (2.1, 3.1, 4.1),
        }

    def test_inactive_bookmaker_is_pulled(self) -> None:
        feed = _feed(
            {
                "odds": {"16": [2.0, 3.0, 4.0], "417": [2.1, 3.1, 4.1]},
                "act": {"16": False, "417": True},
            }
        )

        result = extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES)

        assert {b.name: (b.prices, b.pulled) for b in result} == {
            "bet365": ((2.0, 3.0, 4.0), True),
            "Betway": ((2.1, 3.1, 4.1), False),
        }

    def test_unknown_bookmaker_skipped(self) -> None:
        feed = _feed({"odds": {"9999": [2.0, 3.0, 4.0]}, "act": {"9999": True}})

        assert extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES) == []

    def test_missing_market_returns_empty(self) -> None:
        feed = _feed({"odds": {"16": [2.0, 2.0]}}, key="E-2-2-0-2.5-0")

        assert extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES) == []

    @pytest.mark.parametrize(
        "feed",
        [
            {"d": {}},
            {"d": {"oddsdata": None}},
            {"d": {"oddsdata": []}},
            {"d": {"oddsdata": {"back": None}}},
            {"d": {"oddsdata": {"back": []}}},
        ],
    )
    def test_no_odds_posted_yet_is_empty(self, feed: dict[str, Any]) -> None:
        assert extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES) == []

    @pytest.mark.parametrize(
        "feed",
        [
            {"d": None},
            {"d": []},
            {"d": {"oddsdata": "x"}},
            {"d": {"oddsdata": {"back": 3}}},
        ],
    )
    def test_structurally_wrong_feed_raises(self, feed: dict[str, Any]) -> None:
        with pytest.raises(OddsPortalError, match="unexpected feed shape"):
            extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES)

    @pytest.mark.parametrize(
        "prices", [[2.0, 3.0], [2.0, 0, 4.0], [2.0, None, 4.0], {"0": 2.0, "1": 3.0}, None]
    )
    def test_bad_prices_skipped(self, prices: Any) -> None:
        feed = _feed({"odds": {"16": prices}, "act": {"16": True}})

        assert extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES) == []

    def test_volumes_and_change_time(self) -> None:
        feed = _feed(
            {
                "odds": {"44": [2.0, 3.0, 4.0], "16": [2.0, 3.0, 4.0]},
                "act": {"44": True, "16": True},
                "volume": {"44": {"0": 100, "1": 200, "2": 300}},
                "changeTime": {"44": {"0": 1_760_000_000, "1": 1_760_000_100, "2": 1_760_000_050}},
            }
        )

        by_name = {b.name: b for b in extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES)}

        assert by_name["Betfair Exchange"].volumes == (100, 200, 300)
        assert by_name["Betfair Exchange"].last_change == datetime.fromtimestamp(
            1_760_000_100, tz=UTC
        )
        assert by_name["bet365"].volumes is None
        assert by_name["bet365"].last_change is None

    def test_empty_list_volume_is_ignored(self) -> None:
        feed = _feed({"odds": {"16": [2.0, 3.0, 4.0]}, "volume": [], "act": []})

        assert [b.volumes for b in extract_market(feed, FEED_MARKETS[Market.ONE_X_TWO], NAMES)] == [
            None
        ]


ARCHIVE = "ajax-sport-country-tournament-archive_/1/AbCdEfGh/X1X2/1/0"
RESULTS_HTML = (
    '<script>self.__next_f.push([1,"1:{\\"url\\":\\"https://www.oddsportal.com/'
    + ARCHIVE
    + '\\"}\\n"])</script>'
)


def _ts(day: int) -> int:
    return int(datetime(2026, 10, day, 15, 0, tzinfo=UTC).timestamp())


def _row(
    home: str, away: str, day: int, status: int = 3, home_result: str = "2", away_result: str = "1"
) -> dict[str, Any]:
    return {
        "home-name": home,
        "away-name": away,
        "date-start-timestamp": _ts(day),
        "status-id": status,
        "homeResult": home_result,
        "awayResult": away_result,
    }


def _archive_feed(rows: list[dict[str, Any]], total: int = 4, one_page: int = 2) -> dict[str, Any]:
    return {"s": 1, "d": {"rows": rows, "total": total, "onePage": one_page}}


FRESH_FEED = _feed({"odds": {"16": [2.0, 3.0, 4.0]}, "act": {"16": True}})
PROXY_503 = "URL:/ajax-sport-country-tournament-archive_/1/SY30SsKF/X0X1/1/0/page/1/ Status: 503"


class FakeClient(OddsPortalClient):
    """Client whose HTTP layer replays scripted responses."""

    def __init__(self, *responses: _Response | BaseException) -> None:
        super().__init__()
        self.responses = list(responses)
        self.requests: list[tuple[str, Mapping[str, str]]] = []

    async def _fetch(self, url: str, headers: Mapping[str, str]) -> _Response:
        self.requests.append((url, headers))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    async def odds(self, market: Market = Market.ONE_X_TWO) -> list[BookmakerPrices]:
        return await self.fetch_odds(EVENT, market, REGION, NAMES)


class TestRequests:
    async def test_odds_request_shape(self, encrypt_payload: Encrypt) -> None:
        client = FakeClient(_Response(200, encrypt_payload(FRESH_FEED)))

        result = await client.odds()

        assert [b.name for b in result] == ["bet365"]
        [(url, headers)] = client.requests
        assert re.fullmatch(
            re.escape(
                "https://www.oddsportal.com/proxy/match-event/"
                f"1-1-2wo3m634-1-2-{'a' * 32}.dat?geo=GB&lang=en&cb="
            )
            + "[0-9a-f]{32}",
            url,
        )
        assert headers["Referer"] == (
            "https://www.oddsportal.com/football/h2h/chelsea-x/everton-y/"
        )
        assert headers["X-Requested-With"] == "XMLHttpRequest"
        assert headers["x-client-platform"] == "next-op"
        assert headers["x-language"] == "en"
        assert headers["Accept"] == "*/*"
        assert headers["Accept-Language"] == "en-GB"
        assert "Chrome/" in headers["User-Agent"]

    async def test_totals_ask_for_the_over_under_feed(self, encrypt_payload: Encrypt) -> None:
        client = FakeClient(
            _Response(200, encrypt_payload(_feed({"odds": {}}, key="E-2-2-0-2.5-0")))
        )

        assert await client.odds(Market.TOTALS) == []
        assert "-2-2-" in client.requests[0][0]

    async def test_each_odds_request_busts_the_cache_afresh(self, encrypt_payload: Encrypt) -> None:
        served = _Response(200, encrypt_payload(FRESH_FEED))
        client = FakeClient(served, served)

        await client.odds()
        await client.odds()

        assert client.requests[0][0] != client.requests[1][0]

    async def test_region_and_names_are_one_request_each(self, oddsportal_fixtures: Path) -> None:
        client = FakeClient(
            _Response(200, _read(oddsportal_fixtures, "home_data.enc")),
            _Response(200, _read(oddsportal_fixtures, "providers.enc")),
        )

        assert await client.fetch_region() == Region("GB", "2f97c08752e51a3424ea2efa16c1cc0e")
        assert (await client.fetch_names())["16"] == "bet365"

        assert [url for url, _ in client.requests] == [
            "https://www.oddsportal.com/proxy/api/home-data",
            "https://www.oddsportal.com/proxy/ajax-providers-bonus-data/0/?logged=0",
        ]

    async def test_an_unexpected_region_or_names_shape_raises(
        self, encrypt_payload: Encrypt
    ) -> None:
        empty = _Response(200, encrypt_payload({}))
        client = FakeClient(empty, empty)

        with pytest.raises(OddsPortalError, match="region"):
            await client.fetch_region()
        with pytest.raises(OddsPortalError, match="names"):
            await client.fetch_names()

    async def test_a_listing_is_one_page_request(self, oddsportal_fixtures: Path) -> None:
        client = FakeClient(_Response(200, _read(oddsportal_fixtures, "epl_listing.html")))

        events = await client.fetch_listing("/football/england/premier-league/")

        assert len(events) == 5
        assert [url for url, _ in client.requests] == [
            "https://www.oddsportal.com/football/england/premier-league/"
        ]

    async def test_results_are_asked_for_by_archive_page(self, encrypt_payload: Encrypt) -> None:
        client = FakeClient(
            _Response(200, RESULTS_HTML),
            _Response(200, encrypt_payload(_archive_feed([_row("Arsenal", "Everton", 4)]))),
        )

        path = await client.fetch_archive_path("/football/england/premier-league/results/")
        page = await client.fetch_results_page(path, 2)

        assert [m.home_team for m in page.matches] == ["Arsenal"]
        assert client.requests[1][0] == f"https://www.oddsportal.com/proxy/{ARCHIVE}/page/2/"

    async def test_context_manager_opens_and_closes_session(self) -> None:
        with pytest.raises(RuntimeError):
            await OddsPortalClient()._fetch("http://x", {})
        async with OddsPortalClient() as client:
            session = client._session
            assert session is not None
        assert session.closed


class TestRefusals:
    @pytest.mark.parametrize(
        ("answer", "reason", "rate_limited"),
        [
            (_Response(429, ""), "HTTP 429", True),
            (_Response(200, PROXY_503.replace("503", "429")), "HTTP 429", True),
            (_Response(503, ""), "HTTP 503", False),
            (_Response(200, PROXY_503), "HTTP 503", False),
            (TimeoutError(), "TimeoutError", False),
            (aiohttp.ClientConnectionError("boom"), "ClientConnectionError", False),
        ],
    )
    async def test_a_refused_request_is_sent_once(
        self, answer: _Response | BaseException, reason: str, rate_limited: bool
    ) -> None:
        client = FakeClient(answer)

        with pytest.raises(RequestRefused) as refused:
            await client.odds()

        assert (refused.value.reason, refused.value.rate_limited) == (reason, rate_limited)
        assert len(client.requests) == 1

    async def test_a_feed_error_is_a_refusal(self, encrypt_payload: Encrypt) -> None:
        body = encrypt_payload({"s": 1, "d": {"E": "notFound"}, "refresh": 20})

        with pytest.raises(RequestRefused, match="notFound"):
            await FakeClient(_Response(200, body)).odds()

    @pytest.mark.parametrize(
        ("age", "stale"),
        [
            (None, False),
            (MAX_FEED_AGE_SECONDS, False),
            (MAX_FEED_AGE_SECONDS + 1, True),
            (math.inf, True),
        ],
    )
    async def test_an_old_cached_feed_is_refused(
        self, encrypt_payload: Encrypt, age: float | None, stale: bool
    ) -> None:
        client = FakeClient(_Response(200, encrypt_payload(FRESH_FEED), age))

        if stale:
            with pytest.raises(RequestRefused, match="stale"):
                await client.odds()
        else:
            assert await client.odds()

    @pytest.mark.parametrize(
        ("raw", "expected"), [(None, None), ("0", 0.0), ("13790", 13790.0), ("soon", math.inf)]
    )
    def test_age_header_parsing(self, raw: str | None, expected: float | None) -> None:
        assert _age_seconds(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "seconds"), [(None, None), ("120", 120), ("-5", 0), ("soon", None)]
    )
    async def test_retry_after_is_carried(self, raw: str | None, seconds: int | None) -> None:
        with pytest.raises(RequestRefused) as refused:
            await FakeClient(_Response(429, "", retry_after=raw)).odds()

        expected = None if seconds is None else timedelta(seconds=seconds)
        assert refused.value.retry_after == expected

    async def test_retry_after_can_be_a_date(self) -> None:
        at = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
        with pytest.raises(RequestRefused) as refused:
            await FakeClient(_Response(429, "", retry_after=at)).odds()

        assert refused.value.retry_after is not None
        assert timedelta(minutes=59) < refused.value.retry_after <= timedelta(hours=1)

    @pytest.mark.parametrize(
        ("answer", "message"),
        [
            (_Response(404, ""), "HTTP 404 for .*match-event"),
            (_Response(200, "URL:/ajax-x_/1/a/ Status: 404"), "HTTP 404 for .*match-event"),
            (_Response(200, ""), "match-event"),
        ],
    )
    async def test_an_unusable_answer_is_a_fault(self, answer: _Response, message: str) -> None:
        with pytest.raises(OddsPortalError, match=message) as fault:
            await FakeClient(answer).odds()

        assert not isinstance(fault.value, RequestRefused)


class TestResultsParsing:
    def test_archive_path_is_the_proxy_path_without_a_page(self) -> None:
        assert parse_archive_path(RESULTS_HTML) == f"/proxy/{ARCHIVE}"

    def test_page_without_archive_url_raises(self) -> None:
        with pytest.raises(OddsPortalError, match="archive"):
            parse_archive_path(EMPTY_LISTING)

    def test_finished_rows_carry_scores(self) -> None:
        page = parse_results_page(_archive_feed([_row("Arsenal", "Leeds", 10, away_result="0")]))

        [match] = page.matches
        assert (match.home_team, match.away_team) == ("Arsenal", "Leeds")
        assert (match.home_score, match.away_score) == (2, 0)
        assert match.start_time == datetime(2026, 10, 10, 15, 0, tzinfo=UTC)

    def test_cancelled_rows_are_collected_apart_from_finished_ones(self) -> None:
        rows = [_row("A", "B", 10, status=5, home_result="", away_result=""), _row("G", "H", 13)]

        page = parse_results_page(_archive_feed(rows))

        assert [m.home_team for m in page.matches] == ["G"]
        [cancelled] = page.cancelled
        assert (cancelled.home_team, cancelled.away_team) == ("A", "B")
        assert cancelled.start_time == datetime(2026, 10, 10, 15, 0, tzinfo=UTC)

    def test_unfinished_and_unscored_rows_are_skipped(self) -> None:
        rows = [
            _row("A", "B", 10, status=1, home_result="", away_result=""),
            _row("E", "F", 12, home_result="", away_result=""),
            _row("G", "H", 13),
        ]

        page = parse_results_page(_archive_feed(rows))

        assert [m.home_team for m in page.matches] == ["G"]
        assert page.cancelled == []
        assert page.oldest_start == datetime(2026, 10, 10, 15, 0, tzinfo=UTC)

    def test_page_count_rounds_up(self) -> None:
        assert parse_results_page(_archive_feed([], total=101, one_page=50)).page_count == 3

    @pytest.mark.parametrize(
        "feed", [{}, {"d": {}}, {"d": {"rows": [], "total": "x", "onePage": 1}}]
    )
    def test_unexpected_shape_raises(self, feed: dict[str, Any]) -> None:
        with pytest.raises(OddsPortalError, match="archive feed"):
            parse_results_page(feed)


class TestRecordedResultsFeed:
    def test_archive_path_from_a_real_page(self, oddsportal_fixtures: Path) -> None:
        path = parse_archive_path(_read(oddsportal_fixtures, "mlb_results_page.html"))

        assert path.startswith("/proxy/ajax-sport-country-tournament-archive_/6/")

    def test_rows_from_a_real_feed_page(self, oddsportal_fixtures: Path) -> None:
        feed = json.loads(_read(oddsportal_fixtures, "mlb_results_feed.json"))

        page = parse_results_page(feed)

        assert page.rows_seen == 5
        assert page.page_count == 50
        assert [(m.home_team, m.away_team, m.home_score, m.away_score) for m in page.matches] == [
            ("Cleveland Guardians", "Tampa Bay Rays", 1, 3),
            ("Cleveland Guardians", "Tampa Bay Rays", 3, 7),
            ("Los Angeles Dodgers", "Milwaukee Brewers", 4, 6),
        ]
