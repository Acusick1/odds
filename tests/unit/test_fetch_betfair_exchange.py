"""Tests for fetch_betfair_exchange job helpers."""

from __future__ import annotations

import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from betfairlightweight.exceptions import LoginError
from odds_lambda.betfair.client import BetfairBook
from odds_lambda.betfair.constants import SPORT_CONFIG
from odds_lambda.betfair.session import BetfairLoginFailed
from odds_lambda.fetch_tier import FetchTier
from odds_lambda.jobs.fetch_betfair_exchange import (
    CADENCE,
    IngestionStats,
    _should_skip_book,
    main,
)
from odds_lambda.scheduling.decision import ScheduleDecision
from odds_lambda.scheduling.jobs import JobContext


def _book(
    *,
    inplay: bool = False,
    status: str = "OPEN",
    runners_count: int = 3,
) -> BetfairBook:
    from odds_lambda.betfair.client import BetfairRunner

    runners = [
        BetfairRunner(
            selection_id=i,
            runner_name=f"R{i}",
            best_back=2.0,
            best_lay=2.05,
            back_size=10.0,
            lay_size=10.0,
            last_price_traded=2.0,
        )
        for i in range(runners_count)
    ]
    return BetfairBook(
        market_id="1.x",
        market_type="MATCH_ODDS",
        betfair_event_id="x",
        betfair_event_name="A v B",
        market_start_time=datetime(2026, 4, 25, 14, 0, tzinfo=UTC),
        market_status=status,
        inplay=inplay,
        total_matched=1000.0,
        runners=runners,
    )


class TestBetfairCadence:
    """Validate the BFE-specific cadence values (aggressive cheap-API polling)."""

    def test_closing_band(self) -> None:
        assert CADENCE.interval_for(FetchTier.CLOSING) == 0.25

    def test_pregame_band(self) -> None:
        assert CADENCE.interval_for(FetchTier.PREGAME) == 0.5

    def test_far_bands_all_2h(self) -> None:
        assert CADENCE.interval_for(FetchTier.DAY_BEFORE) == 2.0
        assert CADENCE.interval_for(FetchTier.EARLY) == 2.0
        assert CADENCE.interval_for(FetchTier.OPENING) == 2.0

    def test_no_game_band(self) -> None:
        assert CADENCE.no_game == 6.0


class TestShouldSkipBook:
    def test_inplay_skipped(self) -> None:
        assert _should_skip_book(_book(inplay=True), SPORT_CONFIG["soccer_epl"].match_odds)

    @pytest.mark.parametrize("status", ["CLOSED", "INACTIVE", "closed"])
    def test_closed_skipped(self, status: str) -> None:
        assert _should_skip_book(_book(status=status), SPORT_CONFIG["soccer_epl"].match_odds)

    def test_open_3way_kept(self) -> None:
        assert not _should_skip_book(_book(runners_count=3), SPORT_CONFIG["soccer_epl"].match_odds)

    def test_2way_for_3way_market_skipped(self) -> None:
        # EPL is 3-way h2h, but only 2 runners → skip (corrupt)
        assert _should_skip_book(_book(runners_count=2), SPORT_CONFIG["soccer_epl"].match_odds)

    def test_2way_for_2way_market_kept(self) -> None:
        assert not _should_skip_book(
            _book(runners_count=2), SPORT_CONFIG["baseball_mlb"].match_odds
        )


class TestBetfairPreparation:
    @pytest.mark.asyncio
    async def test_missing_credentials_follow_prebooking_and_prevent_collection(self) -> None:
        from odds_lambda.jobs.fetch_betfair_exchange import main
        from odds_lambda.scheduling.decision import ScheduleDecision
        from odds_lambda.scheduling.jobs import JobContext

        settings = SimpleNamespace(
            betfair=SimpleNamespace(enabled=True, username="test", password="test", app_key=None),
            scheduler=SimpleNamespace(dry_run=True),
        )
        decision = ScheduleDecision(
            should_execute=True,
            reason="scheduled game",
            next_execution=datetime.now(UTC) + timedelta(hours=1),
            tier=FetchTier.CLOSING,
        )
        with (
            patch("odds_lambda.jobs.fetch_betfair_exchange.get_settings", return_value=settings),
            patch(
                "odds_lambda.jobs.fetch_betfair_exchange.decide_collection_run",
                AsyncMock(return_value=decision),
            ),
            patch(
                "odds_lambda.scheduling.collection.self_schedule", new_callable=AsyncMock
            ) as book,
            patch(
                "odds_lambda.scheduling.collection.job_alert_context", new_callable=Mock
            ) as alerts,
            patch("odds_lambda.jobs.fetch_betfair_exchange.shared_session") as session,
        ):
            with pytest.raises(AssertionError):
                await main(JobContext(sport="soccer_epl"))
        book.assert_awaited_once()
        alerts.assert_not_called()
        session.assert_not_called()


class TestBetfairSharedLogin:
    @pytest.fixture
    def job(self) -> Iterator[SimpleNamespace]:
        settings = SimpleNamespace(
            betfair=SimpleNamespace(
                enabled=True,
                username="u",
                password="p",
                app_key="k",
                cert_file="cert",
                cert_key="key",
                lookahead_hours=168,
            ),
            scheduler=SimpleNamespace(dry_run=False),
        )
        decision = ScheduleDecision(
            should_execute=True,
            reason="scheduled game",
            next_execution=datetime.now(UTC) + timedelta(hours=1),
            tier=FetchTier.CLOSING,
        )

        @asynccontextmanager
        async def alert_context(name: str) -> AsyncIterator[None]:
            yield

        client = Mock()
        client.trading.session_token = None
        client.trading.session_expired = False

        def login() -> None:
            client.trading.session_token = "token"

        client.login.side_effect = login
        module = "odds_lambda.jobs.fetch_betfair_exchange"
        with (
            patch(f"{module}.get_settings", return_value=settings),
            patch(f"{module}.decide_collection_run", AsyncMock(return_value=decision)),
            patch("odds_lambda.scheduling.collection.self_schedule", new_callable=AsyncMock),
            patch("odds_lambda.scheduling.collection.job_alert_context", alert_context),
            patch(f"{module}.require_rows_for_games", new_callable=AsyncMock) as require_rows,
            patch(f"{module}.ingest_sport", new_callable=AsyncMock) as ingest,
            patch(
                "odds_lambda.betfair.session.BetfairExchangeClient", return_value=client
            ) as client_class,
            patch("odds_lambda.betfair.session._sessions", weakref.WeakKeyDictionary()),
        ):
            ingest.side_effect = lambda cfg, **_: IngestionStats(sport=cfg.sport_key)
            yield SimpleNamespace(
                client=client, client_class=client_class, ingest=ingest, require_rows=require_rows
            )

    async def test_two_leagues_runs_share_one_login(self, job: SimpleNamespace) -> None:
        await main(JobContext(sport="soccer_epl"))
        await main(JobContext(sport="soccer_spain_la_liga"))

        assert job.client.login.call_count == 1
        assert job.ingest.await_count == 2
        job.client.logout.assert_not_called()

    async def test_the_client_gets_the_configured_certificate(self, job: SimpleNamespace) -> None:
        await main(JobContext(sport="soccer_epl"))

        kwargs = job.client_class.call_args.kwargs
        assert (kwargs["cert_file"], kwargs["cert_key"]) == ("cert", "key")

    async def test_a_login_that_never_succeeds_fails_the_run(self, job: SimpleNamespace) -> None:
        job.client.login.side_effect = LoginError({"loginStatus": "CERT_AUTH_REQUIRED"})

        with pytest.raises(BetfairLoginFailed):
            await main(JobContext(sport="soccer_epl"))
        job.ingest.assert_not_awaited()

    async def test_an_ingestion_error_is_recorded_without_failing_the_run(
        self, job: SimpleNamespace
    ) -> None:
        job.ingest.side_effect = RuntimeError("catalogue unreadable")

        await main(JobContext(sport="soccer_epl"))

        errors = job.require_rows.await_args.kwargs["errors_by_sport"]
        assert errors == {"soccer_epl": ["catalogue unreadable"]}
