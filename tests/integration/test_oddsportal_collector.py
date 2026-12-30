"""The OddsPortal collector against a database: a restart, and one game from listing to price."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from odds_core.models import OddsSnapshot
from odds_core.vocabulary import Market
from odds_lambda import oddsportal_collector
from odds_lambda.oddsportal_client import OddsPortalClient, Region
from odds_lambda.oddsportal_collector import PACE, OddsPortalCollector
from odds_lambda.oddsportal_leagues import LEAGUE_SPECS
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import bet365_prices, listed_game, store_oddsportal
from tests.virtual_time import VirtualTime

EPL = LEAGUE_SPECS[0]


class TestRestart:
    async def test_a_restart_repeats_no_fetch_that_is_still_fresh(
        self, job_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = datetime.now(UTC)
        fresh = listed_game("Arsenal", "Chelsea", now + timedelta(hours=2))
        overdue = listed_game("Liverpool", "Everton", now + timedelta(hours=2))
        prices = bet365_prices(2.0, 3.3, 3.5)
        for game, ago in ((fresh, timedelta(minutes=30)), (overdue, timedelta(hours=3))):
            await store_oddsportal(
                EPL.sport_key, (game, Market.ONE_X_TWO, prices), fetched_at=now - ago
            )
        client = AsyncMock(spec=OddsPortalClient)
        client.fetch_region.return_value = Region("GB", "X0")
        client.fetch_names.return_value = {"16": "bet365"}
        client.fetch_listing.return_value = [fresh, overdue]
        client.fetch_odds.return_value = prices
        time = VirtualTime(now, io_seconds=0.2)
        monkeypatch.setattr(oddsportal_collector, "record_to_alert_history", AsyncMock())
        collector = OddsPortalCollector(client, [EPL], {}, now=time.now, sleep=time.sleep)

        with pytest.raises(asyncio.CancelledError):
            await time.run(collector.run(), until=now + 8 * PACE)

        assert [call.args[0] for call in client.fetch_odds.await_args_list] == [overdue]
        stored = (await job_session.execute(select(OddsSnapshot.snapshot_time))).scalars().all()
        assert sorted(stored)[-1] == now + 4 * PACE
