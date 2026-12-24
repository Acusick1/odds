"""The daily report of candidates' inputs served and OddsPortal's feed responses."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from odds_core.models import AlertHistory, OddsSnapshot
from odds_core.vocabulary import Market, Source, TimeBasis
from odds_lambda.candidate_rules.snapshot import registry_snapshot
from odds_lambda.oddsportal_coverage import coverage_window, daily_coverage
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import make_epl_event

KICKOFF = datetime(2026, 11, 21, 15, 0, tzinfo=UTC)
NOW = datetime(2026, 11, 21, 20, 0, tzinfo=UTC)


@pytest.fixture
def one_candidate(registry: Path) -> Iterator[None]:
    fields = {
        "name": "gap",
        "description": "d",
        "kind": "rule",
        "books": "uk_retail",
        "market": "1x2",
        "leagues": ["soccer_epl"],
        "version": 1,
        "issue": 1,
        "start_date": "2026-11-09",
        "status": "active",
        "rule": "exchange_gap",
        "rule_sha256": "0" * 64,
        "params": {
            "threshold": 0.01,
            "minutes_before_kickoff": [60, 30],
            "max_input_age_minutes": 10,
        },
    }
    (registry / "gap.yaml").write_text(yaml.safe_dump(fields))
    yield


def _snapshot(event_id: int, minutes_before: int, **changes: object) -> OddsSnapshot:
    return OddsSnapshot(
        event_id=event_id,
        snapshot_time=KICKOFF - timedelta(minutes=minutes_before),
        time_basis=TimeBasis.OBSERVED,
        **({"source": Source.ODDSPORTAL, "market": Market.ONE_X_TWO} | changes),
    )


@pytest.mark.usefixtures("one_candidate")
class TestDailyCoverage:
    async def test_counts_the_decisions_a_snapshot_of_the_market_served(
        self, pglite_async_session: AsyncSession
    ) -> None:
        session = pglite_async_session
        for event_id in (1, 2):
            session.add(
                make_epl_event(
                    event_id, KICKOFF, home_team=f"H{event_id}", away_team=f"A{event_id}"
                )
            )
        await session.flush()
        session.add_all(
            [
                _snapshot(1, 65),  # serves KO-60
                _snapshot(1, 45),  # too old for KO-30
                _snapshot(2, 35, source=Source.BETFAIR),
                _snapshot(2, 32, market=Market.TOTALS),
                AlertHistory(
                    alert_type="oddsportal_feeds:soccer_epl",
                    severity="info",
                    message="m",
                    context={"served": 3, "notFound": 1},
                    sent_at=KICKOFF,
                ),
                AlertHistory(
                    alert_type="oddsportal_feeds:basketball_nba",
                    severity="info",
                    message="m",
                    context={"served": 2},
                    sent_at=KICKOFF,
                ),
            ]
        )
        await session.commit()

        since, until = coverage_window(1, NOW)
        [day] = await daily_coverage(session, registry_snapshot().candidates, since, until)

        assert day.day == date(2026, 11, 21)
        assert (day.decisions_served, day.decisions_due) == (1, 4)
        assert day.responses == Counter(served=5, notFound=1)

    async def test_a_decision_still_to_come_is_not_due(
        self, pglite_async_session: AsyncSession
    ) -> None:
        pglite_async_session.add(make_epl_event(1, KICKOFF))
        await pglite_async_session.commit()

        since, until = coverage_window(1, KICKOFF - timedelta(minutes=45))
        [day] = await daily_coverage(
            pglite_async_session, registry_snapshot().candidates, since, until
        )

        assert day.decisions_due == 1
