"""Unit tests for BackfillExecutor."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from odds_analytics import backfill_executor
from odds_analytics.backfill_executor import BackfillExecutor, CallProgress
from odds_analytics.backfill_plan import Call, Game, Manifest, Target
from odds_core.api_models import HistoricalOddsResponse, parse_api_event
from odds_core.config import APIConfig, Settings
from odds_core.models import OddsSnapshot
from odds_core.vocabulary import Market, Source, TimeBasis
from sqlalchemy.ext.asyncio import AsyncSession

from tests.test_helpers import add_event, make_epl_event

T0 = datetime(2026, 4, 18, 9, 55, 38, tzinfo=UTC)
# The provider's snapshot drifts seconds from its grid time.
SNAPSHOT = T0 + timedelta(seconds=3)
KICKOFF = datetime(2026, 4, 18, 15, 0, tzinfo=UTC)


def manifest(**overrides: Any) -> Manifest:
    data: dict[str, Any] = {
        "sport": "soccer_epl",
        "seasons": {"2025-26": {"start": "2025-07-01T00:00:00Z", "end": "2026-07-01T00:00:00Z"}},
        "markets": ["h2h", "totals"],
        "bookmakers": ["pinnacle", "williamhill"],
        "coverage": [{"min_lead_minutes": 1, "max_lead_minutes": 120, "max_input_age_minutes": 10}],
        "snapshot_grid": [{"start": "2022-09-01T00:00:38Z", "step_minutes": 5}],
        "probe": {
            "snapshots": ["2026-04-18T09:55:38Z"],
            "min_game_lead_hours": 12,
            "required_bookmakers": {},
        },
    }
    return Manifest.model_validate(data | overrides)


def call(at: datetime, *event_ids: int) -> Call:
    m = manifest()
    band = m.coverage[0]
    return Call(at, tuple(Target(Game(i, KICKOFF), band, at, at) for i in event_ids))


def raw_event(api_id: str) -> dict[str, Any]:
    return {
        "id": api_id,
        "sport_key": "soccer_epl",
        "sport_title": "EPL",
        "commence_time": KICKOFF.isoformat(),
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "bookmakers": [],
    }


def response(
    *api_ids: str, units: int | None = 20, quota: int | None = 1000, at: datetime = SNAPSHOT
) -> Any:
    raws = [raw_event(i) for i in api_ids]
    return HistoricalOddsResponse(
        events=[parse_api_event(r) for r in raws],
        raw_events_data=raws,
        response_time_ms=5,
        quota_remaining=quota,
        quota_used=4000,
        snapshot_time=at,
        units_used=units,
    )


class FakeClient:
    quota_remaining: int | None = 950
    quota_used: int | None = 4050

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []

    async def get_historical_odds(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Factory:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    def __call__(self) -> Factory:
        return self

    async def __aenter__(self) -> AsyncSession:
        return self._session

    async def __aexit__(self, *args: object) -> bool:
        return False


class FakeWriter:
    stored: list[dict[str, Any]] = []
    fetch_logs: list[Any] = []
    fail_store: bool = False

    def __init__(self, session: AsyncSession) -> None:
        pass

    async def store_envelope(self, **kwargs: Any) -> Any:
        if self.fail_store:
            raise RuntimeError("store failed")
        self.stored.append(kwargs)
        return SimpleNamespace(snapshots_written=2)

    async def log_fetch(self, fetch_log: Any) -> Any:
        self.fetch_logs.append(fetch_log)
        return fetch_log


@pytest.fixture
def writer(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[FakeWriter]]:
    """Every returned game resolves to the event whose id is its position in the response."""
    FakeWriter.stored = []
    FakeWriter.fetch_logs = []
    FakeWriter.fail_store = False

    async def finder(sport_key: str, events: Any) -> None:
        return None

    async def resolve(finder: Any, session: Any, event: Any) -> Any:
        return SimpleNamespace(event=SimpleNamespace(id=int(event.odds_api_id[-1])))

    async def payload(session: Any, raw: Any) -> int:
        return 7

    monkeypatch.setattr(backfill_executor, "OddsWriter", FakeWriter)
    monkeypatch.setattr(backfill_executor, "odds_api_finder", finder)
    monkeypatch.setattr(backfill_executor, "attach_historical_odds_api_event", resolve)
    monkeypatch.setattr(backfill_executor, "store_payload", payload)
    yield FakeWriter


def executor(client: FakeClient, session: AsyncSession, **kwargs: Any) -> BackfillExecutor:
    return BackfillExecutor(
        manifest(),
        client=client,  # type: ignore[arg-type]
        session_factory=Factory(session),
        **kwargs,
    )


async def seed_snapshot(
    session: AsyncSession,
    event_id: int,
    at: datetime,
    source: Source,
    markets: tuple[Market, ...] = (Market.ONE_X_TWO, Market.TOTALS),
) -> None:
    for market in markets:
        session.add(
            OddsSnapshot(
                event_id=event_id,
                snapshot_time=at,
                source=source,
                market=market,
                time_basis=TimeBasis.SOURCE_STAMPED,
            )
        )
    await session.flush()


@pytest.mark.asyncio
class TestBackfillExecutor:
    async def test_the_request_comes_from_the_manifest_half_a_step_after_the_snapshot(
        self, test_session, writer
    ) -> None:
        client = FakeClient(response("e1"))

        async with executor(client, test_session, skip_existing=False) as ex:
            await ex.execute([call(T0, 1)])

        assert client.requests == [
            {
                "sport": "soccer_epl",
                "date": "2026-04-18T09:58:08Z",
                "markets": ["h2h", "totals"],
                "regions": None,
                "bookmakers": ["pinnacle", "williamhill"],
            }
        ]

    async def test_stores_every_returned_event_as_source_stamped_at_the_snapshot_time(
        self, test_session, writer
    ) -> None:
        client = FakeClient(response("e1", "e2", units=20, quota=900))
        progress: list[CallProgress] = []

        async with executor(client, test_session, skip_existing=False) as ex:
            result = await ex.execute([call(T0, 1, 2)], progress.append)

        assert [(s["event_id"], s["snapshot_time"]) for s in writer.stored] == [
            (1, SNAPSHOT),
            (2, SNAPSHOT),
        ]
        assert {(s["shape"].source, s["shape"].time_basis) for s in writer.stored} == {
            (Source.ODDS_API, TimeBasis.SOURCE_STAMPED)
        }
        assert [
            (f.sport_key, f.api_quota_remaining, f.api_quota_used) for f in writer.fetch_logs
        ] == [("soccer_epl", None, None)]
        assert (result.games_stored, result.snapshots_stored) == (2, 4)
        assert progress == [CallProgress(T0, "fetched", 2, 20, 900)]

    async def test_units_and_quota_follow_the_calls(self, test_session, writer) -> None:
        client = FakeClient(
            response("e1", units=20, quota=980),
            response("e1", units=20, quota=960, at=SNAPSHOT + timedelta(minutes=5)),
        )

        async with executor(client, test_session, skip_existing=False) as ex:
            result = await ex.execute([call(T0, 1), call(T0 + timedelta(minutes=5), 1)])

        assert (result.calls_made, result.units_used, result.quota_remaining) == (2, 40, 960)

    @pytest.mark.parametrize(("pause", "sleeps"), [(0.0, []), (0.5, [0.5, 0.5])])
    async def test_pauses_only_when_asked(
        self, test_session, writer, monkeypatch: pytest.MonkeyPatch, pause: float, sleeps: list
    ) -> None:
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        monkeypatch.setattr(backfill_executor.asyncio, "sleep", sleep)
        client = FakeClient(response("e1"), response("e1", at=SNAPSHOT + timedelta(minutes=5)))

        async with executor(client, test_session, skip_existing=False, pause_seconds=pause) as ex:
            await ex.execute([call(T0, 1), call(T0 + timedelta(minutes=5), 1)])

        assert slept == sleeps

    async def test_skips_a_call_whose_games_all_have_its_snapshot(
        self, test_session, writer
    ) -> None:
        for event_id in (1, 2):
            await add_event(test_session, make_epl_event(event_id, KICKOFF))
            await seed_snapshot(test_session, event_id, SNAPSHOT, Source.ODDS_API)
        client = FakeClient()

        async with executor(client, test_session) as ex:
            result = await ex.execute([call(T0, 1, 2)])

        assert (result.calls_made, result.calls_skipped) == (0, 1)
        assert client.requests == []

    async def test_skips_a_call_when_any_served_game_has_the_snapshot(
        self, test_session, writer
    ) -> None:
        for event_id in (1, 2):
            await add_event(test_session, make_epl_event(event_id, KICKOFF))
        await seed_snapshot(test_session, 1, SNAPSHOT, Source.ODDS_API)
        client = FakeClient()

        async with executor(client, test_session) as ex:
            result = await ex.execute([call(T0, 1, 2)])

        assert (result.calls_made, result.calls_skipped) == (0, 1)

    async def test_a_call_serving_only_the_game_without_the_snapshot_is_made(
        self, test_session, writer
    ) -> None:
        for event_id in (1, 2):
            await add_event(test_session, make_epl_event(event_id, KICKOFF))
        await seed_snapshot(test_session, 1, SNAPSHOT, Source.ODDS_API)
        client = FakeClient(response("e2"))

        async with executor(client, test_session) as ex:
            result = await ex.execute([call(T0, 2)])

        assert (result.calls_made, result.calls_skipped) == (1, 0)

    async def test_calls_when_no_served_game_has_a_requested_market(
        self, test_session, writer
    ) -> None:
        await add_event(test_session, make_epl_event(1, KICKOFF))
        await seed_snapshot(test_session, 1, SNAPSHOT, Source.ODDS_API, (Market.H2H,))
        client = FakeClient(response("e1"))

        async with executor(client, test_session) as ex:
            result = await ex.execute([call(T0, 1)])

        assert (result.calls_made, result.calls_skipped) == (1, 0)

    @pytest.mark.parametrize(
        ("offset", "source"),
        [
            (timedelta(minutes=-2, seconds=-30), Source.ODDS_API),
            (timedelta(minutes=2, seconds=31), Source.ODDS_API),
            (timedelta(0), Source.POLYMARKET),
        ],
    )
    async def test_a_snapshot_outside_the_step_or_of_another_source_does_not_count(
        self, test_session, writer, offset: timedelta, source: Source
    ) -> None:
        await add_event(test_session, make_epl_event(1, KICKOFF))
        await seed_snapshot(test_session, 1, T0 + offset, source)
        client = FakeClient(response("e1"))

        async with executor(client, test_session) as ex:
            result = await ex.execute([call(T0, 1)])

        assert result.calls_made == 1

    async def test_dry_run_makes_no_call(self, test_session, writer) -> None:
        client = FakeClient()
        progress: list[CallProgress] = []

        async with executor(client, test_session, dry_run=True) as ex:
            result = await ex.execute(
                [call(T0, 1), call(T0 + timedelta(minutes=5), 1)], progress.append
            )

        assert client.requests == []
        assert (result.would_fetch, result.calls_made, result.units_used) == (2, 0, 0)
        assert [p.status for p in progress] == ["would_fetch", "would_fetch"]
        assert writer.stored == []

    async def test_an_exception_stops_the_run(self, test_session, writer) -> None:
        client = FakeClient(response("e1"), RuntimeError("quota exhausted"), response("e1"))
        progress: list[CallProgress] = []
        calls = [call(T0 + timedelta(minutes=5 * i), 1) for i in range(3)]

        async with executor(client, test_session, skip_existing=False) as ex:
            with pytest.raises(RuntimeError, match="quota exhausted"):
                await ex.execute(calls, progress.append)

        assert len(client.requests) == 2
        assert [p.status for p in progress] == ["fetched", "failed"]
        assert progress[-1].message == "quota exhausted"

    async def test_a_failed_request_is_logged_without_a_quota(self, test_session, writer) -> None:
        client = FakeClient(RuntimeError("429 Too Many Requests"))

        async with executor(client, test_session, skip_existing=False) as ex:
            with pytest.raises(RuntimeError):
                await ex.execute([call(T0, 1), call(T0 + timedelta(minutes=5), 1)])

        assert len(client.requests) == 1
        assert [
            (log.success, log.api_quota_remaining, log.api_quota_used) for log in writer.fetch_logs
        ] == [(False, None, None)]
        assert "429" in writer.fetch_logs[0].error_message

    async def test_a_failed_store_is_logged_without_a_quota_and_stops(
        self, test_session, writer
    ) -> None:
        writer.fail_store = True
        client = FakeClient(response("e1", quota=900), response("e1"))
        client.quota_remaining = 900

        async with executor(client, test_session, skip_existing=False) as ex:
            with pytest.raises(RuntimeError, match="store failed"):
                await ex.execute([call(T0, 1), call(T0 + timedelta(minutes=5), 1)])

        assert len(client.requests) == 1
        assert [(log.success, log.api_quota_remaining) for log in writer.fetch_logs] == [
            (False, None)
        ]


class _KeyRecordingSession:
    def __init__(self) -> None:
        self.api_keys: list[str] = []

    def get(self, url: str, params: dict[str, Any], timeout: Any) -> _KeyRecordingResponse:
        self.api_keys.append(params["apiKey"])
        return _KeyRecordingResponse()

    async def close(self) -> None:
        return None


class _KeyRecordingResponse:
    status = 200
    headers = {"x-requests-remaining": "900", "x-requests-used": "100", "x-requests-last": "0"}

    def raise_for_status(self) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return {"timestamp": "2026-04-18T09:55:41Z", "data": []}

    async def __aenter__(self) -> _KeyRecordingResponse:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.mark.asyncio
class TestAcquisitionKey:
    @pytest.mark.parametrize(
        "sport", ["soccer_epl", "basketball_nba", "baseball_mlb", "soccer_spain_la_liga"]
    )
    async def test_every_manifest_spends_the_acquisition_key(
        self, test_session, writer, sport: str
    ) -> None:
        settings = Settings(
            api=APIConfig(keys="live,nba-live,purchased", acquisition_key_index=2),
            database={"url": "postgresql+asyncpg://localhost/test"},
        )
        recorder = _KeyRecordingSession()

        with (
            patch.object(backfill_executor, "get_settings", return_value=settings),
            patch("odds_lambda.data_fetcher.get_settings", return_value=settings),
        ):
            async with BackfillExecutor(
                manifest().model_copy(update={"sport": sport}),
                session_factory=Factory(test_session),
                skip_existing=False,
            ) as ex:
                ex._client.session = recorder  # type: ignore[union-attr]
                await ex.execute([call(T0, 1)])
                attempts = ex._client.rate_limit_attempts  # type: ignore[union-attr]

        assert recorder.api_keys == ["purchased"]
        assert attempts == backfill_executor.RATE_LIMIT_ATTEMPTS > 1

    async def test_an_unset_acquisition_key_stops_a_real_run(self, test_session, writer) -> None:
        settings = Settings(
            api=APIConfig(keys="a,b"),
            database={"url": "postgresql+asyncpg://localhost/test"},
        )

        with patch.object(backfill_executor, "get_settings", return_value=settings):
            with pytest.raises(ValueError, match="ODDS_API_ACQUISITION_KEY_INDEX"):
                async with BackfillExecutor(manifest(), session_factory=Factory(test_session)):
                    pass

    async def test_a_dry_run_needs_no_acquisition_key(self, test_session, writer) -> None:
        settings = Settings(
            api=APIConfig(keys="a,b"),
            database={"url": "postgresql+asyncpg://localhost/test"},
        )

        with patch.object(backfill_executor, "get_settings", return_value=settings):
            async with BackfillExecutor(
                manifest(), session_factory=Factory(test_session), dry_run=True
            ) as ex:
                result = await ex.execute([call(T0, 1)])

        assert result.would_fetch == 1
