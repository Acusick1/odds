"""Which crowded kick-offs move to the Odds API, and when its calls for them are made (#736)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Collection, Sequence
from datetime import UTC, datetime, timedelta
from itertools import count
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from odds_core.vocabulary import Market
from odds_lambda import crowded_kickoffs
from odds_lambda.crowded_kickoffs import (
    CALL_MARGIN,
    CrowdedPlan,
    Fixture,
    Move,
    OddsApiUse,
    assign,
    serve_crowded_kickoffs,
    serve_moved_games,
)
from odds_lambda.oddsportal_schedule import InputPoint

from tests.virtual_time import VirtualTime

CHAMP = "soccer_efl_champ"
EPL = "soccer_epl"
LA_LIGA = "soccer_spain_la_liga"
SERIE_A = "soccer_italy_serie_a"
FOOTBALL = (EPL, CHAMP, LA_LIGA, SERIE_A, "soccer_germany_bundesliga", "soccer_france_ligue_one")
BOXING_DAY = datetime(2026, 12, 26, tzinfo=UTC)
KICKOFF = BOXING_DAY.replace(hour=15)

_ids = count(1)


def _games(sport_key: str, kickoff: datetime, n: int) -> list[Fixture]:
    return [Fixture(kickoff, sport_key, next(_ids)) for _ in range(n)]


def _at(hour: int, minute: int = 0) -> datetime:
    return BOXING_DAY.replace(hour=hour, minute=minute)


def _point(before: int, max_age: int = 10, market: Market = Market.ONE_X_TWO) -> InputPoint:
    return InputPoint(market, timedelta(minutes=before), timedelta(minutes=max_age))


# The 1x2 points of the six-league candidates: each decision time with its own 10-minute age,
# exchange-steam-continuation's 180-minute lookbacks of 120 and 60 and team-news-latency's
# 15-minute lookbacks of 50 and 40.
POINTS = [
    _point(360),
    _point(300, 60),
    _point(240, 60),
    _point(120),
    _point(65),
    _point(60),
    _point(55),
    _point(50),
    _point(40),
    _point(30),
]


class TestAssign:
    def test_boxing_day_moves_only_the_championships_three_pm_games(self) -> None:
        fixtures = [
            *_games(CHAMP, _at(12, 30), 2),
            *_games(EPL, _at(12, 30), 1),
            *_games(CHAMP, _at(15), 10),
            *_games(EPL, _at(15), 4),
            *_games(EPL, _at(17, 30), 1),
            *_games(EPL, _at(20), 1),
        ]

        assert assign(fixtures, FOOTBALL) == (Move(CHAMP, _at(15), _at(15)),)

    def test_a_quiet_day_moves_none(self) -> None:
        fixtures = [*_games(CHAMP, _at(15), 3), *_games(LA_LIGA, _at(15, 15), 3)]

        assert assign(fixtures, FOOTBALL) == ()

    def test_the_epl_never_moves_even_as_the_largest_league(self) -> None:
        fixtures = [*_games(EPL, _at(15), 9), *_games(LA_LIGA, _at(15), 2)]

        assert assign(fixtures, FOOTBALL) == (Move(LA_LIGA, _at(15), _at(15)),)
        assert assign(_games(EPL, _at(15), 10), FOOTBALL) == ()

    def test_largest_league_moves_first_until_six_games_remain(self) -> None:
        fixtures = [
            *_games(CHAMP, _at(15), 3),
            *_games(LA_LIGA, _at(15), 5),
            *_games(SERIE_A, _at(15), 4),
            *_games(EPL, _at(15), 2),
        ]

        # 14 games: La Liga leaves 9, then Serie A leaves 5.
        assert assign(fixtures, FOOTBALL) == (
            Move(LA_LIGA, _at(15), _at(15)),
            Move(SERIE_A, _at(15), _at(15)),
        )

    def test_a_league_moves_all_its_games_of_the_cluster(self) -> None:
        fixtures = [
            *_games(CHAMP, _at(15), 4),
            *_games(CHAMP, _at(15, 30), 2),
            *_games(EPL, _at(15, 45), 3),
        ]

        assert assign(fixtures, FOOTBALL) == (Move(CHAMP, _at(15), _at(15, 30)),)

    def test_games_more_than_45_minutes_after_a_clusters_first_start_another(self) -> None:
        fixtures = [*_games(CHAMP, _at(15), 5), *_games(LA_LIGA, _at(15, 46), 5)]

        assert assign(fixtures, FOOTBALL) == ()

    def test_a_league_without_an_odds_api_path_stays(self) -> None:
        fixtures = [*_games(CHAMP, _at(15), 5), *_games(LA_LIGA, _at(15), 4)]

        assert assign(fixtures, [EPL, LA_LIGA]) == (Move(LA_LIGA, _at(15), _at(15)),)

    def test_the_result_depends_on_the_fixtures_alone_not_their_order(self) -> None:
        fixtures = [*_games(CHAMP, _at(15), 10), *_games(EPL, _at(15), 4)]

        assert assign(reversed(fixtures), FOOTBALL) == assign(fixtures, FOOTBALL)

    def test_a_cluster_keeps_its_games_once_its_first_has_kicked_off(self) -> None:
        early = _games(EPL, _at(14, 30), 1)
        later = [*_games(CHAMP, _at(15), 5), *_games(LA_LIGA, _at(15, 10), 2)]

        # Read before and after 14:30: the 14:30 game is in both reads, so the grouping holds.
        assert assign([*early, *later], FOOTBALL) == (Move(CHAMP, _at(15), _at(15)),)


class FakeOddsApi:
    """The stored Odds API snapshots, and the calls that add to them."""

    def __init__(self, time: VirtualTime, games: Sequence[Fixture]) -> None:
        self.time = time
        self.games = games
        self.calls: list[datetime] = []
        self.stored: defaultdict[int, list[datetime]] = defaultdict(list)
        self.spare = True
        self.fail_at: set[int] = set()
        self.missed: list[str] = []

    async def snapshot_times(
        self, event_ids: Collection[int], since: datetime
    ) -> dict[int, list[datetime]]:
        return {e: [t for t in self.stored[e] if t >= since] for e in event_ids}

    async def has_spare_units(self, sport_key: str) -> bool:
        return self.spare

    async def call(
        self, sport_key: str, games: Sequence[Fixture], use: OddsApiUse, now: datetime
    ) -> None:
        self.calls.append(self.time.now())
        if len(self.calls) in self.fail_at:
            raise RuntimeError("HTTP 500")
        use.calls += 1
        for game in games:
            self.stored[game.event_id].append(self.time.now())

    async def alert_missed(self, sport_key: str, problem: str) -> None:
        self.missed.append(problem)


GAMES = [Fixture(KICKOFF, CHAMP, 1), Fixture(KICKOFF, CHAMP, 2)]
PLAN = CrowdedPlan(tuple(GAMES), (Move(CHAMP, KICKOFF, KICKOFF),))


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeOddsApi:
    time = VirtualTime(KICKOFF - timedelta(hours=7))
    fake = FakeOddsApi(time, GAMES)
    monkeypatch.setattr(crowded_kickoffs, "_sleep", time.sleep)
    monkeypatch.setattr(crowded_kickoffs, "_snapshot_times", fake.snapshot_times)
    monkeypatch.setattr(crowded_kickoffs, "has_spare_units", fake.has_spare_units)
    monkeypatch.setattr(crowded_kickoffs, "_call", fake.call)
    monkeypatch.setattr(crowded_kickoffs, "_alert_missed", fake.alert_missed)
    return fake


async def _serve(
    api: FakeOddsApi,
    ends: datetime,
    plan: CrowdedPlan = PLAN,
    points: Sequence[InputPoint] = POINTS,
) -> OddsApiUse:
    return await api.time.run(serve_moved_games(CHAMP, plan, points, ends, clock=api.time.now))


def _before(*minutes: int) -> list[datetime]:
    return [KICKOFF - timedelta(minutes=m) - CALL_MARGIN for m in minutes]


class TestServeMovedGames:
    async def test_one_call_serves_each_group_of_windows_that_one_snapshot_can(
        self, api: FakeOddsApi
    ) -> None:
        use = await _serve(api, KICKOFF)

        # 65 serves the 70 window too, 55 the 60 one; the others share no time.
        assert api.calls == _before(360, 300, 240, 120, 65, 55, 40, 30)
        assert use.calls == 8
        assert not api.missed

    async def test_a_call_after_the_run_ends_is_left_for_the_next_run(
        self, api: FakeOddsApi
    ) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=75)

        await _serve(api, KICKOFF - timedelta(minutes=60))

        assert api.calls == _before(65)

    async def test_a_window_opening_after_the_run_is_not_waited_for(self, api: FakeOddsApi) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=125)

        await _serve(api, KICKOFF - timedelta(minutes=110))

        assert api.calls == _before(120)

    async def test_a_window_already_served_gets_no_call(self, api: FakeOddsApi) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=70)
        for game in GAMES:
            api.stored[game.event_id].append(KICKOFF - timedelta(minutes=68))

        await _serve(api, KICKOFF - timedelta(minutes=50))

        # The 75-65 and 70-60 windows hold the snapshot at 68; 65-55 still needs a call.
        assert api.calls == _before(55)

    async def test_no_call_when_the_key_has_no_spare_units(self, api: FakeOddsApi) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=35)
        api.spare = False

        use = await _serve(api, KICKOFF)

        assert api.calls == []
        assert use.stopped

    async def test_a_failed_call_is_recorded_and_the_next_window_still_gets_its_call(
        self, api: FakeOddsApi
    ) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=45)
        api.fail_at = {1}

        use = await _serve(api, KICKOFF)

        assert api.calls == _before(40, 30)
        assert use.errors == ["RuntimeError: HTTP 500"]
        assert "1 calls failed" in api.missed[-1]

    async def test_a_window_that_closed_with_no_snapshot_alerts(self, api: FakeOddsApi) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=45)

        await _serve(api, KICKOFF - timedelta(minutes=44))

        assert len(api.missed) == 1
        assert "input windows of moved games closed" in api.missed[0]

    async def test_only_the_leagues_moved_games_and_served_market_count(
        self, api: FakeOddsApi
    ) -> None:
        api.time.moment = KICKOFF - timedelta(minutes=45)
        plan = CrowdedPlan(
            (*GAMES, Fixture(KICKOFF, LA_LIGA, 3)), (Move(LA_LIGA, KICKOFF, KICKOFF),)
        )

        use = await _serve(api, KICKOFF, plan=plan, points=[_point(30, market=Market.TOTALS)])

        assert (api.calls, use) == ([], OddsApiUse())


class TestServeCrowdedKickoffs:
    async def _run(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch, plan: AsyncMock
    ) -> list[CrowdedPlan]:
        """The plans handed over from 7 h before kick-off to kick-off."""
        taken: list[CrowdedPlan] = []
        monkeypatch.setattr(crowded_kickoffs, "crowded_plan", plan)
        with pytest.raises(asyncio.CancelledError):
            await api.time.run(
                serve_crowded_kickoffs({CHAMP: POINTS}, taken.append, clock=api.time.now),
                until=KICKOFF,
            )
        return taken

    async def test_every_window_gets_its_one_call_across_the_readings_of_the_plan(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        taken = await self._run(api, monkeypatch, AsyncMock(return_value=PLAN))

        assert api.calls == _before(360, 300, 240, 120, 65, 55, 40, 30)
        assert not api.missed
        assert len(taken) > 30

    async def test_an_unreadable_plan_leaves_the_games_to_oddsportal_until_the_next_reading(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = AsyncMock(side_effect=[RuntimeError("no database"), *[PLAN] * 100])

        taken = await self._run(api, monkeypatch, plan)

        assert taken[:2] == [CrowdedPlan(), PLAN]
        assert len(api.calls) == 8

    async def test_a_failure_while_serving_does_not_end_the_service(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(crowded_kickoffs, "serve_moved_games", AsyncMock(side_effect=OSError))

        taken = await self._run(api, monkeypatch, AsyncMock(return_value=PLAN))

        assert len(taken) > 30
        assert taken[1] == CrowdedPlan()

    async def test_a_key_at_its_reserve_hands_the_games_back_at_once(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api.spare = False

        taken = await self._run(
            api, monkeypatch, AsyncMock(side_effect=[PLAN, *[CrowdedPlan()] * 100])
        )

        assert taken[:2] == [PLAN, CrowdedPlan()]
        assert api.calls == []

    async def test_a_pass_that_hangs_hands_the_games_back(
        self, api: FakeOddsApi, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def hang(*args: object, **kwargs: object) -> None:
            await asyncio.Event().wait()

        taken: list[CrowdedPlan] = []
        monkeypatch.setattr(crowded_kickoffs, "PASS_TIMEOUT", timedelta(milliseconds=20))
        monkeypatch.setattr(crowded_kickoffs, "crowded_plan", AsyncMock(return_value=PLAN))
        monkeypatch.setattr(crowded_kickoffs, "serve_moved_games", hang)
        service = asyncio.create_task(
            serve_crowded_kickoffs({CHAMP: POINTS}, taken.append, clock=api.time.now)
        )

        await asyncio.sleep(0.2)
        service.cancel()

        assert taken == [PLAN, CrowdedPlan()]


class TestCall:
    async def test_only_moved_games_not_yet_under_way_are_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = KICKOFF
        started, due = now - timedelta(hours=2), now + timedelta(hours=1)
        kept: list[datetime] = []

        class Client:
            units_used = 1

            async def __aenter__(self) -> Client:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

        class Service:
            def __init__(self, client: Client) -> None:
                pass

            async def ingest_sport(self, sport_key: str, **kwargs: Any) -> Any:
                for listed in (started, due, due + timedelta(minutes=4), due + timedelta(hours=1)):
                    event = SimpleNamespace(commence_time=listed)
                    if kwargs["keep"](event):
                        kept.append(listed)
                assert (kwargs["regions"], kwargs["markets"]) == (["uk"], ["h2h"])
                return SimpleNamespace(processed_events=len(kept), quota_remaining=200, failures=[])

        monkeypatch.setattr(crowded_kickoffs, "TheOddsAPIClient", Client)
        monkeypatch.setattr(crowded_kickoffs, "OddsIngestionService", Service)
        monkeypatch.setattr(crowded_kickoffs, "record_to_alert_history", AsyncMock())
        use = OddsApiUse()

        await crowded_kickoffs._call(
            CHAMP, [Fixture(started, CHAMP, 1), Fixture(due, CHAMP, 2)], use, now
        )

        assert kept == [due, due + timedelta(minutes=4)]
        assert (use.calls, use.units, use.snapshots_stored) == (1, 1, 2)
