"""Which OddsPortal request goes next: a pure choice, tested without a clock or a network."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from odds_core.models import EventStatus
from odds_core.vocabulary import Market
from odds_lambda.oddsportal_client import ListingEvent, Region
from odds_lambda.oddsportal_leagues import LEAGUE_SPECS
from odds_lambda.oddsportal_schedule import (
    PATIENCE,
    CollectorState,
    InputPoint,
    ListingRequest,
    NamesRequest,
    OddsRequest,
    RegionRequest,
    Request,
    ResultsRequest,
    next_request,
)
from odds_lambda.pending_results import PendingEvent

NOW = datetime(2026, 11, 21, 12, tzinfo=UTC)
QUARTER = timedelta(minutes=15)
EPL, NBA = "soccer_epl", "basketball_nba"
SPECS = {spec.sport_key: spec for spec in LEAGUE_SPECS}


def game(event_id: str, kickoff: datetime) -> ListingEvent:
    return ListingEvent(event_id, 1, f"Home {event_id}", f"Away {event_id}", kickoff, "")


def point(before: int, max_age: int = 10, market: Market = Market.ONE_X_TWO) -> InputPoint:
    return InputPoint(market, timedelta(minutes=before), timedelta(minutes=max_age))


def finished(hours_ago: float) -> PendingEvent:
    return PendingEvent(1, NOW - timedelta(hours=hours_ago), EventStatus.LIVE)


def known(**games: Sequence[ListingEvent]) -> CollectorState:
    """A collector of the leagues in ``games`` that has asked for everything but their odds."""
    state = CollectorState({sport: SPECS[sport] for sport in games})
    state.region, state.names = Region("GB", "X0"), {}
    for request in (RegionRequest(), NamesRequest(), *map(ListingRequest, games)):
        state.succeeded(request, NOW)
    for sport, events in games.items():
        state.heard_listing(sport, list(events))
    return state


def order(
    state: CollectorState, points: dict[str, list[InputPoint]], now: datetime, count: int
) -> list[Request | None]:
    """The next ``count`` requests when each is served at once."""
    asked: list[Request | None] = []
    for _ in range(count):
        request = next_request(state, points, now)
        asked.append(request)
        if request is not None:
            state.succeeded(request, now)
    return asked


def odds(event_id: str, sport: str = EPL, market: Market = Market.ONE_X_TWO) -> OddsRequest:
    return OddsRequest(sport, event_id, market)


class TestDecisions:
    def test_an_open_input_goes_before_odds_never_fetched(self) -> None:
        state = known(
            soccer_epl=[
                game("near", NOW + timedelta(minutes=30)),
                game("decided", NOW + timedelta(minutes=65)),
            ]
        )

        assert next_request(state, {EPL: [point(60)]}, NOW) == odds("decided")

    def test_the_earliest_deadline_goes_first(self) -> None:
        state = known(
            soccer_epl=[
                game("later", NOW + timedelta(minutes=68)),
                game("sooner", NOW + timedelta(minutes=62)),
            ]
        )

        assert order(state, {EPL: [point(60)]}, NOW, 2) == [odds("sooner"), odds("later")]

    @pytest.mark.parametrize("minutes", [71, 60])
    def test_a_window_that_has_not_opened_or_has_closed_asks_for_nothing(
        self, minutes: int
    ) -> None:
        state = known(soccer_epl=[game("a", NOW + timedelta(minutes=minutes))])
        state.succeeded(odds("a"), NOW - timedelta(minutes=30))

        assert next_request(state, {EPL: [point(60)]}, NOW) is None

    def test_one_fetch_serves_each_window_once(self) -> None:
        state = known(soccer_epl=[game("a", NOW + timedelta(minutes=65))])
        points = {EPL: [point(60), point(30)]}

        assert order(state, points, NOW, 2) == [odds("a"), None]
        assert next_request(state, points, NOW + timedelta(minutes=30)) == odds("a")

    def test_a_long_window_waits_for_the_short_one_inside_it(self) -> None:
        state = known(soccer_epl=[game("a", NOW + timedelta(minutes=80))])
        state.succeeded(odds("a"), NOW - timedelta(minutes=30))
        points = {EPL: [point(60, max_age=30), point(60, max_age=10)]}

        assert next_request(state, points, NOW) is None
        assert order(state, points, NOW + timedelta(minutes=10), 2) == [odds("a"), None]

    def test_totals_are_fetched_only_for_a_decision(self) -> None:
        state = known(soccer_epl=[game("a", NOW + timedelta(minutes=65))])
        totals = point(60, market=Market.TOTALS)

        assert order(state, {}, NOW, 2) == [odds("a"), None]
        assert next_request(state, {EPL: [totals]}, NOW) == odds("a", market=Market.TOTALS)

    def test_fourteen_games_at_one_kick_off_get_every_request_in_a_stable_order(self) -> None:
        games = [game(f"{i:02}", NOW + timedelta(minutes=65)) for i in range(14)]
        state = known(soccer_epl=games, basketball_nba=[game("nba", NOW + timedelta(hours=9))])
        points = {EPL: [point(60)]}

        asked = order(state, points, NOW, 15)

        assert asked == [*(odds(f"{i:02}") for i in range(14)), odds("nba", NBA, Market.H2H)]

    def test_a_refused_input_keeps_its_place_until_it_fails_again_and_again(self) -> None:
        state = known(
            soccer_epl=[
                game("first", NOW + timedelta(minutes=62)),
                game("second", NOW + timedelta(minutes=68)),
            ]
        )
        points = {EPL: [point(60)]}
        for _ in range(PATIENCE):
            assert next_request(state, points, NOW) == odds("first")
            state.failed(odds("first"), NOW)

        assert order(state, points, NOW, 2) == [odds("second"), odds("first")]

    def test_a_broken_input_goes_after_everything_else_that_is_due(self) -> None:
        state = known(
            soccer_epl=[
                game("dead", NOW + timedelta(minutes=65)),
                game("other", NOW + timedelta(hours=5)),
            ]
        )
        for _ in range(PATIENCE):
            state.failed(odds("dead"), NOW)

        assert order(state, {EPL: [point(60)]}, NOW, 3) == [odds("other"), odds("dead"), None]


class TestServedElsewhere:
    @staticmethod
    def _state(moved_at: datetime) -> CollectorState:
        state = known(**{EPL: [game("moved", moved_at), game("stays", moved_at + QUARTER)]})
        state.served_elsewhere = lambda sport, market, kickoff: (
            (sport, market, kickoff) == (EPL, Market.ONE_X_TWO, moved_at)
        )
        return state

    def test_its_open_input_is_left_to_the_other_source(self) -> None:
        points = {EPL: [point(60, max_age=30), point(60, 30, Market.TOTALS)]}

        asked = order(self._state(NOW + timedelta(minutes=65)), points, NOW, 4)

        assert asked == [
            odds("moved", market=Market.TOTALS),
            odds("stays"),
            odds("stays", market=Market.TOTALS),
            None,
        ]

    def test_it_is_fetched_routinely_outside_its_windows(self) -> None:
        asked = order(self._state(NOW + timedelta(hours=3)), {EPL: [point(60)]}, NOW, 3)

        assert asked == [odds("moved"), odds("stays"), None]


class TestRoutine:
    def test_a_new_collector_asks_for_what_the_others_need_first(self) -> None:
        state = CollectorState({EPL: SPECS[EPL]})

        assert order(state, {EPL: [point(60)]}, NOW, 4) == [
            RegionRequest(),
            NamesRequest(),
            ListingRequest(EPL),
            None,
        ]

    def test_the_most_overdue_goes_first(self) -> None:
        state = known(
            soccer_epl=[
                game("soon", NOW + timedelta(hours=2)),
                game("tomorrow", NOW + timedelta(hours=30)),
            ]
        )
        # 1.4 intervals of 1.5 h, and 1.25 of 4 h.
        state.succeeded(odds("soon"), NOW - timedelta(hours=2, minutes=6))
        state.succeeded(odds("tomorrow"), NOW - timedelta(hours=5))
        state.succeeded(ListingRequest(EPL), NOW - timedelta(hours=3, minutes=30))

        assert order(state, {}, NOW, 4) == [
            odds("soon"),
            odds("tomorrow"),
            ListingRequest(EPL),
            None,
        ]

    def test_odds_never_fetched_go_by_kick_off(self) -> None:
        state = known(
            soccer_epl=[game("epl", NOW + timedelta(hours=9))],
            basketball_nba=[game("nba", NOW + timedelta(hours=5))],
        )

        assert order(state, {}, NOW, 2) == [odds("nba", NBA, Market.H2H), odds("epl")]

    def test_nothing_is_asked_for_twice_while_fresh_or_about_a_far_game(self) -> None:
        state = known(
            soccer_epl=[
                game("fresh", NOW + timedelta(hours=2)),
                game("far", NOW + timedelta(hours=49)),
            ]
        )
        state.succeeded(odds("fresh"), NOW - timedelta(hours=1))

        assert next_request(state, {}, NOW) is None

    def test_a_league_with_no_game_near_is_listed_less_often(self) -> None:
        state = known(soccer_epl=[game("far", NOW + timedelta(days=5))])

        assert next_request(state, {}, NOW + timedelta(hours=11)) is None
        assert next_request(state, {}, NOW + timedelta(hours=12)) == ListingRequest(EPL)

    def test_a_failed_request_goes_after_the_others(self) -> None:
        state = known(
            soccer_epl=[
                game("refused", NOW + timedelta(hours=2)),
                game("working", NOW + timedelta(hours=3)),
            ]
        )
        state.failed(odds("refused"), NOW)

        assert order(state, {}, NOW, 3) == [odds("working"), odds("refused"), None]

    def test_a_request_that_keeps_failing_is_left_alone_ever_longer(self) -> None:
        state = known(soccer_epl=[game("broken", NOW + timedelta(hours=2))])
        for _ in range(PATIENCE):
            assert next_request(state, {}, NOW) == odds("broken")
            state.failed(odds("broken"), NOW)

        assert next_request(state, {}, NOW + timedelta(minutes=14)) is None
        assert next_request(state, {}, NOW + timedelta(minutes=15)) == odds("broken")
        state.failed(odds("broken"), NOW + timedelta(minutes=15))
        assert next_request(state, {}, NOW + timedelta(minutes=44)) is None
        assert next_request(state, {}, NOW + timedelta(minutes=45)) == odds("broken")

    def test_a_new_listing_forgets_the_games_that_left_it(self) -> None:
        state = known(soccer_epl=[game("gone", NOW + timedelta(hours=2))])
        state.failed(odds("gone"), NOW)

        state.heard_listing(EPL, [game("new", NOW + timedelta(hours=2))])

        assert not state.failures
        assert next_request(state, {}, NOW) == odds("new")


class TestResults:
    @pytest.mark.parametrize(
        ("hours_since_kickoff", "hours_since_fetched", "wanted"),
        [
            (2, 100, False),  # still being played
            (5, 2.9, False),
            (5, 3, True),
            (30, 23, False),  # an old game is looked for once a day
            (30, 24, True),
        ],
    )
    def test_results_are_wanted_while_a_finished_game_has_none(
        self, hours_since_kickoff: float, hours_since_fetched: float, wanted: bool
    ) -> None:
        state = known(soccer_epl=[])
        state.awaiting[EPL] = [finished(hours_since_kickoff)]
        state.succeeded(ResultsRequest(EPL), NOW - timedelta(hours=hours_since_fetched))

        assert next_request(state, {}, NOW) == (ResultsRequest(EPL) if wanted else None)

    def test_a_league_settled_elsewhere_is_never_asked_for_results(self) -> None:
        state = known(basketball_nba=[])
        state.awaiting[NBA] = [finished(5)]

        assert next_request(state, {}, NOW) is None
