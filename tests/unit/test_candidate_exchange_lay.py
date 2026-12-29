"""A rule that declares the exchange lay input reads the Betfair Exchange's lays and back-lay
spread from its retail snapshot."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest
from odds_core.bookmakers import UK_RETAIL_BOOKMAKERS
from odds_core.market_prices import Outcome
from odds_core.quotes import Quote
from odds_core.vocabulary import Market, Side
from odds_lambda.candidate_rules import (
    Lookback,
    MarketState,
    SharpInput,
    build_market_state,
)
from odds_lambda.candidate_rules.market_state import ExchangeSpread

from tests.test_helpers import (
    make_epl_event,
    make_quotes,
    odds_api_exchange_bookmaker,
    three_way_bookmaker,
)

KICKOFF = datetime(2026, 11, 7, 15, 0, tzinfo=UTC)
T = KICKOFF - timedelta(hours=1)
EVENT = make_epl_event(1, KICKOFF)
HOME, DRAW, AWAY = Outcome.HOME, Outcome.DRAW, Outcome.AWAY
MAX_AGE = timedelta(minutes=10)
EXCHANGE = frozenset({SharpInput.EXCHANGE})
LAY = frozenset({SharpInput.EXCHANGE_LAY})
BOTH = EXCHANGE | LAY
BET365 = three_way_bookmaker("bet365", (2.0, 3.0, 4.0))


def _snap(
    snapshot_id: int,
    minutes_before_t: float,
    lays: tuple[float, float, float] | None = (2.1, 4.2, 4.4),
    backs: tuple[float, float, float] = (2.0, 4.0, 4.0),
) -> list[Quote]:
    return make_quotes(
        EVENT,
        snapshot_id,
        T - timedelta(minutes=minutes_before_t),
        [BET365, odds_api_exchange_bookmaker(backs, lays)],
        None,
    )


def _state(
    quotes: list[Quote],
    sharp_inputs: frozenset[SharpInput] = BOTH,
    lookbacks: tuple[Lookback, ...] = (),
) -> MarketState:
    return build_market_state(
        EVENT,
        Market.ONE_X_TWO,
        quotes,
        T,
        MAX_AGE,
        sharp_inputs,
        UK_RETAIL_BOOKMAKERS,
        lookbacks=lookbacks,
    )


class TestExchangeSpread:
    def test_relative_spread_is_the_gap_over_the_back(self) -> None:
        assert ExchangeSpread(back=2.0, lay=2.1).relative == pytest.approx(0.05)


class TestExchangeLayState:
    def test_each_outcome_has_its_back_lay_and_spread(self) -> None:
        state = _state(_snap(10, 2))
        assert state.snapshot_id == 10
        spread = state.exchange_spread[None]
        assert spread == {
            HOME: ExchangeSpread(2.0, 2.1),
            DRAW: ExchangeSpread(4.0, 4.2),
            AWAY: ExchangeSpread(4.0, 4.4),
        }
        assert spread[AWAY].relative == pytest.approx(0.1)

    def test_the_devigged_back_price_is_unchanged(self) -> None:
        with_lay = _state(_snap(10, 2))
        without = _state(_snap(10, 2), EXCHANGE)
        assert with_lay.exchange == without.exchange
        assert with_lay.retail == without.retail
        assert with_lay.exchange[None].fair[HOME] == pytest.approx(0.5)

    def test_a_rule_without_the_input_gets_no_spread(self) -> None:
        assert _state(_snap(10, 2), EXCHANGE).exchange_spread == {}

    def test_a_snapshot_without_lays_is_skipped_for_an_earlier_one(self) -> None:
        state = _state(_snap(10, 8) + _snap(20, 2, lays=None))
        assert state.snapshot_id == 10

    def test_without_the_lay_input_the_later_snapshot_counts(self) -> None:
        assert _state(_snap(10, 8) + _snap(20, 2, lays=None), EXCHANGE).snapshot_id == 20

    def test_no_snapshot_with_lays_leaves_no_inputs(self) -> None:
        assert not _state(_snap(20, 2, lays=None)).has_input

    def test_an_outcome_without_a_lay_is_absent(self) -> None:
        quotes = [q for q in _snap(10, 2) if not (q.side is Side.LAY and q.outcome is DRAW)]
        assert set(_state(quotes).exchange_spread[None]) == {HOME, AWAY}

    def test_lays_do_not_reach_retail(self) -> None:
        assert _state(_snap(10, 2)).retail == {None: {"bet365": {HOME: 2.0, DRAW: 3.0, AWAY: 4.0}}}

    def test_the_spread_is_read_only(self) -> None:
        state = _state(_snap(10, 2))
        with pytest.raises(TypeError):
            state.exchange_spread[None][HOME] = ExchangeSpread(1.0, 1.0)  # type: ignore[index]
        with pytest.raises(FrozenInstanceError):
            state.exchange_spread[None][HOME].lay = 9.0  # type: ignore[misc]

    def test_each_lookback_point_has_its_own_spread(self) -> None:
        quotes = _snap(10, 2) + _snap(20, 62, lays=(2.4, 4.4, 4.4))
        state = _state(quotes, lookbacks=(Lookback(60, timedelta(minutes=10)),))
        assert state.lookbacks[60].exchange_spread[None][HOME] == ExchangeSpread(2.0, 2.4)
        assert state.exchange_spread[None][HOME] == ExchangeSpread(2.0, 2.1)

    def test_a_lookback_point_without_lays_leaves_no_inputs(self) -> None:
        quotes = _snap(10, 2) + _snap(20, 62, lays=None)
        assert not _state(quotes, lookbacks=(Lookback(60, timedelta(minutes=10)),)).has_input
