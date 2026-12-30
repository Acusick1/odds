"""The price-only rules of ideation round 2 on hand-built market states."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from odds_core.bookmakers import UK_RETAIL_BOOKMAKERS
from odds_core.exchange_price import ExchangePrice
from odds_core.market_prices import Outcome
from odds_core.vocabulary import Source, TimeBasis
from odds_lambda.candidate_rules import BetIntent, MarketState, PolymarketPrice
from odds_lambda.candidate_rules.capped_gap import CappedGapParams, capped_gap
from odds_lambda.candidate_rules.exchange_reversal import (
    ExchangeReversalParams,
    exchange_reversal,
)
from odds_lambda.candidate_rules.inputs import SharpInput
from odds_lambda.candidate_rules.persistent_gap import PersistentGapParams, persistent_gap
from odds_lambda.candidate_rules.polymarket_lead_gap import (
    PolymarketLeadGapParams,
    polymarket_lead_gap,
)
from odds_lambda.candidate_rules.registry import RULES
from odds_lambda.candidate_rules.retail_drift import RetailDriftParams, retail_drift
from odds_lambda.candidate_rules.sibling_lag import (
    SIBLING_FAMILIES,
    SiblingLagParams,
    sibling_lag,
)
from pydantic import ValidationError

HOME, DRAW, AWAY = Outcome.HOME, Outcome.DRAW, Outcome.AWAY
KICKOFF = datetime(2026, 11, 7, 15, 0, tzinfo=UTC)
T = KICKOFF - timedelta(hours=1)
BASE: dict[str, Any] = {"minutes_before_kickoff": [60], "max_input_age_minutes": 10}
MINUTES = 30
LOOKBACK: dict[str, Any] = {
    "lookbacks": [{"minutes_before_decision": MINUTES, "max_input_age_minutes": 10}]
}

Retail = dict[str, dict[Outcome, float]]


def ev(fair: float, price: float) -> Any:
    return pytest.approx(fair * price - 1)


def h2h(home: float) -> dict[Outcome, float]:
    return {HOME: home, AWAY: 1 - home}


def three_way(home: float, draw: float, away: float) -> dict[Outcome, float]:
    return {HOME: home, DRAW: draw, AWAY: away}


def exchange(fair: dict[Outcome, float]) -> ExchangePrice:
    return ExchangePrice(
        time=T,
        source=Source.ODDSPORTAL,
        time_basis=TimeBasis.OBSERVED,
        in_play=False,
        fair=fair,
        overround=0.0,
    )


def state(
    retail: Retail,
    fair: dict[Outcome, float] | None,
    *,
    market: str = "1x2",
    polymarket: dict[Outcome, float] | None = None,
    then_retail: Retail | None = None,
    then_fair: dict[Outcome, float] | None = None,
) -> MarketState:
    """A decision at T; with ``then_retail`` or ``then_fair``, a lookback point ``MINUTES``
    before it holding them."""

    def one(prices: Retail, sharp: dict[Outcome, float] | None) -> MarketState:
        return MarketState(
            event_id=1,
            sport_key="basketball_nba" if market == "h2h" else "soccer_epl",
            market=market,
            kickoff=KICKOFF,
            decision_time=T,
            snapshot_id=1,
            snapshot_time=T,
            retail={None: prices} if prices else {},
            exchange={} if sharp is None else {None: exchange(sharp)},
            polymarket=({} if polymarket is None else {None: PolymarketPrice(2, T, polymarket)}),
        )

    now = one(retail, fair)
    if then_retail is None and then_fair is None:
        return now
    then = one(retail if then_retail is None else then_retail, then_fair)
    return replace(now, lookbacks={MINUTES: then})


class TestRegistration:
    @pytest.mark.parametrize(
        ("rule", "sharp_inputs"),
        [
            ("capped_gap", {SharpInput.EXCHANGE}),
            ("polymarket_lead_gap", {SharpInput.EXCHANGE, SharpInput.POLYMARKET}),
            ("persistent_gap", {SharpInput.EXCHANGE}),
            ("exchange_reversal", {SharpInput.EXCHANGE}),
            ("retail_drift", {SharpInput.EXCHANGE}),
            ("sibling_lag", {SharpInput.EXCHANGE}),
        ],
    )
    def test_each_rule_declares_its_sharp_inputs(
        self, rule: str, sharp_inputs: set[SharpInput]
    ) -> None:
        spec = RULES[rule]
        assert spec.sharp_inputs == sharp_inputs
        assert not spec.also_markets
        assert not spec.game_inputs


class TestCappedGap:
    @staticmethod
    def params(threshold: float = 0.0, max_gap: float | None = 0.05) -> CappedGapParams:
        return CappedGapParams(threshold=threshold, max_gap=max_gap, **BASE)

    def test_bets_the_one_side_of_the_highest_ev_within_the_cap(self) -> None:
        # Home 0.5 × 2.06 − 1 = 0.03, away 0.5 × 2.04 − 1 = 0.02.
        s = state({"bet365": {HOME: 2.06, AWAY: 2.04}}, h2h(0.5), market="h2h")
        assert capped_gap(s, self.params()) == [
            BetIntent(HOME, "bet365", 2.06, 1.0, estimated_ev=ev(0.5, 2.06))
        ]

    def test_a_gap_above_the_cap_is_not_bet(self) -> None:
        # Home 0.5 × 2.2 − 1 = 0.1, above the cap; away 0.02 is within it.
        s = state({"bet365": {HOME: 2.2, AWAY: 2.04}}, h2h(0.5), market="h2h")
        assert capped_gap(s, self.params()) == [
            BetIntent(AWAY, "bet365", 2.04, 1.0, estimated_ev=ev(0.5, 2.04))
        ]

    def test_the_cap_is_inclusive_and_the_threshold_strict(self) -> None:
        # 0.5 × 2.5 − 1 is exactly 0.25 and 0.5 × 2.0 − 1 exactly 0.
        at_cap = state({"bet365": {HOME: 2.5}}, h2h(0.5), market="h2h")
        assert [b.outcome for b in capped_gap(at_cap, self.params(max_gap=0.25))] == [HOME]
        at_threshold = state({"bet365": {AWAY: 2.0}}, h2h(0.5), market="h2h")
        assert capped_gap(at_threshold, self.params()) == []

    def test_the_cap_is_on_the_longest_price_only(self) -> None:
        # The longest home price is over the cap, so home does not qualify at a shorter book.
        s = state({"bet365": {HOME: 2.2}, "betway": {HOME: 2.06}}, h2h(0.5), market="h2h")
        assert capped_gap(s, self.params()) == []

    def test_a_null_cap_caps_nothing(self) -> None:
        s = state({"bet365": {HOME: 3.0}}, h2h(0.5), market="h2h")
        assert capped_gap(s, self.params(max_gap=None)) == [
            BetIntent(HOME, "bet365", 3.0, 1.0, estimated_ev=ev(0.5, 3.0))
        ]

    def test_no_exchange_price_no_bet(self) -> None:
        assert capped_gap(state({"bet365": {HOME: 3.0}}, None, market="h2h"), self.params()) == []

    @pytest.mark.parametrize(
        "fields",
        [
            {"threshold": -0.01, "max_gap": None},
            {"threshold": 0.0, "max_gap": 0.0},
            {"threshold": 0.05, "max_gap": 0.05},
            {"threshold": 0.0},
        ],
    )
    def test_invalid_params_fail(self, fields: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            CappedGapParams.model_validate({**fields, **BASE})


class TestPolymarketLeadGap:
    @staticmethod
    def params(min_lead: float = 0.0, threshold: float = 0.0) -> PolymarketLeadGapParams:
        return PolymarketLeadGapParams(min_lead=min_lead, threshold=threshold, **BASE)

    def test_bets_the_exchange_gap_polymarket_leads(self) -> None:
        s = state({"bet365": {HOME: 2.1}}, h2h(0.5), market="h2h", polymarket=h2h(0.52))
        assert polymarket_lead_gap(s, self.params(min_lead=0.02)) == [
            BetIntent(HOME, "bet365", 2.1, 1.0, estimated_ev=ev(0.5, 2.1))
        ]

    def test_a_lead_below_the_minimum_is_not_bet(self) -> None:
        s = state({"bet365": {HOME: 2.1}}, h2h(0.5), market="h2h", polymarket=h2h(0.51))
        assert polymarket_lead_gap(s, self.params(min_lead=0.02)) == []

    def test_at_zero_lead_polymarket_must_rate_the_side_at_least_as_high(self) -> None:
        level = state({"bet365": {HOME: 2.1}}, h2h(0.5), market="h2h", polymarket=h2h(0.5))
        behind = state({"bet365": {HOME: 2.1}}, h2h(0.5), market="h2h", polymarket=h2h(0.49))
        assert [b.outcome for b in polymarket_lead_gap(level, self.params())] == [HOME]
        assert polymarket_lead_gap(behind, self.params()) == []

    def test_the_gap_is_against_the_exchange_and_strict(self) -> None:
        # Polymarket's fair price would give a gap; the exchange's is exactly the threshold.
        s = state({"bet365": {HOME: 2.0}}, h2h(0.5), market="h2h", polymarket=h2h(0.6))
        assert polymarket_lead_gap(s, self.params()) == []

    def test_one_side_per_game(self) -> None:
        # Home's gap is the larger, but Polymarket rates home below the exchange.
        s = state({"bet365": {HOME: 2.4, AWAY: 2.1}}, h2h(0.5), market="h2h", polymarket=h2h(0.45))
        assert polymarket_lead_gap(s, self.params()) == [
            BetIntent(AWAY, "bet365", 2.1, 1.0, estimated_ev=ev(0.5, 2.1))
        ]

    def test_no_polymarket_price_no_bet(self) -> None:
        s = state({"bet365": {HOME: 2.4}}, h2h(0.5), market="h2h")
        assert polymarket_lead_gap(s, self.params()) == []

    def test_a_negative_lead_fails(self) -> None:
        with pytest.raises(ValidationError):
            PolymarketLeadGapParams.model_validate({"min_lead": -0.01, "threshold": 0, **BASE})


class TestPersistentGap:
    @staticmethod
    def params(threshold: float = 0.0) -> PersistentGapParams:
        return PersistentGapParams(threshold=threshold, **LOOKBACK, **BASE)

    def test_bets_a_price_that_beats_the_fair_price_now_and_at_the_lookback(self) -> None:
        s = state(
            {"bet365": {HOME: 2.2}}, three_way(0.5, 0.3, 0.2), then_fair=three_way(0.48, 0.3, 0.22)
        )
        assert persistent_gap(s, self.params()) == [
            BetIntent(HOME, "bet365", 2.2, 1.0, estimated_ev=ev(0.5, 2.2))
        ]

    def test_a_gap_only_now_is_not_bet(self) -> None:
        # 0.5 × 2.1 − 1 = 0.05 now, 0.45 × 2.1 − 1 < 0 at the lookback.
        s = state(
            {"bet365": {HOME: 2.1}}, three_way(0.5, 0.3, 0.2), then_fair=three_way(0.45, 0.3, 0.25)
        )
        assert persistent_gap(s, self.params()) == []

    def test_a_gap_only_at_the_lookback_is_not_bet(self) -> None:
        s = state(
            {"bet365": {HOME: 2.1}}, three_way(0.45, 0.3, 0.25), then_fair=three_way(0.5, 0.3, 0.2)
        )
        assert persistent_gap(s, self.params()) == []

    def test_both_gaps_use_todays_longest_price(self) -> None:
        # The lookback's retail is irrelevant: only the price at the decision is tested.
        s = state(
            {"bet365": {HOME: 2.2}},
            three_way(0.5, 0.3, 0.2),
            then_retail={"bet365": {HOME: 1.5}},
            then_fair=three_way(0.5, 0.3, 0.2),
        )
        assert [b.price_decimal for b in persistent_gap(s, self.params())] == [2.2]

    def test_one_outcome_per_match(self) -> None:
        fair = three_way(0.4, 0.3, 0.3)
        s = state({"bet365": {HOME: 2.8, AWAY: 3.6}}, fair, then_fair=fair)
        assert persistent_gap(s, self.params()) == [
            BetIntent(HOME, "bet365", 2.8, 1.0, estimated_ev=ev(0.4, 2.8))
        ]

    def test_no_exchange_at_the_lookback_no_bet(self) -> None:
        s = state({"bet365": {HOME: 2.2}}, three_way(0.5, 0.3, 0.2), then_retail={})
        assert persistent_gap(s, self.params()) == []

    @pytest.mark.parametrize(
        "lookbacks",
        [
            [],
            [
                {"minutes_before_decision": 15, "max_input_age_minutes": 10},
                {"minutes_before_decision": 30, "max_input_age_minutes": 10},
            ],
        ],
    )
    def test_exactly_one_lookback(self, lookbacks: list[dict[str, int]]) -> None:
        with pytest.raises(ValidationError):
            PersistentGapParams.model_validate({"threshold": 0, "lookbacks": lookbacks, **BASE})


class TestExchangeReversal:
    @staticmethod
    def params(min_fall: float = 0.03, threshold: float = 0.0) -> ExchangeReversalParams:
        return ExchangeReversalParams(
            min_fall=min_fall, threshold=threshold, min_spread=None, **LOOKBACK, **BASE
        )

    def test_bets_a_side_whose_fair_probability_fell(self) -> None:
        # Home fell from 0.55 to 0.5; 0.5 × 2.02 − 1 = 0.01.
        s = state({"bet365": {HOME: 2.02}}, h2h(0.5), market="h2h", then_fair=h2h(0.55))
        assert exchange_reversal(s, self.params()) == [
            BetIntent(HOME, "bet365", 2.02, 1.0, estimated_ev=ev(0.5, 2.02))
        ]

    def test_a_rise_is_not_bet(self) -> None:
        s = state({"bet365": {HOME: 2.02}}, h2h(0.5), market="h2h", then_fair=h2h(0.45))
        assert exchange_reversal(s, self.params()) == []

    def test_the_fall_is_inclusive(self) -> None:
        s = state({"bet365": {HOME: 2.02}}, h2h(0.5), market="h2h", then_fair=h2h(0.5625))
        assert exchange_reversal(s, self.params(min_fall=0.0625)) != []
        assert exchange_reversal(s, self.params(min_fall=0.0626)) == []

    def test_a_negative_threshold_bets_a_price_just_short_of_the_fair_price(self) -> None:
        # 0.5 × 1.99 − 1 = −0.005.
        s = state({"bet365": {HOME: 1.99}}, h2h(0.5), market="h2h", then_fair=h2h(0.55))
        assert exchange_reversal(s, self.params()) == []
        assert exchange_reversal(s, self.params(threshold=-0.01)) == [
            BetIntent(HOME, "bet365", 1.99, 1.0, estimated_ev=ev(0.5, 1.99))
        ]

    def test_a_spread_gate_needs_the_lay_input_so_only_null_validates(self) -> None:
        fields = {"min_fall": 0.03, "threshold": 0, **LOOKBACK, **BASE}
        assert (
            ExchangeReversalParams.model_validate({**fields, "min_spread": None}).min_spread is None
        )
        with pytest.raises(ValidationError):
            ExchangeReversalParams.model_validate({**fields, "min_spread": 0.02})


class TestRetailDrift:
    @staticmethod
    def params(
        min_lengthening: float = 0.02,
        max_fair_fall: float = 0.005,
        min_vig_drop: float | None = None,
        gap: float = 0.0,
    ) -> RetailDriftParams:
        return RetailDriftParams(
            min_lengthening=min_lengthening,
            max_fair_fall=max_fair_fall,
            min_vig_drop=min_vig_drop,
            gap=gap,
            **LOOKBACK,
            **BASE,
        )

    FAIR = three_way(0.5, 0.3, 0.2)

    def test_bets_a_book_that_lengthened_an_outcome_the_exchange_did_not_move(self) -> None:
        s = state(
            {"bet365": {HOME: 2.1}},
            self.FAIR,
            then_retail={"bet365": {HOME: 2.0}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params()) == [
            BetIntent(HOME, "bet365", 2.1, 1.0, estimated_ev=ev(0.5, 2.1))
        ]

    def test_a_lengthening_below_the_minimum_is_not_bet(self) -> None:
        s = state(
            {"bet365": {HOME: 2.1}},
            self.FAIR,
            then_retail={"bet365": {HOME: 2.08}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params()) == []

    def test_an_exchange_fall_of_the_maximum_or_more_explains_it(self) -> None:
        fell = three_way(0.505, 0.3, 0.195)
        s = state(
            {"bet365": {HOME: 2.1}}, self.FAIR, then_retail={"bet365": {HOME: 2.0}}, then_fair=fell
        )
        assert retail_drift(s, self.params(max_fair_fall=0.005 - 1e-9)) == []
        assert retail_drift(s, self.params(max_fair_fall=0.006)) != []

    def test_the_vig_gate_needs_the_books_overround_to_fall(self) -> None:
        then = {"bet365": {HOME: 2.0, DRAW: 3.2, AWAY: 4.8}}
        dipped = state(
            {"bet365": {HOME: 2.1, DRAW: 3.2, AWAY: 4.8}},
            self.FAIR,
            then_retail=then,
            then_fair=self.FAIR,
        )
        offset = state(
            {"bet365": {HOME: 2.1, DRAW: 3.2, AWAY: 4.4}},
            self.FAIR,
            then_retail=then,
            then_fair=self.FAIR,
        )
        assert [b.outcome for b in retail_drift(dipped, self.params(min_vig_drop=0.005))] == [HOME]
        assert retail_drift(offset, self.params(min_vig_drop=0.005)) == []

    def test_the_vig_gate_needs_every_outcome_at_both_points(self) -> None:
        s = state(
            {"bet365": {HOME: 2.1, DRAW: 3.2, AWAY: 4.8}},
            self.FAIR,
            then_retail={"bet365": {HOME: 2.0, DRAW: 3.2}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params(min_vig_drop=0.005)) == []
        assert retail_drift(s, self.params()) != []

    def test_the_gap_is_strict_against_the_fair_price_now(self) -> None:
        s = state(
            {"bet365": {HOME: 2.0}},
            self.FAIR,
            then_retail={"bet365": {HOME: 1.9}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params()) == []

    def test_a_price_missing_at_the_lookback_is_not_bet(self) -> None:
        s = state(
            {"bet365": {HOME: 2.1}},
            self.FAIR,
            then_retail={"betway": {HOME: 2.0}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params()) == []

    def test_one_bet_per_decision_and_not_only_the_longest_book(self) -> None:
        # betway is longer but did not move; bet365 and coral lengthened.
        s = state(
            {"bet365": {HOME: 2.1}, "coral": {AWAY: 5.4}, "betway": {HOME: 2.3}},
            self.FAIR,
            then_retail={"bet365": {HOME: 2.0}, "coral": {AWAY: 5.0}, "betway": {HOME: 2.3}},
            then_fair=self.FAIR,
        )
        assert retail_drift(s, self.params()) == [
            BetIntent(AWAY, "coral", 5.4, 1.0, estimated_ev=ev(0.2, 5.4))
        ]


class TestSiblingLag:
    @staticmethod
    def params(min_ratio: float = 1.02, gap: float = 0.0) -> SiblingLagParams:
        return SiblingLagParams(min_ratio=min_ratio, gap=gap, **LOOKBACK, **BASE)

    FAIR = three_way(0.5, 0.3, 0.2)

    def test_bets_a_book_left_long_after_its_sibling_shortened(self) -> None:
        s = state(
            {"ladbrokes": {HOME: 2.2}, "coral": {HOME: 2.1}},
            self.FAIR,
            then_retail={"ladbrokes": {HOME: 2.2}, "coral": {HOME: 2.2}},
            then_fair=self.FAIR,
        )
        assert sibling_lag(s, self.params()) == [
            BetIntent(HOME, "ladbrokes", 2.2, 1.0, estimated_ev=ev(0.5, 2.2))
        ]

    def test_a_book_that_moved_itself_is_not_bet(self) -> None:
        s = state(
            {"ladbrokes": {HOME: 2.2}, "coral": {HOME: 2.1}},
            self.FAIR,
            then_retail={"ladbrokes": {HOME: 2.15}, "coral": {HOME: 2.2}},
            then_fair=self.FAIR,
        )
        assert sibling_lag(s, self.params()) == []

    def test_no_sibling_changed_no_bet(self) -> None:
        retail = {"ladbrokes": {HOME: 2.2}, "coral": {HOME: 2.1}}
        s = state(retail, self.FAIR, then_retail=retail, then_fair=self.FAIR)
        assert sibling_lag(s, self.params()) == []

    def test_a_sibling_missing_at_the_lookback_did_not_change(self) -> None:
        s = state(
            {"ladbrokes": {HOME: 2.2}, "coral": {HOME: 2.1}},
            self.FAIR,
            then_retail={"ladbrokes": {HOME: 2.2}},
            then_fair=self.FAIR,
        )
        assert sibling_lag(s, self.params()) == []

    def test_the_ratio_is_inclusive_against_the_longest_sibling(self) -> None:
        # 1.02 × 2.0 is exactly 2.04.
        then = {"ladbrokes": {HOME: 2.04}, "coral": {HOME: 2.2}, "bwin": {HOME: 1.9}}
        s = state(
            {"ladbrokes": {HOME: 2.04}, "coral": {HOME: 2.0}, "bwin": {HOME: 1.9}},
            self.FAIR,
            then_retail=then,
            then_fair=self.FAIR,
        )
        assert [b.bookmaker for b in sibling_lag(s, self.params(min_ratio=1.02))] == ["ladbrokes"]
        assert sibling_lag(s, self.params(min_ratio=1.021)) == []

    def test_books_of_different_families_are_not_siblings(self) -> None:
        s = state(
            {"ladbrokes": {HOME: 2.2}, "williamhill": {HOME: 2.1}},
            self.FAIR,
            then_retail={"ladbrokes": {HOME: 2.2}, "williamhill": {HOME: 2.2}},
            then_fair=self.FAIR,
        )
        assert sibling_lag(s, self.params()) == []

    def test_the_gap_is_strict_against_the_exchange(self) -> None:
        s = state(
            {"ladbrokes": {HOME: 2.0}, "coral": {HOME: 1.9}},
            self.FAIR,
            then_retail={"ladbrokes": {HOME: 2.0}, "coral": {HOME: 2.0}},
            then_fair=self.FAIR,
        )
        assert sibling_lag(s, self.params()) == []

    def test_the_families_are_disjoint_retail_books(self) -> None:
        books = [b for family in SIBLING_FAMILIES for b in family]
        assert len(books) == len(set(books))
        assert set(books) <= UK_RETAIL_BOOKMAKERS

    def test_a_ratio_of_one_fails(self) -> None:
        with pytest.raises(ValidationError):
            SiblingLagParams.model_validate({"min_ratio": 1.0, "gap": 0, **LOOKBACK, **BASE})
