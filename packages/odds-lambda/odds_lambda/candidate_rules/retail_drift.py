"""The retail-drift rule: back a book that lengthened an outcome by itself over a lookback while
the exchange did not move against it."""

from __future__ import annotations

from collections.abc import Mapping

from odds_core.market_prices import Outcome, market_outcomes
from pydantic import Field, NonNegativeFloat, PositiveFloat

from odds_lambda.candidate_rules.inputs import SharpInput
from odds_lambda.candidate_rules.market_state import MarketState
from odds_lambda.candidate_rules.rules import (
    BetIntent,
    EstimateBasis,
    LookbackParams,
    RuleParams,
    RuleSpec,
    best_bet,
)


class RetailDriftParams(RuleParams):
    min_lengthening: PositiveFloat = Field(allow_inf_nan=False)
    max_fair_fall: NonNegativeFloat = Field(allow_inf_nan=False)
    min_vig_drop: PositiveFloat | None = Field(allow_inf_nan=False)
    gap: NonNegativeFloat = Field(allow_inf_nan=False)
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def _overround(prices: Mapping[Outcome, float], outcomes: tuple[Outcome, ...]) -> float | None:
    """``Σ 1/price`` over ``outcomes``; None when the book does not price them all."""
    if not all(o in prices for o in outcomes):
        return None
    return sum(1 / prices[o] for o in outcomes)


def retail_drift(state: MarketState, params: RetailDriftParams) -> list[BetIntent]:
    """Bet the one (book, outcome) of the highest exchange EV, on a line with an exchange price
    at the decision and the lookback point, whose price rose by at least ``min_lengthening``
    relative to its price at the lookback, whose exchange fair probability fell by less than
    ``max_fair_fall``, whose book's overround fell by at least ``min_vig_drop`` when that is
    set, and whose EV against the exchange fair price now exceeds ``gap``."""
    earlier_state = state.lookbacks[params.lookbacks[0].minutes_before_decision]
    outcomes = market_outcomes(state.market)
    scored: list[BetIntent] = []
    for line, now in state.exchange.items():
        earlier = earlier_state.exchange.get(line)
        if earlier is None:
            continue
        then_retail = earlier_state.retail.get(line, {})
        for book, prices in state.retail.get(line, {}).items():
            then_prices = then_retail.get(book, {})
            if params.min_vig_drop is not None:
                vig_now = _overround(prices, outcomes)
                vig_then = _overround(then_prices, outcomes)
                if vig_now is None or vig_then is None or vig_then - vig_now < params.min_vig_drop:
                    continue
            for outcome in outcomes:
                price = prices.get(outcome)
                then_price = then_prices.get(outcome)
                if (
                    price is None
                    or then_price is None
                    or price / then_price - 1 < params.min_lengthening
                    or earlier.fair[outcome] - now.fair[outcome] >= params.max_fair_fall
                ):
                    continue
                ev = now.fair[outcome] * price - 1
                if ev > params.gap:
                    scored.append(BetIntent(outcome, book, price, 1.0, line, estimated_ev=ev))
    return best_bet(state.market, scored)


RETAIL_DRIFT = RuleSpec(
    retail_drift,
    RetailDriftParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
