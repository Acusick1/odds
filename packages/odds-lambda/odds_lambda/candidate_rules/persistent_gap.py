"""The persistent-gap rule: back a retail price that beats the exchange fair price both now and
at a lookback point."""

from __future__ import annotations

from odds_core.market_prices import market_outcomes
from pydantic import Field, NonNegativeFloat

from odds_lambda.candidate_rules.inputs import SharpInput
from odds_lambda.candidate_rules.market_state import MarketState
from odds_lambda.candidate_rules.rules import (
    BetIntent,
    EstimateBasis,
    LookbackParams,
    RuleParams,
    RuleSpec,
    best_bet,
    longest_retail,
)


class PersistentGapParams(RuleParams):
    threshold: NonNegativeFloat = Field(allow_inf_nan=False)
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def persistent_gap(state: MarketState, params: PersistentGapParams) -> list[BetIntent]:
    """Bet the one outcome of the highest EV now whose longest retail price now has EV above
    ``threshold`` against the exchange fair price both now and at the lookback point."""
    before = state.lookbacks[params.lookbacks[0].minutes_before_decision].exchange
    scored: list[BetIntent] = []
    for line, now in state.exchange.items():
        earlier = before.get(line)
        if earlier is None:
            continue
        for outcome in market_outcomes(state.market):
            longest = longest_retail(state.retail.get(line, {}), outcome)
            if longest is None:
                continue
            price, book = longest
            ev = now.fair[outcome] * price - 1
            if ev > params.threshold and earlier.fair[outcome] * price - 1 > params.threshold:
                scored.append(BetIntent(outcome, book, price, 1.0, line, estimated_ev=ev))
    return best_bet(state.market, scored)


PERSISTENT_GAP = RuleSpec(
    persistent_gap,
    PersistentGapParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
