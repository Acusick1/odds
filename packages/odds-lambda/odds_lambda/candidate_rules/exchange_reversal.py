"""The exchange-reversal rule: back the longest retail price on an outcome the exchange has moved
away from, betting the move partly reverses by the close."""

from __future__ import annotations

from odds_core.market_prices import market_outcomes
from pydantic import Field, PositiveFloat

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


class ExchangeReversalParams(RuleParams):
    min_fall: PositiveFloat = Field(allow_inf_nan=False)
    threshold: float = Field(allow_inf_nan=False)
    # A spread gate reads the exchange lay, which this rule does not declare as an input.
    min_spread: None = None
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def exchange_reversal(state: MarketState, params: ExchangeReversalParams) -> list[BetIntent]:
    """Bet the one outcome of the highest EV whose exchange fair probability fell by at least
    ``min_fall`` since the lookback point and whose longest retail price has EV above
    ``threshold`` against the exchange fair price now."""
    before = state.lookbacks[params.lookbacks[0].minutes_before_decision].exchange
    scored: list[BetIntent] = []
    for line, now in state.exchange.items():
        earlier = before.get(line)
        if earlier is None:
            continue
        for outcome in market_outcomes(state.market):
            longest = longest_retail(state.retail.get(line, {}), outcome)
            if longest is None or earlier.fair[outcome] - now.fair[outcome] < params.min_fall:
                continue
            price, book = longest
            ev = now.fair[outcome] * price - 1
            if ev > params.threshold:
                scored.append(BetIntent(outcome, book, price, 1.0, line, estimated_ev=ev))
    return best_bet(state.market, scored)


EXCHANGE_REVERSAL = RuleSpec(
    exchange_reversal,
    ExchangeReversalParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
