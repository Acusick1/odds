"""The exchange-reversal rule: back the longest retail price on an outcome the exchange has moved
away from, betting the move partly reverses by the close."""

from __future__ import annotations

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
    gap_bets,
)


class ExchangeReversalParams(RuleParams):
    min_fall: PositiveFloat = Field(allow_inf_nan=False)
    threshold: float = Field(allow_inf_nan=False)
    # A spread gate reads the exchange lay, which this rule does not declare as an input, so
    # only null is valid.
    min_spread: None = None
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def exchange_reversal(state: MarketState, params: ExchangeReversalParams) -> list[BetIntent]:
    """Bet the one outcome of the highest EV whose exchange fair probability fell by at least
    ``min_fall`` since the lookback point and whose longest retail price has EV above
    ``threshold`` against the exchange fair price now."""
    then = state.lookbacks[params.lookbacks[0].minutes_before_decision].exchange
    fairs = {line: p.fair for line, p in state.exchange.items() if line in then}
    return best_bet(
        state.market,
        [
            bet
            for bet in gap_bets(state, fairs, params.threshold, 1.0)
            if then[bet.line].fair[bet.outcome] - fairs[bet.line][bet.outcome] >= params.min_fall
        ],
    )


EXCHANGE_REVERSAL = RuleSpec(
    exchange_reversal,
    ExchangeReversalParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
