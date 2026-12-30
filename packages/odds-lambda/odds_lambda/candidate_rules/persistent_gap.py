"""The persistent-gap rule: back a retail price that beats the exchange fair price both now and
at a lookback point."""

from __future__ import annotations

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
    gap_bets,
)


class PersistentGapParams(RuleParams):
    threshold: NonNegativeFloat = Field(allow_inf_nan=False)
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def persistent_gap(state: MarketState, params: PersistentGapParams) -> list[BetIntent]:
    """Bet the one outcome of the highest EV now whose longest retail price now has EV above
    ``threshold`` against the exchange fair price both now and at the lookback point."""
    then = state.lookbacks[params.lookbacks[0].minutes_before_decision].exchange
    fairs = {line: p.fair for line, p in state.exchange.items() if line in then}
    return best_bet(
        state.market,
        [
            bet
            for bet in gap_bets(state, fairs, params.threshold, 1.0)
            if then[bet.line].fair[bet.outcome] * bet.price_decimal - 1 > params.threshold
        ],
    )


PERSISTENT_GAP = RuleSpec(
    persistent_gap,
    PersistentGapParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
