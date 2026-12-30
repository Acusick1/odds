"""The Polymarket-lead gap rule: the exchange gap on an outcome Polymarket rates at least as
high as the exchange does."""

from __future__ import annotations

from pydantic import Field, NonNegativeFloat

from odds_lambda.candidate_rules.inputs import SharpInput
from odds_lambda.candidate_rules.market_state import MarketState
from odds_lambda.candidate_rules.rules import (
    BetIntent,
    EstimateBasis,
    RuleParams,
    RuleSpec,
    best_bet,
    gap_bets,
)


class PolymarketLeadGapParams(RuleParams):
    min_lead: NonNegativeFloat = Field(allow_inf_nan=False)
    threshold: NonNegativeFloat = Field(allow_inf_nan=False)


def polymarket_lead_gap(state: MarketState, params: PolymarketLeadGapParams) -> list[BetIntent]:
    """Bet the one outcome of the highest exchange EV, on a line with both an exchange and a
    Polymarket price, whose Polymarket fair probability exceeds its exchange fair probability
    by at least ``min_lead`` and whose longest retail price has EV above ``threshold`` against
    the exchange fair price."""
    fairs = {line: p.fair for line, p in state.exchange.items() if line in state.polymarket}
    return best_bet(
        state.market,
        [
            bet
            for bet in gap_bets(state, fairs, params.threshold, 1.0)
            if state.polymarket[bet.line].fair[bet.outcome] - fairs[bet.line][bet.outcome]
            >= params.min_lead
        ],
    )


POLYMARKET_LEAD_GAP = RuleSpec(
    polymarket_lead_gap,
    PolymarketLeadGapParams,
    frozenset({SharpInput.EXCHANGE, SharpInput.POLYMARKET}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
