"""The Polymarket-lead gap rule: the exchange gap on an outcome Polymarket rates at least as
high as the exchange does."""

from __future__ import annotations

from odds_core.market_prices import market_outcomes
from pydantic import Field, NonNegativeFloat

from odds_lambda.candidate_rules.inputs import SharpInput
from odds_lambda.candidate_rules.market_state import MarketState
from odds_lambda.candidate_rules.rules import (
    BetIntent,
    EstimateBasis,
    RuleParams,
    RuleSpec,
    best_bet,
    longest_retail,
)


class PolymarketLeadGapParams(RuleParams):
    min_lead: NonNegativeFloat = Field(allow_inf_nan=False)
    threshold: NonNegativeFloat = Field(allow_inf_nan=False)


def polymarket_lead_gap(state: MarketState, params: PolymarketLeadGapParams) -> list[BetIntent]:
    """Bet the one outcome of the highest exchange EV, on a line with both an exchange and a
    Polymarket price, whose Polymarket fair probability exceeds its exchange fair probability
    by at least ``min_lead`` and whose longest retail price has EV above ``threshold`` against
    the exchange fair price."""
    scored: list[BetIntent] = []
    for line, exchange in state.exchange.items():
        polymarket = state.polymarket.get(line)
        if polymarket is None:
            continue
        for outcome in market_outcomes(state.market):
            longest = longest_retail(state.retail.get(line, {}), outcome)
            fair = exchange.fair[outcome]
            if longest is None or polymarket.fair[outcome] - fair < params.min_lead:
                continue
            price, book = longest
            ev = fair * price - 1
            if ev > params.threshold:
                scored.append(BetIntent(outcome, book, price, 1.0, line, estimated_ev=ev))
    return best_bet(state.market, scored)


POLYMARKET_LEAD_GAP = RuleSpec(
    polymarket_lead_gap,
    PolymarketLeadGapParams,
    frozenset({SharpInput.EXCHANGE, SharpInput.POLYMARKET}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
