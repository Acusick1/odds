"""The sibling-lag rule: back a book left long within its platform family because a sibling
repriced and it did not."""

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
)

# Books that share one trading platform, grouped by ownership as the idea (#993) froze them.
SIBLING_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"ladbrokes", "coral", "bwin", "betmgm"}),
    frozenset({"paddypower", "skybet", "betfair_sportsbook"}),
    frozenset({"williamhill", "888sport"}),
    frozenset({"unibet_uk", "betuk"}),
)


class SiblingLagParams(RuleParams):
    min_ratio: float = Field(gt=1, allow_inf_nan=False)
    gap: NonNegativeFloat = Field(allow_inf_nan=False)
    lookbacks: tuple[LookbackParams, ...] = Field(min_length=1, max_length=1)


def sibling_lag(state: MarketState, params: SiblingLagParams) -> list[BetIntent]:
    """Bet the one (book, outcome) of the highest exchange EV, on a line with an exchange price,
    whose price is at least ``min_ratio`` times every sibling's quoting the outcome now, is the
    same as at the lookback point while a sibling's price on it changed, and has EV above
    ``gap`` against the exchange fair price now."""
    then_state = state.lookbacks[params.lookbacks[0].minutes_before_decision]
    scored: list[BetIntent] = []
    for line, exchange in state.exchange.items():
        now_retail = state.retail.get(line, {})
        then_retail = then_state.retail.get(line, {})
        for outcome in market_outcomes(state.market):
            for family in SIBLING_FAMILIES:
                quoted = {
                    book: now_retail[book][outcome]
                    for book in sorted(family)
                    if book in now_retail and outcome in now_retail[book]
                }
                for book, price in quoted.items():
                    siblings = {b: p for b, p in quoted.items() if b != book}
                    if not siblings or price < params.min_ratio * max(siblings.values()):
                        continue
                    if then_retail.get(book, {}).get(outcome) != price:
                        continue
                    moved = any(
                        (earlier := then_retail.get(b, {}).get(outcome)) is not None
                        and earlier != p
                        for b, p in siblings.items()
                    )
                    ev = exchange.fair[outcome] * price - 1
                    if moved and ev > params.gap:
                        scored.append(BetIntent(outcome, book, price, 1.0, line, estimated_ev=ev))
    return best_bet(state.market, scored)


SIBLING_LAG = RuleSpec(
    sibling_lag,
    SiblingLagParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
