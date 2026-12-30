"""The capped-gap rule: the exchange gap, left unbet when it is too large to be a real price."""

from __future__ import annotations

from pydantic import Field, NonNegativeFloat, PositiveFloat, model_validator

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


class CappedGapParams(RuleParams):
    threshold: NonNegativeFloat = Field(allow_inf_nan=False)
    max_gap: PositiveFloat | None = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _cap_above_threshold(self) -> CappedGapParams:
        if self.max_gap is not None and self.max_gap <= self.threshold:
            raise ValueError(
                f"max_gap {self.max_gap} must exceed threshold {self.threshold}, "
                "or no gap could qualify"
            )
        return self


def capped_gap(state: MarketState, params: CappedGapParams) -> list[BetIntent]:
    """Bet the one exchange-gap bet of the highest EV whose EV against the exchange fair price
    is above ``threshold`` and at most ``max_gap``; a null ``max_gap`` caps nothing."""
    fairs = {line: p.fair for line, p in state.exchange.items()}
    cap = params.max_gap
    return best_bet(
        state.market,
        [
            bet
            for bet in gap_bets(state, fairs, params.threshold, 1.0)
            if cap is None or (bet.estimated_ev is not None and bet.estimated_ev <= cap)
        ],
    )


CAPPED_GAP = RuleSpec(
    capped_gap,
    CappedGapParams,
    frozenset({SharpInput.EXCHANGE}),
    estimate_basis=EstimateBasis.EXCHANGE,
)
