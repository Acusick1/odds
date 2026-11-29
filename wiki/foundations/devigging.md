---
type: explanation
title: Devigging and vig-inclusive prices
description: How proportional and power devigging work here, which consumers devig and which stay vig-inclusive, and what that means for comparing prices.
sources:
  - odds_core.odds_math.devig_probabilities
  - odds_core.odds_math.decimal_to_implied_probability
  - odds_analytics.utils.per_book_market_holds
  - odds_analytics.retail_ev
  - odds_analytics.feature_groups._compute_target
  - odds_mcp.server.find_retail_edges
  - odds_mcp.prices.selection_sharp_reading
mentions:
  - odds_analytics.candidate_report.power_devig
status: stable
---

# Devigging and vig-inclusive prices

Book prices converted to implied probability (`odds_core.odds_math.decimal_to_implied_probability` on the stored decimal price, `odds_core.models.Price.price`) sum to more than 1 by the [vig](glossary.md#vig); [devigging](glossary.md#devig) gives the [fair probability](glossary.md#fair-probability). The helper functions are on [Odds arithmetic helpers](odds-math.md).

## What exists

Proportional (multiplicative) devigging is the method every score and model uses: `odds_core.odds_math.devig_probabilities` divides each implied probability by their sum, for 2-way and 3-way markets. A power devig, `odds_analytics.candidate_report.power_devig`, which raises each implied probability to the one power that makes them sum to 1, scores candidate bets against the close for information only ([report](../evaluation/candidate-registry.md#odds-candidates-report), [#770](https://github.com/Acusick1/odds/issues/770)). No Shin or additive method is implemented. Devigging is per book. Two consumers below then combine books: the retail consensus of the candidate rules and the sharp reading of an agent's bet.

There are three consumers. The first is the `retail_ev` target, and the [retail-EV model rule](../evaluation/candidate-rules.md#the-retail-ev-model-rule) that trains on it. `odds_analytics.retail_ev` devigs every outcome of the exchange (with `odds_core.exchange_price.devig`, which `odds_core.exchange_price.exchange_price` also applies to the Betfair Exchange backs on one line of a retail snapshot, the over/under pair of a totals line, for the [candidate rules' market state](../evaluation/candidate-rules.md#market-state)), Polymarket (through `odds_core.book_price.polymarket_price`) and book prices, proportionally and per snapshot, for the events that have kicked off and have a close (a fully priced live Betfair snapshot or, for a football league, FDUK's close; an NBA event closed by Polymarket's fallback, or an event whose league and market have no close in `odds_core.close.CLOSES`, such as MLB h2h or a backfill-only football league's 1x2, gives it no rows), reading their price rows through `odds_core.quotes.quotes` (`odds_analytics.retail_ev.load_retail_ev_dataset`). `odds_analytics.feature_groups.prepare_training_data`, whose `raw` target compares a decision snapshot, sampled only of the sources whose last snapshot has a sharp book, with its own source's last snapshot, hands `retail_ev` configs on to `odds_analytics.retail_ev.prepare_retail_ev_training_data` (which loads the ESPN games table only for a configured `schedule_as_of_t` group), so they never reach `odds_analytics.feature_groups._compute_target`, and `odds_analytics.training.config.FeatureConfig.retail_ev_arm` does not change how they devig ([Retail-EV target](../modelling/clv-target.md#the-retail-ev-target), [target functions](../modelling/clv-target-functions.md#retail-ev-rows)).

The second is the retail consensus of the [retail-consensus rules](../evaluation/candidate-rules.md#the-retail-consensus-rules). `odds_lambda.candidate_rules.retail_consensus.group_probabilities` devigs each UK retail book in a book group that prices every outcome with `odds_core.odds_math.devig_probabilities`, and `odds_lambda.candidate_rules.retail_consensus.consensus` takes the median across groups and normalises it.

The third is the sharp probability `odds_mcp.server.place_bet` records on an agent's bet (`odds_mcp.prices.selection_sharp_reading`, [sharp fields](../agent/bets.md#sharp-fields)). It devigs the sharp prices of every outcome of the market on the selection's line as `odds_mcp.prices.resolve_sharp_prices` picks them, one book per outcome, so when the outcomes resolve to different books it devigs across Pinnacle and Betfair Exchange prices.

## Vig-inclusive consumers

These use raw implied probabilities (1 over a price row's decimal price) and are not devigged:

- `target_type="raw"`: mean implied-probability delta across books, snapshot to last snapshot (`odds_analytics.feature_groups._compute_target`).
- `odds_mcp.server.find_retail_edges` (for one integer event id, with [shared market-window projections](../agent/mcp-market-tools.md#retail-edges)): `divergence = retail_implied_prob - sharp_implied_prob`, both vig-inclusive (`1 / price_decimal`) and taken from back prices at the row's own line: the sharp probability comes from a book in the sharp list, and only the rows are retail books (the sharp list, Pinnacle and Polymarket are never rows), so a sharp book's own vig is part of every divergence ([retail edges](../agent/mcp-market-tools.md#retail-edges)).
- The `sharp_prob` and `retail_sharp_diff` model features ([Sharp references](../modelling/sharp-benchmark.md)).
- Vig measurement (`odds_analytics.utils.per_book_market_holds`, over decimal prices) measures the vig rather than removing it.

Comparing a vig-inclusive probability with a devigged one mixes two scales; the vig-inclusive consumers above are the places where that can happen `(inferred)`.

## Related

- [Odds arithmetic helpers](odds-math.md)
- [Look-ahead bias](../modelling/look-ahead-bias.md)
