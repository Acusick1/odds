---
type: explanation
title: The retail-EV model on the dense backfill
description: The December 2026 exploratory run of the price-only residual retail-EV model against the martingale baseline and a constant shrinkage, on co-timed Odds API snapshots of 9,324 development events of the 18 football leagues, with the row and fold layout, the keep-bar metrics overall, by league tier, horizon and both together, by league and season, per fold, how the gain spreads over events, and feature importances.
sources:
  - experiments/scripts/retail_ev_dense_backfill.py
  - experiments/results/retail_ev_dense_backfill/results.csv
  - experiments/results/retail_ev_dense_backfill/summary.json
  - experiments/results/retail_ev_dense_backfill/folds.csv
  - experiments/results/retail_ev_dense_backfill/rows.csv
  - experiments/results/retail_ev_dense_backfill/trials.csv
  - experiments/results/retail_ev_dense_backfill/event_contributions.csv
  - experiments/results/retail_ev_dense_backfill/feature_importance.csv
  - odds_analytics.candidate_model.state_inputs
  - odds_lambda.candidate_rules.build_market_state
  - odds_core.close.event_close
  - odds_analytics.holdout.development_segments
  - odds_analytics.retail_ev.LOSS_WEIGHT_SCALE
  - odds_analytics.retail_ev_metrics.mse_gain
  - odds_analytics.retail_ev_metrics.pick_ev_gain
status: stable
---

# The retail-EV model on the dense backfill

This page records the run of #971: the residual arm of the [price-only](exp-epl-retail-ev-price-only.md) [retail-EV](../foundations/glossary.md#retail-ev) model against the martingale baseline, on the Odds API historical backfill of the 18 football leagues. Earlier runs had EPL rows only, almost all from FDUK opening snapshots, and the [power study](exp-retail-ev-power.md) had 49 dense events. This run has 9,324 events, each priced at up to 12 times before kick-off.

**This is [development data](../foundations/glossary.md#development-data), and the results are exploratory.** Nothing here is a keep-bar result or a claim of skill; only a live forward test promotes a model ([goal and strategy](../foundations/goal-and-strategy.md)).

**Findings.**

- The residual arm beats the baseline by 20.1 × 10⁻⁶ weighted MSE [15.8, 24.4] (seed 42) and 21.6 [16.9, 26.2] (seed 7), 0.9% of the baseline's 2,351.1. Both CIs exclude zero, and so do both pick gains: 0.177 [0.119, 0.236] and 0.176 [0.114, 0.238] event units.
- The gain grows with the horizon. It is negative within an hour of kick-off (−1.9 [−2.7, −1.0]), and 112 to 122 at 3 to 7 days, 2% of the baseline's MSE there.
- Every tier gains, the other top flights most (35.1 and 36.6, 1.4% of their baseline MSE).
- The gain is spread over events, and is about the baseline's picks far from kick-off: the baseline's picks 1 to 7 days out lose 0.33 event units against the close, and the model makes fewer of them.
- The gain is small in money. Over 6,892 scored events the model's picks total about 0.20 event units of realised EV, against 0.025 for the baseline's.

## Setup

- **Script.** `experiments/scripts/retail_ev_dense_backfill.py` builds the rows, tunes and scores, and writes `experiments/results/retail_ev_dense_backfill/`. It takes no config file; its constants hold the date range, grid, tuning range, fold counts and seeds, and `summary.json` records them with the git SHA and the SHA-256 of the script and of the rows' event IDs and targets.
- **Events.** Every event of the 18 leagues of `odds_core.close.FDUK_CLOSED_LEAGUES` kicking off from 2024-07-01 to 2026-11-30, less each league's [sealed holdout](../foundations/glossary.md#sealed-holdout) windows (`odds_analytics.holdout.development_segments`, [ADR-0021](../../docs/adr/0021-sealed-holdout-and-one-shot-gate.md), [ADR-0029](../../docs/adr/0029-seal-the-twelve-leagues-nba-and-mlb.md)). That is 9,365 events: the 18 leagues' 2024-25, EPL 2025-26, the Belgian Pro League's 8 events of late July 2025, and the 18 leagues' 2026-27 to the end of November. The script fails if any event falls in a sealed window.
- **Close.** The ADR-0012 [close](../foundations/glossary.md#close) (`odds_core.close.event_close`): the live Betfair close, else FDUK's fallback close. The backtest substitute close of [ADR-0028](../../docs/adr/0028-substitute-close-for-every-league-backtest.md) is not used, so the bought 2021-24 seasons, whose FDUK files carry no Betfair Exchange price, give no rows; [adding them under the substitute](exp-retail-ev-substitute-history.md) does not improve the model. 19 events have no close and 22 no rows (`summary.json` `drops`), which leaves 9,324 events; 270 are closed by live Betfair and 9,054 by FDUK.
- **Rows.** Rows come only from Odds API snapshots of `1x2`. Each is the [market state](../foundations/glossary.md#market-state) `odds_lambda.candidate_rules.build_market_state` builds at a [decision time](../foundations/glossary.md#decision-time), read by `odds_analytics.candidate_model.state_inputs`: the prices of the `uk_retail` [book set](../foundations/glossary.md#book-set) and the devigged Betfair Exchange back price of one snapshot that quotes both. This differs from the [retail-EV target's](../modelling/clv-target.md#the-retail-ev-target) rows, whose exchange price at t comes only from the live Betfair job or an FDUK opening snapshot, so they would hold almost none of the backfill; it is how the [retail-EV model rule](candidate-rules.md#the-retail-ev-model-rule) builds its training rows. The baseline is therefore the Odds API exchange price in the row's own snapshot, and `exchange_age_hours` is zero on every row.
- **Grid.** The decision times are 5, 15 and 30 minutes, 1, 2, 3, 6 and 12 hours, and 1, 2, 4 and 6 days before kick-off (`summary.json` `grid`). Each takes the latest such snapshot at most 10 minutes older (to 2 hours out), 60 minutes (to 24 hours) or 6 hours (beyond), the ages of the backfill manifests' coverage bands; a snapshot two points both take gives its rows once. Without the grid, the five-minute steps near kick-off would hold most rows and need hours more to read (inferred from the backfill's density, about 75 snapshots per event in the window). The grid sets how weight spreads over horizons: an event's rows share `w_event`, so each point an event has a snapshot for carries an equal part of it.
- **Rows and weight.** 2,907,279 rows, about 312 per event. By horizon, in rows and event units (`rows.csv`): 0–1 h 809,326 and 2,630, 1–6 h 864,083 and 2,816, 6–24 h 580,704 and 1,891, 1–3 d 487,794 and 1,536, 3–7 d 165,372 and 451. Few events have a snapshot more than 3 days out with an exchange price: 2,468 of the 6,892 scored events, most of them big-six.
- **Features and weights.** The 39 price columns of `odds_analytics.retail_ev.RetailEvFeatures` with no optional groups, and the loss weight `(1/odds²) × w_event` at the fixed scale `odds_analytics.retail_ev.LOSS_WEIGHT_SCALE`, as in the [price-only run](exp-epl-retail-ev-price-only.md#rerun-with-the-pipeline-residual-arm-and-a-fixed-weight-scale). Ten book columns are constant zero, because the Odds API's UK region does not return those books.
- **Tuning.** The 2,432 events before 2024-12-01 (747,843 rows) are the tuning range. Its second half is four validation blocks of 304 events, each trained on the earlier events that kicked off at least 7 days before the block. Each seed runs 50 Optuna TPE trials over the price-only search space (`odds_analytics.candidate_model.SEARCH_SPACES`), with gamma and alpha fixed at zero, scored by mean fold weighted MSE. The best trial is then frozen.
- **Scoring.** The remaining 6,892 events (2,159,436 rows) are scored in 12 blocks of 574 or 575 events, each by a refit on every earlier event that kicked off at least 7 days before the block. Each row gets the baseline, the shrinkage (baseline × β, β by weighted least squares on the block's training rows) and the residual arm under seeds 42 and 7.
- **Metrics.** `odds_analytics.retail_ev_metrics.mse_gain` and `odds_analytics.retail_ev_metrics.pick_ev_gain`, with event-clustered bootstrap 95% CIs over 2,000 resamples, as on the price-only page. A pick total is in event units.
- **Tiers.** Big six: EPL, the Championship, La Liga, Serie A, the Bundesliga and Ligue 1. Other top flights: the Scottish Premiership, the Eredivisie, the Belgian Pro League, the Primeira Liga, the Süper Lig and the Greek Super League. Second and third tiers: League One, League Two, the 2. Bundesliga, Serie B, the Segunda and Ligue 2.
- **How it ran.** The first process was stopped during seed 7's tuning. A second run with `--resume` reused the cached rows and seed 42's finished study, ran seed 7's 17 missing trials (the interrupted trial is recorded as failed) and scored both seeds; its seed-42 fold results equal the first run's. `summary.json` records `resumed` true, and `git_dirty` true because a wiki page was edited during the run; the script is the one at the recorded SHA. Later edits to the script change how it computes the loss weights, records drops and chooses its close rule, not their values: rebuilding every event gives the same event IDs and targets (`native_data_sha256` in the [substitute-close history run](exp-retail-ev-substitute-history.md#setup)'s `summary.json`).

## Tuning

Mean fold weighted MSE on the four tuning folds is 2,361.4 × 10⁻⁶ for the baseline and 2,361.3 for the shrinkage (`summary.json`). 44 of seed 42's 50 completed trials and 49 of seed 7's beat the baseline: the best is 2,344.8 and 2,345.0, the median 2,346, the worst 2,404.5 and 2,361.9 (`trials.csv`). In the price-only run none of 200 trials did.

| Seed | Best trial | Hyperparameters |
|---|---|---|
| 42 | 42 | 300 trees, depth 3, lr 0.011, mcw 1,694, subsample 0.9, colsample 0.7, λ 0.84 |
| 7 | 38 | 250 trees, depth 3, lr 0.016, mcw 970, subsample 0.5, colsample 0.8, λ 0.23 |

At the fixed scale an event weighs about 156, so `min_child_weight` 970 to 1,694 is about 6 to 11 events per leaf, near the price-only run's 13.

## Results

Weighted MSE gain over the baseline in units of 10⁻⁶, with 95% CIs, over the 6,892 scored events (`results.csv`). The baseline's weighted MSE is 2,351.1.

| | Gain over baseline | Gain over shrinkage |
|---|---|---|
| Shrinkage | 0.2 [0.1, 0.3] | |
| Residual, seed 42 | 20.1 [15.8, 24.4] | 20.0 [15.6, 24.2] |
| Residual, seed 7 | 21.6 [16.9, 26.2] | 21.4 [16.8, 26.0] |

- **Shrinkage.** β is 0.993 to 0.998 in every block, so the target is spread slightly narrower than the baseline, the opposite of the price-only run's 1.02. The gain is negligible.
- **Seeds.** Seed 7 minus seed 42 is 1.4 [1.0, 1.9]: the seeds agree to within 10% of the gain.

Picks, in event units. The baseline makes 19,508 picks with a total realised EV of 0.025:

| | Picks | Pick gain |
|---|---|---|
| Residual, seed 42 | 19,144 | 0.177 [0.119, 0.236] |
| Residual, seed 7 | 19,105 | 0.176 [0.114, 0.238] |

### By tier and horizon

Gain over the baseline for seed 42, MSE gain in 10⁻⁶ and pick gain in event units, with each slice's baseline weighted MSE. Seed 7's MSE gains are within 15% of seed 42's in every row; its pick gain for the second and third tiers is 0.024 [0.002, 0.045]:

| Slice | Events | Baseline wMSE | MSE gain | Pick gain |
|---|---|---|---|---|
| Big six | 2,649 | 2,103.5 | 15.5 [9.4, 21.6] | 0.060 [0.012, 0.105] |
| Other top flights | 1,719 | 2,478.9 | 35.1 [24.2, 45.8] | 0.085 [0.056, 0.117] |
| Second and third tiers | 2,524 | 2,526.3 | 13.9 [6.4, 21.6] | 0.031 [0.010, 0.052] |
| 0–1 h | 6,886 | 290.9 | −1.9 [−2.7, −1.0] | −0.005 [−0.009, −0.002] |
| 1–6 h | 6,888 | 2,032.8 | 6.6 [2.7, 10.4] | 0.009 [−0.003, 0.021] |
| 6–24 h | 6,882 | 3,162.5 | 16.7 [11.1, 22.3] | 0.033 [0.018, 0.048] |
| 1–3 d | 6,524 | 4,592.6 | 60.3 [47.7, 72.3] | 0.067 [0.039, 0.097] |
| 3–7 d | 2,468 | 5,409.0 | 112.0 [78.3, 144.3] | 0.073 [0.026, 0.117] |

MSE gain by tier and horizon, seed 42:

| Tier | 0–1 h | 1–6 h | 6–24 h | 1–3 d | 3–7 d |
|---|---|---|---|---|---|
| Big six | −1.8 [−2.7, −0.9] | 4.4 [0.1, 8.9] | 5.9 [0.3, 11.7] | 21.0 [10.8, 31.1] | 92.1 [59.2, 125.5] |
| Other top flights | −0.6 [−2.3, 1.2] | 12.9 [4.4, 21.1] | 30.1 [16.7, 43.5] | 120.1 [87.8, 152.3] | 336.9 [150.0, 519.2] |
| Second and third tiers | −2.9 [−4.6, −1.3] | 3.9 [−3.4, 10.6] | 16.7 [6.8, 26.7] | 63.3 [39.5, 87.6] | 77.7 [−50.2, 195.1] |

- **Near kick-off the model loses.** Within an hour of kick-off the exchange price is already close to the close (baseline weighted MSE 291 against 2,351 overall), and the model adds noise there in every tier.
- **Far out it gains most where the exchange is thinnest.** The other top flights gain more than the big six at every horizon beyond an hour (inferred: their exchange books are thinner, so the exchange price at t is a weaker forecast of its close).
- **Pick gain far out comes from avoiding the baseline's picks.** The baseline's picks 1 to 3 days out total −0.187 and 3 to 7 days out −0.138; close to kick-off they total 0.277 (0–1 h). The model makes 115 and 173 fewer picks in those two far buckets.
- **Multiple comparisons.** `results.csv` has 50 slices, each with an MSE and a pick test, for two seeds: 200 tests, so a Bonferroni correction needs a z-score of about 3.7. Approximating each standard error from the CI's width (CI width / 3.92), the overall MSE and pick gains (z ≈ 9 and 6) clear it. Among the tier and horizon slices the MSE gains of the big six and other top flights, of 6–24 h, 1–3 d and 3–7 d, and of the 1–3 d cells of every tier clear it under both seeds, as does the 0–1 h loss overall (the big six's 0–1 h loss is at z ≈ 3.6); the 1–6 h and 6–24 h big-six cells (z ≈ 2.0) do not. Of the pick gains, the other top flights' (z ≈ 5.5) and those of 6–24 h and 1–3 d clear it.

### By league and season

MSE gain by league, seed 42, in 10⁻⁶: the Scottish Premiership 56.6 [30.2, 81.8], the Eredivisie 53.3 [27.1, 79.1], the 2. Bundesliga 49.1 [28.1, 69.6], La Liga 40.9 [22.8, 58.8], Serie B 40.8 [23.3, 58.2], the Belgian Pro League 37.5 [10.4, 63.5], the Greek Super League 35.2 [3.5, 66.6] and Ligue 1 24.8 [6.9, 41.6] exclude zero. EPL is 6.3 [−4.6, 18.1], Serie A 5.9 [−8.4, 20.0], the Championship 11.2 [−1.7, 24.3], and League One the only negative, −10.0 [−25.6, 5.9].

By season: 2024-25 18.3 [13.1, 24.0] (4,133 events), 2026-27 27.5 [19.0, 36.1] (2,382 events), and 2025-26 −6.9 [−21.2, 7.9] (377 events: EPL's 369 and the Belgian Pro League's 8 July events), the only season without the other leagues' full rows.

### By fold

Weighted MSE per scoring block, in 10⁻⁶ (`folds.csv`). The model beats the baseline in 11 of 12 blocks under both seeds; block 7 is level:

| Block | Validation kick-offs | Baseline | Seed 42 | Seed 7 |
|---|---|---|---|---|
| 0 | 2024-12-01 to 2024-12-22 | 2,238.0 | 2,214.8 | 2,213.1 |
| 1 | 2024-12-22 to 2025-01-19 | 2,179.4 | 2,160.5 | 2,159.0 |
| 2 | 2025-01-19 to 2025-02-11 | 2,026.7 | 2,002.6 | 2,001.6 |
| 3 | 2025-02-11 to 2025-03-04 | 1,988.7 | 1,968.0 | 1,965.8 |
| 4 | 2025-03-04 to 2025-04-02 | 1,992.6 | 1,982.5 | 1,981.0 |
| 5 | 2025-04-02 to 2025-04-25 | 2,175.1 | 2,165.4 | 2,164.7 |
| 6 | 2025-04-25 to 2025-05-18 | 3,475.7 | 3,453.6 | 3,453.3 |
| 7 | 2025-05-18 to 2026-08-15 | 2,804.3 | 2,805.4 | 2,805.8 |
| 8 | 2026-08-15 to 2026-09-06 | 2,821.2 | 2,802.5 | 2,802.7 |
| 9 | 2026-09-06 to 2026-10-11 | 1,974.4 | 1,950.8 | 1,949.1 |
| 10 | 2026-10-11 to 2026-11-01 | 2,192.0 | 2,170.2 | 2,167.6 |
| 11 | 2026-11-01 to 2026-11-30 | 2,320.7 | 2,271.1 | 2,266.8 |

Block 7 runs from the end of 2024-25 through 2025-26, where the development events are EPL's and 8 Belgian, to the first two weeks of 2026-27. The model's prediction correlates 0.995 to 0.997 with the baseline, and differs from it by a weighted standard deviation of 0.34 to 0.42 pp.

### How the gain spreads over events

`event_contributions.csv` splits each run's gain into per-event parts that sum to it (`summary.json` `concentration`). For seed 42 the top ten events add 1.7 × 10⁻⁶ and the bottom ten −1.6, so the gain without both tails is 20.0 of 20.1; 3,884 events gain and 3,008 lose. The pick gain is 0.167 of 0.177 without its tails. Seed 7's gain is 21.4 of 21.6 without both tails, and its pick gain 0.166 of 0.176. No few events carry the result.

## Feature importances

Mean share of total gain over the 12 block models (`feature_importance.csv`), above 0.5%:

| Feature | Seed 42 | Seed 7 |
|---|---|---|
| `consensus_prob` | 0.206 | 0.194 |
| `exchange_overround` | 0.187 | 0.187 |
| `hours_to_kickoff` | 0.185 | 0.199 |
| `sharp_prob` | 0.118 | 0.108 |
| `outcome_away` | 0.087 | 0.075 |
| `outcome_draw` | 0.073 | 0.086 |
| `book_fair_prob` | 0.028 | 0.033 |
| `retail_sharp_diff` | 0.028 | 0.031 |
| `baseline_ev` | 0.017 | 0.017 |
| `day_of_week` | 0.016 | 0.020 |
| `retail_consensus_diff` | 0.015 | 0.016 |
| `retail_implied_prob` | 0.015 | 0.008 |
| `outcome_home` | 0.014 | 0.012 |
| `num_bookmakers` | 0.006 | 0.005 |

The model splits on the retail consensus, the exchange vig and the horizon, as the price-only run's residual arm did, now with the horizon among the top three. It learns where, by horizon and exchange width, the exchange price at t is a biased forecast of the close and the retail consensus says which way (inferred).

## Caveats

- **Development data.** The leagues' 2024-25 and 2026-27 have been read before by the backfill audits and the close comparisons ([ADR-0029](../../docs/adr/0029-seal-the-twelve-leagues-nba-and-mlb.md#consequences)); EPL's seasons by the earlier retail-EV runs. Every number here is exploratory.
- **The baseline here is the Odds API exchange price.** A live model would see the live Betfair price; [#730](https://github.com/Acusick1/odds/issues/730)'s comparisons measured the Odds API price only near kick-off, so how it compares further out is not measured.
- **The grid and the tuning range were set before the run, the fold counts by the event counts.** Neither was tuned on the scored rows.
- **The pick gain is not money at the longest price.** It is per row, across every book, as ADR-0012 defines it, not the longest-price bet the model rule places.
- **2026-27 is the season of the live forward tests.** Reading it here changes no registered candidate's verdict.

## Related

- [Price-only models on the retail-EV target](exp-epl-retail-ev-price-only.md), [Training targets](../modelling/clv-target.md#the-retail-ev-target), [The retail-EV model rule](candidate-rules.md#the-retail-ev-model-rule)
