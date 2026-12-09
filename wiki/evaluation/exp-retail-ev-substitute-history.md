---
type: explanation
title: Substitute-close history in the retail-EV model
description: The December 2026 exploratory run that adds the 18 football leagues' 2021-24 seasons, labelled with the backtest substitute close, to the training rows of the dense-backfill retail-EV run, with both arms' keep-bar metrics and their difference on the same native-close rows, overall, by league tier, horizon and both together, by league and per fold.
sources:
  - experiments/scripts/retail_ev_substitute_history.py
  - experiments/scripts/retail_ev_dense_backfill.py
  - experiments/results/retail_ev_substitute_history/results.csv
  - experiments/results/retail_ev_substitute_history/summary.json
  - experiments/results/retail_ev_substitute_history/folds.csv
  - experiments/results/retail_ev_substitute_history/history_rows.csv
  - odds_core.close.backtest_close
  - odds_core.close.substitute_close
  - odds_analytics.retail_ev_metrics.mse_gain
  - odds_analytics.retail_ev_metrics.pick_ev_gain
status: stable
---

# Substitute-close history in the retail-EV model

This page records the run of #1037: does training the [retail-EV](../foundations/glossary.md#retail-ev) residual arm of the [dense-backfill run](exp-retail-ev-dense-backfill.md) on more history help it, when that history is labelled with the backtest substitute close? The bought 2021-24 seasons of the 18 football leagues have no ADR-0012 [close](../foundations/glossary.md#close), so the dense-backfill run had no rows from them. [ADR-0028](../../docs/adr/0028-substitute-close-for-every-league-backtest.md) keeps the substitute out of the retail-EV target; this run measures what including it as a training label would buy, and changes nothing in ADR-0028.

**This is [development data](../foundations/glossary.md#development-data), and the results are exploratory.** Nothing here is a keep-bar result or a claim of skill ([goal and strategy](../foundations/goal-and-strategy.md)).

**Findings.**

- **The extra history does not help.** On the same 6,892 scored events, arm (b) minus arm (a) is −2.5 × 10⁻⁶ weighted MSE [−5.8, 1.1] (seed 42) and −1.1 [−4.3, 2.2] (seed 7); both CIs include zero, and both point estimates are slightly worse. The pick gain differences are 0.007 [−0.022, 0.036] and 0.015 [−0.012, 0.044] event units, also within noise.
- **Arm (b) is worse far from kick-off and in the big six, better within an hour.** At 3 to 7 days the difference is −23.9 [−41.1, −7.0] and −9.9 [−25.3, 5.0]; in the big six −5.7 [−11.2, −0.6] and −3.3 [−8.3, 1.4]. Within an hour it is 1.3 [0.7, 1.9] and 0.6 [−0.0, 1.1].
- **It helps only where native rows are fewest.** In the first scoring block, trained on 700,653 native rows, arm (b) cuts weighted MSE by 18.6 and 23.4 (seeds 42 and 7); from the second block on, arm (a) wins 9 of 11 blocks under seed 42 and 7 under seed 7.
- **Both arms beat the baseline.** Arm (a) gains 20.1 [15.8, 24.4] and 21.2 [16.7, 25.6]; arm (b) 17.7 [11.6, 23.6] and 20.1 [14.3, 25.7].

## Setup

- **Script.** `experiments/scripts/retail_ev_substitute_history.py` imports the row builder, folds, tuning and scoring of `experiments/scripts/retail_ev_dense_backfill.py` and writes `experiments/results/retail_ev_substitute_history/`. Its `summary.json` records the git SHA, the SHA-256 of the script and of each data set's event IDs and targets, and each run's hyperparameters.
- **Arm (a).** The dense-backfill run, rerun: the same 9,324 events, 2,907,279 rows, grid, features, loss weights, tuning range, 50 Optuna trials per seed, 12 scoring blocks, seeds 42 and 7 and martingale baseline ([dense backfill](exp-retail-ev-dense-backfill.md#setup)). Its rows' fingerprint equals the dense-backfill run's (`summary.json` `native_data_sha256`). Seed 42 tunes to the same trial and scores the same in every block. Seed 7 tunes to a different trial (trial 18: 200 trees, depth 4, lr 0.011, mcw 826, subsample 0.6, colsample 0.6, λ 3.36; the dense-backfill run's seed-7 study was interrupted and resumed, so its sampler's draws differ (inferred)), and gains 21.2 against the earlier 21.6.
- **History rows.** Every development event of the 18 leagues kicking off from 2021-07-01 to 2024-06-30, less the [sealed holdout](../foundations/glossary.md#sealed-holdout) windows, built on the same grid from the same Odds API snapshots. Each is labelled with `odds_core.close.backtest_close`: the ADR-0012 close where one exists, else the substitute (`odds_core.close.substitute_close`, the Odds API's Betfair Exchange price in the last historical snapshot at most 10 minutes before kick-off). No history event has an ADR-0012 close, so every label is the substitute. 1,414 of 19,981 events have no substitute close, which leaves 18,567 events and 4,582,081 rows (`summary.json` `history`): 5,971 events in 2021-22, 5,931 in 2022-23 and 6,665 in 2023-24. Ligue 2, the 2. Bundesliga and Serie B have almost no Odds API snapshots before 2023-24, so they add few events.
- **Arm (b).** Each of arm (a)'s 12 scoring blocks is refitted on its own training rows plus every history row, with arm (a)'s tuned hyperparameters for the seed. The training rows grow from 0.70M–2.64M to 5.28M–7.22M (`folds.csv`). The last history kick-off, 2024-06-02, is more than the 7-day gap before the first scoring block.
- **Evaluation rows.** Both arms are scored on arm (a)'s 6,892 scored events (2,159,436 rows), each closed by live Betfair (270) or FDUK (6,622). No substitute-labelled row is scored.
- **Metrics.** `odds_analytics.retail_ev_metrics.mse_gain` and `odds_analytics.retail_ev_metrics.pick_ev_gain`, with event-clustered bootstrap 95% CIs over 2,000 resamples. Both are linear in the challenger, so (b) − (a) is each metric with arm (a) in the baseline's place, resampled over the same events. MSE is in units of 10⁻⁶, picks in event units.
- **How it ran.** The first process stopped without a traceback during arm (b)'s seed-42 block 6, probably out of memory on the 11 GB host (inferred: the run allocated a new copy of every block's training rows). A second run of the script, which writes each arm's per-seed results to `experiments/cache/retail_ev_substitute_history_runs/` and reuses one training buffer across blocks, ran with `--resume`: it reused the cached rows and the two Optuna studies the first process had finished, rescored arm (a), whose block results equal the first run's, then scored arm (b) and wrote the results. `summary.json` records `resumed` true, and `tune_seconds` 0 because the studies ran no new trials; the first process's trials took a median of 61 and 50 seconds (seeds 42 and 7).

## Results

Weighted MSE gain over the baseline and (b) − (a), in 10⁻⁶, over the 6,892 scored events (`results.csv`). The baseline's weighted MSE is 2,351.1.

| | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|
| Seed 42 | 20.1 [15.8, 24.4] | 17.7 [11.6, 23.6] | −2.5 [−5.8, 1.1] |
| Seed 7 | 21.2 [16.7, 25.6] | 20.1 [14.3, 25.7] | −1.1 [−4.3, 2.2] |

Pick gain over the baseline, in event units. The baseline makes 19,508 picks:

| | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|
| Seed 42 | 0.177 [0.119, 0.236] | 0.184 [0.122, 0.245] | 0.007 [−0.022, 0.036] |
| Seed 7 | 0.152 [0.095, 0.210] | 0.167 [0.106, 0.228] | 0.015 [−0.012, 0.044] |

Arm (b) makes fewer picks: 18,560 and 18,932, against arm (a)'s 19,144 and 19,509. The shrinkage reference gains 0.2 [0.1, 0.3] in MSE and makes the baseline's picks, as in the dense-backfill run.

### By tier and horizon

MSE gain over the baseline for each arm, and (b) − (a), seed 42:

| Slice | Events | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|---|
| Big six | 2,649 | 15.5 [9.4, 21.6] | 9.8 [1.0, 18.2] | −5.7 [−11.2, −0.6] |
| Other top flights | 1,719 | 35.1 [24.2, 45.8] | 37.1 [24.5, 50.6] | 2.1 [−5.2, 9.3] |
| Second and third tiers | 2,524 | 13.9 [6.4, 21.6] | 11.6 [0.2, 23.0] | −2.3 [−8.4, 3.9] |
| 0–1 h | 6,886 | −1.9 [−2.7, −1.0] | −0.5 [−1.3, 0.2] | 1.3 [0.7, 1.9] |
| 1–6 h | 6,888 | 6.6 [2.7, 10.4] | 5.4 [−0.4, 11.1] | −1.1 [−4.9, 2.1] |
| 6–24 h | 6,882 | 16.7 [11.1, 22.3] | 14.0 [5.9, 22.5] | −2.7 [−8.0, 2.8] |
| 1–3 d | 6,524 | 60.3 [47.7, 72.3] | 55.5 [39.2, 72.1] | −4.8 [−13.5, 3.7] |
| 3–7 d | 2,468 | 112.0 [78.3, 144.3] | 88.0 [51.8, 124.3] | −23.9 [−41.1, −7.0] |

The same for seed 7:

| Slice | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|
| Big six | 17.1 [10.9, 23.3] | 13.7 [5.6, 21.7] | −3.3 [−8.3, 1.4] |
| Other top flights | 33.8 [23.1, 44.3] | 37.6 [25.3, 50.4] | 3.9 [−3.1, 11.0] |
| Second and third tiers | 16.1 [8.3, 23.8] | 13.7 [3.0, 24.2] | −2.4 [−8.0, 3.2] |
| 0–1 h | −0.7 [−1.4, 0.1] | −0.1 [−1.0, 0.7] | 0.6 [−0.0, 1.1] |
| 1–6 h | 7.5 [3.6, 11.2] | 6.3 [0.8, 11.6] | −1.2 [−4.7, 1.9] |
| 6–24 h | 16.1 [10.6, 21.8] | 14.1 [6.6, 21.9] | −2.0 [−7.0, 3.1] |
| 1–3 d | 62.3 [49.2, 74.9] | 62.3 [46.4, 78.4] | −0.0 [−8.0, 8.2] |
| 3–7 d | 115.9 [81.2, 150.0] | 106.0 [69.0, 140.9] | −9.9 [−25.3, 5.0] |

(b) − (a) by tier and horizon, seed 42 (seed 7 in `results.csv`, with the same sign in 14 of 15 cells):

| Tier | 0–1 h | 1–6 h | 6–24 h | 1–3 d | 3–7 d |
|---|---|---|---|---|---|
| Big six | 1.2 [0.5, 1.8] | −0.1 [−4.3, 4.3] | −4.7 [−10.8, 1.5] | −13.5 [−23.6, −3.4] | −25.4 [−42.7, −6.8] |
| Other top flights | 1.5 [0.3, 2.7] | −0.4 [−7.6, 6.9] | 5.9 [−5.8, 17.9] | 8.8 [−9.8, 29.3] | −60.2 [−118.4, −1.1] |
| Second and third tiers | 1.3 [0.2, 2.4] | −2.7 [−9.6, 4.2] | −7.2 [−17.6, 2.1] | −4.4 [−20.1, 11.6] | 43.0 [−20.2, 103.0] |

Pick gain over the baseline for each arm, and (b) − (a), in event units, seed 42:

| Slice | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|
| Big six | 0.060 [0.012, 0.105] | 0.063 [0.013, 0.111] | 0.002 [−0.014, 0.018] |
| Other top flights | 0.085 [0.056, 0.117] | 0.104 [0.070, 0.139] | 0.019 [−0.001, 0.036] |
| Second and third tiers | 0.031 [0.010, 0.052] | 0.017 [−0.006, 0.040] | −0.014 [−0.030, 0.001] |
| 0–1 h | −0.005 [−0.009, −0.002] | −0.003 [−0.007, −0.000] | 0.002 [−0.001, 0.005] |
| 1–6 h | 0.009 [−0.003, 0.021] | 0.000 [−0.012, 0.012] | −0.009 [−0.017, −0.002] |
| 6–24 h | 0.033 [0.018, 0.048] | 0.026 [0.009, 0.042] | −0.007 [−0.018, 0.003] |
| 1–3 d | 0.067 [0.039, 0.097] | 0.085 [0.052, 0.116] | 0.018 [−0.001, 0.038] |
| 3–7 d | 0.073 [0.026, 0.117] | 0.077 [0.027, 0.121] | 0.003 [−0.012, 0.017] |

The same for seed 7:

| Slice | Arm (a) | Arm (b) | (b) − (a) |
|---|---|---|---|
| Big six | 0.048 [0.001, 0.091] | 0.058 [0.008, 0.103] | 0.010 [−0.007, 0.026] |
| Other top flights | 0.089 [0.060, 0.119] | 0.092 [0.059, 0.125] | 0.003 [−0.014, 0.019] |
| Second and third tiers | 0.016 [−0.003, 0.034] | 0.018 [−0.004, 0.040] | 0.002 [−0.012, 0.018] |
| 0–1 h | −0.005 [−0.008, −0.001] | −0.002 [−0.005, 0.001] | 0.003 [−0.000, 0.006] |
| 1–6 h | 0.008 [−0.002, 0.018] | 0.002 [−0.010, 0.013] | −0.006 [−0.013, 0.001] |
| 6–24 h | 0.021 [0.006, 0.035] | 0.025 [0.010, 0.040] | 0.004 [−0.008, 0.016] |
| 1–3 d | 0.067 [0.040, 0.097] | 0.071 [0.040, 0.103] | 0.004 [−0.013, 0.021] |
| 3–7 d | 0.061 [0.014, 0.103] | 0.071 [0.020, 0.117] | 0.010 [−0.008, 0.026] |

Every pick gain difference is within ±0.02 event units, and every CI but seed 42's 1–6 h includes zero.

- **Within an hour arm (b) loses less.** 335,226 history rows (7.3%) have a target equal to their baseline, because the grid's 5- and 15-minute points take the same snapshot the substitute close comes from; that is 24% of the history's 0–1 h rows. Those rows teach the model to keep its prediction at the baseline near kick-off, where arm (a) adds noise (inferred).
- **Far out arm (b) is worse.** The 3–7 d bucket, the one with the most gain to lose, loses a fifth of arm (a)'s gain under seed 42. Whether the substitute labels' noise or a change in how far-out exchange prices relate to the close between 2021-24 and 2024-27 drives this is not separated here.
- **Multiple comparisons.** `results.csv` has 42 slices, each with an MSE and a pick difference for two seeds: 168 tests, so a Bonferroni correction needs a z-score of about 3.6. Approximating each standard error from the CI's width (CI width / 3.92), only the 0–1 h MSE difference clears it (z ≈ 4.5, seed 42); the big six's 0–1 h is at 3.6 and every other difference below 3.4.

### By league

(b) − (a) by league, in 10⁻⁶: the Scottish Premiership gains 20.2 [1.3, 39.4] and 24.8 [6.8, 44.1] under the two seeds; EPL loses −11.9 [−22.0, −2.3] and −10.6 [−19.6, −1.9], and Serie A −15.7 [−27.9, −3.4] under seed 42 (−10.6 [−21.7, 1.3] under seed 7). Every other league's CI includes zero under both seeds.

### By fold

Weighted MSE per scoring block, in 10⁻⁶ (`folds.csv`), and the training rows of each arm:

| Block | Rows (a) | Rows (b) | Baseline | (a) s42 | (b) s42 | (a) s7 | (b) s7 |
|---|---|---|---|---|---|---|---|
| 0 | 700,653 | 5,282,734 | 2,238.0 | 2,214.8 | 2,196.2 | 2,216.4 | 2,193.0 |
| 1 | 869,934 | 5,452,015 | 2,179.4 | 2,160.5 | 2,168.1 | 2,157.7 | 2,163.4 |
| 2 | 1,037,325 | 5,619,406 | 2,026.7 | 2,002.6 | 2,008.5 | 1,999.8 | 2,006.9 |
| 3 | 1,211,487 | 5,793,568 | 1,988.7 | 1,968.0 | 1,978.6 | 1,964.8 | 1,976.5 |
| 4 | 1,363,355 | 5,945,436 | 1,992.6 | 1,982.5 | 1,984.5 | 1,981.5 | 1,981.3 |
| 5 | 1,522,793 | 6,104,874 | 2,175.1 | 2,165.4 | 2,172.0 | 2,165.5 | 2,168.8 |
| 6 | 1,694,498 | 6,276,579 | 3,475.7 | 3,453.6 | 3,446.5 | 3,454.2 | 3,449.2 |
| 7 | 1,866,281 | 6,448,362 | 2,804.3 | 2,805.4 | 2,815.9 | 2,804.3 | 2,814.0 |
| 8 | 2,080,432 | 6,662,513 | 2,821.2 | 2,802.5 | 2,812.8 | 2,802.2 | 2,810.4 |
| 9 | 2,227,864 | 6,809,945 | 1,974.4 | 1,950.8 | 1,953.5 | 1,950.7 | 1,951.7 |
| 10 | 2,456,698 | 7,038,779 | 2,192.0 | 2,170.2 | 2,168.3 | 2,169.9 | 2,166.2 |
| 11 | 2,641,041 | 7,223,122 | 2,320.7 | 2,271.1 | 2,272.5 | 2,268.0 | 2,267.5 |

Only block 0, with the fewest native rows, shows a clear gain from the history. The single block is not evidence on its own that history helps a thin native set, but it is where a gain would show (inferred).

## Caveats

- **Arm (b) is not retuned.** It keeps arm (a)'s hyperparameters, so the arms differ only in their rows. Retuning on 5 to 7 million rows would take about ten hours per seed on the host (inferred: 50 trials at arm (a)'s median of 50 to 61 seconds each, on about ten times the tuning folds' rows). A model with more rows may want more capacity, so this measures the history under arm (a)'s settings, not at its best.
- **The history's labels are the substitute.** The substitute's Δp standard deviation against FDUK's close, 0.29 to 0.75 pp in the twelve backfill-only leagues ([ADR-0028](../../docs/adr/0028-substitute-close-for-every-league-backtest.md)), is, squared, of the order of the model's gain of about 20 × 10⁻⁶. This run measures the history and its labels together, and does not separate the two.
- **Development data.** The 2021-24 seasons have been read by the [manifest audits](../collection/howto-backfill-odds-api-history.md#audit-a-finished-manifest) of their backfills; every number here is exploratory.

## Related

- [The retail-EV model on the dense backfill](exp-retail-ev-dense-backfill.md), [Training targets](../modelling/clv-target.md#the-retail-ev-target), [ADR-0028](../../docs/adr/0028-substitute-close-for-every-league-backtest.md)
