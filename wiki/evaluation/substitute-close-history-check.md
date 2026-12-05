---
type: reference
title: Substitute-close history check
description: What the substitute-close history check script compares (the substitute close against FDUK's Pinnacle close, 2021-23 against 2024-25, per football league), issue 969's pass, fail and untestable rule, its report, and the seeded sample of games it writes for a backfill.
sources:
  - scripts.check_substitute_close_history.PINNACLE_CLOSE
  - scripts.check_substitute_close_history.period_deltas
  - scripts.check_substitute_close_history.league_test
  - scripts.check_substitute_close_history.league_report
  - scripts.check_substitute_close_history.load_period
  - scripts.check_substitute_close_history.on_sample_grid
  - scripts.check_substitute_close_history.sample_window
  - scripts.check_substitute_close_history.sample_events
  - scripts.check_substitute_close_history.load_sample_events
  - scripts.check_substitute_close_history.main
mentions:
  - scripts.compare_substitute_close.load_comparisons
  - scripts.compare_substitute_close.reference_close
  - odds_core.close.substitute_close
  - odds_core.close.SUBSTITUTE_CLOSE_AGE
  - odds_core.exchange_price.MAX_EXCHANGE_OVERROUND
  - odds_analytics.holdout.require_clear
status: stable
---

# Substitute-close history check

`scripts.check_substitute_close_history` tests whether the substitute close ([ADR-0023](../../docs/adr/0023-odds-api-betfair-substitute-close-for-epl-backtests.md), [ADR-0028](../../docs/adr/0028-substitute-close-for-every-league-backtest.md)) holds on 2021-23, where FDUK has no Betfair Exchange close, so that a league's 2021-23 history is bought only where it does ([#969](https://github.com/Acusick1/odds/issues/969)). FDUK's Pinnacle close stands in as the reference, and each league's 2021-23 gap to it is judged against the same league's 2024-25 gap. The rule was fixed on #969 before any sample was bought. The script reads only: its transaction is `SET TRANSACTION READ ONLY`, and it calls no API.

## Usage

```
uv run python scripts/check_substitute_close_history.py [--sport LEAGUE ...] [--json report.json]
uv run python scripts/check_substitute_close_history.py --sport LEAGUE --sample-events N [--seed 969] --out ids.txt
```

`--sport` is repeatable and takes the football leagues that `odds_core.league_teams.LEAGUE_TEAMS` lists; without it every football league is checked. The first form prints the report below and, with `--json`, writes the same figures. The second writes a sample of games instead (see [Sample of games](#sample-of-games)).

## What is compared

For each league, `scripts.check_substitute_close_history.load_period` compares every `FINAL` game of each period through `scripts.compare_substitute_close.load_comparisons`; a period that touches the league's [sealed holdout](candidate-backtest.md#sealed-holdout) is refused before anything is read (`odds_analytics.holdout.require_clear`). The periods are `scripts.check_substitute_close_history.SAMPLE` and `scripts.check_substitute_close_history.BASELINE` in the script, each from its first day up to, not including, its end day.

- **Substitute close:** the price `odds_core.close.substitute_close` takes within `odds_core.close.SUBSTITUTE_CLOSE_AGE`, as on the [substitute-close comparison](substitute-close-comparison.md#what-is-compared).
- **Reference:** FDUK's Pinnacle closing prices (`scripts.check_substitute_close_history.PINNACLE_CLOSE`: bookmaker `pinnacle` on FDUK's close snapshot), picked by `scripts.compare_substitute_close.reference_close` with the same completeness check and vig cap, `odds_core.exchange_price.MAX_EXCHANGE_OVERROUND`.

Both are devigged proportionally. `scripts.check_substitute_close_history.period_deltas` keeps the games whose substitute close is stamped at most `scripts.check_substitute_close_history.MAX_LEAD` before kick-off, so both periods have the same timing: before `scripts.check_substitute_close_history.GRID_SWITCH` the historical grid is 10 minutes, and a kick-off at :15 or :45 has its substitute close 10 minutes out. For each kept game and outcome, Δp = p(substitute) − p(Pinnacle), in percentage points.

## Rule

`scripts.check_substitute_close_history.league_test` gives each league one verdict:

- **untestable** when fewer than `scripts.check_substitute_close_history.MIN_SAMPLE_GAMES` 2021-23 games are kept, or fewer than two 2024-25 games. #969 buys such a league and flags it.
- **fail** when, for any outcome, the 95% CI of (2021-23 mean Δp − 2024-25 mean Δp) lies wholly outside ±`scripts.check_substitute_close_history.EQUIVALENCE_PP`, or the 2021-23 sd exceeds `scripts.check_substitute_close_history.MAX_SD_RATIO` times the 2024-25 sd.
- **pass** otherwise.

The CI is the 2.5th and 97.5th percentiles of the difference of means over `scripts.check_substitute_close_history.RESAMPLES` bootstrap resamples, seeded with `scripts.check_substitute_close_history.SEED`, that resample games within each period; one draw of games serves all three outcomes.

## Report

For each league, `scripts.check_substitute_close_history.league_report` gives:

- The verdict and the reasons for it.
- Per outcome: n, mean and sd of Δp in each period, the difference of means, its CI and the sd ratio.
- Per period: the final games, the counts missing each price (as on the [substitute-close comparison](substitute-close-comparison.md#report)), the games compared and those kept, and the lead of every compared game's substitute close, in whole minutes.

## Sample of games

With `--sample-events N`, the script writes the event ids of a seeded uniform sample of N `FINAL` games of one league's sample period (`scripts.check_substitute_close_history.load_sample_events`), one per line and sorted: the events file that restricts a [backfill](../collection/odds-api-backfill.md) to named games ([#973](https://github.com/Acusick1/odds/issues/973)). A league's sample period is `scripts.check_substitute_close_history.sample_window`: `scripts.check_substitute_close_history.SAMPLE`, or a later start in `scripts.check_substitute_close_history.SAMPLE_STARTS`. `scripts.check_substitute_close_history.on_sample_grid` admits a kick-off before `scripts.check_substitute_close_history.GRID_SWITCH` only on whole 10 minutes, so each sampled game has a snapshot about 5 minutes before it. `scripts.check_substitute_close_history.sample_events` draws without replacement from the eligible ids, sorted first so the sample depends only on the stored games and `--seed`; a league with fewer eligible games gives them all.

## Tests

`tests/unit/test_check_substitute_close_history.py` tests the rule's verdicts, the bootstrap's seed, the lead filter, the sample and the refusal of sealed periods; `tests/integration/test_check_substitute_close_history.py` runs `scripts.check_substitute_close_history.load_period` and `scripts.check_substitute_close_history.load_sample_events` on the test database.
