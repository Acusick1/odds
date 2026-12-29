---
type: reference
title: Cell selection
description: What odds candidates select replays for a pre-registered grid, each round's rule and development blocks, the eligibility rule, the bootstrap lower bound and tie-breaks that pick a cell, the power-devig score it reports for information, the selection file it writes and its JSON output.
sources:
  - odds_analytics.cell_selection
  - odds_cli.commands.candidates.select_command
  - odds_cli.commands.candidates._selection_table
  - odds_cli.commands.candidates._selection_json
  - odds_analytics.backtest_store.grid_records
mentions:
  - odds_analytics.holdout.load_preregistration
  - odds_analytics.holdout_run.pooled_draft
  - odds_analytics.candidate_backtest.collect
  - odds_analytics.retail_ev_metrics.event_clustered_ratio
  - odds_analytics.candidate_report.power_devig
status: stable
---

# Cell selection

`odds candidates select <preregistration>` picks the one cell of a pre-registered grid that runs on the [sealed holdout](candidate-backtest.md#sealed-holdout), by the selection rule the grid file links to, from development data. No eligible cell kills the idea on development data. The step's place in the order of work is on [Take an idea to a verdict](howto-take-an-idea-to-a-verdict.md).

## Command

`odds_cli.commands.candidates.select_command` takes the path of a grid file, `candidates/preregistrations/<issue>-<market>-v<version>.yaml` ([sealed holdout files](candidate-registry.md#sealed-holdout-files)), `--json <path>` and `--store`. It opens one database session in a read-only transaction and calls `odds_analytics.cell_selection.select_cell`; it writes to the database only with `--store` ([storing the grid](#storing-the-grid)).

Before anything is replayed, `odds_analytics.cell_selection.load_selectable` refuses, printing the reason and exiting 1:

- a file outside `candidates/preregistrations/`, or one not named by its own issue, market and version (`odds_analytics.holdout.load_preregistration`);
- a file whose `selection_rule` is not the link of a [round's rule](#rules) (`odds_analytics.cell_selection.rule_of`);
- a grid whose selection file already exists, since a selection is never changed (with `--store` the replay is instead [checked against it](#storing-the-grid));
- any cell that does not resolve as a pooled draft: a rule name that is not registered (the error lists the registered rules), a market one of the draft's leagues has no rule for, a rule that reads the exchange lay without the exchange backs, or params the rule rejects (`odds_lambda.candidate_rules.registry.resolve_rule`).

## Rules

Each round of ideas has its own selection rule, the text at the link its grid files carry in `selection_rule`. `odds_analytics.cell_selection.RULES` keys each `odds_analytics.cell_selection.SelectionRule` by that link, with the round's bootstrap seed and development blocks; the eligibility thresholds, the interval, the resamples and the pick order are shared.

| Rule | Link | Seed |
|---|---|---|
| `odds_analytics.cell_selection.ROUND_ONE` | [#821](https://github.com/Acusick1/odds/issues/821#issuecomment-6769611091) | 821 |
| `odds_analytics.cell_selection.ROUND_TWO` | [#975](https://github.com/Acusick1/odds/issues/975#issuecomment-7410049481) | 975 |

A block (`odds_analytics.cell_selection.Block`) is judged as one, and is made of segments (`odds_analytics.cell_selection.Segment`), each a range of days of some leagues, so a block can cover different days per league. A grid file replays on its rule's blocks limited to the file's leagues: a segment keeps only the file's leagues, and a block or segment with none of them is left out (`odds_analytics.cell_selection.SelectionRule.development_blocks`). Round 2's pools therefore stay apart: an NBA file gets the three NBA blocks only. No block touches a [sealed window](candidate-backtest.md#sealed-holdout).

Round 1's blocks are the development seasons of [ADR-0021](../../docs/adr/0021-sealed-holdout-and-one-shot-gate.md) and [ADR-0024](../../docs/adr/0024-epl-2022-24-is-development-data.md):

| Block | Days, inclusive | Leagues |
|---|---|---|
| EPL 2022-24 | 2022-08-01 to 2024-07-31 | EPL |
| EPL 2024-26 | 2024-08-01 to 2026-07-31 | EPL |
| five leagues 2024-25 | 2024-08-01 to 2025-07-31 | `odds_analytics.holdout.FIVE_LEAGUES`: the Championship, La Liga, Serie A, the Bundesliga, Ligue 1 |

FDUK's Betfair close starts in 2024-25, so an EPL bet in the EPL 2022-24 block has a close only from the Odds API substitute ([replay close](candidate-backtest.md#replay), [ADR-0023](../../docs/adr/0023-odds-api-betfair-substitute-close-for-epl-backtests.md)), which begins on 2023-04-01; a bet before then has none.

Round 2's blocks avoid the sealed windows of [ADR-0029](../../docs/adr/0029-seal-the-twelve-leagues-nba-and-mlb.md). The football leagues are `odds_analytics.cell_selection.FOOTBALL_LEAGUES`: EPL, the five leagues and the twelve backfill-only leagues (`odds_core.close.BACKFILL_FOOTBALL_LEAGUES`).

| Pool | Block | Leagues and days, inclusive |
|---|---|---|
| Football | football 2021-24 | all 18 leagues, 2021-08-01 to 2024-07-31 |
| Football | six leagues 2024-26 | EPL 2024-08-01 to 2026-07-31; the five leagues 2024-08-01 to 2025-07-31 |
| Football | twelve leagues 2024-25 | the twelve backfill-only leagues, 2024-08-01 to 2025-07-31 |
| NBA | NBA 2020-23 | 2020-12-01 to 2023-07-31 |
| NBA | NBA 2023-25 | 2023-08-01 to 2025-07-31 |
| NBA | NBA 2026-27 | 2026-07-01 to 2026-12-03 |
| MLB | MLB 2021-22 | 2021-01-01 to 2022-12-31 |
| MLB | MLB 2023-24 | 2023-01-01 to 2024-12-31 |
| MLB | MLB 2025 | 2025-01-01 to 2025-12-31 |

## Replay

`odds_analytics.cell_selection.replay_cells` takes the cells in grid order (`odds_analytics.holdout.Preregistration.candidate_cells`: the grid's cartesian product in the file's key order, or the listed `cells`). Each cell becomes one pooled draft over the file's leagues with the cell as params (`odds_analytics.holdout_run.pooled_draft`, [ADR-0022](../../docs/adr/0022-pooled-league-candidates.md)), replayed on each of the file's [blocks](#rules), each league on its own segment's days, with `odds_analytics.candidate_backtest.collect`, the replay the [backtest](candidate-backtest.md#replay) uses, so the seal refuses any sealed day. A replay over six leagues takes a few minutes per cell.

## Score and pick

`odds_analytics.cell_selection.score_cell` scores a cell over its bets with a close, each bet's EV that of the [replay backtest](candidate-backtest.md#replay) (`odds_analytics.candidate_report.ScoredBet.ev`): the bet count, the distinct events, each block's bets and mean EV, the pooled mean EV (total EV over the bet count), the lower bound, and the interval's upper bound (`odds_analytics.cell_selection.CellScore.upper_bound`, for information) and the bets counted by the source of their close (`odds_analytics.cell_selection.CellScore.closes`), for information.

- **Eligible** (`odds_analytics.cell_selection.is_eligible`): at least `odds_analytics.cell_selection.MIN_BETS` (50) bets in at least `odds_analytics.cell_selection.MIN_EVENTS` (30) events, and a mean EV above 0 in every block with at least `odds_analytics.cell_selection.MIN_BLOCK_BETS` (20) bets.
- **Lower bound** (`odds_analytics.cell_selection.lower_bound`): the lower end of the 90% (`odds_analytics.cell_selection.INTERVAL_LEVEL`) event-clustered percentile bootstrap interval of the mean EV, from `odds_analytics.retail_ev_metrics.event_clustered_ratio` (`odds_analytics.cell_selection.bootstrap_interval`) with `odds_analytics.cell_selection.RESAMPLES` (10,000) resamples and the [rule's seed](#rules), its generator created afresh for each cell. Each resample draws the events, in id order, with replacement, and its mean is its bets' total EV over their count. The bound is the 5% quantile.
- **Pick** (`odds_analytics.cell_selection.pick`): the eligible cell with the highest lower bound; ties go to the higher mean EV, then more events, then the earlier cell in grid order.
- **Power devig.** When any cell placed a bet above `odds_analytics.cell_selection.LONGSHOT_PRICE` (4.0), every cell also reports its mean EV against the close devigged by the power method (`odds_analytics.candidate_report.ScoredBet.ev_power`, [#770](https://github.com/Acusick1/odds/issues/770)), for information. It never changes eligibility or the pick.

## Storing the grid

`--store` writes every cell of the grid to the database as a `development` [stored run](candidate-backtest.md#stored-runs) (`odds_analytics.backtest_store.grid_records`), after the selection file, if any, is written. A cell's run covers its bets pooled over the development blocks: its day range runs from the earliest segment's start to the latest segment's end, its leagues are the file's, and it lists each block with its segments, bets and mean EV. Its estimate is the cell's mean EV with the 90% interval of the [lower bound](#score-and-pick), and it records whether the cell was eligible and whether it was picked. Only the picked cell keeps its bets, which a page charts; the other cells are scores alone, so a killed idea's best cell is never charted, since choosing it after the fact biases what its series suggests.

A grid that already has a selection file is replayed, not refused, when `--store` is given: `odds_analytics.cell_selection.check_recorded` requires the grid file's hash to be the one the selection records and the replay to pick the cell the file records, and the command exits 1 with nothing stored otherwise. The file is left alone. This stores the results of a selection made before runs were stored.

## Output

The command prints one table: each cell's number, the parameters that vary across the grid (the title names the fixed ones), bets, events, each block's bets and mean EV, the mean EV, the lower bound, the power-devig mean EV when reported, the bets by close source, and whether it is eligible, the picked row marked (`odds_cli.commands.candidates._selection_table`).

With an eligible cell, `odds_analytics.cell_selection.write_selection` writes `candidates/selections/<issue>-<market>-v<version>.yaml`, an `odds_analytics.holdout.Selection` of the issue, market, version, the grid file's sha256 and the picked cell, which `odds_analytics.holdout.load_plan` loads, and the command prints the next step: commit it in its own commit and run the holdout. It refuses to replace an existing file. Without one it prints that the idea is killed on development data and writes nothing; the exit code is 0 either way.

`--json` writes `odds_cli.commands.candidates._selection_json`: the grid's identity, sha256 and selection rule, the blocks with their segments, whether the power-devig score is reported, the picked cell's index (0-based, or `null`) and each cell's score with every bet it placed, labelled with its block, in the per-bet form of [the backtest's JSON](candidate-backtest.md#json-output).
