---
type: reference
title: Replication report
description: What odds candidates replicate replays (a registered candidate on the development blocks its cell selection never saw), which leagues and days each replication block holds, how each block is scored and what the report may affect.
sources:
  - odds_analytics.replication
  - odds_cli.commands.candidates.replicate_command
  - odds_cli.commands.candidates._replication_table
  - odds_cli.commands.candidates._replication_json
mentions:
  - odds_analytics.candidate_backtest.collect
  - odds_analytics.cell_selection.bootstrap_interval
  - odds_analytics.cell_selection.DEVELOPMENT_BLOCKS
status: stable
---

# Replication report

`odds candidates replicate <name-or-path>...` replays [rule candidates](../foundations/glossary.md#rule-candidate) on [development data](../foundations/glossary.md#development-data) outside the blocks their [cell selection](cell-selection.md) replayed, and prints how each block scores. The report is for information only: no checkpoint, gate or verdict reads it, so it never kills or promotes a candidate ([#972](https://github.com/Acusick1/odds/issues/972)).

## Command

`odds_cli.commands.candidates.replicate_command` resolves each argument as [`odds candidates backtest`](candidate-backtest.md#command) does, a registered candidate's name or a candidate file's path, opens one database session in a read-only transaction and calls `odds_analytics.replication.replicate` for each candidate in turn. `--json <path>` also writes, per candidate, its identity, the blocks, each block's score, the pooled score and every placed bet labelled with its block (`odds_cli.commands.candidates._replication_json`, each bet in the per-bet form of [the backtest's JSON](candidate-backtest.md#json-output)). An unknown candidate, an agent candidate or a rule that does not resolve prints the error and exits 1.

## Blocks

`odds_analytics.replication.REPLICATION_BLOCKS` holds the blocks, every one outside the [cell selection's blocks](cell-selection.md#replay) (`odds_analytics.cell_selection.DEVELOPMENT_BLOCKS`) and the [sealed holdout](candidate-backtest.md#sealed-holdout):

| Block | Days, inclusive | Leagues |
|---|---|---|
| EPL 2021-22 | 2021-08-01 to 2022-07-31 | EPL |
| five leagues 2021-22 | 2021-08-01 to 2022-07-31 | `odds_analytics.holdout.FIVE_LEAGUES` |
| five leagues 2022-24 | 2022-08-01 to 2024-07-31 | `odds_analytics.holdout.FIVE_LEAGUES` |
| twelve leagues 2021-23 | 2021-08-01 to 2023-07-31 | `odds_core.close.BACKFILL_FOOTBALL_LEAGUES` less `odds_analytics.replication.CLOSE_CHECK_FAILED` and `odds_analytics.replication.CLOSE_CHECK_UNTESTABLE` |
| Greek Super League 2021-23, close untested | 2021-08-01 to 2023-07-31 | `odds_analytics.replication.CLOSE_CHECK_UNTESTABLE` |
| twelve leagues 2023-25 | 2023-08-01 to 2025-07-31 | `odds_core.close.BACKFILL_FOOTBALL_LEAGUES` |

`odds_analytics.replication.CLOSE_CHECK_FAILED` holds the 2. Bundesliga, Serie B and Ligue 2, the leagues whose 2021-23 substitute close failed the [substitute-close history check](substitute-close-history-check.md) ([#969](https://github.com/Acusick1/odds/issues/969)), so their 2021-23 data is left out. `odds_analytics.replication.CLOSE_CHECK_UNTESTABLE` holds the Greek Super League, whose 2021-23 substitute close the check could not test, so its 2021-23 data is a block of its own, kept apart from the closes the check passed. FDUK's Betfair close starts in 2024-25, so a bet before then has a close only from the Odds API substitute ([replay close](candidate-backtest.md#replay)).

## Replay and score

`odds_analytics.replication.replicate` replays each block with `odds_analytics.candidate_backtest.collect`, the [backtest's replay](candidate-backtest.md#replay), so the seal applies. The draft of a block (`odds_analytics.replication.block_draft`) is the candidate with the block's leagues added after its own, and only the block's leagues are replayed, on the block's days. A rule that reads the kick-offs of every league it bets in, such as the crowded-gap rule's concurrent kick-offs ([game context](candidate-rules.md#game-context)), so counts the candidate's own leagues with the block's.

`odds_analytics.replication.score` scores each block, and every block's bets pooled (`odds_analytics.replication.POOLED`), over the bets with a close: the bets placed, the bets with a close and their distinct events, the mean EV and its 90% event-clustered interval from `odds_analytics.cell_selection.bootstrap_interval`, the interval the cell selection's lower bound comes from, and the bets counted by the source of their close.

## Output

`odds_cli.commands.candidates._replication_table` prints one table per candidate: a row per block and a bold row for the blocks pooled, each with the bets placed, the bets with a close, events, mean EV, the 90% interval and the close sources.
