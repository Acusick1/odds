---
type: howto
title: Take an idea to a verdict
description: The steps from a candidate idea issue through a development backtest, the cell selection, the one-shot sealed-holdout run, registration, the forward test and its checkpoints and the parity check, to promoting or killing the candidate.
sources:
  - odds_cli.commands.candidates
  - odds_analytics.holdout
  - odds_analytics.holdout_run
  - odds_analytics.cell_selection.select_cell
  - odds_cli.commands.candidates.store_holdout
  - scripts.check_candidate_versions.check
status: stable
---

# Take an idea to a verdict

What a [candidate](../foundations/glossary.md#candidate) is and when it is promoted or killed is on [Goal and strategy](../foundations/goal-and-strategy.md#how-a-candidate-is-judged). This page is the order of work for a rule candidate; an agent candidate has no backtest step.

1. **Open an idea issue** labelled `candidate`.
   - State the rule, the reason it might earn EV and the pre-registered grid: the parameter values, the data range and how a cell is selected. Fix these before any backtest runs, as [#626](https://github.com/Acusick1/odds/issues/626) does.
   - A rule that is not in `odds_lambda.candidate_rules.registry.RULES` needs a module of its own first, with its function, params model and spec, and a registry entry ([rule interface](candidate-rules.md#rule-interface)). Its spec declares the sharp inputs, extra markets and [game context](candidate-rules.md#game-context) it reads and the basis of its [estimates](candidate-rules.md#estimates); the [round-1 football rules](candidate-rules.md#the-football-rules-of-round-1) and the [round-2 price-only rules](candidate-rules.md#the-price-only-rules-of-round-2) are examples. A [model rule](candidate-rules.md#model-rules) can only be backtested, because the live runner does not run one.
2. **Backtest a draft on development data.**
   - Write a draft file outside `candidates/` with every required field of `odds_core.candidates.RuleCandidate` except its hash ([file format](candidate-registry.md#file-format)): its `books` ([book set](candidate-rules.md#book-set)), its `leagues` (several pool their bets into one verdict), a market that has a close in `odds_core.close.CLOSES` for each league (MLB `totals` has none) if it is to get an EV verdict, and params with `minutes_before_kickoff` and `max_input_age_minutes` (10 for a version to register; a draft may widen it to reach older snapshots, [rule interface](candidate-rules.md#rule-interface)).
   - For example:

     ```yaml
     name: back-longest
     description: Back the longest retail price when it beats the exchange fair price by 2%.
     kind: rule
     market: 1x2
     books: uk_retail
     leagues: [soccer_epl, soccer_italy_serie_a]
     version: 1
     issue: 626
     start_date: 2026-11-01
     status: active
     rule: exchange_gap
     params:
       threshold: 0.02
       minutes_before_kickoff: [60]
       max_input_age_minutes: 10
     ```

   - Run `uv run odds candidates backtest <path> --from 2024-08-01 --to 2026-07-31`, with `--json <file>` to keep the result, its summary carrying the draft's registry status ([replay backtest](candidate-backtest.md)).
   - Read the [coverage](candidate-backtest.md#coverage) first: decisions with every input the rule needs, bets with a close by close source (`odds_api` is the substitute close), and the share of decisions that quoted each book of the set. Snapshots that carry retail and exchange prices together start with live OddsPortal collection in March 2026. Then read k (the versions in the draft's [family](../foundations/glossary.md#family) that have decided, plus this draft) and the checkpoint and overall estimates, whose promote interval widens as k grows ([scoring](candidate-backtest.md#scoring)).
   - Development data can kill an idea and never promotes one: the output says `meets_promote_bar`, not `promote`, and the range has been examined many times.
   - Add `--store` to keep the run in the database, where the [candidate page](../operations/odds-web.md#candidate-page) shows it ([stored runs](candidate-backtest.md#stored-runs)). Run it on the production host, whose database the web UI reads; the command stores through a second connection after the replay, so a failed store prints the replay and exits 1.
3. **Run the sealed holdout once.** Development screening ends with one selected cell, chosen by the rule fixed in step 1; only that cell runs on the sealed holdout, each pre-registered league's sealed window (`odds_analytics.holdout.holdout_windows`) ([sealed holdout](candidate-backtest.md#sealed-holdout)).
   - Before the Odds API backfill reaches the database, commit `candidates/preregistrations/<issue>-<market>-v<version>.yaml` in one commit: the issue, name, version, rule, market, league set, the full grid (or listed cells, when parameters vary together) and the selection rule's link, with no cell.
   - After screening, run `uv run odds candidates select candidates/preregistrations/<issue>-<market>-v<version>.yaml --json <file>`. It replays every cell on the development blocks of the rule the grid file links to and picks one by that rule ([cell selection](cell-selection.md#rules)). With an eligible cell it writes `candidates/selections/<issue>-<market>-v<version>.yaml`, the grid file's sha256 and the picked cell; commit it alone, in one commit. With none, the idea is killed on development data: record the table on the idea issue, and it gets no sealed-holdout run. Add `--store` to keep every cell's score in the database, which the [Killed list](../operations/odds-web.md#killed-ideas) shows ([storing the grid](cell-selection.md#storing-the-grid)).
   - Run `uv run odds candidates holdout candidates/selections/<issue>-<market>-v<version>.yaml` from a clean checkout. It reserves the version in the holdout ledger (`odds_analytics.holdout.HOLDOUT_LEDGER`), replays one pooled draft over the pre-registered leagues that have a sealed window, each on its own, and prints the gate; commit the ledger.
   - Run `uv run odds candidates store-holdout candidates/selections/<issue>-<market>-v<version>.yaml` after the ledger row is committed to store the sealed-holdout run in the database. It replays the windows the ledger's row records again and stores the run only if it reproduces the ledger's result ([replaying a spent holdout](candidate-backtest.md#replaying-a-spent-holdout)).
   - The [gate](candidate-backtest.md#sealed-holdout) passes at mean EV above 0 and not killed; under 30 bets, not killed alone passes, and the result is flagged on the idea issue. A second run of the idea and version is refused, and a failure after the reservation, a crash or power loss included, spends the run.
   - An idea that fails the gate is not registered. An idea with no sealed-holdout data (EPL-only: EPL has no sealed window, [ADR-0024](../../docs/adr/0024-epl-2022-24-is-development-data.md)) goes straight to the forward test; a file that lists EPL with other leagues runs on the others and its result row records EPL as without a window.
4. **Register it** with a pull request that adds `candidates/<name>.yaml`.
   - Take the hash from `uv run odds candidates rule-hash <rule>`, list the leagues it runs in (each needs a close for its market in `odds_core.close.CLOSES`, and live collection to bet at all: a backfill-only football league has no live retail prices until [#959](https://github.com/Acusick1/odds/issues/959)), and set `kind: rule`, `version: 1`, the issue, a `start_date` and `status: active` ([file format](candidate-registry.md#file-format)).
   - `uv run odds candidates list` validates the file, and the `candidate-versions` hook checks that a later change carries a new version once the start date has arrived, and that a name's rule and market never change (another rule or market is a new name) ([version check](candidate-registry.md#version-check)). Any code edit in a module the rule imports shows up in the file as a new hash, so it needs a new version, unless the edit leaves every bet the same (step 8); so does adding or dropping a league.
5. **Deploy.** The [run-candidates job](run-candidates-job.md) places the candidate's bets from its start date and records every decision, and the [fetch-oddsportal job](../collection/fetch-oddsportal-job.md#input-points) scrapes each of its leagues before every decision time and lookback point. Nothing else is needed.
6. **Read the report on the production host.** `odds copy from-prod` copies no bets or decisions, so a local database cannot show them ([report](candidate-registry.md#odds-candidates-report)).
   - `ssh` to the production host, `cd ~/odds`, then run `uv run odds candidates report`, or open the candidate's page in the [web UI](../operations/odds-web.md#candidate-page), which reads the same report.
   - The verdict is read only at 100, 200, … bets with a close. Below 100 it is `not_yet`; do not act on a running mean.
   - The delayed-fill table below it shows what the same bets score at their book's price 5 and 10 minutes after placement, and how many the book did not offer then ([delayed fill](candidate-registry.md#odds-candidates-report)). It never changes the verdict, but a bet placed by hand gets the price on offer when it is placed.
   - `uv run odds candidates replicate <name>` replays the candidate on development data its cell selection never saw and scores each block ([replication report](replication-report.md)). It is for information and never changes the verdict.
7. **Run the parity check on the production host**: `ssh` to it, `cd ~/odds`, then `uv run odds candidates parity <name>` ([parity check](candidate-parity.md)).
   - It replays each decision from the snapshots it recorded. A mismatch means the rule or state code does not reproduce the live bets, which is a bug to fix before trusting either result; it exits 1.
   - A data difference (the database now yields other bets than the recorded inputs did) is informational: the backtest, which loads from the database, would not reproduce that decision.
   - "No decisions to check" means the candidate has not decided yet.
8. **Rehash after a code change that leaves its bets alone.** When a pull request edits a module the rule imports, `odds candidates list` fails on the stale hash. If the change should leave every bet the same, commit it, then run on the production host from the branch's checkout `uv run odds candidates rehash <rule> --database-url "$WEB_DATABASE_URL" --from 2015-08-01 --to <yesterday> --evidence <PR link>` ([rehash ledger](candidate-registry.md#rehash-ledger)).
   - It replays every candidate of the rule under the base revision's code and the branch's on one read-only snapshot of production, and checks parity.
   - It writes the new hashes and the ledger row only if the candidates record the base's hash, the replays are byte-identical with decisions and bets, and parity holds. Commit both; the `candidate-versions` hook accepts the hash change at the same version.
   - If it refuses, the change alters bets: give each candidate a new version instead.
9. **Promote or kill** by changing the status in a pull request, which needs no version bump.
   - Promote when the report says `promote`, then pass the stake-capacity gate before real money (not yet defined).
   - Kill when it says `kill`, or by choice. Record the result on the idea issue and close it. Never delete the file.
