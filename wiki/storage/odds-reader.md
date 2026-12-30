---
type: reference
title: OddsReader
description: Every OddsReader query and its time-window semantics.
sources:
  - odds_lambda.storage.readers.OddsReader
  - odds_lambda.storage.readers.OddsReader.count_events_by_status
  - odds_lambda.storage.readers.OddsReader.estimate_row_count
  - odds_lambda.storage.readers.OddsReader.get_games_by_date
  - odds_lambda.storage.readers.OddsReader.get_events_by_date_range
  - odds_lambda.storage.readers.OddsReader.get_snapshot_coverage
status: stable
---

# OddsReader

`odds_lambda.storage.readers.OddsReader` is the read side for events, snapshots and the operational logs: one class of async methods, built on an `AsyncSession`. It reads no prices; price rows are read through `odds_core.quotes.quotes` ([Reading quotes](price-tables.md#reading-prices)). Module map and commit rules are on [Storage layer](storage-layer.md).

## Methods

**Snapshot and event accessors**: `odds_lambda.storage.readers.OddsReader.get_snapshot_count_for_event` (counts distinct snapshot times per event, since a fetch stores one snapshot per market at one time), `odds_lambda.storage.readers.OddsReader.get_snapshots_for_event`, `odds_lambda.storage.readers.OddsReader.get_events_by_date_range` (optional `min_snapshots`, counted in distinct snapshot times; ordered by `commence_time`, then the integer event id, so events with the same kick-off have a fixed order that does not depend on the query plan), `odds_lambda.storage.readers.OddsReader.get_events_by_team`, `odds_lambda.storage.readers.OddsReader.get_event_by_id`. Each takes the event's integer id.

**Operational**: `odds_lambda.storage.readers.OddsReader.get_fetch_logs`, `odds_lambda.storage.readers.OddsReader.get_data_quality_logs`, `odds_lambda.storage.readers.OddsReader.count_events_by_status`, `odds_lambda.storage.readers.OddsReader.estimate_row_count`, `odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key`, `odds_lambda.storage.readers.OddsReader.get_quota_burn`, `odds_lambda.storage.readers.OddsReader.get_games_by_date`.

**Coverage**: `odds_lambda.storage.readers.OddsReader.get_snapshot_coverage(sport_key)`, a sport's events per season and the distinct events each source has a snapshot of in each tier (tiered by `odds_lambda.tier_utils.tiers_by_event`), read by `odds status coverage` ([odds status](../operations/health-monitor.md#odds-status)).

## Other behaviour

- `odds_lambda.storage.readers.OddsReader.count_events_by_status()` returns the exact number of events in each status that has any. `odds_lambda.storage.readers.OddsReader.estimate_row_count(model)` returns the planner's estimate of a table's rows (`pg_class.reltuples`) without reading the table: it lags until the next autovacuum or `ANALYZE`, and is None when neither has run. Counting the rows of `prices` instead reads the whole table (12 minutes on average in production, #1077). `odds status show` prints both ([odds status](../operations/health-monitor.md#odds-status)).
- `odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key` returns the newest remaining and used quota per Odds API key, with the plan size and remaining fraction they give, ignoring rows over 31 days old or without a used count; `odds status` and the [health monitor](../operations/health-monitor.md) read it. `odds_lambda.storage.readers.OddsReader.get_fetch_logs` skips null quotas only with `with_quota=True` ([Odds API quota](../collection/odds-api-quota.md#where-quota-is-recorded-alerted-and-checked)).
- `odds_lambda.storage.readers.OddsReader.get_games_by_date(target_date, sport_key, status=FINAL)` returns one league's events that commence on a calendar day in the league's timezone (`odds_core.sports.game_day_window`); `validate daily` reads it with every status ([Coverage and completeness checks](coverage-checks.md#tiercoveragevalidator)).

## Naming

- The sibling readers `odds_lambda.storage.injury_reader.InjuryReader` and `odds_lambda.storage.game_log_reader.GameLogReader` take the same integer event id.
- "Snapshot" means an `odds_core.models.OddsSnapshot` ([columns and indexes](odds-tables.md#odds_snapshots)) row in every method, and something else again in the Polymarket tables.

## Related

- [Storage layer](storage-layer.md)
- [How odds are stored](odds-storage-model.md)
- [Event matching across sources](event-matching.md)
- [Training targets](../modelling/clv-target.md) and [Replay backtest](../evaluation/candidate-backtest.md) consume these queries
