---
type: reference
title: Odds API ingestion service
description: OddsIngestionService steps and callbacks, the fetch_logs table, and odds fetch current / odds discover upcoming.
sources:
  - odds_lambda.ingestion.OddsIngestionService
  - odds_lambda.ingestion.OddsIngestionCallbacks
  - odds_lambda.ingestion.SportIngestionResult
  - odds_lambda.odds_api_events.resolve_odds_api_event
  - odds_lambda.storage.shaped_snapshots.store_payload
  - odds_lambda.storage.writers.OddsWriter.store_envelope
  - odds_lambda.storage.writers.OddsWriter.log_fetch
  - odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key
  - odds_core.models.FetchLog
  - odds_cli.commands.fetch._fetch_current
  - odds_cli.commands.discover.upcoming
status: stable
---

# Odds API ingestion service

`odds_lambda.ingestion.OddsIngestionService` is the single path from [the Odds API client](odds-api-client.md) to the database; its `odds_lambda.ingestion.OddsIngestionService.ingest_sport` takes the `regions`, `markets` and `keep` arguments the [crowded kick-offs](oddsportal-collector.md#crowded-kick-offs) use. It has three callers: the crowded kick-offs (`odds_lambda.crowded_kickoffs.serve_crowded_kickoffs`), the fetch-odds job ([fetch-odds-job](fetch-odds-job.md)) and `odds fetch current` (`odds_cli.commands.fetch._fetch_current`), which passes `odds_lambda.ingestion.OddsIngestionCallbacks` to show progress and print each event that fails.

## Steps per sport

`odds_lambda.ingestion.OddsIngestionService.ingest_sport`:

1. `client.get_odds(...)` with regions and markets from `odds_core.config.DataCollectionConfig.regions` and `odds_core.config.DataCollectionConfig.markets`, and the league's books from `odds_core.config.DataCollectionConfig.bookmakers_for` ([sport-and-market-keys](sport-and-market-keys.md#odds-api-scope)). The keyword arguments `regions` and `markets` replace those defaults; a `regions` argument requests every book of those regions (an empty `bookmakers` list) instead of the league's books, as the [crowded kick-offs](../collection/oddsportal-collector.md#crowded-kick-offs) do.
   - The keyword argument `keep`, a predicate on `odds_core.api_models.ApiEvent`, limits the games that steps 2 and 3 resolve and store to those it accepts; the other listed games are neither resolved nor counted in `odds_lambda.ingestion.SportIngestionResult.total_events`.
2. For each listed game (an `odds_core.api_models.ApiEvent`), in its own session and commit: `odds_lambda.odds_api_events.resolve_odds_api_event` resolves the game to its stored event through the [event resolver](../storage/event-resolver.md), recording the game's id as the event's `odds_api` external id and offering the listed kick-off to the [kick-off authority](../storage/kickoff-authority.md) (an event another source stored is matched by teams and start, and an MLB game by its `gamePk`; [Odds API events](../storage/event-matching.md#odds-api-events)). Then `odds_lambda.storage.writers.OddsWriter.store_envelope` ([odds-writer](../storage/odds-writer.md)) stores the envelope under the stored event's integer id with the shape source `odds_api`, time basis `observed` and the run's payload (`odds_lambda.storage.shaped_snapshots.store_payload` archives the run's envelopes, `raw_events_data`, as one `odds_core.models.SnapshotPayload` in the transaction of the first event that stores a snapshot, so a run that stores none writes none): one `odds_core.models.OddsSnapshot` per market (`1x2`, `spreads`, `totals`; [columns and constraints](../storage/odds-tables.md#odds_snapshots)) with its `prices` rows ([price tables](../storage/price-tables.md#writing-price-rows)). Tiers are not stored; they are derived from the snapshot's time and source ([fetch-tier](../storage/fetch-tier.md)). A game the MLB schedule lacks, or one of another league listed under way (at or before the fetch time) that matches no event, is not a failure: it is logged as `odds_api_game_dropped`, collected in `odds_lambda.ingestion.SportIngestionResult.dropped_games`, which the fetch-odds job reports through `odds_lambda.live_events.alert_dropped_games` (`games_dropped:<job>`, `stored="odds"` by default; games under way excepted), and `odds_core.models.FetchLog.success` stays true.
3. Validation runs once per envelope, inside `odds_lambda.storage.writers.OddsWriter.store_envelope` when `data_quality.enable_validation` (or the `validate` argument) is set; warnings become `odds_core.models.DataQualityLog` rows ([odds-validator](../storage/odds-validator.md)).
4. One `odds_core.models.FetchLog` row via `odds_lambda.storage.writers.OddsWriter.log_fetch`, then a `odds_lambda.ingestion.SportIngestionResult` ([fetch logs](#fetch-logs)).

`odds_lambda.ingestion.OddsIngestionService.ingest_sports` loops leagues sequentially. `odds_lambda.ingestion.OddsIngestionCallbacks` (`on_fetch_complete`, `on_event_processed`, `on_event_failed`) let callers instrument without subclassing, each passing the game's Odds API id; the CLI uses them for progress output. Per-event failures are collected into `odds_lambda.ingestion.SportIngestionResult.failures`, not raised; the job logs them and raises only if the whole fetch fails.

## What the CLI does instead

`odds fetch current` is only the service call and a summary. `--sport` is required because the call spends that league's key (NBA's is `ODDS_API_KEYS` index 1; [keys](odds-api-client.md#retry-and-keys)), and there is no event sync, scheduling or alert. It exits 1 on any exception.

## Fetch logs

`odds_core.models.FetchLog` (`fetch_logs`) is one row per fetch operation: `fetch_time` (indexed, UTC), `sport_key`, `events_count`, `bookmakers_count`, `success`, `error_message`, `api_quota_remaining`, `api_quota_used` (credits spent since the key's last quota reset, from `x-requests-used`), `response_time_ms`.

**Writers.**
- `odds_lambda.ingestion.OddsIngestionService.ingest_sport` adds one row per league after the events are processed. `success` is true when no event failed ingest, and `error_message` then joins each failed game's Odds API id (`odds_lambda.ingestion.EventIngestionFailure.odds_api_id`) and error with `; `. `events_count` counts every game the response listed, kept or not, while `odds_lambda.ingestion.SportIngestionResult.total_events` counts only the kept ones. Quota and response time come from the API response, and `bookmakers_count` is the number of distinct book keys in the response.
- The snapshots and price rows it stores carry the soccer three-way market as `1x2` and pipeline book keys, both rewritten when the client returns the response ([sport-and-market-keys](sport-and-market-keys.md#market-key-dialects)).
- `odds_lambda.storage.writers.OddsWriter.log_fetch` runs only after `odds_lambda.data_fetcher.TheOddsAPIClient.get_odds` returns, so an API error, or its `ValueError` for regions requested without books that share book keys, leaves no row. Outages are alerted by the job's own critical alert and the per-source [stale-data check](../operations/health-monitor.md#stale-data-check), not from this table.
- `fetch-betfair-exchange` adds a league-level row when snapshots were stored or events seen: `success = snapshots_stored > 0`, `bookmakers_count=1`, no quota ([betfair-exchange](betfair-exchange.md)). These rows mix into every reader below; see [odds-api-quota](odds-api-quota.md#where-the-views-disagree).
- `fetch-polymarket-odds` adds a league-level row per run that saw events, with `success` true when a snapshot was stored, `bookmakers_count=1` and no quota ([polymarket-odds-snapshots](polymarket-odds-snapshots.md#the-fetch-polymarket-odds-job)). Scores, events and OddsPortal jobs write nothing here.

**Readers.**
- `odds status show` takes the latest row; `odds status quota` the latest 10 ([odds status](../operations/health-monitor.md#odds-status)).
- `odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key`: the newest `api_quota_remaining` and `api_quota_used` (both non-null) of each Odds API key, ignoring rows over 31 days old.
- `odds_lambda.health_monitor.HealthMonitor.check_api_quota` reads the quota ([health-monitor](../operations/health-monitor.md)).

## Manual event discovery

`odds discover upcoming --sport` (`odds_cli.commands.discover.upcoming`) runs the same free `/events` sync as the job's first step for the given league without fetching odds; it costs 0 quota units.

## Related

- [Odds API client and per-league keys](odds-api-client.md)
- [Odds API quota accounting](odds-api-quota.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
