---
type: reference
title: Storage layer
description: The odds_lambda.storage module map, the commit and flush contract, and the upsert/insert/store verbs.
sources:
  - odds_lambda.storage
  - odds_lambda.storage.event_merge.EventMerger
  - odds_lambda.storage.readers.OddsReader
  - odds_lambda.storage.validators.OddsValidator
  - odds_lambda.storage.tier_validator.TierCoverageValidator
  - odds_lambda.storage.injury_writer.InjuryWriter
  - odds_lambda.storage.mlb_pitcher_writer.MlbPitcherWriter
  - odds_lambda.storage.injury_writer.InjuryWriter.upsert_injury_reports
  - odds_lambda.storage.mlb_pitcher_writer.MlbPitcherWriter.insert_snapshots
  - odds_lambda.ingestion.OddsIngestionService.ingest_sport
status: stable
---

# Storage layer

`packages/odds-lambda/odds_lambda/storage/` holds every DB access class for the pipeline. `__init__.py` is empty, so no contract is written down in the package; this page is the contract. Each module takes an `AsyncSession` in its constructor and issues SQLAlchemy statements against models from `odds-core`.

## Modules

| Module | Class | Notes |
|---|---|---|
| `odds_lambda.storage.writers` / `odds_lambda.storage.readers` | [`odds_lambda.storage.writers.OddsWriter`](odds-writer.md) / [`odds_lambda.storage.readers.OddsReader`](odds-reader.md) | Event status and scores, envelopes stored as snapshots (one per market, counted as distinct snapshot times by the reader) with their source, market, time basis and price rows (reporting whether each was inserted), fetch logs, including their API quota, and data-quality logs; the reader reads events (by date range or a league's local day, league, status and minimum snapshot count), their snapshots, and logs (the newest recorded quota and plan size of each Odds API key, and its burn projection, among them), the number of events in each status, an estimate of a table's rows, and the events each of a sport's sources covers per season and tier, and no prices |
| `odds_lambda.storage.event_unmatched` | functions | [Event resolver](event-resolver.md#no-game-in-the-schedule): marks an MLB event with no game UNMATCHED with an acknowledgement, clears both when it gets a `gamePk`, and reads the events' acknowledged reasons; flushes (clearing does not) |
| `odds_lambda.storage.game_pks` | functions | Reads the MLB `gamePk`s events hold as `mlb_stats_api` external ids, and the events holding given `gamePk`s; read-only |
| `odds_lambda.storage.event_resolver` | functions | [Event resolver](event-resolver.md): finds or creates the event of a game of its league's canonical teams (a league's own aliases read first) (or, for `odds_lambda.storage.event_resolver.attach_listing` and its wrapper `odds_lambda.storage.event_resolver.attach_event`, only attaches to an existing one, optionally by listed start alone, reporting a refused id) under an advisory lock taken in key order (`odds_lambda.storage.event_resolver.lock_game` takes the same lock for code that changes a stored event's identity outside the resolver; ±2 h live window, ±24 h historical, where `odds_lambda.storage.event_resolver.AmbiguousHistoricalMatch` refuses several candidates and none within ±2 h), and records its external ids, the `gamePk` through `odds_lambda.storage.event_resolver.record_game_pk`, which the gamePk backfill also calls; flushes. The live jobs call it through `odds_lambda.live_events`, the ESPN football schedule directly (`odds_lambda.espn_football_schedule.sync_games`, which for a postponed or cancelled game only attaches through `odds_lambda.storage.event_resolver.attach_event`), and the Odds API writers (ingestion, event sync, `odds discover games`, the backfill) through `odds_lambda.odds_api_events`, whose live writers drop a game listed under way that matches no event, except for MLB |
| `odds_lambda.storage.event_kickoff` | functions | [Kick-off authority](kickoff-authority.md): the one function that moves `commence_time`, for the sources in the league's authority order (a backfill-only football league ranks the Odds API, then football-data.co.uk), against a clock the caller passes; does not flush |
| `odds_lambda.storage.shaped_snapshots` | functions | [Writing price rows](price-tables.md#writing-price-rows): stores an envelope as snapshots, its team names read in the event's league, with their source, market, time basis and prices, pulled ones quarantined (one snapshot per market), logging what no row could take with the snapshot time, and a fetch's payload (removing one whose snapshots were all skipped); flushes |
| `odds_lambda.storage.snapshot_store` | functions | [Storing a snapshot under its key](price-tables.md#storing-a-snapshot-under-its-key): inserts a snapshot and its prices, its pulled and corrupt ones to `quarantined_prices` (`odds_lambda.storage.snapshot_store.quarantine`), or keeps the stored one; flushes in a savepoint |
| `odds_lambda.storage.retail_outliers` | `odds_lambda.storage.retail_outliers.long_retail_outliers` | [Quarantined prices](price-tables.md#quarantined-prices): finds the indexes of a snapshot's corrupt long UK retail prices |
| `odds_lambda.storage.data_quality` | `odds_lambda.storage.data_quality.record_issue` | Logs a warning and adds the matching `data_quality_logs` row for an event's integer id, without flushing; used by the resolver, `odds_lambda.storage.snapshot_store`, `odds_lambda.storage.shaped_snapshots` and the merger |
| `odds_lambda.storage.validators` | `odds_lambda.storage.validators.OddsValidator` | [Odds validation](odds-validator.md) (one envelope per call; each decimal price must pass `odds_core.odds_math.is_valid_decimal_price`, with no upper bound; zero-margin books skip the vig floor) |
| `odds_lambda.storage.tier_validator` | `odds_lambda.storage.tier_validator.TierCoverageValidator` | [Coverage and completeness checks](coverage-checks.md#tiercoveragevalidator) (tiers from each snapshot's time basis, market and time, `odds_lambda.storage.tier_validator.covered_tiers` over `odds_lambda.tier_utils.snapshot_tiers`, which holds the OddsPortal and `close` rules; per league and local day, discovery matching by `odds_api` external id for days that began 1 to 3 days ago) |
| `espn_*`, `fpl_availability_*` | per-source pairs | [EPL context](../collection/epl-context-data.md) |
| `mlb_pitcher_*` | `odds_lambda.storage.mlb_pitcher_writer.MlbPitcherWriter` | [MLB pitchers](../collection/mlb-probable-pitchers.md) |
| `injury_*` | `odds_lambda.storage.injury_writer.InjuryWriter` (teams normalised by `odds_core.team.normalize_team_name`, matched to NBA events by `odds_lambda.storage.nba_event_match.match_nba_event`, as game logs are) | [Injuries](../collection/nba-injuries-and-stats.md) |
| `game_log_*`, `pbpstats_*` | per-source pairs | [NBA stats](../collection/nba-injuries-and-stats.md) |

## Commit contract

- `odds_lambda.storage.writers.OddsWriter` never calls `commit()`. It only adds, deletes or executes statements, except that `odds_lambda.storage.writers.OddsWriter.store_envelope` flushes each inserted snapshot, inside a savepoint, so its price rows can carry its id ([OddsWriter](odds-writer.md#store_envelope)). `odds_lambda.storage.event_merge.EventMerger` also leaves the commit to its caller for its foreign-key `UPDATE`s and its deletes (duplicate events, and a duplicate's candidate decisions of a candidate version the kept event also holds decisions of, with their bets), flushing only after deleting a duplicate's clashing external ids and acknowledgements; it reads external ids to pick the event a twin group keeps (`odds_lambda.storage.event_merge.kept_event`), and it re-points every reference to `events.id`, external ids and acknowledgements included, and the event ids a candidate decision recorded; the caller commits, as `odds_lambda.ingestion.OddsIngestionService.ingest_sport` does, once per game it keeps.
- Every per-source writer except `odds_lambda.storage.writers.OddsWriter` flushes after its bulk upsert (for example `odds_lambda.storage.injury_writer.InjuryWriter.upsert_injury_reports`, which matches events through the shared team normalizer and returns the unmatched pairs) but still does not commit.
- Each unit of work gets its own session, never one shared across tasks ([Databases and environments](../foundations/databases-and-environments.md)).

## Verb conventions

- `upsert_*`: Postgres `ON CONFLICT DO UPDATE`, usually with a dynamically built `set_` excluding the key columns. Each per-source writer has its own copy of this loop. Events are not upserted: the [event resolver](event-resolver.md) finds or creates them.
- `insert_*` / `bulk_insert_*`: `ON CONFLICT DO NOTHING` (`odds_lambda.storage.mlb_pitcher_writer.MlbPitcherWriter.insert_snapshots`).
- `store_*`: plain `session.add()`.
- The rule is not enforced anywhere; check the method body before relying on conflict behaviour.

## Related

- [Odds API ingestion service](../collection/odds-ingestion-service.md), the main caller of the writers
- [OddsWriter](odds-writer.md)
- [OddsReader](odds-reader.md)
- [Code conventions](../foundations/code-conventions.md)
