---
type: reference
title: Health monitor, check-health job and odds status
description: HealthMonitor, the check-health job's checks, heartbeat and job-run purges, its own alert path, and what odds status show, quota, coverage and events print and read.
sources:
  - odds_lambda.health_monitor.HealthMonitor
  - odds_lambda.health_monitor.HealthMonitor.purge_old_heartbeats
  - odds_lambda.health_monitor.HealthMonitor.purge_old_job_runs
  - odds_lambda.health_monitor.HealthMonitor.check_stale_sources
  - odds_lambda.health_monitor.StaleSource
  - odds_lambda.health_monitor.HealthMonitor.check_missing_betfair_closes
  - odds_lambda.health_monitor.MissingBetfairClose
  - odds_core.bet_models.Bet.line
  - odds_core.bet_models.Bet.market
  - odds_core.close.LIVE_CLOSE_WINDOW
  - odds_core.close.live_close_quotes
  - odds_core.close.close_status
  - odds_core.close.CloseKind
  - odds_lambda.health_readers.collection_sources
  - odds_lambda.health_readers.source_freshness
  - odds_lambda.health_readers.Freshness
  - odds_lambda.health_readers.last_heartbeats
  - odds_lambda.health_readers.heartbeat_expectations
  - odds_lambda.oddsportal_leagues.ODDS_CADENCE
  - odds_lambda.oddsportal_leagues.LEAGUE_SPECS
  - odds_lambda.collection_calendar.CollectionSource
  - odds_lambda.collection_calendar.game_calendar
  - odds_lambda.collection_calendar.active_hours_between
  - odds_lambda.collection_calendar.latest_snapshot_time
  - odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats
  - odds_lambda.health_monitor.HealthMonitor.check_api_quota
  - odds_lambda.health_monitor.HealthMonitor.check_event_identity
  - odds_lambda.health_monitor.HealthMonitor.find_mlb_events_without_game_pk
  - odds_lambda.health_monitor.HealthMonitor.check_unsettled_events
  - odds_lambda.storage.unsettled_events.find_unsettled_events
  - odds_lambda.health_monitor.HealthMonitor.check_schedule_chains
  - odds_lambda.health_monitor.HealthMonitor.check_candidate_registry
  - odds_lambda.candidate_registry_checks
  - odds_core.candidate_registry_models.CandidateRegistryCheck
  - odds_lambda.health_monitor.HealthMonitor.check_persistent_unmatched_outcomes
  - odds_lambda.health_monitor.HealthMonitor.check_wal_archiving
  - odds_lambda.health_monitor.PersistentUnmatchedOutcome
  - odds_lambda.health_monitor.UNMATCHED_LOOKBACK
  - odds_lambda.health_readers.DeadChain
  - odds_lambda.health_readers.dead_chains
  - odds_lambda.scheduling.jobs.is_job_enabled
  - odds_lambda.health_readers.SCHEDULE_OVERDUE_GRACE
  - odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_outstanding_job_names
  - odds_lambda.health_monitor.check_system_health
  - odds_lambda.health_monitor.HealthMetrics
  - odds_lambda.health_monitor.STATEMENT_TIMEOUT
  - odds_lambda.health_monitor.HealthStatus
  - odds_lambda.jobs.check_health.main
  - odds_core.alerts.ping_dead_mans_switch
  - odds_core.config.AlertConfig.dead_mans_switch_url
  - odds_core.config.AlertConfig
  - odds_core.config.SchedulerConfig.bootstrap_jobs
  - odds_core.config.BetfairConfig.enabled
  - odds_lambda.scheduling.jobs.resolve_target_sports
  - odds_core.models.FetchLog
  - odds_cli.commands.status
  - odds_cli.commands.status._show_quota
  - odds_cli.commands.status.coverage_table
  - odds_cli.commands.scheduler.health
  - odds_lambda.storage.readers.OddsReader.count_events_by_status
  - odds_lambda.storage.readers.OddsReader.estimate_row_count
  - odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key
  - odds_lambda.storage.readers.OddsReader.get_fetch_logs
  - odds_lambda.storage.readers.OddsReader.get_quota_burn
  - odds_lambda.storage.readers.burn_projection
  - odds_lambda.storage.readers.OddsReader.get_snapshot_coverage
  - odds_lambda.storage.readers.SnapshotCoverage
  - odds_lambda.tier_utils.snapshot_tiers
  - odds_lambda.tier_utils.tiers_by_event
  - odds_core.time.season_start
status: stable
---

# Health monitor, check-health job and odds status

`odds_lambda.jobs.check_health.main` runs `odds_lambda.health_monitor.check_system_health` inside `job_alert_context("check-health")`, pings the external [dead-man's switch](#dead-mans-switch), and then books itself 60 minutes ahead through a raw backend call (no pre-schedule; a failed booking sends a `scheduling_failure:check-health` critical; see [self-scheduling](../scheduling/self-scheduling.md)). It is global and in the default production `odds_core.config.SchedulerConfig.bootstrap_jobs` (the same list that holds the per-league jobs), so it runs on the production host against the production database, where every job's heartbeat lands ([job-deployment-matrix](../scheduling/job-deployment-matrix.md#where-each-job-runs)). `odds_lambda.health_monitor.check_system_health` runs, in order:

1. `odds_lambda.health_monitor.HealthMonitor.check_stale_sources`: per collection source, league and market, active hours without a new snapshot of that market versus a threshold derived from the source's cadence, only while the database has events the source should price. Each stale market sends its own critical `stale_data:<source>:<sport>:<market>` ([Stale-data check](#stale-data-check)). It is followed by the MLB schedule check and by `odds_lambda.health_monitor.HealthMonitor.check_missing_betfair_closes`, one critical `missing_betfair_close` listing football events whose Betfair [close](../foundations/glossary.md#close) was not collected ([Betfair close check](#betfair-close-check)).
2. `odds_lambda.health_monitor.HealthMonitor.check_api_quota`: for each Odds API key, `api_quota_remaining` of the latest `fetch_logs` row of the leagues that spend it (`odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key`; rows over 31 days old or without `api_quota_used` are ignored, so an off-season key raises nothing), as a fraction of the key's plan, `api_quota_used` plus `api_quota_remaining` of that row; below 0.1 alert `quota_critical:key<N>`, below 0.2 `quota_low:key<N>`, N the key's index ([keys](../collection/odds-api-client.md#retry-and-keys)). It is the only quota alert; it fires when the condition starts and reminds every `stale_reminder_minutes` ([odds-api-quota](../collection/odds-api-quota.md)).
3. `odds_lambda.health_monitor.HealthMonitor.check_data_quality`: `error` plus `critical` `odds_core.models.DataQualityLog` rows in 24 h (each query capped at 1000) versus `data_quality_error_threshold` (10). The validator itself only emits `warning` and `error`, so `critical` never occurs ([odds-validator](../storage/odds-validator.md)).
4. `odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats`: compares the newest `heartbeat:<job>` row per key in `odds_lambda.health_readers.heartbeat_expectations` (`odds_lambda.health_readers.last_heartbeats`) to its allowed hours (`odds_lambda.health_readers.heartbeat_late`). The default keys and allowed hours are in [Heartbeats](#heartbeats). A job with no history is not alerted (#384).
5. `odds_lambda.health_monitor.HealthMonitor.check_event_identity`: per league, events stored as twins, pairings of a football league in `odds_lambda.health_monitor.LEAGUE_SPORTS` (the EPL, La Liga, Serie A, Bundesliga and Ligue 1; not the Championship, whose play-off semi-finals repeat league pairings) stored twice in a season, and MLB events (by integer id) over 24 h old holding no `gamePk` (`mlb_stats_api` external id) and no `missing_mlb_game_pk` acknowledgement (`odds_lambda.health_monitor.HealthMonitor.find_mlb_events_without_game_pk`), each its own warning (`duplicate_events:<sport>`, `repeated_games:<sport>`, `missing_game_pk:baseball_mlb`). Nothing is merged; `odds events merge-twins --sport <sport> --apply` clears twins, and `odds events assign-game-pks --apply` the missing `gamePk`s ([Event merge](../storage/event-merge.md#detection)).
6. `odds_lambda.health_monitor.HealthMonitor.check_schedule_chains`: dead self-scheduling chains, each its own critical `dead_schedule_chain:<job>` ([Schedule chain check](#schedule-chain-check)).
7. `odds_lambda.health_monitor.HealthMonitor.check_unsettled_events`: per configured league that the OddsPortal collector settles (`settled_here` in `odds_lambda.oddsportal_leagues.LEAGUE_SPECS`, the six football leagues), and per league in `odds_lambda.health_monitor.SETTLING_JOBS` (MLB and NBA) with one of the jobs that settle it bootstrapped on this host, current-season events still SCHEDULED or LIVE more than 24 h after kick-off (`odds_lambda.storage.unsettled_events.find_unsettled_events`), one warning `unsettled_events:<sport>` naming them, repeated once a day. The season starts on 1 August for football and NBA and on 1 January for MLB (`odds_core.time.season_start`). POSTPONED and CANCELLED events are not pending, so a postponed MLB event waiting on its replay stays quiet, and neither are UNMATCHED ones, the MLB events with no game in MLB's schedule, which no results job can settle ([results](../collection/results-jobs.md), [no game in the schedule](../storage/event-resolver.md#no-game-in-the-schedule)).
8. `odds_lambda.health_monitor.HealthMonitor.check_candidate_registry`: leagues whose latest run-candidates run skipped an invalid candidate or could not read the registry ([Candidate check](#candidate-check)), each a warning naming the league and every skipped candidate with its reason.
9. `odds_lambda.health_monitor.HealthMonitor.check_persistent_unmatched_outcomes`: upcoming events where one source's last two scrapes left the same outcome name unmatched, so that source's prices for it were dropped ([Unmatched-outcome check](#unmatched-outcome-check)), one warning `unmatched_outcomes` listing them.
10. `odds_lambda.health_monitor.HealthMonitor.check_wal_archiving`: production's WAL not reaching the backup repository ([WAL archiving](../foundations/database-backup-job.md#wal-archiving)), critical `wal_archiving`.

Then two retention sweeps run on every health check, the only ones in the system: `odds_lambda.health_monitor.HealthMonitor.purge_old_heartbeats` deletes `heartbeat:%` rows older than `heartbeat_retention_days` (7), and `odds_lambda.health_monitor.HealthMonitor.purge_old_job_runs` deletes [run records](../scheduling/local-scheduler.md#run-records) that started more than `odds_lambda.health_monitor.JOB_RUN_RETENTION` (30 days) ago.

## Dead-man's switch

Every check above runs on the host it watches, so none of them can report that the host or its scheduler has stopped. An external monitor covers that: it expects a ping every hour and alerts by its own channels (email or Discord) when pings stop.

- After a run leaves `job_alert_context("check-health")` without raising, `odds_lambda.jobs.check_health.main` calls `odds_core.alerts.ping_dead_mans_switch`, which sends a GET to `odds_core.config.AlertConfig.dead_mans_switch_url` (`DEAD_MANS_SWITCH_URL`) with a 10 s timeout. A run that found issues still pings, since those reach Discord already and the monitor answers only whether the host is running. A run that raised does not ping.
- It sends nothing when the URL is unset or empty, or under `SCHEDULER_DRY_RUN` (the deploy smoke is not a scheduled run).
- A failed ping (error status, timeout, no connection) is logged as `dead_mans_switch_ping_failed` or `dead_mans_switch_ping_error` and never fails the job; the missed ping is what the monitor alerts on.

The monitor is a [healthchecks.io](https://healthchecks.io/docs/) check (the free tier allows 20) with a period of 1 h and a grace time of 1 h, so a stopped scheduler or host alerts within about 2 h of its last ping. The production host and the [AWS collector](aws-collector.md) each have a check of their own. Production's ping URL goes in the production host's `.env` ([add a setting](../foundations/howto-add-setting.md)); the check's period, grace and notification channels live in the healthchecks.io account, not in the repo.

## Schedule chain check

`odds_lambda.health_monitor.HealthMonitor.check_schedule_chains` catches a self-scheduling job whose chain has ended, before its data goes stale. It reads the schedules and outstanding jobs from the scheduler and passes them to `odds_lambda.health_readers.dead_chains`, the judgement the web UI's [status strip](odds-web.md#status-strip) also uses with its own read-only readers. It runs only when `odds_lambda.health_monitor.check_system_health` is given the local scheduler store (`SCHEDULER_BACKEND=local`); a `odds_lambda.health_monitor.HealthMonitor` built without one skips it. It covers every compound job that `odds_core.config.SchedulerConfig.bootstrap_jobs` expands to (`run-candidates` included), except:

- check-health itself, which is running the check and books its next run when it ends;
- cron jobs, which APScheduler re-fires on its own;
- jobs switched off by a setting, which return before booking a run: those whose `odds_core.job_specs.JobSpec` `enabled` predicate is false (`odds_lambda.scheduling.jobs.is_job_enabled`; the gated jobs are listed in the [registry](../scheduling/job-registry.md#registry));
- jobs with a released, unfinished APScheduler job under their job name, the task id of every booking (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_outstanding_job_names`). A job that books its next run only after its work has no schedule while it runs. A run cannot stay outstanding past its run timeout, so a hung run is cancelled instead of hiding its chain here. A chain that keeps failing is re-booked every 15 minutes and so stays booked; the `job_chain_rebooked:<job>` warning is what shows it ([Alerts](alerts.md#alert-history)).

A covered job is dead when it has no stored schedule, or when its next run is more than `odds_lambda.health_readers.SCHEDULE_OVERDUE_GRACE` (15 min) in the past. Each run of `deploy.sh` restarts the scheduler on the code it just pulled (and then the web UI, once the `odds_web` grants and role check pass), which restarts a dead chain, including after it recreated the Postgres container with the scheduler stopped; its smoke step skips jobs that spend Odds API quota or place bets ([bootstrap](../scheduling/local-scheduler.md#bootstrap-jobs-and-cron-table)).

## Stale-data check

`odds_lambda.health_readers.collection_sources` lists the `odds_lambda.collection_calendar.CollectionSource` each collection job declares at module level: its name, the `source` of its snapshots (`odds_core.vocabulary.Source`), cadence, an `odds_lambda.collection_calendar.SportCollection` per league (its horizon and the markets it writes), and whether it honours the overnight window. `odds_lambda.health_readers.source_freshness` judges each market without alerting, as `odds_lambda.health_readers.Freshness` `fresh`, `stale`, `idle` (no game inside the horizon) or `unknown` (no history); the check alerts on the `stale` ones, and the web UI's [status strip](odds-web.md#status-strip) shows all of them. It covers each source whose job is in `odds_core.config.SchedulerConfig.bootstrap_jobs` (a job that stores no snapshots, such as `run-candidates`, declares no source), each league the job covers (`odds_lambda.scheduling.jobs.resolve_target_sports`), and each market the source declares for that league. A source collected by a service (`odds_lambda.collection_calendar.CollectionSource.is_service`, the OddsPortal collector) is covered for every configured league with no `bootstrap_jobs` entry. A market is stale when all of these hold:

- `odds_lambda.collection_calendar.game_calendar` finds an event of the league inside the source's horizon (leaving out any the caller passes as `excluding`), so international breaks, off-seasons and the days before the first event raise nothing. The football and NBA calendars are SCHEDULED events (for the five leagues other than the EPL, created by the [ESPN football schedule](../collection/espn-football-schedule.md)); the MLB calendar is the games of the latest `odds_core.mlb_data_models.MlbProbablePitchers` fetch (every row of a fetch shares one `fetched_at`, and the scheduled job is the only writer) when that fetch is under 36 h old, with a priced game type, a known start time and a status other than Postponed, Cancelled or If Necessary. So the MLB calendar does not depend on the monitored collectors creating events. A fetch that finds no games writes no rows, so an MLB off-season, like any other, raises nothing; but when SCHEDULED MLB events lie within the next 72 h the job itself fails on the empty fetch ([MLB probable pitchers](../collection/mlb-probable-pitchers.md#flow)), so an in-season empty schedule does not silence the checks unnoticed. A probables job that stops completing shows as a missing `fetch-mlb-probables` heartbeat (30 h) and not as a calendar alert.
- The source has written an `observed` snapshot of the market for the sport before (`odds_lambda.collection_calendar.latest_snapshot_time`), the same no-history rule as heartbeats, so a job that was never enabled, or a market it has not yet written, raises nothing (#384). Backfilled history (time basis `upper_bound` or `source_stamped`) does not count.
- `odds_lambda.collection_calendar.active_hours_between` the later of the market's last snapshot and the moment the next kick-off entered the horizon, and now, excluding the league's overnight window when the job honours it (`odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS`), exceeds the largest of `stale_data_hours` (2), `stale_cadence_multiplier` (3) times the job's cadence interval at the tier of the next kick-off, and `stale_last_interval_multiplier` (1.5) times the interval at the tier the next kick-off had when the last snapshot was written, both tiers from `odds_lambda.tier_utils.calculate_tier` (a kick-off exactly 3 h away is closing; the tier at the last snapshot is computed from that snapshot's hours to the kick-off). The last term allows for the wait the job chose then, which can be longer than the one that applies now.

The check alerts on a stale market unless the job's own failure alert is a recent, unanswered one: `job_failure:<job>` newer than its heartbeat (`odds_core.alerts.job_outage_alerted_at`) and at most two reminder intervals old, since a job writes that row only once per reminder interval during an outage. While that holds, the job's critical covers the outage and no stale alert is added; an older failure with no heartbeat since does not suppress.

Each market is checked on its own, so a source that keeps writing one market cannot hide another it has stopped writing: on 2026-10-19 OddsPortal's EPL `totals` stayed fresh while its `1x2` stopped 4h47m before a kick-off (#666). A stale market alerts once and then repeats every `stale_reminder_minutes` (360) while it stays stale, like every other warning of this monitor ([alerts](alerts.md#alert-history)). The interval is measured from the last alert, not from the condition: a market that recovers and goes stale again within 6 h of its last stale alert is muted until the interval ends. The last-snapshot lookup takes the newest row of the source and market with time basis `observed` through the `snapshot_time` index (`ORDER BY snapshot_time DESC LIMIT 1`), so a source with no recent rows scans back further.

| Source | Horizon | Markets | Overnight window | Threshold (active hours) |
|---|---|---|---|---|
| OddsPortal | 48 h | each football league `1x2`; MLB `h2h`; NBA `h2h` (the `market` of each `odds_lambda.oddsportal_leagues.LEAGUE_SPECS` entry) | no | 4.5 h under 3 h to kick-off, 6 h at 3-12 h, 12 h beyond (`odds_lambda.oddsportal_leagues.ODDS_CADENCE`) |
| Betfair Exchange | 72 h football, 6 h MLB and NBA | each football league `1x2`, `totals`; MLB and NBA `h2h` (horizon and markets from each `odds_lambda.betfair.constants.SPORT_CONFIG` entry) | yes | 2 h under 12 h to kick-off, 6 h beyond (cadence 0.25, 0.5, then 2 h) |
| Odds API | 48 h EPL (NBA is not checked: its schedule is sparse, so the EPL cadence's threshold would fire between runs) | EPL `1x2`, `spreads`, `totals` | no | 2 h under 3 h to kick-off, 9 h at 3-12 h, 36 h at 12-24 h, 72 h at 24-72 h (cadence 0.5, 3, 12, 24 h) |
| Polymarket odds | 5 days | EPL `1x2`; NBA `h2h` (from `odds_lambda.polymarket_sports.POLYMARKET_SPORTS`) | yes | 2 h under 3 h to kick-off, then 3 times the tier step (0.25 to 2 h, floored) |

A collector that is dormant (no event within 28 days, [dormancy](../scheduling/decision-engine.md#dormancy)) never meets this check: every source horizon above is shorter, and the chain wakes when an event enters the 28 days.

The thresholds are computed from each job's cadence, not configured. The Odds API horizon bounds the gap measured before an event is 12 h away, so that source is effectively checked only inside 12 h of kick-off. Betfair's MLB horizon is short because its markets are posted late, and its MLB name parsing is a separate defect.

## Betfair close check

`odds_lambda.health_monitor.HealthMonitor.check_missing_betfair_closes` records which events of the leagues in `odds_lambda.health_monitor.BETFAIR_CLOSE_SPORTS` lack the close, on the three-way market and on the line of each totals bet, that [ADR-0012](../../docs/adr/0012-retail-ev-against-betfair-exchange-close.md) takes from the live Betfair job. FDUK can leave its Betfair close blank for whole matchdays (2026-04-20 to 2026-05-04), and then the live snapshot is the only close. `odds_lambda.health_monitor.BETFAIR_CLOSE_SPORTS` are the leagues whose `1x2` entry in `odds_core.close.CLOSES` is a close spec: every football league in `odds_core.close.FDUK_CLOSED_LEAGUES`; a league of `odds_core.close.BACKFILL_FOOTBALL_LEAGUES` raises nothing until Betfair collects it (below). MLB and NBA `h2h` are not checked. An event of one of them is missing its close when all of these hold:

- Its kick-off passed within `odds_core.config.AlertConfig.betfair_close_lookback_hours` (default 24; environment variable `BETFAIR_CLOSE_LOOKBACK_HOURS`, since `odds_core.config.AlertConfig` has an empty `env_prefix`).
- `odds_core.config.BetfairConfig.enabled` is true, `fetch-betfair-exchange` is in the default or configured `odds_core.config.SchedulerConfig.bootstrap_jobs`, its league is among the job's target leagues (`odds_lambda.scheduling.jobs.resolve_target_sports`), and Betfair has written a snapshot of that league before (a snapshot with source `betfair`), so a league whose collection has not started raises nothing.
- Its status is not postponed or cancelled, and it has at least one live Betfair snapshot (source `betfair`) in the 72 h before kick-off. A ghost, an unannounced postponement and a twin whose prices sit on the other event therefore raise nothing.
- It has no live close: `odds_core.close.close_status` for the event's league, over the Betfair Exchange backs of its live Betfair snapshots within `odds_core.close.LIVE_CLOSE_WINDOW` (30 min) before kick-off (`odds_core.close.live_close_quotes`), is not `odds_core.close.CloseKind` `live`. That is the live [close](../modelling/clv-target.md#the-retail-ev-target) the candidate report scores against.
- It has no live close on the line (`odds_core.bet_models.Bet.line`) of a totals bet (`odds_core.bet_models.Bet.market` `totals`) placed on it: `odds_core.close.close_status` with that `line`, over the `totals` prices from `odds_core.close.live_close_quotes`. An event is missing when it lacks either close, and the alert names which.

The missing events of a run are one critical `missing_betfair_close` listing every event with its league, so a matchday cannot storm. Its `alert_history` context holds the integer event ids (`event_ids`). A later run reports only events not named in an alert inside the lookback, so an event drops out of `issues_detected` once its alert was recorded; a run whose send failed, or whose alerts are off, records nothing and lists the events again next run. A snapshot whose back book is wider than the cap is not a close, so an event whose only window snapshots are wide is reported.

The alert fires after kick-off, when the close cannot be collected. It is a coverage record for the retail-EV evaluation and does not catch a gap in time to fill it. Protection before kick-off is in the job's schedule: it books a run 5 min before each kick-off ([lead runs](../scheduling/decision-engine.md#lead-runs)), and a scheduler restart keeps that pending run ([bootstrap](../scheduling/local-scheduler.md#bootstrap-jobs-and-cron-table)). An alert therefore has one of these causes:

- the close run failed;
- the scheduler was down at the close;
- the job's chain had ended ([Schedule chain check](#schedule-chain-check));
- the kick-off was added or moved after the job's last run booked its next one, so no close run was booked for it.

## Candidate check

Each [run-candidates](../evaluation/run-candidates-job.md#one-run) run replaces its league's row of `odds_core.candidate_registry_models.CandidateRegistryCheck` (table `candidate_registry_checks`, one row per league): the run time, the registry error when the registry could not be read, and the reason each skipped candidate is invalid, by name. `odds_lambda.health_monitor.HealthMonitor.check_candidate_registry` reads the rows of the leagues the job runs for (`odds_lambda.scheduling.jobs.resolve_target_sports`), only when `run-candidates` is in `odds_core.config.SchedulerConfig.bootstrap_jobs`, and reports each row with a registry error or an invalid candidate. A league whose latest run was clean reports nothing, so fixing a candidate clears the issue at the league's first run after the scheduler restarts and reads the fixed registry ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)).

The warning is the one the run itself sends, with the same type (`odds_lambda.candidate_registry_checks.candidates_alert_type`): `candidates_invalid:registry` for a registry error, else `candidates_invalid:` and the skipped candidates' names, sorted and comma-separated. The run and the health check therefore share one alert per set of skipped candidates, reminded every `stale_reminder_minutes`, and a run whose alert could not be sent is alerted again by the next health check. The message is cut at `odds_lambda.candidate_registry_checks.MAX_MESSAGE_CHARS`, below Discord's limit, after the names.

## Unmatched-outcome check

A source's price is dropped, not stored, when its outcome name is neither team after normalisation, a draw, over nor under; each drop is a `unmatched_outcome` row in `data_quality_logs`, whose context holds the source, the name and the scrape's snapshot time ([Reading an envelope](../storage/price-tables.md#reading-an-envelope)). `odds_lambda.health_monitor.HealthMonitor.check_persistent_unmatched_outcomes` reads the rows logged in `odds_lambda.health_monitor.UNMATCHED_LOOKBACK` (72 h, so a source that scrapes an event once a day, as the Odds API does 24 to 72 h out, still has two scrapes in it) for events that have not kicked off. For each event and source it takes the source's two latest snapshot times of the event; an outcome name logged at both is reported, with the event's league, teams, kick-off and id (`odds_lambda.health_monitor.PersistentUnmatchedOutcome`). One unmatched scrape, a later scrape that matches the name, or the kick-off clears it. The events of a run are one warning `unmatched_outcomes`, its `alert_history` context holding their ids, reminded every `stale_reminder_minutes`; the message lists the first 10. A team name is matched once `odds_core.team.normalize_team_name` maps it to the event's canonical team name ([canonical teams](../storage/event-resolver.md#canonical-teams)).

## Heartbeats

A job inside [`odds_core.alerts.job_alert_context`](alerts.md#delivery) inserts `heartbeat:<name>` on clean exit and none when the job raises ([alerts](alerts.md#alert-history)). A dormant `fetch-betfair-exchange` or `fetch-polymarket-odds` run enters the context without scraping, so its 6 h check-ins keep the heartbeat inside the expectations below. `odds_core.config.AlertConfig.heartbeat_expectations` holds the configured hours per key, which an operator can replace; the defaults are the `heartbeats` of each `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS` (a per-league job has one per league suffix, such as `fetch-espn-games-bundesliga`); `odds_lambda.health_readers.heartbeat_expectations` drops the retired jobs' keys and adds the collector's. The table lists every job module under `odds_lambda.jobs` and whether it writes a heartbeat, and the collector. How the mechanisms fit together is on [alerting-and-heartbeats](alerting-and-heartbeats.md).

| Job | Writes a heartbeat | Default expectation |
|---|---|---|
| oddsportal-collector (a service, [collector](../collection/oddsportal-collector.md#heartbeat-and-alerts)) | yes | 1 h (`odds_lambda.health_readers.COLLECTOR_HEARTBEAT_HOURS`) |
| fetch-mlb-results | yes | 26 h |
| check-health | yes | 2 h |
| update-status | yes | none |
| fetch-betfair-exchange (per league) | yes | 10 h each football league, 11 h MLB, 11 h NBA (overnight window plus the 2 h interval) |
| fetch-polymarket-odds (per league) | yes | 11 h EPL and NBA (overnight window plus polling interval, plus 1 h slack) |
| fetch-mlb-probables | yes | 30 h |
| fetch-injuries (NBA) | yes | 15 h (up to 14 h between runs over the NBA overnight window, since lead runs restart the 6 h cadence, plus 1 h slack; a dormant run still writes it) |
| fetch-espn-games (per league: bare key for EPL, a suffix for NBA and each other football league) | yes | 26 h (daily cron plus slack) |
| fetch-odds (EPL) | yes | 49 h (48 h opening-tier interval plus 1 h; no overnight pause) |
| fetch-odds (NBA) | yes | 35 h (24 h interval pushed to 10:00 UTC by the 00:00-10:00 quiet window, about 33 h, plus slack) |
| fetch-scores (EPL) | yes | 13 h (12 h idle interval plus 1 h; no overnight pause) |
| backup-database | yes, once a new backup is stored | 26 h (daily cron plus slack; [backup job](../foundations/database-backup-job.md#missing-backups)) |
| agent-run | no: not wrapped in `odds_core.alerts.job_alert_context` (#438) | none |

## Failure handling

- If any step raises, the monitor sends `health_check_failure` (critical) and returns an unhealthy `odds_lambda.health_monitor.HealthStatus` instead of raising. `check_health` therefore writes a heartbeat after a failed run, and it schedules after the work, so an exception that did escape would end the chain (#438).
- Each statement of the check is cancelled after `odds_lambda.health_monitor.STATEMENT_TIMEOUT` (60 s), which raises as above and alerts once per reminder interval, so a query that has outgrown its table alerts and the checks after it are skipped until the next run. Under `SCHEDULER_DRY_RUN` no alert is sent and the job still passes the deploy smoke, so only the log shows it. The limit is set in every transaction of the check's own session and applies to no other job.
- `odds_lambda.health_monitor.HealthMetrics` holds the hours since the newest snapshot, and the quota per key and 24 h error count that the quota and data-quality checks read. It is returned in `odds_lambda.health_monitor.HealthStatus` and logged but never sent to Discord; only issue strings are alerted (#384).

## Alert path

`odds_lambda.health_monitor.HealthMonitor._send_alert` checks `odds_core.config.Settings.alerts_deliverable` (false when alerts are off or `SCHEDULER_DRY_RUN` is on, so a deploy smoke neither posts nor writes a dedup row), then hands off to `odds_core.alerts.send_recorded_alert` with the injected `AsyncSession`, the alert's context and an interval of `odds_core.config.AlertConfig.stale_reminder_minutes`; `odds_lambda.health_monitor.HealthMonitor.check_unsettled_events` passes 24 h and `odds_lambda.health_monitor.HealthMonitor.check_system_health` passes no interval for `missing_betfair_close`, whose per-event dedup is the listing above ([alerts](alerts.md#alert-history)).

## odds status

`odds_cli.commands.status` is the on-demand view of the same tables. It prints Rich tables only; there is no machine-readable output.

- `odds status show [--verbose]`: latest fetch (minutes ago, tick or cross), event counts by status (`odds_lambda.storage.readers.OddsReader.count_events_by_status`), estimated price and snapshot rows (`≈`, one snapshot row per market; `unknown` for a table never analyzed; `odds_lambda.storage.readers.OddsReader.estimate_row_count`), one quota row per key from `odds_lambda.storage.readers.OddsReader.get_latest_quota_by_key`; `--verbose` adds data-quality rows from the last 24 h (limit 10).
- `odds status quota`: latest quota and plan size per key, its burn projection, and, for each key, the last 10 `odds_core.models.FetchLog` rows of its leagues that have a quota (`odds_cli.commands.status._show_quota`). The projection (`odds_lambda.storage.readers.OddsReader.get_quota_burn`) is the spend per day and the days the balance lasts, from the key's readings of the last 7 days after its latest reset (a reading above the one before it); with under a day of such readings it prints `unknown` (`odds_lambda.storage.readers.burn_projection`). The web UI's status strip shows the same projection. Rows with a null quota are skipped ([odds-api-quota](../collection/odds-api-quota.md#where-quota-is-recorded-alerted-and-checked)); when none has a quota it prints `No fetch log records an API quota`. A failure to read prints the error and exits 1.
- `odds status coverage [--sport KEY]` (default `soccer_epl`): one row per season and price source, giving the season's event count and, per tier from opening to in-play, the distinct events the source has a snapshot of in that tier, with a total per source over all seasons and `-` for an empty cell (`odds_cli.commands.status.coverage_table`). Every season lists each source the sport has any snapshot from, so a source a season lacks has `-` in every tier cell; a sport with no snapshots at all gives each season one row with `-` for source and tiers. `odds_lambda.storage.readers.OddsReader.get_snapshot_coverage` returns the counts as an `odds_lambda.storage.readers.SnapshotCoverage`: it tiers every snapshot of the sport by `odds_lambda.tier_utils.snapshot_tiers` over its event's snapshots (`odds_lambda.tier_utils.tiers_by_event`), so an FDUK opening, stamped at its collection deadline, falls in whichever tier that deadline does ([historical ingest](../collection/historical-ingest-scripts.md)), and keys seasons by the year `odds_core.time.season_start` gives (seasons from 1 August, labelled like `2024-25`, or the calendar year for MLB, labelled by the year). It reads every snapshot row of the sport: on the production database in November 2026 (about 680,000 EPL snapshots) `odds status coverage` took 20 s.
- `odds scheduler health` (not part of `odds status`): prints a green or red overall status, the backend name, the passed and failed checks and any details from `odds_lambda.scheduling.backends.base.SchedulerBackend.health_check`, and exits 1 when unhealthy or on error.
- `odds status events --days N --team T` (default 7 days): recent events with integer id, status and scores. It has no league filter.
- `status show` takes the latest fetch row from all sources, so Betfair rows can distort it. It has no success rate: `fetch_logs` has no source column and a failed Odds API call writes no row, so a rate over it could not show an Odds API outage. Its quota is read as in `status quota` ([odds-api-quota](../collection/odds-api-quota.md#where-quota-is-recorded-alerted-and-checked), [fetch logs](../collection/odds-ingestion-service.md#fetch-logs)).

## Related

- [Alerts and the alert_history table](alerts.md)
- [How failures are detected](alerting-and-heartbeats.md)
- [Reporting surfaces](reporting-surfaces.md)
- [Add a scheduler job](../scheduling/howto-add-scheduler-job.md)
