---
type: explanation
title: How failures are detected
description: How event-driven alerts, heartbeats and the polling health monitor fit together, which jobs each covers, and the blind spots.
sources:
  - odds_core.alerts.job_alert_context
  - odds_core.alerts.send_job_warning
  - odds_core.config.AlertConfig.heartbeat_expectations
  - odds_lambda.health_readers.heartbeat_expectations
  - odds_lambda.health_monitor.HealthMonitor
  - odds_lambda.collection_calendar.require_rows_for_games
  - odds_lambda.collection_calendar.EmptyCollectionError
  - odds_lambda.jobs.check_health.main
  - odds_core.alerts.ping_dead_mans_switch
status: stable
---

# How failures are detected

Three mechanisms watch the system, and each sees a different failure.

| Mode | Mechanism | Sees |
|---|---|---|
| Event-driven | `odds_core.alerts.job_alert_context` sends `job_failure:<job>` once per outage (first failure since the last heartbeat, then each reminder interval) through `odds_core.alerts.send_job_failure` ([a failing send never masks the job's exception](alerts.md#delivery)) `odds_core.alerts.send_job_warning` sends soft-failure warnings, and `odds_core.alerts.send_scheduling_failure` reports a job that could not book its next run, reminded rather than per run ([alerts](alerts.md)) | a job that raised or wrote nothing while events were scheduled |
| Heartbeat | `heartbeat:<job>` rows written on clean exit, compared to the per-job allowed hours (overnight pause or daily cadence, plus slack), keyed by compound job name (NBA's schedule sync is `fetch-espn-games-nba` and its injury reports `fetch-injuries-nba`; the global nightly backup is `backup-database`), in `odds_core.config.AlertConfig.heartbeat_expectations`, without the retired jobs' and with the OddsPortal collector's `oddsportal-collector` added (`odds_lambda.health_readers.heartbeat_expectations`) | a job that stopped running |
| Poll-driven | the checks of `odds_lambda.health_monitor.HealthMonitor` (stale sources, per-key quota against each key's plan, data quality, heartbeats, event identity, unsettled events, the schedule chains of the other jobs, skipped candidates, unmatched outcomes, WAL archiving), run hourly by `check-health` with a time limit on each query ([health-monitor](health-monitor.md)); the freshness, heartbeat, heartbeat-lateness and dead-chain judgements behind them (the dead-chain one reads each job's latest booking by job name and skips a job whose `enabled` predicate in `odds_core.job_specs.JOB_SPECS` is false) are `odds_lambda.health_readers`, which the web UI's [status strip](odds-web.md#status-strip) also shows | a source that stopped writing snapshots of one of its markets for longer than its cadence allows while its job is not itself failing, an MLB schedule job that stopped completing (a missing heartbeat), football events of the leagues Betfair collects, without a live Betfair [close](../foundations/glossary.md#close) (the live price only; a fallback of `odds_core.close.CLOSES`, FDUK's, does not count), on 1x2 or on the line of a bet on totals (reported after kick-off, once Betfair has stored snapshots of the league), low quota, data-quality errors, duplicate events, MLB events (named by integer id) without a `gamePk` that have no acknowledgement of having none, football, MLB and NBA events left pending long after kick-off, results runs that settle nothing, self-scheduling jobs with no run booked or an overdue one, candidates the latest run-candidates run of a league skipped as invalid or a registry it could not read, a source's prices dropped by an outcome name it left unmatched in two scrapes in a row, production's WAL not reaching the backup repository |

A persisting poll-driven condition alerts when it starts and then at most every `odds_core.config.AlertConfig.stale_reminder_minutes`, the interval a job outage also reminds at; both go through `odds_core.alerts.send_recorded_alert` and neither sends a message when it clears; a failed send is not recorded ([alerts](alerts.md#alert-history)).

Event-driven alerts fire only if the job runs far enough to raise. A job that never starts, or whose chain of self-scheduled runs ended, raises nothing, which is what heartbeats and the poll cover; the poll's [schedule chain check](health-monitor.md#schedule-chain-check) sees an ended chain directly. None of these alerts is sent, or recorded, under `SCHEDULER_DRY_RUN` (`odds_core.config.Settings.alerts_deliverable`). The poll covers data symptoms (no new snapshots from a source within its cadence) that do not depend on a single job writing a row. (Inferred: the split exists because self-scheduling ends a chain silently when a run dies; see [self-scheduling](../scheduling/self-scheduling.md#failure-policy-by-job).)

## Heartbeats

On clean exit a job inside [`odds_core.alerts.job_alert_context(name)`](alerts.md#delivery) inserts `heartbeat:<name>`. The check-health job compares the newest row per expectation key to its allowed hours and purges old heartbeat rows; defaults come from the `heartbeats` of each `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS` (one key per league suffix, such as `fetch-espn-games-laliga` or `fetch-betfair-exchange-seriea`; [ESPN football schedule](../collection/espn-football-schedule.md)), and operators can override them through `odds_core.config.AlertConfig.heartbeat_expectations` ([health-monitor](health-monitor.md#heartbeats)). Nothing checks that a job's `odds_core.alerts.job_alert_context` name matches an expectation key, and a key with no history is not alerted, so a rename leaves a stale key and the check passes silently (#384).

Which jobs write a heartbeat (the EPL Polymarket job included), and their default expectations, are in [health-monitor](health-monitor.md#heartbeats).

A heartbeat says only that a job completed. How long each run took is in the scheduler's [run records](../scheduling/local-scheduler.md#run-records), written for every run the scheduler starts, failed and timed-out ones included, which no health check reads; the web UI's [performance page](odds-web.md#performance-page) charts them.

## Empty collection

A collection job that has run cleanly can still have collected nothing. `odds_lambda.collection_calendar.require_rows_for_games` closes that gap for the Betfair Exchange and Odds API jobs (the Odds API's horizon is 48 h for EPL and 14 h for NBA, [fetch-odds-job](../collection/fetch-odds-job.md#flow)): when a league got zero snapshots in a run while the database has a SCHEDULED event of that league inside the job's horizon for the league (the league's `odds_lambda.collection_calendar.SportCollection`, which also lists the markets the job writes for it, in the job's `odds_lambda.collection_calendar.CollectionSource`, which names the `source` its snapshots are stored under), it raises `odds_lambda.collection_calendar.EmptyCollectionError`. Betfair raises inside `odds_core.alerts.job_alert_context`, so the run sends the critical `job_failure:<job>` and writes no heartbeat; fetch-odds raises inside its own handler, which sends a critical. A run with no events in the horizon (international break, off-season) passes and writes its heartbeat. The Betfair job leaves out the events it identified but rightly did not price, such as markets in play (`accounted_by_sport`, [Betfair flow](../collection/betfair-exchange.md#flow)), so a run whose only events are in play passes while another event with no rows still raises. The Polymarket odds job keeps its own listing check ([polymarket-odds-snapshots](../collection/polymarket-odds-snapshots.md#the-fetch-polymarket-odds-job)), and the results job `fetch-mlb-results` fails when updating an event in the database raised ([results-jobs](../collection/results-jobs.md#run-alerts-and-booking)). A failing Betfair run puts its own errors in the message. The OddsPortal collector is a service with no run to fail, so its [heartbeat](../collection/oddsportal-collector.md#heartbeat-and-alerts) and the stale-data check cover it. The poll-side counterpart is the [per-source stale-data check](health-monitor.md#stale-data-check).

## Blind spots

- All three mechanisms run on the host whose jobs they watch: the production host ([ADR-0008](../../docs/adr/0008-mini-pc-is-production.md)) or the temporary [AWS collector](aws-collector.md), each with its own webhook and ping URL. If that host or the scheduler stops, nothing on it raises an alert; the external [dead-man's switch](health-monitor.md#dead-mans-switch) that `check-health` pings through `odds_core.alerts.ping_dead_mans_switch` alerts instead, about 2 h after the last completed run, and only when `DEAD_MANS_SWITCH_URL` is set.
- Delivery depends on the environment that runs the job: on the dormant AWS stack, see the alert variables per function on [aws-infrastructure](aws-infrastructure.md).
- `fetch_logs` records no failed API call, and no check reads it for outages: a fetch-odds failure reaches Discord only through the job's own critical and the stale-data check ([fetch logs](../collection/odds-ingestion-service.md#fetch-logs)).
- Discord is the only channel and a failed post is still recorded, so a failed delivery suppresses retries for the window ([alerts](alerts.md#delivery)).
- The Lambda handler adds a second critical on top of the job's own ([lambda-handler](../scheduling/scheduler-backends.md#lambda-handler)).

## Related

- [Alerts and the alert_history table](alerts.md)
- [Health monitor and check-health job](health-monitor.md)
- [Reporting surfaces](reporting-surfaces.md)
