---
type: reference
title: Local scheduler
description: The APScheduler-on-Postgres backend, its scheduling primitives, the odds scheduler commands, bootstrap jobs and the cron table.
sources:
  - odds_lambda.scheduling.backends.local.LocalSchedulerBackend
  - odds_lambda.scheduling.backends.local.utc_cron_trigger
  - odds_lambda.scheduling.backends.local.schedules_by_job
  - odds_lambda.scheduling.schedule_store.BOOKED_AT
  - odds_lambda.scheduling.schedule_store.booking_stamp
  - odds_lambda.scheduling.bootstrap.bootstrap_job
  - odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_one_off_run
  - odds_lambda.scheduling.runner.run_scheduled_job
  - odds_lambda.scheduling.runner.run_chain_job
  - odds_cli.commands.scheduler.start_local
  - odds_cli.commands.scheduler.info
  - odds_cli.commands.scheduler.smoke
  - odds_cli.commands.scheduler.health
  - odds_core.config.SchedulerConfig
  - odds_core.job_specs.JOB_SPECS
  - odds_lambda.scheduling.jobs.resolve_target_sports
  - odds_lambda.jobs.agent_run.schedule_next
  - odds_mcp.server.refresh_scrape
  - odds_mcp.server.get_scheduled_jobs
  - odds_lambda.jobs.fetch_oddsportal.ingest_league
  - packages/odds-lambda/pyproject.toml
status: stable
---

# Local scheduler

`odds_lambda.scheduling.backends.local.LocalSchedulerBackend` runs APScheduler 4 (pinned `4.0.0a6` in `packages/odds-lambda/pyproject.toml`; odds-cli and odds-mcp also declare it, as `>=4.0.0a6`, because they import it) with `SQLAlchemyDataStore` and `AsyncpgEventBroker` on the project Postgres, so any process sharing the database can add a schedule and the running scheduler sees it via LISTEN/NOTIFY. It is the default backend (`SCHEDULER_BACKEND=local`), and production runs it: every scheduled job runs there ([Where each job runs](job-deployment-matrix.md#where-each-job-runs), [ADR-0008](../../docs/adr/0008-mini-pc-is-production.md)). The MCP tools `odds_mcp.server.refresh_scrape` and `odds_mcp.server.get_scheduled_jobs` use this store (the latter lists each job's schedule there by job name, never EventBridge rules); `odds_mcp.server.refresh_scrape` queues `odds_lambda.jobs.fetch_oddsportal.ingest_league` jobs (each scrapes OddsPortal over HTTP at the process's [feed pace](../collection/fetch-oddsportal-job.md#which-feeds-a-run-asks-for), without the candidates' input points or a moved-game predicate (so no game is treated as moved), and stores each market as it arrives, like the scheduled job) that wait if no scheduler process is running and, unlike the scheduled job, neither alert on an empty run ([empty-run check](../collection/fetch-oddsportal-job.md#flow)) nor write a heartbeat ([MCP scheduling tools](../agent/mcp-server.md#scrape-and-scheduling-tools)). To run it as a service, see [Run the scheduler as a systemd service](howto-run-scheduler-service.md).

`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_scheduled_jobs` lists one schedule per job name; it returns `[]` only for a backend built with `dry_run=True`; `odds scheduler list-jobs` builds it without, so `SCHEDULER_DRY_RUN` does not empty the listing.

## Scheduling primitives

- Every booking is a schedule of its own, with a random id, the job name as its task, and its booking time in its metadata (`odds_lambda.scheduling.schedule_store.BOOKED_AT`, written by `odds_lambda.scheduling.schedule_store.booking_stamp`). After adding it, the backend removes the job's schedules booked before it, so a new booking replaces the pending one, and of two bookings made at once the later survives. A job's schedule is its latest booking (`odds_lambda.scheduling.backends.local.schedules_by_job`), and the backend finds a job's schedules by job name, never by schedule id: its status (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_job_status`), its pending one-off run (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_one_off_run`), its unfinished runs (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_outstanding_job_names`) and its cancellation (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.cancel_scheduled_execution`). Separate ids keep a chain's next booking safe from the scheduler: a run books its successor while the scheduler still holds the schedule that fired it, and APScheduler 4.0.0a6 releases that schedule by id, writing its exhausted trigger back; under one shared id that erased the new booking and the cleanup then deleted it (#1041).
- `odds_lambda.scheduling.backends.local.LocalSchedulerBackend.schedule_next_execution` books a one-shot `DateTrigger`. It raises `odds_lambda.scheduling.exceptions.SchedulingFailedError` for a job whose `odds_core.job_specs.JobSpec` record sets `cron`, because the one-off run would replace that job's cron.
- `odds_lambda.scheduling.backends.local.LocalSchedulerBackend.schedule_cron` books a `CronTrigger` the same way, built by `odds_lambda.scheduling.backends.local.utc_cron_trigger`: UTC fields, matched from the current UTC time. APScheduler's default start time is the naive local time, which on the production host in BST put a `*/30` cron's first fire an hour late (#562).
- Every schedule runs `odds_lambda.scheduling.runner.run_scheduled_job` as a task of its own, named after the job, so APScheduler's one running job per task limits a chain to one run at a time and a hung run cannot hold up another league's chain of the same job. Misfire grace time stays unset, so a run that fires late, such as after the scheduler was down, still runs. Its retry bookings go through a backend that honours `SCHEDULER_DRY_RUN`, so a dry-run scheduler writes no schedules.
- `odds_lambda.scheduling.runner.run_chain_job` bounds each run at `odds_lambda.scheduling.runner.JOB_TIMEOUT` (20 min), or at the job's `odds_core.job_specs.JobSpec.timeout` when it sets one (`odds_lambda.scheduling.jobs.get_job_timeout`); the inline bootstrap run always uses `odds_lambda.scheduling.runner.JOB_TIMEOUT`. A run that times out is cancelled, logged as `job_timed_out` and alerted as `job_failure:<job>`. A run of a self-scheduling job that raises or times out and left no run booked books one `odds_lambda.scheduling.runner.CHAIN_RETRY_DELAY` (15 min) later (`job_chain_rebooked`), then re-raises. The re-booking comes first, then a `job_chain_rebooked:<job>` warning once per outage and, after a timeout, the failure alert; each recovery step is bounded by `odds_lambda.scheduling.runner.RECOVERY_TIMEOUT` (30 s) and its failure is logged, so a stalled database cannot hang or end the chain. Sibling leagues of one job run concurrently, because each has its own task. A run that returns without booking is left alone, as with a disabled Betfair job. A cron job keeps its cron.
- `odds_lambda.scheduling.runner.run_scheduled_job` records each run it starts in `job_runs` ([Run records](#run-records)).
- Both reuse a live scheduler (the backend's own, or `current_async_scheduler` while a job runs); otherwise `build_scheduler(role=SchedulerRole.scheduler)` opens a short-lived one that only writes to the store.
- `odds_lambda.scheduling.backends.local.LocalSchedulerBackend.cancel_scheduled_execution` removes every schedule of the job and needs a started scheduler.

## Run records

`odds_lambda.scheduling.runner.run_scheduled_job` writes one `odds_core.job_run_models.JobRun` row per run through `odds_lambda.scheduling.runner.record_job_run`: the job name (`fetch-oddsportal-epl`), when the run started and when the job body returned, raised or was cancelled, and its `odds_core.job_run_models.JobOutcome`, `succeeded`, `failed`, or `timed_out` at the run timeout. The finish is taken before any chain re-booking or alert, so recovery time is not counted. The row is written after the run succeeds, fails or times out, then a failure re-raises; a run cancelled from outside, as when the scheduler stops for a restart, writes none. The write is bounded by `odds_lambda.scheduling.runner.RECOVERY_TIMEOUT`, and a failed write is logged as `job_run_record_failed` and never masks the run's own error. `SCHEDULER_DRY_RUN` writes no row, as it writes no heartbeat. Run records are separate from heartbeats: a heartbeat is written by the job's `odds_core.alerts.job_alert_context` on success only, under the heartbeat name, and only heartbeats feed the [heartbeat check](../operations/health-monitor.md#heartbeats). Only runs the scheduler starts are recorded; the inline bootstrap run, `odds scheduler run-once`, `odds scheduler smoke` and the AWS Lambda handler write none. The health check deletes rows older than `odds_lambda.health_monitor.JOB_RUN_RETENTION` (30 days) (`odds_lambda.health_monitor.HealthMonitor.purge_old_job_runs`). The [performance page](../operations/odds-web.md#performance-page) charts them.

## CLI

The commands live in `odds_cli.commands.scheduler`:

- `odds_cli.commands.scheduler.start_local` exits 1 unless `SCHEDULER_BACKEND=local`, and exits 1 before starting the scheduler when the candidate registry cannot be read, taking the registry snapshot every run in the process uses and importing the run-candidates job, so both are those of its start ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)). With bootstrap on, it first removes stored schedules not in `expected_compound_job_names(bootstrap_jobs, sports)`, then calls `odds_lambda.scheduling.bootstrap.bootstrap_job` for each job in `odds_core.config.SchedulerConfig.bootstrap_jobs` ([Bootstrap jobs and cron table](#bootstrap-jobs-and-cron-table)). A per-league job is expanded only for the sports `odds_lambda.scheduling.jobs.resolve_target_sports` returns, and each configured league outside its allowlist prints a skip line. `--db NAME` swaps the database name in `DATABASE_URL` and defaults bootstrap off; `--bootstrap` forces it on. With `--db` set and bootstrap off, stale-schedule pruning is also skipped. Sidecar mode keeps a scheduler on a sandbox database from starting an agent run alongside one you are driving by hand. Invocations: `odds scheduler start` (prod-like, bootstrap on), `odds scheduler start --db odds_test` (dev sidecar, bootstrap off), `odds scheduler start --db odds_test --bootstrap` (dev full-loop smoke test); it runs until Ctrl+C. In-process sessions follow the swap ([The `--db` flag](../foundations/databases-and-environments.md#the---db-flag)).
- `run-once JOB`: runs one registered job on any backend. A per-league job needs its compound name (`fetch-odds-epl`); the bare name exits 1 with an error, while a global job such as `update-status` runs without a sport.
- `odds_cli.commands.scheduler.smoke` exits 1 before running any job when the candidate registry cannot be read, as `start` would. It runs every bootstrapped job once and prints PASS/FAIL/SKIP, with how long each job that ran took; exit code is the failed count (max 255). `agent-run` is skipped unless `--include-agent` (`odds_core.job_specs.JOB_SPECS`), `run-candidates` unless `--include-candidates` (`odds_core.job_specs.JOB_SPECS`), and `fetch-odds` and `fetch-scores` are skipped unless `--include-paid-api` (`odds_core.job_specs.JOB_SPECS`), so a deploy spends no Odds API quota. `--only` and `--exclude` take base or compound names and may repeat. Gated jobs run their body only when due, so smoke otherwise checks imports, config, decision and schema (#395). It calls each job's real `main()`: `SCHEDULER_DRY_RUN` suppresses schedule writes and every Discord alert and alert-history row (`odds_core.config.Settings.alerts_deliverable`), so a failing job pages no one and the exit code is the only signal; with `--include-paid-api`, a due `fetch-odds` or `fetch-scores` spends Odds API quota, and `fetch-odds` always calls the free `/events` endpoint.
- `list-jobs [--backend aws]`, `odds_cli.commands.scheduler.info` (the active backend, dry-run, lookahead days, leagues, markets and each league's Odds API books, plus the AWS region and Lambda ARN on the AWS backend), `odds_cli.commands.scheduler.health`, `test-backend`: inspection. A fresh `odds_cli.commands.scheduler.health` process has no running scheduler and reports "initialized (not started)".

## Bootstrap jobs and cron table

`odds_core.config.SchedulerConfig.bootstrap_jobs` is the production job set, `run-candidates` included; `agent-run` has `bootstrap=False` in its record, so it is opt-in via `SCHEDULER_BOOTSTRAP_JOBS` ([configuration](../foundations/configuration.md#sections)). `fetch-polymarket-odds` is bootstrapped for EPL ([ADR-0013](../../docs/adr/0013-collect-polymarket-epl-as-sharp-reference.md)), and `fetch-injuries` for NBA only ([NBA injury reports](../collection/nba-injuries-and-stats.md#the-fetch-injuries-job)). On a development machine the default set includes `fetch-odds` and `fetch-scores`, so `odds scheduler start` there spends Odds API quota; set `SCHEDULER_BOOTSTRAP_JOBS` to the jobs you need. For `agent-run` ([the agent-run job](../agent/agent-run-job.md#the-agent-run-job)) the bootstrap function is `odds_lambda.jobs.agent_run.schedule_next`, not `odds_lambda.jobs.agent_run.main`, which requires `ctx.sport`.

`odds_lambda.scheduling.bootstrap.bootstrap_job` installs one job, per target league for a per-league job:

- A job with `cron` set in `odds_core.job_specs.JOB_SPECS` has its cron re-applied on every start, so an edit to the expression takes effect.
- A self-scheduling job that has a pending one-off run (`odds_lambda.scheduling.backends.local.LocalSchedulerBackend.get_one_off_run`) keeps it as it is; the scheduler is already running, so re-booking it under a new schedule id could fire the run twice (#1041). A restart, such as a deploy, therefore never moves the run the job booked for itself.
- A self-scheduling job without one has any other stored schedule removed (such as a cron stored for it under an earlier cron configuration), then runs its bootstrap function inline under the run timeout. For the data jobs that is a full run that books the next one. `fetch-oddsportal` is booked for now instead, because its run may wait 15 minutes for [match feeds](../collection/fetch-oddsportal-job.md#which-feeds-a-run-asks-for) and would hold up the jobs after it.

The `cron` fields of `odds_core.job_specs.JOB_SPECS` hold the fixed cron expressions: `fetch-espn-games` (one entry per configured league of its allowlist) and `fetch-mlb-probables`, both `0 6 * * *`, and `backup-database`, `0 5 * * *`; no other job has a fixed cron. A cron and a self-schedule of one job share its task, and each booking removes the earlier ones, so a self-scheduling job never also has a cron entry.

The `sports` field of each `odds_core.job_specs.JobSpec` in `odds_core.job_specs.JOB_SPECS` holds the league allowlist, for cron and self-scheduling jobs alike; [Where each job runs](job-deployment-matrix.md#where-each-job-runs) lists each job's leagues. An allowlist keeps a job whose `main()` raises on other leagues from alerting on every fire (`fetch-oddsportal-results` lists the six football leagues and refuses MLB, which `fetch-mlb-results` settles), or keeps a job from spending quota on every configured league (`fetch-polymarket-odds` lists the keys of `odds_lambda.polymarket_sports.POLYMARKET_SPORTS`, EPL and NBA; `fetch-odds` runs for EPL and NBA, `fetch-scores` for EPL; `fetch-injuries` for NBA, the only league with the report; `fetch-espn-games` for EPL, NBA and the five leagues whose events ESPN's scoreboards create, [ESPN football schedule](../collection/espn-football-schedule.md)). A league in an allowlist but absent from `data_collection.sports` is never scheduled.

No Lambda image runs `fetch-oddsportal`. A re-enabled AWS rule would run the same job on both hosts and double-fetch; `odds scheduler list-jobs --backend aws` shows the rule states ([Deployed state](job-deployment-matrix.md#deployed-state)).

## Related

- [Run the scheduler as a systemd service](howto-run-scheduler-service.md)
- [Scheduler backends](scheduler-backends.md)
- [Where each job runs](job-deployment-matrix.md)
- [Decision engine](decision-engine.md)
- [The odds CLI](../foundations/odds-cli.md)
