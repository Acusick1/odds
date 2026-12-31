---
type: reference
title: Job registry
description: Which jobs exist in the registry, bootstrap and smoke policies, which jobs are per sport and how compound names are built, and what JobContext carries.
sources:
  - odds_core.job_specs
  - odds_core.job_specs.JOB_SPECS
  - odds_lambda.scheduling.jobs.get_job_sports
  - odds_lambda.scheduling.jobs.is_job_enabled
  - odds_lambda.scheduling.jobs.job_family
  - odds_lambda.scheduling.jobs.resolve_target_sports
  - odds_lambda.scheduling.jobs._SPORT_SUFFIX_MAP
  - odds_lambda.scheduling.jobs.JobContext
  - odds_lambda.scheduling.jobs.get_job_function
  - odds_lambda.scheduling.jobs.get_bootstrap_function
  - odds_lambda.scheduling.jobs.RETIRED_JOBS
  - odds_lambda.scheduling.jobs.list_available_jobs
  - odds_lambda.scheduling.jobs.make_compound_job_name
  - odds_lambda.scheduling.jobs.resolve_job_name
  - odds_lambda.jobs.update_status
status: stable
---

# Job registry

`odds_core.job_specs.JOB_SPECS` contains immutable `odds_core.job_specs.JobSpec` records. Each record owns the entry point, league routing (`fetch-espn-games` lists seven leagues; `fetch-betfair-exchange` carries a heartbeat for each league it collects), bootstrap default and override, smoke side effects, the setting that switches it off, the shared source its runs queue on, forward cadence, static cron, heartbeat identifiers and any run timeout longer than the default. Core stores module names without importing runtime code; `odds_lambda.scheduling.jobs` resolves names and imports entry points lazily. [Where each job runs](job-deployment-matrix.md#where-each-job-runs) covers deployment.

## Registry

- `module` and `function` identify the normal entry point. `odds_lambda.scheduling.jobs.get_job_function` imports it on first use and caches the function. `function` defaults to `main`; `update-status` sets only `module` (`odds_lambda.jobs.update_status`), so it runs once for all leagues, bootstraps by default, and has no static cron, cadence or heartbeat expectation; its run decision and its status flips share one look-back, `odds_lambda.jobs.update_status.STATUS_WINDOW`.
- `bootstrap_function` optionally names a different function in the same module. `odds_lambda.scheduling.jobs.get_bootstrap_function` adapts it to `odds_lambda.scheduling.jobs.JobContext`; `agent-run` books its next wake-up through `odds_lambda.jobs.agent_run.schedule_next`.
- `bootstrap` controls membership in `odds_core.job_specs.default_bootstrap_jobs`. `odds_core.config.SchedulerConfig.bootstrap_jobs` remains the operator override, including an explicitly empty list.
- `agent_bets`, `candidate_bets` and `paid_api` drive the separate smoke opt-ins `--include-agent`, `--include-candidates` and `--include-paid-api` ([CLI](local-scheduler.md#cli)).
- `enabled` optionally names the setting that switches the job off, as a predicate on the `odds_core.config.Settings` object; without one the job is always enabled. `fetch-betfair-exchange` reads `odds_core.config.BetfairConfig.enabled` and `fetch-polymarket-odds` reads `odds_core.config.PolymarketConfig.enabled`. `odds_lambda.scheduling.jobs.is_job_enabled` evaluates it for a base or compound name: each gated job's `main` returns before booking a run when it is false, and the [schedule chain check](../operations/health-monitor.md#schedule-chain-check) skips the job then, so the two read one definition.
- `family` names the shared source a job's runs queue on, an `odds_core.job_specs.JobFamily`: `fetch-betfair-exchange` is Betfair and `fetch-polymarket-odds` is Polymarket; every other job is `other`, the default, and the retired OddsPortal records keep `oddsportal`. `odds_lambda.scheduling.jobs.job_family` reads it for a base or compound name, and gives `other` for a name not in the registry. The [hourly job load](../operations/odds-web.md#performance-page) on `/perf` merges the overlapping runs of Betfair and Polymarket, and counts each `other` run.
- `cron` gives the fixed local schedule. A self-scheduling job leaves it unset; bootstrap otherwise replaces its pending run with that cron.
- `per_sport` controls compound naming. `sports` optionally restricts configured leagues through an explicit tuple or a lazy `odds_core.job_specs.SportMap` reference to the adapter's authoritative map; `odds_lambda.scheduling.jobs.resolve_target_sports` intersects the allowlist with the operator's configured leagues. An unrestricted job runs for every configured league.
- `cadence` holds the default forward polling intervals in hours, one per `odds_core.job_specs.Cadence` field (`closing`, `pregame`, `day_before`, `early`, `opening` and `no_game`); `sport_cadences` supplies league overrides. `odds_core.job_specs.job_cadence` selects them without runtime imports. Runtime `odds_lambda.scheduling.decision.CadenceConfig` adds `odds_lambda.scheduling.decision.CadenceConfig.interval_for`, the lookup from an `odds_lambda.fetch_tier.FetchTier`, to the core value record.
- `heartbeats` carries exact persisted identifiers, allowed hours and leagues. `odds_core.job_specs.default_heartbeat_expectations` supplies defaults to `odds_core.config.AlertConfig.heartbeat_expectations`; that setting remains an independent operator override.
- `odds_lambda.scheduling.jobs.RETIRED_JOBS` names `fetch-oddsportal` and `fetch-oddsportal-results`, which the [OddsPortal collector](../collection/oddsportal-collector.md) replaced. Their records stay in `odds_core.job_specs.JOB_SPECS` because editing it changes the hash of every registered candidate rule. `odds_lambda.scheduling.jobs.resolve_target_sports` gives them no league, and `odds_lambda.scheduling.jobs.get_job_function` and `odds_lambda.scheduling.jobs.list_available_jobs` leave them out, so a host whose `bootstrap_jobs` still lists them schedules nothing for them.

## Compound job names

`odds_lambda.scheduling.jobs._SPORT_SUFFIX_MAP` maps sport keys to `epl`, `mlb`, `nba`, `championship`, `laliga`, `seriea`, `bundesliga` and `ligue1`. `odds_lambda.scheduling.jobs.make_compound_job_name("fetch-odds", "soccer_epl")` returns `fetch-odds-epl`, the EventBridge rule suffix and APScheduler schedule id; `odds_lambda.scheduling.jobs.resolve_job_name` reverses it. An unknown sport suffix keeps the bare name; a per-league job given no sport raises `ValueError`.

Heartbeat identifiers are separate from schedule ids. `odds_core.job_specs.heartbeat_name` preserves the bare `fetch-mlb-probables` and EPL `fetch-espn-games` identifiers; their schedules remain `fetch-mlb-probables-mlb` and `fetch-espn-games-epl`. NBA ESPN uses `fetch-espn-games-nba` for both.

## JobContext

`odds_lambda.scheduling.jobs.JobContext` is the dataclass every `main(ctx)` receives; it carries only `sport`. `odds_lambda.scheduling.jobs.JobContext.from_payload` keeps known keys and drops unknown ones with a debug log, so a typo in an EventBridge payload is silent. `odds_lambda.scheduling.jobs.require_sport` returns `ctx.sport` or raises `ValueError`; every per-league `main` calls it first, so a run without a sport fails before it books anything. Jobs read dry-run from `settings.scheduler.dry_run`.

## Related

- [Where each job runs](job-deployment-matrix.md)
- [Self-scheduling](self-scheduling.md)
- [Add a scheduler job](howto-add-scheduler-job.md)
