---
type: reference
title: Configuration (Settings)
description: The Settings sections and env names, the JSON list fields, the committed schedule profiles, what is read at import, and the variables read with os.getenv outside Settings.
sources:
  - odds_core.config.Settings
  - odds_core.config.ConfigSection
  - odds_core.config.get_settings
  - odds_core.config.reset_settings_cache
  - odds_core.config.SchedulerConfig
  - odds_core.config.AlertConfig
  - odds_core.config.PolymarketConfig
  - odds_core.config.BackupConfig
  - odds_core.config.DataQualityConfig
  - odds_core.database
  - odds_core.alerts.alert_manager
  - odds_cli.db_override.override_database_url
  - odds_lambda.scheduling.backends.aws
  - schedules/production.env
  - schedules/aws.env
status: stable
---

# Configuration (Settings)

`odds_core.config` defines operator settings and environment names. `odds_core.job_specs.JOB_SPECS` owns the per-job scheduling metadata (one `odds_core.job_specs.JobSpec` record for each job) (including the optional `enabled` predicate that gates a job on its settings) and supplies the default bootstrap membership, per-league allowlists, heartbeat expectations (one per league suffix, such as `fetch-oddsportal-laliga`) and forward polling cadences (the `cadence` field: one interval in hours per fetch tier, plus `no_game`). `odds_core.config.SchedulerConfig.bootstrap_jobs` and `odds_core.config.AlertConfig.heartbeat_expectations` remain environment overrides; other defaults, including alert reminder intervals, belong to their settings classes. No setting names a season or its months: collectors go dormant from the event calendar ([dormancy](../scheduling/decision-engine.md#dormancy)). Per-league Polymarket identifiers live in `odds_lambda.polymarket_sports.POLYMARKET_SPORTS`. `odds_core.config.Settings` composes one section per concern and reads the environment and `.env`. One other class does: `odds_lambda.oddsportal_feeds.FeedPaceSettings` (`ODDSPORTAL_FEED_INTERVAL_SECONDS`), because every edit of `odds_core.config` changes the registered rules' [hashes](../evaluation/candidate-rules.md#rule-pinning). Each section is a plain `odds_core.config.ConfigSection` model whose `env_prefix` class variable names its variables, so `Settings(_env_file=None)` keeps `.env` out of every section and a section built directly (such as `odds_core.config.AlertConfig(alert_enabled=True)` in a test) reads nothing but its arguments. `odds_core.config.get_settings()` returns a cached instance and `odds_core.config.reset_settings_cache()` clears it. `odds_core.config.Settings.alerts_deliverable` is the one switch the alert paths read: `alert_enabled` and not `SCHEDULER_DRY_RUN`. The variable template is described in [Databases and environments](databases-and-environments.md#environments). The `project_root` field of `odds_core.config.Settings` is the repo root derived from the file location. To add a field, see [Set up and run locally](howto-add-setting.md).

`ODDS_API_KEYS` and `ODDS_API_KEY` are both optional; settings import without either of them, and `odds_lambda.data_fetcher.TheOddsAPIClient` raises `ValueError` at construction when neither is set and no key is passed to it as an argument, or when a sport's key index (`ODDS_API_KEY_INDEX_BY_SPORT`, a JSON object; NBA is 1, every other sport 0) has no key ([keys](../collection/odds-api-client.md#retry-and-keys)). `REGIONS` takes effect only for a league with no configured books, since the API gives named books priority, and for a request that passes an empty `bookmakers` list (`odds_lambda.data_fetcher.TheOddsAPIClient.get_odds` then omits the `bookmakers` parameter); the client then refuses regions that share book keys ([shared keys](../collection/sport-and-market-keys.md#odds-api-scope)). No setting holds a key's plan size; the client reads it from each response's quota headers ([cost per call](../collection/odds-api-client.md#cost-per-call)). `odds backfill exchange-totals` spends the acquisition key too ([exchange totals](../collection/odds-api-backfill.md#exchange-totals)).

Model and feature settings (`target_type`, `sharp_bookmakers`) are not here: they live in the training YAML ([Training config](../modelling/training-config.md)).

## Sections

| Attribute | Class | Env names | Owning page |
|---|---|---|---|
| `api` | `odds_core.config.APIConfig` | `ODDS_API_KEY`, `ODDS_API_KEYS`, `ODDS_API_KEY_INDEX_BY_SPORT`, `ODDS_API_ACQUISITION_KEY_INDEX` (unset by default; `odds backfill execute` and `odds backfill probe` need it), `ODDS_API_BASE_URL` | [Odds API client](../collection/odds-api-client.md) |
| `database` | `odds_core.config.DatabaseConfig` | `DATABASE_URL`, `DATABASE_POOL_SIZE`; `AGENT_DATABASE_URL` as `agent_url` ([Database role](../agent/agent-run-job.md#database-role)), `WEB_DATABASE_URL` as `web_url` ([the web database role](databases-and-environments.md#the-web-database-role)), `PROD_DATABASE_URL` and `LOCAL_DATABASE_URL` as `prod_url` and `local_url` ([copy production data](howto-copy-production-data.md)) | [Databases and environments](databases-and-environments.md) |
| `data_collection` | `odds_core.config.DataCollectionConfig` | `SPORTS` (default: EPL, MLB and NBA), `BOOKMAKERS`, `MARKETS`, `REGIONS` (bare) | [Sport, market and book keys](../collection/sport-and-market-keys.md) |
| `scheduler` | `odds_core.config.SchedulerConfig` | `SCHEDULER_BACKEND` (`local` or `aws`), `_DRY_RUN`, `_LOOKAHEAD_DAYS`, `_BOOTSTRAP_JOBS` | [Local scheduler](../scheduling/local-scheduler.md) |
| `aws` | `odds_core.config.AWSConfig` | `AWS_REGION`, `AWS_LAMBDA_ARN`, `AWS_RULE_PREFIX` | [Scheduler backends](../scheduling/scheduler-backends.md) |
| `data_quality` | `odds_core.config.DataQualityConfig` | `ENABLE_VALIDATION` (bare), read only in `odds_lambda.ingestion.OddsIngestionService.ingest_sport` (Odds API ingestion, which resolves each listed event, an `odds_core.api_models.ApiEvent`, through the event resolver and drops one of a league other than MLB listed under way that matches no stored event), whose `validate` argument overrides it (its `keep` argument narrows the listed games it resolves) | [Odds validation](../storage/odds-validator.md) |
| `alerts` | `odds_core.config.AlertConfig` | `DISCORD_WEBHOOK_URL`, `ALERT_ENABLED`, `DEAD_MANS_SWITCH_URL` (see [dead-man's switch](../operations/health-monitor.md#dead-mans-switch)), thresholds (stale data uses `STALE_DATA_HOURS` as a floor, `STALE_CADENCE_MULTIPLIER` and `STALE_LAST_INTERVAL_MULTIPLIER` times each job's cadence, `STALE_REMINDER_MINUTES` between repeats, `BETFAIR_CLOSE_LOOKBACK_HOURS` for the missing-Betfair-close check, see [health monitor](../operations/health-monitor.md#stale-data-check) and [Betfair close check](../operations/health-monitor.md#betfair-close-check)), `HEARTBEAT_EXPECTATIONS` (bare, hours per compound job name such as `fetch-espn-games`, 2 to 49 by default) | [Alerts](../operations/alerts.md) |
| `backup` | `odds_core.config.BackupConfig` | `BACKUP_REMOTE`, `BACKUP_KEEP_DAILY`, `BACKUP_KEEP_WEEKLY`; `ODDS_BACKUP_DIR` as `dir`, shared with `scripts/backup-prod-db.sh` | [Nightly database backup job](database-backup-job.md) |
| `agent` | `odds_core.config.AgentConfig` | `AGENT_MODEL`, the model of the agent subprocess (default `claude-sonnet-4-6`) | [Agent runtime](../agent/agent-run-job.md#runtime) |
| `logging` | `odds_core.config.LoggingConfig` | `LOG_LEVEL`, `LOG_FILE` | [Code conventions](code-conventions.md#logging) |
| `polymarket`, `betfair` | `odds_core.config.PolymarketConfig`, `odds_core.config.BetfairConfig` | `POLYMARKET_GAMMA_BASE_URL`, `POLYMARKET_CLOB_BASE_URL`, `POLYMARKET_ENABLED`, `BETFAIR_*` (neither has a sport list; a job's sport comes from its compound name) | [Polymarket odds snapshots](../collection/polymarket-odds-snapshots.md) (series and tag IDs and team naming are per league in `odds_lambda.polymarket_sports.POLYMARKET_SPORTS`, not settings), [Betfair Exchange](../collection/betfair-exchange.md) |

A section reads `<env_prefix><FIELD>` for each field, and a field with a string `validation_alias` (such as `AGENT_DATABASE_URL` or `ODDS_BACKUP_DIR`) reads that full name instead. Nine sections carry an env prefix and three are bare (`SPORTS`, `ALERT_ENABLED`, `HEARTBEAT_EXPECTATIONS` as raw JSON). An exported variable overrides the same name in `.env`, and a section instance passed to `odds_core.config.Settings` as an argument overrides both.

## List fields and the template

List fields (`SPORTS`, `MARKETS`, `REGIONS`, `SCHEDULER_BOOTSTRAP_JOBS`) are parsed as JSON arrays, and `BOOKMAKERS` as a JSON object of sport key to book list that replaces the whole default map; a comma-separated value makes `odds_core.config.get_settings()` raise `SettingsError`. The template leaves these fields commented out ([Databases and environments](databases-and-environments.md#environments)). `odds_core.config.SchedulerConfig` generates the code default for `SCHEDULER_BOOTSTRAP_JOBS` from `odds_core.job_specs.default_bootstrap_jobs`: the production job set, which includes `run-candidates`, `fetch-injuries`, `fetch-mlb-results` and `backup-database`, with `agent-run` excluded by its record ([Where each job runs](../scheduling/job-deployment-matrix.md#where-each-job-runs)).

## Schedule profiles

Two committed files hold the settings that decide which leagues are collected and which jobs run. They hold no secrets, which `tests/unit/test_schedule_profile.py` checks along with the exact job names each gives.

- `schedules/production.env` is the documented production schedule: `SPORTS`, `SCHEDULER_BOOTSTRAP_JOBS` and `BETFAIR_ENABLED`.
- `schedules/aws.env` goes on top of it for the [AWS collector](../operations/aws-collector.md). It leaves out `run-candidates`, `backup-database` and the two OddsPortal jobs. A list setting replaces the whole list, so it repeats the jobs it keeps. `check-health` comes last, because the scheduler starts jobs in this order and the check reports a job that has never been booked.

Load them by naming the files, relative to the repo root, in `UV_ENV_FILE`, which every `uv run` reads ([uv](https://docs.astral.sh/uv/reference/environment/#uv_env_file)):

```bash
export UV_ENV_FILE=schedules/production.env                        # production
export UV_ENV_FILE="schedules/production.env schedules/aws.env"    # AWS
uv run odds scheduler info
```

uv puts the values in the process environment, so they override `.env`. A later file overrides an earlier one, and a variable already exported overrides both. A missing file fails the command. JSON values need single quotes, because uv strips the double quotes of an unquoted value. A command started without `uv run` does not load a profile.

The production host has not adopted the profile: its `.env` sets its schedule, which may differ. Setting the variable in the scheduler's unit is [an optional install step](../scheduling/howto-run-scheduler-service.md#install-the-unit).

## Read at import

- `odds_core.alerts.alert_manager` snapshots `ALERT_ENABLED` and the webhook at import (#457).

## Variables read outside Settings

These are read with `os.getenv`. pydantic-settings reads `.env` relative to the working directory but never exports it to the process environment, so they must be exported in the shell:

- `LAMBDA_ARN` and `RULE_PREFIX` on the deployed Lambdas (`odds_lambda.scheduling.backends.aws`, whose schedule expressions are UTC); a local `odds scheduler list-jobs --backend aws` uses the prefixed `AWS_LAMBDA_ARN` and `AWS_RULE_PREFIX` through `odds_core.config.AWSConfig`.
- `AWS_LAMBDA_FUNCTION_NAME` (`odds_core.database`), which switches an engine built while it is set and non-empty to `NullPool` ([Engine creation](databases-and-environments.md#engine-creation)).

## Related

- [About the system and its pivots](project-overview.md) — where config sits in the stack
- [Sport, market and book keys](../collection/sport-and-market-keys.md) — what `SPORTS` accepts
- [Code conventions](code-conventions.md) — logging rules
