---
type: howto
title: Add a setting
description: Steps to add a configuration setting so it loads from .env and reaches the production host.
sources:
  - odds_core.config.Settings
  - odds_core.config.ConfigSection
  - .env.example
  - deployment/aws/terraform/lambda.tf
  - deployment/aws/terraform/variables.tf
status: stable
---

# Add a setting

How settings are structured and which variables bypass them is in [Configuration](configuration.md).

1. **Add the field** to the right settings class `odds_core.config.Settings` composes (job bootstrap membership, per-sport allowlists (`sports`) and heartbeat defaults (`heartbeats`) belong in the `odds_core.job_specs.JobSpec` records of `odds_core.job_specs.JOB_SPECS`, as does a job's on/off predicate (`enabled`, taking the `odds_core.config.Settings`); `odds_core.config.SchedulerConfig.bootstrap_jobs` and `odds_core.config.AlertConfig.heartbeat_expectations` are operator overrides) (a derived switch such as `odds_core.config.Settings.alerts_deliverable` is a property on `odds_core.config.Settings`, not a field) with a type and a default (a credential that deployments may supply one of two ways, such as `odds_core.config.APIConfig.key` and `odds_core.config.APIConfig.keys`, defaults to `None`; [credential handling](../collection/odds-api-client.md#retry-and-keys)), plus a description (a dict default such as `odds_core.config.AlertConfig.heartbeat_expectations` maps compound job names (such as `fetch-polymarket-odds-epl`, `fetch-odds-epl`, `fetch-oddsportal-nba`, `fetch-injuries-nba`, or a global job's bare name such as `fetch-mlb-results`) to allowed hours rather than holding a scalar). The Betfair-close lookback hours is a setting on `odds_core.config.AlertConfig`; the repeat interval of a job-failure alert and of every health-monitor warning is `stale_reminder_minutes` there; per-source stale-data thresholds are not settings either: they are the job's cadence times the multipliers in `odds_core.config.AlertConfig` ([Stale-data check](../operations/health-monitor.md#stale-data-check)). Per-sport identifiers such as Polymarket series IDs are not settings; they live in a per-sport map beside their client ([Polymarket odds snapshots](../collection/polymarket-odds-snapshots.md#sport-config-and-discovery)).
   - A section with an `env_prefix` reads `<PREFIX><FIELD>`; a bare section reads the upper-cased field name; `odds_core.config.PolymarketConfig.enabled` is `POLYMARKET_ENABLED` ([Sections](configuration.md#sections)).
   - A new section subclasses `odds_core.config.ConfigSection`, sets its `env_prefix` class variable, and becomes a field of `odds_core.config.Settings`, which finds it by that base class. It is never a `BaseSettings`: only `odds_core.config.Settings` reads the environment, except `odds_lambda.oddsportal_feeds.FeedPaceSettings`, kept apart because an edit of `odds_core.config` changes every registered rule's hash ([rule pinning](../evaluation/candidate-rules.md#rule-pinning)).
2. **Add it to `.env.example`**, which documents the settings, the `COMPOSE_FILE` variable Docker Compose reads, and how to provision the restricted database roles (for example the `bets`, `briefs` and `agent_wakeups` grants of the agent role), and is not their source of defaults. When a field is removed, remove its setting from the template in the same change.
   - Write list fields as JSON arrays and dict fields (such as `BOOKMAKERS` or `ODDS_API_KEY_INDEX_BY_SPORT`) as JSON objects; a comma-separated list makes `odds_core.config.get_settings` raise. A setting with a usable default, such as `AGENT_MODEL`, goes in commented out, so a copy of the template keeps the code default ([List fields and the template](configuration.md#list-fields-and-the-template)). A setting with no default that a command needs before it runs, such as `ODDS_API_ACQUISITION_KEY_INDEX`, also goes in commented out, with a note that the command refuses to run until it is set.
   - The configuration unit tests load the template with and without its commented assignments enabled, so run them after editing it. Their env-name table (`ENV_VAR_MAPPING` in `tests/unit/test_config.py`) must list every section field, and a test fails when one is missing, so add the new variable there too.
3. **Set it on the production host** if it needs a non-default value (such as `DEAD_MANS_SWITCH_URL`): add it to the `.env` in the production host's repo checkout, which `odds-scheduler.service` reads, then redeploy ([Run the scheduler as a systemd service](../scheduling/howto-run-scheduler-service.md)).
4. **Read it through Settings.**
   - A variable read with `os.getenv` bypasses `.env` ([Configuration](configuration.md#variables-read-outside-settings)). A variable without the section's prefix, such as `AGENT_DATABASE_URL` and `WEB_DATABASE_URL` on `odds_core.config.DatabaseConfig` or `ODDS_BACKUP_DIR` on `odds_core.config.BackupConfig` (shared with a shell script), takes its full name as the field's `validation_alias`.

## Related

- [Configuration](configuration.md)
- [Set up and run locally](howto-develop-locally.md)
