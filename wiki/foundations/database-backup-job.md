---
type: reference
title: Nightly database backup job
description: What the backup-database job does each night, when it takes a full backup, how long backups are kept, and how a failed or missing backup or stopped WAL archiving is reported.
sources:
  - odds_lambda.jobs.backup_database
  - odds_lambda.health_readers.archiving_enabled
  - odds_lambda.health_readers.read_wal_archiving
  - odds_lambda.health_readers.WalArchiving
  - odds_lambda.health_readers.WAL_ARCHIVE_MAX_AGE
  - deployment/postgres/pgbackrest.conf
mentions:
  - odds_core.alerts.job_alert_context
  - odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats
  - odds_lambda.health_monitor.HealthMonitor.check_wal_archiving
status: draft
---

# Nightly database backup job

`backup-database` (`odds_lambda.jobs.backup_database.main`) runs a [pgBackRest](https://pgbackrest.org/user-guide.html) backup of the production Postgres server every night, into the object store that also receives its write-ahead log (WAL) ([ADR-0032](../../docs/adr/0032-back-up-production-with-pgbackrest.md)). A backup and the WAL after it restore the server to any later moment, so the job bounds how much WAL a restore replays; it does not bound what a lost host loses. Restoring is on [Back up and restore](howto-back-up-production-database.md#restore).

It is a global job (not `per_sport`) with the cron `0 5 * * *`, the `cron` field of its `odds_core.job_specs.JobSpec` record in `odds_core.job_specs.JOB_SPECS`, and it is among the default `odds_core.config.SchedulerConfig.bootstrap_jobs` ([Where each job runs](../scheduling/job-deployment-matrix.md#where-each-job-runs)).

## Flow

1. **Gate.** Under `SCHEDULER_DRY_RUN` (the deploy smoke) it logs `backup_dry_run_skipped` and returns. On a server whose `archive_mode` is off (`odds_lambda.health_readers.archiving_enabled`), which is every one but [production](databases-and-environments.md#environments), it logs `backup_skipped_no_archiving` and returns. Neither writes a heartbeat.
2. **Choose the type.** It lists the backups with `pgbackrest info`, and fails if the repository cannot be read. It takes a full backup when there is none or the newest full started at least 7 days ago, counted in UTC days (`odds_lambda.jobs.backup_database.FULL_EVERY`), and an incremental otherwise (`odds_lambda.jobs.backup_database.next_type`). An incremental stores what changed since the newest backup.
3. **Back up.** It runs `pgbackrest backup` inside the compose `postgres` container. pgBackRest uploads the backup, then [expires](#retention) old ones.
4. **Check.** It lists the backups again and fails unless a new one is there. A backup in which pgBackRest found invalid page checksums does not count (`odds_lambda.jobs.backup_database.parse_backups`).

Steps 2 to 4 run inside `odds_core.alerts.job_alert_context("backup-database")`: a failure raises with pgBackRest's error, which sends the critical `job_failure:backup-database` and writes no heartbeat ([Alerts](../operations/alerts.md#delivery)), and a clean run writes `heartbeat:backup-database`.

**When the scheduler stops.** The backup is a process of the container, so it finishes even when the scheduler that started it crashes or the job is cancelled; that run writes no heartbeat. The container ends a backup that runs longer than `odds_lambda.jobs.backup_database.BACKUP_TIMEOUT`, which is just under the job's `odds_core.job_specs.JobSpec.timeout` (2 h) ([Local scheduler](../scheduling/local-scheduler.md#scheduling-primitives)).

The job shells out to `docker compose`, so it runs only on the production host, as the user of `odds-scheduler.service` ([scheduler service](../scheduling/howto-run-scheduler-service.md)).

## Retention

`deployment/postgres/pgbackrest.conf` holds the retention, which pgBackRest applies after each backup: 56 days of full backups, the incrementals that depend on them, and the WAL since the oldest one kept. The newest full backup older than that also stays, so there is always one to restore any moment of the last 56 days from. Nights that failed never expire the last good backups.

The object store's credentials are in `.env.pgbackrest` on the production host ([set up](howto-back-up-production-database.md#set-up-the-repository)).

## Missing backups

The job's `heartbeats` entry allows 26 hours between runs (`odds_core.config.AlertConfig.heartbeat_expectations`), so the hourly health check sends `missing_heartbeat:backup-database` after a day plus slack without a clean run (`odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats`; [Heartbeats](../operations/health-monitor.md#heartbeats)). Like every heartbeat expectation it stays silent until the job's first clean run.

## WAL archiving

On a server that archives, the health check also reads `pg_stat_archiver` (`odds_lambda.health_readers.read_wal_archiving`, `odds_lambda.health_monitor.HealthMonitor.check_wal_archiving`) and sends the critical `wal_archiving` when the last attempt failed, or when nothing has been archived for `odds_lambda.health_readers.WAL_ARCHIVE_MAX_AGE` while Postgres was up. Production closes a WAL segment at least every 5 minutes while it writes (`archive_timeout` in `docker-compose.production.yml`).

While uploads fail, a lost host loses everything written since the last archived segment, and the WAL collects in the data volume until they succeed. `/var/log/pgbackrest` in the container says why they fail.

## Related

- [Back up and restore the production database](howto-back-up-production-database.md)
- [Databases and environments](databases-and-environments.md)
- [Health monitor](../operations/health-monitor.md)
