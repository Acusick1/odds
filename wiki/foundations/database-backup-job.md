---
type: reference
title: Nightly database backup job
description: What the backup-database job does each night, its settings, how it checks free space, which nightly and labelled dumps its retention keeps on the host and the remote, and how a failed or missing backup is reported.
sources:
  - odds_lambda.jobs.backup_database
  - odds_core.config.BackupConfig
  - scripts/backup-prod-db.sh
  - odds_core.disk
mentions:
  - odds_core.alerts.job_alert_context
  - odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats
  - odds_lambda.health_monitor.HealthMonitor.check_disk_space
status: draft
---

# Nightly database backup job

`backup-database` (`odds_lambda.jobs.backup_database.main`) dumps the production database every night and copies the dump off the production host with [rclone](https://rclone.org/docs/), to an S3-compatible object store. It is a global job (not `per_sport`) with the cron `0 5 * * *`, the `cron` field of its `odds_core.job_specs.JobSpec` record in `odds_core.job_specs.JOB_SPECS`, whose `heartbeats` entry allows 26 hours between runs, and it is among the default `odds_core.config.SchedulerConfig.bootstrap_jobs`, so the production scheduler runs it ([Where each job runs](../scheduling/job-deployment-matrix.md#where-each-job-runs)). Restoring a dump is on [Back up and restore](howto-back-up-production-database.md#restore-from-the-off-host-copy).

## Flow

1. **Gate.** With `BACKUP_REMOTE` unset the job logs `backup_remote_not_configured` and returns, writing no heartbeat and sending no alert. Under `SCHEDULER_DRY_RUN` (the deploy smoke) it logs `backup_dry_run_skipped` and returns.
2. **Free-space check** (`odds_lambda.jobs.backup_database.check_free_space`). The job needs `free_space_factor` times the size of the newest dump in the directory, at least `free_space_floor_gb`. If the filesystem holding the backup directory, or any path in `DISK_WATCH_PATHS`, has less free, the job raises `odds_lambda.jobs.backup_database.InsufficientSpace` naming the path, its free space and the space needed, before any dump is written. `scripts/backup-prod-db.sh` makes the same check with the same variables, so `deploy.sh` and hand-run dumps are covered too ([Back up](howto-back-up-production-database.md#back-up)).
3. **Dump.** It runs `scripts/backup-prod-db.sh nightly` with `ODDS_BACKUP_DIR` set to the job's directory. The script writes and checks `odds-nightly-<UTC timestamp>.dump` and prints its path on stdout.
4. **Upload.** `rclone copyto` copies the dump to `<remote>/<file name>`, where `<remote>` is `BACKUP_REMOTE`.
5. **Sweep labelled dumps.** It lists `<remote>/<labelled_prefix>` once with `rclone lsf --files-only` and copies every labelled dump in the directory that the listing lacks, so a labelled dump is uploaded once.
6. **Prune remote nightlies** with `rclone deletefile`, by the [retention](#retention).
7. **Prune remote labelled dumps** older than `remote_labelled_days`.
8. **Prune local nightlies** beyond the newest `keep_local_nightly`, only those the step 6 listing showed on the remote.
9. **Prune local labelled dumps** older than `local_labelled_days`, only those on the remote.

Steps 2 to 9 run inside `odds_core.alerts.job_alert_context("backup-database")`. A failed check, dump, upload or prune raises with the command's stderr or the free-space figures, which sends the critical `job_failure:backup-database` and writes no heartbeat ([Alerts](../operations/alerts.md#delivery)); a labelled dump whose upload fails stays on the host. A run cancelled by the run timeout first sends the command's process group SIGTERM, then SIGKILL after `odds_lambda.jobs.backup_database.STOP_GRACE`, so no host-side dump or upload outlives it; the `pg_dump` inside the container ends when it next writes to the closed pipe. A clean run writes `heartbeat:backup-database`, so a heartbeat means tonight's nightly dump reached the remote and the labelled sweep succeeded. Nothing on the host is deleted unless the remote listing shows its copy. The run must finish within the job's `odds_core.job_specs.JobSpec.timeout` (2 h) ([Local scheduler](../scheduling/local-scheduler.md#scheduling-primitives)). The completion log `backup_completed` lists `uploaded_labelled` and, for each of remote and local, `pruned_*_nightly` and `pruned_*_labelled`.

The job shells out to `rclone` on the scheduler's `PATH` and to `docker compose`, so it runs only on the production host, as the user of `odds-scheduler.service` ([scheduler service](../scheduling/howto-run-scheduler-service.md)). rclone reads its remotes from that user's `~/.config/rclone/rclone.conf`; no bucket or credential is in the repo or in `.env`.

## Settings

`odds_core.config.BackupConfig`, the `odds_core.config.Settings.backup` section (`BACKUP_` prefix; [configuration](configuration.md#sections)):

| Env name | Field | Default | Meaning |
|---|---|---|---|
| `BACKUP_REMOTE` | `remote` | unset | rclone destination, such as `r2:odds-backups`; a remote name ending in `:` takes the file at its root |
| `ODDS_BACKUP_DIR` | `dir` | `~/backups` | local dump directory, shared with `scripts/backup-prod-db.sh` |
| `BACKUP_KEEP_DAILY` | `keep_daily` | 14 | days whose newest nightly dump is kept on the remote |
| `BACKUP_KEEP_WEEKLY` | `keep_weekly` | 8 | ISO weeks whose newest nightly dump is kept on the remote |
| `BACKUP_KEEP_LOCAL_NIGHTLY` | `keep_local_nightly` | 2 | newest nightly dumps kept on the host (at least 1) |
| `BACKUP_LOCAL_LABELLED_DAYS` | `local_labelled_days` | 7 | age after which a labelled dump on the remote is deleted from the host |
| `BACKUP_REMOTE_LABELLED_DAYS` | `remote_labelled_days` | 90 | age after which a labelled dump is deleted from the remote |
| `BACKUP_LABELLED_PREFIX` | `labelled_prefix` | `manual/` | remote prefix of labelled dumps |
| `BACKUP_FREE_SPACE_FACTOR` | `free_space_factor` | 2 | multiple of the newest dump's size that must be free |
| `BACKUP_FREE_SPACE_FLOOR_GB` | `free_space_floor_gb` | 5 | free space required when no dump exists |
| `DISK_WATCH_PATHS` | `odds_core.config.AlertConfig.disk_watch_paths` | empty | comma-separated paths the free-space check also measures; the [health check](../operations/health-monitor.md#disk-space-check) watches the same list |

## Retention

Every file in the directory is one of three classes by name (`odds_lambda.jobs.backup_database.parse_nightly`, `odds_lambda.jobs.backup_database.parse_labelled`), the timestamp being the one the script writes in `<YYYYmmddTHHMMZ>`:

- **Nightly:** `odds-nightly-<stamp>.dump`. `odds_lambda.jobs.backup_database.select_kept` keeps the newest dump of each of the `keep_daily` most recent UTC days that have a dump, and the newest of each of the `keep_weekly` most recent ISO weeks that have one, on the remote; a dump kept by either rule stays. Periods are counted among those that hold a dump, so nights the job failed never push the last good dumps out. The host keeps only the newest `keep_local_nightly`, and only deletes the rest once the remote holds them.
- **Labelled:** `odds-<label>-<stamp>.dump` for any other label, such as `pre-deploy-*` (taken by `deploy.sh` after pulling and before it runs a pending migration, and never for a Postgres recreate alone) or a hand-run `pre-<issue>`. They are copied to `<remote>/<labelled_prefix>` at the next nightly run, kept on the host for `local_labelled_days` and on the remote for `remote_labelled_days`, counted from the timestamp in the name. Retention is by age, not per label, because labels are free-form.
- **Other files** (logs, `.bak` copies, scripts, `.partial` files, and the legacy `odds-<stamp>-pre-<n>.dump` names) are never touched.

## Missing backups

`backup-database` has a 26 h entry in `odds_core.config.AlertConfig.heartbeat_expectations`, so the hourly health check sends `missing_heartbeat:backup-database` when no run has reached the remote for a day plus slack (`odds_lambda.health_monitor.HealthMonitor.check_job_heartbeats`, [Heartbeats](../operations/health-monitor.md#heartbeats)). Like every heartbeat expectation it stays silent until the job's first clean run, so a host where `BACKUP_REMOTE` was never set raises nothing.

## Related

- [Back up and restore the production database](howto-back-up-production-database.md)
- [Databases and environments](databases-and-environments.md)
- [Health monitor](../operations/health-monitor.md)
