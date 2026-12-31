---
type: howto
title: Back up and restore the production database
description: How to set up the backup repository, make a restore point before a write, check that production restores, and restore it in place or on a new host.
sources:
  - scripts/restore-point.sh
  - scripts/restore-check.sh
  - deploy.sh
  - docker-compose.production.yml
  - .env.pgbackrest.example
mentions:
  - odds_lambda.jobs.backup_database.main
status: draft
---

# Back up and restore the production database

Production is the Compose Postgres on the production host ([Databases and environments](databases-and-environments.md#environments)), and its data cannot be recreated from the repo. Run these steps on that host, or on its replacement when restoring there, from the repo root.

[pgBackRest](https://pgbackrest.org/user-guide.html) keeps backups and the write-ahead log (WAL) in an object store off the host, so production can be restored to any moment they cover. The [nightly job](database-backup-job.md) takes the backups. Every write that is not routine collection is preceded by a **restore point**, a named moment to go back to: [deploy.sh](../scheduling/howto-run-scheduler-service.md#redeploy) makes one itself before a pending migration, and you make one before anything else.

## Make a restore point

1. **Run the script before the write.** `./scripts/restore-point.sh <label>`, with a label naming what is about to write, such as `pre-712` for a PR's data fix. It takes seconds, whatever the size of the database.
   - It exits non-zero, and you must not write, unless a backup exists and the WAL holding the restore point is in the object store.
2. **Keep the line it prints,** the options that [restore](#restore) production to this point.

`deploy.sh` runs it before every pending migration, with the services stopped ([Redeploy](../scheduling/howto-run-scheduler-service.md#redeploy)). A deploy that only recreates the Postgres container or applies the `odds_web` role's grants makes none.

## Check that production restores

`./scripts/restore-check.sh` restores the newest backup and all archived WAL into a throwaway container and compares its row counts of `events`, `odds_snapshots`, `prices`, `candidate_decisions` and `bets` with production's. With the options a restore point printed after it, it restores to that point.

- It leaves rows newer than the restored copy out of production's counts, so the counts differ only by rows deleted since, and it exits non-zero when they do.
- It needs free disk for a second copy of the database, and reads all of it from the object store.
- The container archives nothing, publishes no port and is removed on exit. Production and the repository are only read.

## Restore

A restore replaces the whole Postgres server, with every database and role in it. To recover a few rows, restore into a scratch server on another port and copy them from there.

When a deploy failed with only the web UI down, the scheduler is already running on the new code and schema: do not restore.

> [!WARNING]
> Everything written after the moment you restore to is lost from production. If any of it matters, [make a restore point](#make-a-restore-point) first, so you can come back.

1. **Stop everything that writes.** `sudo systemctl stop odds-scheduler odds-web`, and end any agent session, whose MCP server holds connections to the database.
2. **Stop Postgres.** `docker compose stop postgres`.
3. **Restore the files.** `--delta` rewrites only those that differ:

   ```bash
   docker compose run --rm -T -u postgres --entrypoint pgbackrest postgres --stanza=odds --delta \
     <options the restore point printed> restore
   ```

   - For a moment without a restore point, the options are `--type=time --target='<YYYY-MM-DD HH:MM:SS+00>' --target-action=promote`. If production has been restored since that moment, add `--target-timeline=<n>`, or the restore silently follows the newer history. `<n>` is the first 8 hex digits, in decimal, of the WAL names `pgbackrest --stanza=odds info` shows for the backup before that moment.
   - For the newest state, give none.
4. **Start Postgres.** `docker compose up -d --wait postgres`. It replays the WAL up to the target, then accepts writes. If Compose calls the container unhealthy, replay is still running: follow it with `docker compose logs -f postgres`.
5. **Check it is ready.** `docker compose exec -T postgres psql -U postgres -d odds -Atc 'select pg_is_in_recovery()'` prints `f`, and `docker compose exec -T -u postgres postgres pgbackrest --stanza=odds check` succeeds, so the restored server archives.
6. **Take a backup.** `uv run odds scheduler run-once backup-database`. A restore starts a new timeline, and `scripts/restore-point.sh` refuses until a backup of it exists.
7. **Check out the matching code,** the code that was running at that moment. For a `pre-deploy-*` restore point the failed `deploy.sh` printed the commands.
   - If the service units name a [schedule profile](configuration.md#schedule-profiles), that commit must hold the file, or the services will not start.
   - `uv run alembic current` then names that commit's newest revision.
8. **Start the services.** `sudo systemctl start odds-scheduler odds-web`, then `uv run odds scheduler list-jobs`.

### On a new host

1. **Set up the checkout** and its `.env`, with `COMPOSE_FILE` set as `.env.example` shows, and the repository's credentials ([step 2](#set-up-the-repository)).
2. **Restore into the empty volume,** without starting Postgres first: step 3 above for the newest state, without `--delta`.
3. **Continue from step 4 above.**

> [!WARNING]
> Never start a second server that archives while the old host still runs: both would write WAL to the same repository.

## Set up the repository

Once, for a new object store or production host.

1. **Create the bucket and a token.** In Cloudflare R2, create a private bucket and an API token with read and write access to that bucket only.
2. **Fill in the credentials.** Copy `.env.pgbackrest.example` to `.env.pgbackrest`, mode 600, on the production host.
3. **Select the production Compose file.** Set `COMPOSE_FILE` in `.env` as `.env.example` shows, then, on a running host, `./deploy.sh`, which recreates Postgres with archiving on.
4. **Create the stanza** straight away, for a new bucket only: `docker compose exec -T -u postgres postgres pgbackrest --stanza=odds stanza-create`. Until it exists, archiving fails and the WAL collects on disk.
5. **Take the first backup.** `uv run odds scheduler run-once backup-database`, then [check that it restores](#check-that-production-restores).

## Related

- [Nightly database backup job](database-backup-job.md)
- [Create and apply a database migration](howto-database-migration.md)
- [Run the scheduler as a systemd service](../scheduling/howto-run-scheduler-service.md)
