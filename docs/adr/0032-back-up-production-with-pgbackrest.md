---
status: accepted
---

# Back up production with pgBackRest

## Context

- Every production backup is a full, single-threaded `pg_dump`: the nightly job, the dump `deploy.sh` takes before a pending migration, and the one taken by hand before any other write.
- Dumps grew from 0.1 GB to 7 GB in six weeks, mostly from backfills (#1045). In late December 2026 a nightly dump took 37 to 75 minutes, and the pre-deploy dump of 2026-12-29 took 100 minutes.
- `deploy.sh` stops the scheduler before its dump, so a deploy with a migration stops collection for that long. Prices missed then mostly have no historical source.
- The dumps have filled the host's disk (#1045), and their load is a suspect in the host's outages (#1046).

## Decision

Made by the user on 2026-12-29.

- **pgBackRest backs up the production Postgres server** to the off-host object store: periodic full backups, incremental backups between them, and continuous archiving of the write-ahead log (WAL).
- **A write to production is preceded by a named restore point, not a dump.** The write starts only once a full backup exists and the WAL holding the restore point is in the object store. This covers `deploy.sh` before a migration and any write by hand.
- **Production runs an image built from the official Postgres image with pgBackRest added,** because Postgres runs the archive command inside its own container. The major version and the data volume do not change.
- **Only production archives.** Development machines and the AWS collector use the same Compose service without archiving.
- **The `pg_dump` backups stay until a pgBackRest restore has been proven** on a copy of production.

Alternatives considered: a parallel or lighter-compressed `pg_dump`, which still reads the whole database each time and helps only if the CPU is the limit, which was not measured; and moving old payloads out of the database, which changes the data model and leaves every backup full.

## Consequences

- A deploy's backup step no longer grows with the database, and production can be restored to any moment the kept backups and WAL cover.
- A restore replaces the whole Postgres server, not one table or database. Recovering part of the data means restoring to a scratch server and copying from it.
- Backups depend on the archive. When uploads fail, WAL collects on the host's disk, so failed archiving needs an alert.
- Full backups still read every file, so they stay the heaviest load.
- The image is rebuilt to take Postgres patch releases, and its Debian release is pinned, because a change of collation library can corrupt text indexes.
- A physical backup restores only into the same Postgres major version. A major upgrade needs its own dump or `pg_upgrade`, then a new full backup.

## Evidence

- Issues: #1070 (this change), #734 (nightly off-host dumps), #1045 (dump sizes and disk use), #1046 (host outages).
- Code: `scripts/backup-prod-db.sh`, `deploy.sh`, `odds_lambda.jobs.backup_database`.
- [pgBackRest user guide](https://pgbackrest.org/user-guide.html) and [configuration reference](https://pgbackrest.org/configuration.html).
