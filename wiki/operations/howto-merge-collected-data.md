---
type: howto
title: Merge collected data into production
description: Add an AWS collector dump to the production database — fetch it, restore it to a scratch database, match the migrations, back up, dry-run, merge and read the result — and what the merge does with data both databases hold.
sources:
  - odds_cli.commands.merge_collected
  - odds_lambda.merge_collected
  - odds_lambda.merge_collected_context
status: stable
---

# Merge collected data into production

The [AWS collector](aws-collector.md) stores its database as dumps in S3. `odds merge collected` adds one dump's data to the production database and replaces nothing already there. Merge the final dump where you can. Merging a later one afterwards adds what is new. The scheduler can keep running.

Run the steps on the production host, from the repo root, unless one says otherwise.

## Merge a dump

1. **Fetch the dump.** On a machine signed in to the AWS account, list the dumps and download one:

   ```bash
   aws s3 ls s3://odds-collector-dumps-<account id>/dumps/
   aws s3 cp s3://odds-collector-dumps-<account id>/dumps/<file>.dump .
   ```

   The newest is last, and `down` prints the name of the final one. Copy the file to the production host.
2. **Restore it to a scratch database** beside production's:

   ```bash
   docker compose exec -T postgres createdb -U postgres scratch_dump
   docker compose exec -T postgres pg_restore -U postgres -d scratch_dump --no-owner --no-privileges < <file>.dump
   ```

   Below, `<production URL>` is `DATABASE_URL` from the host's `.env`, and `<scratch URL>` is the same with `scratch_dump` as the database name.

3. **Compare the migrations.** The dump's name ends with its migration. Print production's:

   ```bash
   docker compose exec -T postgres psql -U postgres -d odds -Atc 'select version_num from alembic_version'
   ```

   The merge refuses two that differ.
   - If production is behind, [deploy](../scheduling/howto-run-scheduler-service.md#redeploy) it, then go on.
   - If the dump is behind, [bring it up to date](#bring-an-older-dump-up-to-date), then restore the new file instead.
4. **Make a restore point.** `./scripts/restore-point.sh pre-merge` ([restore points](../foundations/howto-back-up-production-database.md#make-a-restore-point)).
5. **Dry-run.** It does the whole merge, rolling each [event](../foundations/glossary.md#event) back, so its counts are the real ones:

   ```bash
   LOG_LEVEL=WARNING uv run odds merge collected --source <scratch URL> --target <production URL> --dry-run
   ```

6. **Read what it lists** ([problems](#what-it-reports)). Fix what needs fixing, then run the same command without `--dry-run`.
7. **Drop the scratch database.** `docker compose exec -T postgres dropdb -U postgres scratch_dump`.

Open [bets](../foundations/glossary.md#bet) on events that gained a result settle on the next [run-candidates](../evaluation/run-candidates-job.md#one-run) run.

## Bring an older dump up to date

Do this on a development machine, never on the production host, at the commit production runs. With the local Compose Postgres up:

1. Create `scratch_dump` and restore the dump into it, as in step 2 above.
2. Migrate it: `DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/scratch_dump uv run alembic upgrade head`.
3. Dump it again: `docker compose exec -T postgres pg_dump -U postgres -Fc scratch_dump > <file>-migrated.dump`.

## What it reports

The command exits 1 when it lists a refused event, a conflicting result or a failure. Everything else is still merged. After a fix, run the merge again.

| Listed | Cause | What to do |
|---|---|---|
| Id left out | The event holds another id from that source, which is kept. The refusal is also recorded in `data_quality_logs` | Nothing |
| Kick-off moved | The collected kick-off replaced production's | Check any that looks wrong |
| Finished game whose kick-off differs | The two are less than an hour apart, and production's is kept | Check the start only if the closing prices matter for it |
| Event refused: the source stores the game as several events | Copies in the dump | `DATABASE_URL=<scratch URL> uv run odds events merge-twins --apply` |
| Event refused: its ids are held by several target events | Copies in production | If they are one game, back up, then `uv run odds events merge <keep id> <drop id> --apply` ([event merge](../storage/event-merge.md)) |
| Event refused: the target event is already matched by another source event | The dump holds two events of the pair, more than 2 h apart | If they are one game, `DATABASE_URL=<scratch URL> uv run odds events merge <keep id> <drop id> --apply` |
| Event refused: another `gamePk`, or an MLB event with none | It is a different game, or the dump's event was never assigned one | [Assign the `gamePk`](../storage/howto-assign-mlb-game-pks.md) in the database that has it wrong or missing |
| Result conflicts | Production has another score, a status that takes no result, or a kick-off an hour or more away. Production's event is kept, and any result it lacks is not added | Check the game by hand |
| Failed | The event or table was rolled back | Read the error |

> [!WARNING]
> Without the scratch URL in front, `odds events` commands change production.

## What it merges

`odds_lambda.merge_collected.CollectedDataMerger` writes each event in one transaction, then each context table (`odds_lambda.merge_collected_context`) in one.

- **Events** are matched by external id, then by the [event resolver](../storage/event-resolver.md)'s rules: `gamePk` for MLB, else league, teams and kick-off. An event production lacks is created as collected.
- **[Snapshots](../foundations/glossary.md#snapshot)** are added, with their prices, quarantined prices and payloads, when the event has none of the same [source](../foundations/glossary.md#source), market and time. They keep their original times, so a backtest sees each price from when it was collected.
- **Kick-offs** are offered to `odds_lambda.storage.event_kickoff.move_kickoff`, for the best-ranked source the collected event has an id from ([kick-off authority](../storage/kickoff-authority.md)). A finished game's is offered when it is later than the stored one and nothing shows that production has heard since, also when production has already settled the event at a kick-off an hour or more away. A snapshot from an earlier merge counts as production having heard, so when a game moves between two merged dumps, the second merge keeps the old kick-off and lists the difference. Any other is offered only when the collector learned it after production last updated the event or stored a snapshot of it from a ranked source. In doubt production's stays, and its own jobs correct an upcoming game.
- **Results and statuses** follow the [allowed moves](../collection/event-status-lifecycle.md#allowed-moves). A result is added when the two kick-offs are less than an hour apart, and any other status only when they are equal.
- **Injury reports and probable pitchers** are added when missing. A stored injury report that names no event is linked to its event.
- **ESPN games** are added when missing. A stored one is updated only when the collected version is further on, from scheduled to in play to finished, since its rows do not record when they last changed.

Nothing else is merged: not the scheduler's tables, job runs, alert history or fetch logs, nor bets, [decisions](../foundations/glossary.md#decision) or briefs. The merge itself takes no decision and places no bet.

## Related

- [Collect on AWS while production is unreachable](howto-collect-on-aws.md)
- [Databases and environments](../foundations/databases-and-environments.md)
