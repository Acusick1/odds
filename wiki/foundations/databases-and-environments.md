---
type: reference
title: Databases and environments
description: The session factory and engine (NullPool in Lambda, pool sizes), the test, local, dev and production databases and the Neon archive, which variable points where, and the --db override.
sources:
  - odds_core.database
  - odds_core.database.async_session_maker
  - odds_core.config.DatabaseConfig
  - odds_lambda.jobs.agent_run._build_agent_subprocess_env
  - odds_cli.db_override.override_database_url
  - odds_web.db
  - odds_web.grants
  - odds_web.role_check
  - tests/conftest.py
  - docker-compose.yml
  - docker-compose.production.yml
  - deployment/postgres/Dockerfile
  - deployment/postgres/pgbackrest.conf
  - deployment/aws/terraform/terraform.tfvars.example
  - odds_cli.commands.copy_from_prod.copy_from_production
  - .env.example
  - odds_lambda.copy_from_production
  - .github/workflows/deploy-prod.yml
status: stable
---

# Databases and environments

All code gets sessions from one module-level function: `odds_core.database.async_session_maker`, used as `async with async_session_maker() as session`. It opens a session on the engine for the current `odds_core.config.get_settings()`. A session is never shared across async tasks. Everything is async (`asyncpg` URLs, `AsyncSession`).

## Engine creation

`odds_core.database` builds the engine on the first session, not at import, and builds a new one whenever `DATABASE_URL` or `DATABASE_POOL_SIZE` in `odds_core.config.get_settings()` differs from the engine's (`odds_core.database.get_engine`). The engine it replaces is dropped without being disposed. `tests/migration/conftest.py` replaces the module attribute `odds_core.database.async_session_maker` with a `NullPool` factory, which does not reach modules that already did `from odds_core.database import async_session_maker`. `odds_lambda.ingestion.OddsIngestionService` and `odds_lambda.event_sync.EventSyncService` bind `odds_core.database.async_session_maker` as their default `session_factory` when the module is imported, so the same applies to them unless a factory is passed; `odds_lambda.ingestion.OddsIngestionService.ingest_sport` opens one such session per kept game.

- If `AWS_LAMBDA_FUNCTION_NAME` is set when the engine is built: `NullPool`. Each handler call runs `asyncio.run`, which makes a new event loop, and pooled asyncpg connections bound to an old loop fail. The switch keys on that env var, not on the scheduler backend.
- Otherwise: `pool_size=DatabaseConfig.pool_size` (default 5, env `DATABASE_POOL_SIZE`) with hardcoded `max_overflow=10`, so a process opens up to `DATABASE_POOL_SIZE + 10` connections. No `pool_pre_ping` is set, so stale connections in a long-lived local process are not probed.
- Sessions use `expire_on_commit=False`.

`odds_core.config.DatabaseConfig` has `env_prefix` `DATABASE_`: `DATABASE_URL` (required, no default) and `DATABASE_POOL_SIZE` ([Configuration](configuration.md)). It also holds the optional `AGENT_DATABASE_URL`, `WEB_DATABASE_URL`, `PROD_DATABASE_URL` and `LOCAL_DATABASE_URL` under their full names, so `.env` sets them like any other setting. Importing any `odds_core` module therefore needs `DATABASE_URL` set ([Workspace packages](workspace-packages.md#odds-core)).

## Environments

| Environment | Database | Notes |
|---|---|---|
| Test | in-process PostgreSQL (py-pglite) on automatically allocated TCP ports | `tests/conftest.py` shares ready-before-socket startup across ordinary and legacy databases ([startup contract](test-suite.md#unit-and-integration-databases)), creates tables once per session, truncates all tables before each test, clears the candidate registry snapshot (and offers an empty registry directory to write candidates into), disables Discord alerts and the dead-man's switch ping, and holds the shared fixtures (Gamma EPL and NBA event builders, a recorded MLB Stats API schedule, a mocked Odds API events response, and mocked session and API client factories among them). Used by `tests/unit` and `tests/integration` ([Test suite](test-suite.md)). |
| Local | `odds` in Docker Compose `postgres:15`, host port 5433 | `docker compose up -d postgres`; `postgres/postgres` (`docker-compose.yml`) |
| Dev | remote managed Postgres, a Neon dev branch | CI/CD only, via `secrets.DATABASE_URL` |
| Production | `odds` in the production host's Docker Compose `postgres:15`, host port 5433 | written by the production host's scheduler and by the agent as `odds_agent` ([ADR-0008](../../docs/adr/0008-mini-pc-is-production.md)), read by the web UI as `odds_web` ([ADR-0020](../../docs/adr/0020-read-only-web-ui-on-the-production-host.md)) |
| AWS collector | `odds` in the Compose `postgres:15` of a temporary VM | exists only while the production host is unreachable and starts empty; its dumps go to S3 ([AWS collector](../operations/aws-collector.md)) |
| Neon archive | remote managed Postgres, the Neon main branch | frozen; the database the AWS Lambdas wrote to. Its EPL and MLB data was merged into production on 2026-10-17 (#483). |

Production is the Compose Postgres of a single local host, which its own processes reach through a local `DATABASE_URL`. A development machine never points `DATABASE_URL` at it ([AGENTS.md](../../AGENTS.md#constraints)).

The Compose service publishes port 5433 on the loopback address only (`docker-compose.yml`), so no other machine can connect to it directly. To read production from another machine, run `psql` on the host over SSH, or forward the port with `ssh -N -L 5434:127.0.0.1:5433 <production-host>` and connect to `localhost:5434`.

The `postgres` service sets `shm_size: 1g` (`docker-compose.yml`). Docker's default 64 MB `/dev/shm` is too small for the dynamic shared memory segments of parallel maintenance and queries on the large `prices` table, which fail with `could not resize shared memory segment`. It also preloads `pg_stat_statements` ([Query statistics](#query-statistics)). A container reads its definition only when it is created, so `deploy.sh` recreates the production container whenever the host's Compose files change its definition, with the scheduler and the web UI stopped ([Redeploy](../scheduling/howto-run-scheduler-service.md#redeploy)).

`docker-compose.production.yml` adds [pgBackRest](https://pgbackrest.org/) and WAL archiving to the service ([ADR-0032](../../docs/adr/0032-back-up-production-with-pgbackrest.md)). Only a production host whose `.env` sets `COMPOSE_FILE` to both files uses it; every other database, the AWS collector's included, runs the stock image without archiving. It takes the repository's bucket, endpoint and keys from `.env.pgbackrest` (`.env.pgbackrest.example`) and its other settings from `deployment/postgres/pgbackrest.conf`, which is built into the image with the CA certificates it verifies the store against. The image tag is a digest of `deployment/postgres`, so an edit there changes the definition; `tests/unit/test_production_compose.py` fails until the tag matches. When uploads fail, Postgres keeps running and its WAL collects in the data volume until they succeed; `/var/log/pgbackrest` in the container says why. Stopping the container during such a failure ends in a kill after Docker's grace period, because Postgres waits for a last archive attempt.

`.env.example` defines `LOCAL_DATABASE_URL`, `DEV_DATABASE_URL`, `PROD_DATABASE_URL` and sets `DATABASE_URL=${DEV_DATABASE_URL}`, so a fresh copy points at the shared dev database (`odds_core.config.DatabaseConfig.local_url` and `odds_core.config.DatabaseConfig.prod_url` read the first and third). Writing `${LOCAL_DATABASE_URL}` as the value of `DATABASE_URL` expands to an empty string, because the template defines `LOCAL_DATABASE_URL` below `DATABASE_URL`. The template's optional variables, the list settings included, are commented out so a copy keeps the code defaults ([List fields](configuration.md#list-fields-and-the-template)), and the configuration unit tests load it with and without its commented assignments enabled. The comments in its database section document how to provision the restricted `odds_web` role (`python -m odds_web.grants` applies its grants) and the restricted `odds_agent` role behind `odds_core.config.DatabaseConfig.agent_url`: `SELECT` everywhere, `INSERT, UPDATE` on `bets`, `briefs` and `agent_wakeups`, and write access to the APScheduler tables (`(inferred)`: the tables `odds_mcp.server.refresh_scrape` writes to through APScheduler) ([agent runtime](../agent/agent-run-job.md)). The full variable list, the backup and agent settings included, is in the template; other variables: [Configuration](configuration.md#sections); the Odds API keys, and the `ODDS_API_ACQUISITION_KEY_INDEX` a backfill needs before it runs: [keys](../collection/odds-api-client.md#retry-and-keys). On machines that already have a `.env`, `PROD_DATABASE_URL` names the Neon archive, not the production database. The Lambda function gets `DATABASE_URL` from Terraform, which takes the dev or production Neon connection string per environment (`deployment/aws/terraform/terraform.tfvars.example`; the provider is not verifiable from the repo beyond that template).

- Production migrates only through [deploy.sh](../scheduling/howto-run-scheduler-service.md#redeploy) on the production host, which pulls the code, loads the scheduler unit's [schedule profile](configuration.md#schedule-profiles) if it sets one, and runs `alembic upgrade head` before restarting the scheduler and the web UI ([migrations](howto-database-migration.md)). `.github/workflows/deploy-prod.yml` applies Terraform and migrates the Neon archive, and must not be run ([Where each job runs](../scheduling/job-deployment-matrix.md#dormant-aws-rules)).
- The [nightly backup job](database-backup-job.md) dumps the production database every night and copies the dump to an object store off the host, once `BACKUP_REMOTE` is set. `deploy.sh` also dumps it before every pending migration, and `scripts/backup-prod-db.sh` before any other write ([Back up and restore](howto-back-up-production-database.md)). Most of what production holds, such as co-timed retail and exchange prices, candidate decisions and bets, has no historical source, so a backup is the only way to recover it.
- On the production host `DATABASE_URL` is the production database, because its local Compose Postgres is production.
- `tests/migration` connects to whatever `DATABASE_URL` points at. A bare `uv run pytest` excludes it, and only the deploy workflows run it, by path ([Test suite](test-suite.md#migration-tests)).

### The agent database role

The betting agent subprocess swaps in `AGENT_DATABASE_URL`, from the shell or `.env`, when set (`odds_lambda.jobs.agent_run._build_agent_subprocess_env`). That `odds_agent` role has SELECT on everything, INSERT/UPDATE on `bets`, `briefs` and `agent_wakeups`, and write access to the APScheduler tables (needed by the MCP tool `odds_mcp.server.refresh_scrape`, which queues its scrape there). When the variable is unset the agent inherits the write-capable DSN and only logs a warning ([Database role](../agent/agent-run-job.md#database-role)).

### The `--db` flag

`odds scheduler start --db NAME` and `odds agent run --db NAME` swap the dbname in `DATABASE_URL`, and in `AGENT_DATABASE_URL` and `WEB_DATABASE_URL` when they are set, through `odds_cli.db_override.override_database_url`. It writes both to `os.environ` and clears the settings cache, so in-process sessions (the engine is rebuilt, see [Engine creation](#engine-creation)), later `odds_core.config.get_settings()` calls and subprocesses all use database `NAME`. The agent subprocess keeps the `odds_agent` role on database `NAME` ([The agent database role](#the-agent-database-role)), so that role needs its grants there ([The odds CLI](odds-cli.md#shared-conventions)).

### Query statistics

The Compose Postgres preloads the `pg_stat_statements` extension (`shared_preload_libraries` in `docker-compose.yml`), and the migration `a7c3e9f1b2d4` creates it in `public`, so the server records the execution time of every statement each role runs. It does not track utility statements (`pg_stat_statements.track_utility=off`), whose text keeps its literals, such as a password in `ALTER ROLE`. The web UI's [performance page](../operations/odds-web.md#performance-page) reads the statistics through the web role. A database without the preload, such as a local container created before it, still runs the migration, but reading the statistics fails until the container is recreated (`docker compose up -d postgres`).

### The web database role

`odds web serve` connects as the `odds_web` role through `WEB_DATABASE_URL` (`odds_core.config.DatabaseConfig.web_url`) and refuses to start without it, so it never falls back to `DATABASE_URL`. `odds_core.database.async_session_maker` binds to `DATABASE_URL` only, so `odds_web.db.build_web_database` builds a separate engine and every web reader takes its sessions. The role has `SELECT` on the tables in `odds_web.role_check.READ_TABLES` and nothing else (the stored backtest tables, `candidate_backtests` and `candidate_backtest_bets`, are among the pages' own, the status strip's MLB game calendar adds `mlb_probable_pitchers`, and the performance page's job durations add `job_runs`), with no default privileges on future tables. `odds_web.grants` applies that list over `DATABASE_URL`, revoking every other privilege the role holds on a public table or function and setting the role's read-only default. It also defines the two functions in `odds_web.role_check.READ_FUNCTIONS`, through which the role reads the [query statistics](#query-statistics) as their owner, and grants the role `EXECUTE` on them alone ([ADR-0026](../../docs/adr/0026-web-role-reads-query-statistics.md)). The role is created once per environment by hand ([Set up the odds-web host](../operations/howto-set-up-odds-web-host.md)); `deploy.sh` then applies the grants after every migration and checks them as the role, and fails before any restart when a table in the list does not exist or the statistics cannot be read, printing `uv run python -m odds_web.grants` among the rollback steps once the grants had committed ([odds-web](../operations/odds-web.md#database-access)).

## Copying production data

`odds copy from-prod START END` ([how-to](howto-copy-production-data.md)). `START` and `END` are positional dates in the `strptime` format `%Y-%m-%d` (`odds_cli.commands.copy_from_prod.copy_from_production` rejects anything that format does not parse, such as ISO basic `YYYYMMDD`), where `odds backfill` and `odds quality` use `--start`/`--end`; `END` is inclusive through 23:59:59 UTC. Options (`odds_cli.commands.copy_from_prod.copy_from_production`): `--sport/-s` (default `soccer_epl`), `--dry-run`, `--skip-existing/--overwrite` (default skip existing), `--prod-url`, `--local-url`.

- Source URL: `--prod-url`, else `PROD_DATABASE_URL`. Target URL: `--local-url`, else `LOCAL_DATABASE_URL`. Both settings come from the shell or `.env`; with neither the flag nor the setting for either URL, the command fails. On existing machines `PROD_DATABASE_URL` names the Neon archive, so without `--prod-url` the copy reads frozen data, not the production database.
- Events come from `odds_lambda.storage.readers.OddsReader.get_events_by_date_range` for the league and window, in kick-off order (no status or `min_snapshots` filter). Event ids are numbered per database, so each is matched to its local event by identity (`odds_lambda.copy_from_production.ProductionDataCopier._local_event`): the local event holding any of its external ids; else, as for an event with no ids (football-data.co.uk issues none), the local event of the same league, teams and kick-off, unless it holds a different id from a source the production event has an id from: that is another production event, and matching it would copy two production twins onto one local event, so the production event gets its own. An event with no ids whose kick-off moved since an earlier copy therefore matches nothing and is copied as a second local event, which the twin count below reports. When its ids are held by several local events, the event fails and the twins need merging first. With `--skip-existing` (the default), an event with a local match is skipped untouched.
- `--overwrite` replaces the matched local event. Each event is read from production in its own session and replaced in one local transaction, so a failed production query fails only that event: the local event's snapshots (and, by cascade, their price rows) are deleted, the event row is merged with every column (status, scores and timestamps included) but its id, which stays the local event's, or is a new local id for an event with no local match, and production's snapshots (every column but `id`, `event_id` and `payload_id`, since payloads are not copied, so `created_at` survives) and their price rows (copied, with `snapshot_id` rewritten to the snapshot's new local id, and likewise its [quarantined prices](../storage/price-tables.md#quarantined-prices)) are inserted, and the event's external ids and health-check acknowledgements replace the local event's, keyed to its local id. Snapshot payloads stay in production: they are read only to re-parse after an adapter bug ([snapshot_payloads](../storage/price-tables.md#snapshot_payloads)), and a local snapshot's `payload_id` is NULL; a snapshot production writes during the copy is left out with its rows. After the run the summary counts local matches stored as several events (`odds_lambda.copy_from_production.CopyStats.local_twin_matches`); the copier never merges them ([Event merge](../storage/event-merge.md)).
- An event whose copy raises is rolled back whole, listed by id in the summary, counted in `events_failed` and never in `events_copied`; the run continues and the command exits 1 if any event failed.
- `--dry-run` counts events and snapshots it would copy and writes nothing.

## Related

- [Create and apply a database migration](howto-database-migration.md)
- [Copy production data locally](howto-copy-production-data.md)
- [Set up and run locally](howto-develop-locally.md)
- [Storage layer](../storage/storage-layer.md)
- [AWS infrastructure](../operations/aws-infrastructure.md)
