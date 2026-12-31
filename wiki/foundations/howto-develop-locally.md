---
type: howto
title: Set up and run locally
description: Install, write a working .env, start Postgres, migrate, make a first fetch, enable the pre-commit hooks and issue claiming, and run the offline tests.
sources:
  - migrations/env.py
  - docker-compose.yml
  - pyproject.toml
  - odds_core.config.DataCollectionConfig
  - odds_core.config.SchedulerConfig.bootstrap_jobs
  - odds_cli.commands.status.show_quota
  - tests/conftest.py
  - .pre-commit-config.yaml
  - .githooks/claim-issue.sh
status: stable
---

# Set up and run locally

Prerequisites: Python 3.12+, [uv](https://github.com/astral-sh/uv), Docker, and a The Odds API key ([README](../../README.md#quick-start)).

## Set up

1. **Install.** `uv sync`. This installs the six workspace packages ([Workspace packages](workspace-packages.md)).
2. **Create `.env`.** Copy the [example env file](../../.env.example) and set:
   - `ODDS_API_KEY=<your key>`
   - `DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/odds`, written literally: a fresh copy of the template points at the shared dev database ([Databases and environments](databases-and-environments.md#environments)).
   - Leave `SPORTS`, `MARKETS`, `REGIONS` and `BOOKMAKERS` commented out to keep the defaults (EPL, MLB and NBA). If you set one, write it as JSON, such as `SPORTS=["soccer_epl"]`; a comma-separated list makes `odds_core.config.get_settings` raise ([List fields](configuration.md#list-fields-and-the-template)).
   - Leave `ALERT_ENABLED` false locally; alerts post to Discord only when it is true ([Alerts](../operations/alerts.md#delivery)).
   - `LOCAL_DATABASE_URL`, `PROD_DATABASE_URL`, `AGENT_DATABASE_URL` and `WEB_DATABASE_URL` if you use them; `odds_core.config.Settings` reads them into `odds_core.config.DatabaseConfig` like any other setting ([Sections](configuration.md#sections)).
3. **Start Postgres.** `docker compose up -d postgres` runs `postgres:15` (database `odds`, `postgres`/`postgres`) on host port 5433 of the loopback address, chosen to avoid a system Postgres on 5432, with a 1 GB `/dev/shm` and `pg_stat_statements` preloaded (`docker-compose.yml`). Rerun it after a change to the compose file: it recreates a container whose definition changed and keeps the data volume.
4. **Migrate.** `uv run alembic upgrade head` (Alembic is a dependency of the root project, so `uv sync` installs it). `migrations/env.py` overwrites the `alembic.ini` URL with `DATABASE_URL`, so the 5432 URL in the ini is never used, and imports every model module (the stored backtest, job run, candidate registry check and quarantined price tables included) so Alembic sees each table. Details: [Create and apply a database migration](howto-database-migration.md).
5. **Check.** `uv run odds status show`, then `uv run odds status quota`. The free tier is 500 units per month per key, and each `fetch current` costs 1 unit per region per market (3 by default) ([Odds API client](../collection/odds-api-client.md)).
6. **First fetch.** `uv run odds fetch current --sport soccer_epl`. `--sport` is required ([Sport defaults](odds-cli.md#sport-defaults)). Each fetch costs units.
7. **Enable the hooks** (before committing). `uv run pre-commit install` runs the lint hooks on every commit, including ruff with the `DTZ` datetime and `ANN` annotation rules (configured in `[tool.ruff.lint]` of the root `pyproject.toml`), shellcheck on the shell scripts, and the candidate version check (with the rehash ledger's row model); `uv run pre-commit run --all-files` runs them everywhere ([Code conventions](code-conventions.md#mechanical-gates)).
8. **Enable issue claiming** (before creating an issue branch). `ln -s ../../.githooks/claim-issue.sh "$(git rev-parse --git-common-dir)/hooks/post-checkout"` installs the `claim-issue` git hook, which assigns issue `<n>` to you when you create a branch named `<n>-<slug>` or `issue-<n>-<slug>` and never blocks a checkout (`.githooks/claim-issue.sh`). Install it once per clone; worktrees share it and run the main checkout's copy of the script.
9. **Run the scheduler** (optional). Set `SCHEDULER_BOOTSTRAP_JOBS` to the jobs you need, then `uv run odds scheduler start` ([Local scheduler](../scheduling/local-scheduler.md)). `odds_core.config.SchedulerConfig.bootstrap_jobs` defaults to the `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS`s with `bootstrap` set (a per-league job runs once for each league in its `sports` allowlist): the production job set, including the daily `fetch-espn-games` schedule syncs (one per league suffix), `fetch-odds` and `fetch-scores`, which spend Odds API quota, NBA's on a second key (`fetch-polymarket-odds` spends none), `fetch-injuries`, which downloads one injury-report PDF per run through the bundled JRE and writes the NBA injury table of the database it points at, `fetch-mlb-results`, which settles the MLB events of the database it points at from the MLB Stats API, `backup-database`, which does nothing on a server that does not archive its WAL, and `run-candidates`, which places bets for active candidates in that database ([Where each job runs](../scheduling/job-deployment-matrix.md#where-each-job-runs)).

Every `odds` command builds settings on import, so a missing `ODDS_API_KEY` or `DATABASE_URL` fails every command ([Workspace packages](workspace-packages.md#odds-core)). To seed local data from production see [Copy production data locally](howto-copy-production-data.md). Tests need no local database.

> [!WARNING]
> Never point `DATABASE_URL` at production from a development machine. Production is a single host's local database, migrated only by [deploy.sh](../scheduling/howto-run-scheduler-service.md#redeploy) on that host ([Databases and environments](databases-and-environments.md#environments)).

## Run the tests

```bash
uv run pytest
uv run pytest tests/unit/test_betting.py -v
```

A bare `uv run pytest` from the repo root runs the offline suite, which is what CI runs, and lists the slowest tests before its summary line ([Test suite](test-suite.md#configuration)). Two suites run only when asked for ([AGENTS.md](../../AGENTS.md#tests)):

- `uv run pytest -m live_api -v` calls third-party HTTP APIs.
- `uv run pytest tests/migration -v` connects to whatever `DATABASE_URL` points at and includes write tests, so run it only against the local database ([Create and apply a database migration](howto-database-migration.md)); otherwise leave it to the deploy workflows.

What the suites run against, the shared fixtures in `tests/conftest.py` (among them the `pglite_async_session` database session, which hands each test empty tables on an automatically allocated TCP port, the Gamma event builders, a recorded MLB Stats API schedule, a mocked Odds API events response, and an empty candidate registry directory with the registry snapshot cleared for each test), the markers and the layout are in [Test suite](test-suite.md). A webhook or dead-man's switch URL exported in your shell or `.env` is safe: tests never post to or ping it.

## Related

- [Databases and environments](databases-and-environments.md)
- [Add a setting](howto-add-setting.md)
- [Code conventions](code-conventions.md)
- [About the system and its pivots](project-overview.md)
