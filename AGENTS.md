# Betting Odds Pipeline & Agent

Single-user, sport-agnostic betting odds pipeline with per-league LLM betting agents (EPL and MLB price collection active, NBA from OddsPortal and Betfair configured and waiting on the ESPN NBA schedule; the agents run by hand on the production host and are paused).

## Goal

The goal is profit. Any approach that might get there is fair game, and candidates run in parallel; rule candidates are the current focus. Development data generates ideas and never promotes one. A candidate is promoted or killed at fixed checkpoints of its forward test, scored by retail EV against the close. Terms are defined in the [glossary](wiki/foundations/glossary.md). See [goal and strategy](wiki/foundations/goal-and-strategy.md); the steps from an idea to a verdict are in [take an idea to a verdict](wiki/evaluation/howto-take-an-idea-to-a-verdict.md).

## Documentation

The wiki is the documentation. Before changing a subsystem, read [wiki/index.md](wiki/index.md), then the area index, then the page, then the code it cites. `uv run python scripts/wiki_lint.py --locate <page slug or dotted path>` prints the file and line range of each citation. Page rules are in [wiki/SCHEMA.md](wiki/SCHEMA.md); decisions are in `docs/adr/`.

Every code change keeps the wiki current. `uv run python scripts/wiki_lint.py` (also a pre-commit hook and CI check) lists stale pages, with the changed symbols and the page lines that cite them. Edit those pages to match the new code. A new scheduled job, CLI command or MCP tool needs a page that cites it.

A PR that replaces code deletes what it replaces, with its tests and wiki pages; git history is the record.

## Constraints

- **The production host is currently the mini-PC**: Tailscale host `nucboxg10pro`, repo checkout at `~/odds`. Agents also run on it, so check `hostname` before touching a database.
- **On the production host, `DATABASE_URL` is production.** Its `localhost:5433` is the production Postgres. Read it freely. Before any write to it (a data fix, backfill, re-key, manual SQL), run `./scripts/restore-point.sh <label>`, and write only if it succeeds. Change code on a branch, merge it, then run `./deploy.sh`, which makes a restore point before any migration. Never run `alembic` or `tests/migration` by hand there. See [back up production](wiki/foundations/howto-back-up-production-database.md).
- **Never point `DATABASE_URL` at production** from a development machine. Only `deploy.sh` on the production host migrates it. That rules out migrations, fetches, test runs and `odds copy from-prod` without an explicit production URL. See [databases](wiki/foundations/databases-and-environments.md#environments).
- **AWS collects only while the production host is unreachable.** `scripts/collector.py` creates and destroys a temporary collector there. Get the user's approval of the Terraform plan before `up`, and their go-ahead before `down`. Its database is not production, and it runs no candidates. See [collect on AWS](wiki/operations/howto-collect-on-aws.md) and [ADR-0030](docs/adr/0030-collect-on-aws-while-production-is-unreachable.md).
- **The AWS Lambda stack is dormant, and its deployed state is not in the repo.** The EventBridge rules and the Deploy to Production workflow are disabled; re-enabling the workflow and running it re-enables every rule. `odds scheduler list-jobs --backend aws` is the only record of the AWS state. See [jobs and deployment](wiki/scheduling/job-deployment-matrix.md#dormant-aws-rules) and [ADR-0008](docs/adr/0008-mini-pc-is-production.md).
- **The Odds API costs quota units.** Check `odds status quota` before bulk or historical fetches. See [quota](wiki/collection/odds-api-quota.md).
- **Pass `--sport` and the league's market key.** Several CLI defaults are NBA. EPL odds use `1x2` and MLB uses `h2h`. See [sources and keys](wiki/collection/sport-and-market-keys.md).
- **Historical analysis uses only data at or before decision time.** Bound `odds_core.quotes.quotes` with `until` (and `known_at`). See [look-ahead](wiki/modelling/look-ahead-bias.md).
- **The retail-EV model's target, retail EV against the close, is `target_type: retail_ev`.** See [training targets](wiki/modelling/clv-target.md).
- **Each use has its own sharp reference.** Scoring and the retail-EV model use Betfair Exchange; Pinnacle sits only in the agent tools' and the tabular features' sharp lists. See [sharp references](wiki/modelling/sharp-benchmark.md#which-reference-is-used-for-what).
- **Use one `async with async_session_maker() as session` per task.** Lambda gets `NullPool` automatically. See [databases](wiki/foundations/databases-and-environments.md).

## Tests

- `uv run pytest` runs the offline suite: `tests/unit` and `tests/integration`, without `live_api` tests (`[tool.pytest.ini_options]` in `pyproject.toml`). `tests/migration` writes to whatever `DATABASE_URL` points at, so leave it to the deploy workflows, or run it by path (`uv run pytest tests/migration -v`) only with `DATABASE_URL` pointing at the local database. `uv run pytest -m live_api` calls third-party APIs.
- Unit and integration tests run on in-process PostgreSQL (py-pglite) on automatically allocated TCP ports. Independent pytest processes can run concurrently.
- Settings need some `DATABASE_URL` to import. Export a placeholder when no `.env` is present.

## Agent skills

### Issue tracker

GitHub Issues on `Acusick1/odds`, added to the `Personal` project board. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`, plus `ready-for-ops` for production ops tickets, which only the scheduled production ops task takes. See `docs/agents/triage-labels.md`.

### Domain docs

The [glossary](wiki/foundations/glossary.md) carries the domain vocabulary, and `docs/adr/` carries decisions. The glossary is the `GLOSSARY.md` the domain-modeling skill maintains; never create a root `GLOSSARY.md`. See `docs/agents/domain.md`.
