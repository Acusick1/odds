---
type: reference
title: Code conventions and lint gates
description: The pre-commit hooks and lint workflow, review-only conventions (async DB, model types, job entry points), and logging setup.
sources:
  - odds_core.logging_setup.configure_logging
  - odds_lambda.lambda_handler.lambda_handler
  - odds_cli.main.callback
  - .pre-commit-config.yaml
  - scripts.check_candidate_versions.check
  - .githooks/claim-issue.sh
  - .vale/styles/Temporal/Narration.yml
  - .github/workflows/lint.yml
  - pyproject.toml
  - uv.lock
  - .vale.ini
  - scripts.wiki_lint.WikiLinter
status: stable
---

# Code conventions and lint gates

Mechanical gates come first; the rest is convention checked in review.

## Mechanical gates

Pre-commit (`.pre-commit-config.yaml`) runs on every commit; the `Lint` workflow (`.github/workflows/lint.yml`) runs all hooks, and the Terraform checks of the [AWS collector](../operations/aws-collector.md), on every pushed branch except main, and a newer push to a branch cancels its run still in progress. The Python version CI sets up is on [CI/CD workflows](../operations/ci-cd-workflows.md).

| Hook | Scope | Enforces |
|---|---|---|
| ruff `--fix`, ruff-format | all Python | Rules `E W F I B C4 UP DTZ ANN`, line length 100, target py312, `E501` and `ANN401` ignored, double quotes and space indents (configured in `[tool.ruff]` of the root `pyproject.toml`). `UP` enforces `str | None` and `list[T]`; `ANN` enforces type hints on every argument and return outside `tests/` ([type hints](#type-hints)) |
| shellcheck | shell scripts, detected by shebang or extension (the hook's `types: [shell]`) | Default shellcheck rules; a script disables a rule with a `# shellcheck disable=` directive beside the reason |
| vale | [README.md](../../README.md), [AGENTS.md](../../AGENTS.md), `wiki/` and the Markdown under docs (hook `files` in `.pre-commit-config.yaml`; rules in `.vale.ini`) | `Temporal.Narration` (error on change narration) and `Temporal.TimeRelative` (warning on moment-in-time words) in `.vale/styles/Temporal/` |
| wiki-lint | whole repo, every commit (`always_run`; `--no-write --fail-stale`) | Frontmatter, links, machine-specific terms outside fenced blocks and link targets, citations (paths, and dotted symbols in the packages and `scripts/`), unqualified symbols, index blocks, coverage and staleness of cited symbols, re-export imports and files, counting only page edits that survive a squash onto `origin/main` (`scripts.wiki_lint.WikiLinter`; rules in [SCHEMA](../SCHEMA.md)) |
| candidate-versions | `candidates/*.yaml`, every commit (`always_run`) | No candidate file deleted or renamed, no change to a name's `rule` or `market` (a new name instead), and no version decrease or change beyond the status and description without a higher version once the candidate's start date has arrived (a one-league `sport` or a `sports` list read as `leagues`, so that rename alone is no change; apart from a change to the value `odds_lambda.candidate_rules.pinning.rule_sha256` computes, which the code a rule imports and what it declares (its sharp inputs, extra markets and game inputs) both move, that matches a row of the rehash ledger, `odds_core.rehash_ledger.REHASH_LEDGER`), and no committed row of the holdout ledger changed or removed, version reserved twice, or pre-registration or selection file changed, renamed or deleted; see [version check](../evaluation/candidate-registry.md#version-check) (`scripts.check_candidate_versions.check`) |
| lychee (Docker) | all `.md` | Links and `#heading` anchors, offline |

The `claim-issue` hook (`.githooks/claim-issue.sh`) is a plain `post-checkout` git hook outside pre-commit, installed as in [Set up and run locally](howto-develop-locally.md#set-up).

Ruff selects the whole `DTZ` family for timezone checks ([Timezones](timezones.md#lint-coverage)).

### Type hints

Ruff's `ANN` rules require an annotation on every argument and return value. `tests/**` is exempt through `[tool.ruff.lint.per-file-ignores]`. `ANN401` is ignored, so `Any` is allowed where a value is genuinely untyped, such as JSON payloads, SQL rows and pass-through library parameters. `mypy-init-return` lets an `__init__` with annotated arguments omit `-> None`. No type checker (mypy, ty, pyright) runs in pre-commit or CI, so ruff checks that hints exist, not that they are correct.

### Dependency checks

`deptry` runs in the "Check declared dependencies" step of `.github/workflows/test.yml`, before the tests in every run of the test job (a docs-only branch skips it), once per package (`cd "$pkg" && uv run --project ../.. --with deptry deptry .`, for each `packages/*/`) and fails on a module that a package imports without declaring in its own `pyproject.toml`. Deliberate exceptions sit in that package's `[tool.deptry.per_rule_ignores]` ([Workspace packages](workspace-packages.md#dependency-exceptions)).

## Conventions without tooling

- **Async only** for DB work: `AsyncSession` and `async with async_session_maker() as session`, never a sync `Session`, never a session shared across tasks ([Databases and environments](databases-and-environments.md)). The CLI wraps async code in `asyncio.run()`.
- **Model types.** SQLModel for tables, Pydantic `BaseModel` for API responses and configs, `dataclass` for simple containers.
- **Job entry points** are `async def main(ctx: JobContext)` in `odds_lambda/jobs/` ([Job registry](../scheduling/job-registry.md)).
- **Dependencies.** A uv workspace of six packages ([Workspace packages](workspace-packages.md)); dependencies are managed with `uv add`, `uv remove` (`--package <pkg>` for one package's own dependency, which a package needs for every library it imports even when a sibling already brings it in, as odds-analytics declares aiohttp beside odds-lambda and odds-lambda declares pydantic-settings beside odds-core, see [dependency checks](#dependency-checks)) and `uv sync`, and the resolved versions in `uv.lock` are committed, so a dependency change (`uv add` rewrites both the package's `pyproject.toml` and the lock) updates it in the same commit, and the workspace is declared in `pyproject.toml`. Enabling the hooks is a setup step ([Set up and run locally](howto-develop-locally.md)).

## Logging

structlog configured by `odds_core.logging_setup.configure_logging(settings, json_output)`. Console output is human-readable; the file handler rotates at 10 MB with 5 backups; `json_output=True` renders JSON. An invalid `LOG_LEVEL` falls back to INFO, and an uncreatable log directory falls back to console-only. Config: `LOG_LEVEL`, `LOG_FILE` ([Configuration](configuration.md)).

Only two callers configure logging: the CLI callback (`odds_cli.main.callback`, text) and the Lambda module (`odds_lambda.lambda_handler`, JSON). The MCP server is launched with `fastmcp run` and standalone scripts never call it, so they get structlog defaults and no log file ([odds-mcp server](../agent/mcp-server.md)).

## Related

- [Timezones and time helpers](timezones.md)
- [Documentation and issue tracking](documentation-and-issue-tracking.md)
- [Set up and run locally](howto-develop-locally.md)
