---
type: reference
title: CI/CD workflows
description: What each GitHub Actions workflow runs and when — tests, lint and live-API tests — and the checks a merge requires.
sources:
  - .github/workflows/test.yml
  - .github/workflows/lint.yml
  - .github/workflows/live-api.yml
  - .pre-commit-config.yaml
status: stable
---

# CI/CD workflows

Workflows live in `.github/workflows/`. `test.yml` and `live-api.yml` take their secrets from the `development` GitHub environment. No workflow deploys to production, which is a single host deployed by [deploy.sh](../scheduling/howto-run-scheduler-service.md#redeploy) ([ADR-0008](../../docs/adr/0008-mini-pc-is-production.md)). `test.yml` and `live-api.yml` install uv with `astral-sh/setup-uv` and set up no Python themselves, so `uv sync` picks an interpreter that satisfies `requires-python` in `pyproject.toml`. CI runs the default `uv run pytest` on py-pglite ([test-suite](../foundations/test-suite.md), [howto-develop-locally](../foundations/howto-develop-locally.md)).

| Workflow | Trigger | What it does |
|---|---|---|
| `test.yml` | push to any branch but main, or manual | on a push, a `changes` job compares the branch with `origin/main`, renames counted as a deletion and an addition, and skips the test job when the branch changes only wiki pages, ADRs or other Markdown files (the how-to page whose example draft a unit test validates still counts as code); a failed comparison or a manual run runs the tests. The tests are `deptry` per package under `packages/` (each declares its own imports), then `uv run pytest` (`tests/unit` and `tests/integration` without `live_api`, listing the slowest tests, see [test-suite](../foundations/test-suite.md#configuration)) |
| `lint.yml` | push to any branch but main, or manual | `uvx pre-commit run --all-files` (ruff with all `DTZ` datetime rules and the `ANN` type-hint rules outside `tests/`, as the root `pyproject.toml` configures; shellcheck, Vale, lychee, wiki-lint, candidate-versions, which compares against the merge-base with `origin/main` and validates the rehash ledger); and, in a second job, `terraform fmt` and `validate` on the [AWS collector](aws-collector.md)'s directories ([code-conventions](../foundations/code-conventions.md)) |
| `live-api.yml` | Monday 06:00 UTC, or manual | `pytest -m live_api` against third-party APIs |

A new push to a branch cancels that branch's `test.yml` and `lint.yml` runs still in progress, so only the latest commit is tested. A manual `test.yml` run sits in a separate concurrency group, so it never cancels the push run. Nothing runs on a merge to main. The main ruleset requires the checks `Run Unit and Integration Tests` and `Run pre-commit hooks` to pass on a pull request's head before it merges; a skipped test job passes, so a docs-only pull request merges on Lint alone. The ruleset is GitHub state, not in the repo: `gh api repos/Acusick1/odds/rulesets` lists it.

## Related

- [Job deployment matrix](../scheduling/job-deployment-matrix.md)
- [Scheduler backends](../scheduling/scheduler-backends.md)
- [AWS collector](aws-collector.md)
