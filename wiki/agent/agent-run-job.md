---
type: reference
title: Agent runtime and the agent-run job
description: The claude subprocess, the agent-run job flow and cadence, agent_wakeups, odds agent run and the database role.
sources:
  - odds_lambda.jobs.agent_run.run_claude_agent
  - odds_core.config.AgentConfig
  - odds_lambda.jobs.agent_run._build_agent_subprocess_env
  - odds_lambda.jobs.agent_run.CADENCE
  - odds_lambda.jobs.agent_run.AGENT_TIMEOUT_SECONDS
  - odds_lambda.jobs.agent_run.schedule_next
  - odds_lambda.jobs.agent_run.main
  - odds_lambda.jobs.agent_run._check_agent_requested_wakeup
  - odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS
  - odds_core.job_specs.JOB_SPECS
  - odds_core.agent_wakeup_models.AgentWakeup
  - odds_core.brief_models.Brief
  - odds_cli.commands.agent.run
  - odds_mcp.server.schedule_next_wakeup
  - odds_mcp.server.refresh_scrape
  - .mcp.json
  - .gitignore
  - .claude/skills/agent/SKILL.md
status: stable
---

# Agent runtime and the agent-run job

The runtime of the [betting agent](betting-agent.md) lives in `odds_lambda.jobs.agent_run`.

## Runtime

`odds_lambda.jobs.agent_run.run_claude_agent` spawns `claude -p "/agent {sport}"` with `--model` set to `odds_core.config.AgentConfig.model` (env `AGENT_MODEL`; [Configuration](../foundations/configuration.md#sections)), `--output-format stream-json --verbose` and `--dangerously-skip-permissions`, working directory the repo root, a 15-minute timeout (`odds_lambda.jobs.agent_run.AGENT_TIMEOUT_SECONDS`). A scrape queued by `odds_mcp.server.refresh_scrape` runs in the scheduler, so it outlives the subprocess. A cancelled run (the scheduler's own 20-minute limit, or shutdown) kills the subprocess before the cancellation propagates. `/agent` is the project skill `.claude/skills/agent/SKILL.md`, the only `.claude/` path that `.gitignore` does not exclude. The function passes the full sport key; the skill maps `soccer_epl` (or `epl`) to `packages/odds-mcp/agents/epl/` and `baseball_mlb` (or `mlb`) to `packages/odds-mcp/agents/mlb/`, has the agent read that directory's `base.md` after `packages/odds-mcp/agents/common.md`, and stops for any other sport key; with no sport it runs EPL. A further `review` argument summarises recent briefs and bets without research or bets. The subprocess:

- reaches the pipeline through the `odds` MCP server registered in `.mcp.json` (`uv run fastmcp run odds_mcp.server`), see [odds-mcp server](mcp-server.md);
- researches with web search and Playwright;
- runs under `AGENT_DATABASE_URL` when set, otherwise inherits the parent DSN with a logged warning (`odds_lambda.jobs.agent_run._build_agent_subprocess_env`), see [database role](#database-role);
- writes a JSONL trace per wake-up ([run traces](agent-run-traces.md)).

Two entry paths: the scheduled `agent-run` job, and `odds agent run --sport S` for one wake-up with no scheduling side effects. The `agent-run` record in `odds_core.job_specs.JOB_SPECS` has `agent_bets=True` because it places bets (as does [`run-candidates`](../evaluation/run-candidates-job.md), which has its own `--include-candidates`), so `odds scheduler smoke` skips it unless `--include-agent` ([local scheduler](../scheduling/local-scheduler.md#cli)).

## The agent-run job

The job is opt-in and local-only: no EventBridge rule exists for it, and the default `SCHEDULER_BOOTSTRAP_JOBS` excludes `agent-run` because its record sets `bootstrap=False`, so the loop starts only when you add it ([where each job runs](../scheduling/job-deployment-matrix.md#where-each-job-runs), [configuration](../foundations/configuration.md)). Its bootstrap function, the `odds_core.job_specs.JobSpec.bootstrap_function` of its `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS`, is `odds_lambda.jobs.agent_run.schedule_next`, not `odds_lambda.jobs.agent_run.main`, so `odds scheduler start` never launches the agent itself, and it calls even that only when no wake-up is pending ([bootstrap](../scheduling/local-scheduler.md#bootstrap-jobs-and-cron-table)).

### Flow

1. Requires `ctx.sport`; otherwise raises `ValueError`.
2. `schedule_next(sport)` pre-schedules the next wake-up before any work, so a crash does not break the chain ([self-scheduling](../scheduling/self-scheduling.md)). It calls `odds_lambda.scheduling.decision.decide_forward_resilient` with `odds_lambda.jobs.agent_run.CADENCE`, the sport's overnight window and no leads (so no `run_started`), and uses only `next_execution` (the run gate is ignored: the agent always wakes); kick-offs are the stored events' `commence_time`. Its off-season check-in does not apply the overnight skip ([decision engine](../scheduling/decision-engine.md#forward-decisions)). It raises `ValueError` for a sport missing from `odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS` (22:00-06:00 UTC for EPL and the five other football leagues, MLB 05:00-14:00, NBA 07:00-15:00).
3. `odds_lambda.jobs.agent_run.run_claude_agent(sport)` runs the subprocess; a non-zero exit is logged, not raised.
4. `_check_agent_requested_wakeup(sport)` reads and consumes the `agent_wakeups` row; a failure is logged and swallowed.
5. A requested time in the past is ignored; otherwise `odds_lambda.scheduling.helpers.self_schedule` overrides the pre-scheduled time.

### Cadence

The wake-up interval is the `agent-run` row of the [cadence table](../scheduling/decision-engine.md#cadence): bands come from [fetch tier](../storage/fetch-tier.md) boundaries via the decision engine, with 12 h when no event is within 7 days.

## Wake-up requests

`odds_core.agent_wakeup_models.AgentWakeup` has one row per sport (`uq_agent_wakeup_sport_key`). The MCP tool `odds_mcp.server.schedule_next_wakeup` upserts it, clamps the delay to 0.5-168 hours and resets `consumed_at` ([scheduling tools](mcp-server.md#scrape-and-scheduling-tools)). The job reads rows where `consumed_at IS NULL`. Any future requested time overrides the proximity schedule, later as well as sooner.

### `odds agent run`

`odds agent run --sport S [--db NAME]` calls `odds_lambda.jobs.agent_run.run_claude_agent` directly: no pre-schedule, no wake-up consumption, no reschedule. `--db` swaps the database name in `DATABASE_URL` and `AGENT_DATABASE_URL` (default `odds`, the database the local scheduler writes scraper output to); a timeout exits 1.

## Database role

> [!WARNING]
> Without `AGENT_DATABASE_URL`, the agent subprocess runs with `--dangerously-skip-permissions` against the parent's write-capable `DATABASE_URL`.

If `AGENT_DATABASE_URL` (`odds_core.config.DatabaseConfig.agent_url`) is set, the subprocess gets it as `DATABASE_URL`. The restricted `odds_agent` role it names is provisioned as the template's comments describe ([Databases and environments](../foundations/databases-and-environments.md#environments)). Without it, the agent runs with the parent's write-capable DSN and a warning is logged. The web UI's read-only `WEB_DATABASE_URL` is the same pattern, except that the UI refuses to start without it ([web database role](../foundations/databases-and-environments.md#the-web-database-role)). `odds_lambda.jobs.agent_run._build_agent_subprocess_env` reads it as `agent_url` on `odds_core.config.DatabaseConfig`, so `.env` or the shell can set it, through `odds_core.config.Settings` ([configuration](../foundations/configuration.md#sections)). `odds agent run --db NAME` swaps the database name in it too, so the agent stays the `odds_agent` role on database `NAME` (`odds_cli.db_override.override_database_url`).

## Run traces

Each wake-up writes its `stream-json` output to a JSONL file under `logs/agent_runs/`, described in [Agent run traces](agent-run-traces.md).

## Related

- [The betting agent](betting-agent.md)
- [Agent prompts](agent-prompts.md)
- [Agent run traces](agent-run-traces.md)
- [Briefs](briefs.md) and [bets](bets.md), what the agent writes, each row keyed to an event by its integer id
