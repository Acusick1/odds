---
type: reference
title: odds-mcp server
description: How the FastMCP server is launched and mounted, the 14-tool catalogue and owning pages, sport sub-servers, shared vocabulary, and the scheduling tools (get_scheduled_jobs, schedule_next_wakeup).
sources:
  - odds_mcp.server.mcp
  - odds_mcp.server._coerce_bookmaker_list
  - odds_mcp.server.MarketKey
  - odds_mcp.server.get_scheduled_jobs
  - odds_mcp.server.schedule_next_wakeup
  - odds_mcp.tools.epl.epl_mcp
  - odds_mcp.tools.mlb.mlb_mcp
  - packages/odds-mcp/pyproject.toml
  - odds_lambda.scheduling.backends.local.build_scheduler
  - odds_lambda.scheduling.jobs.sport_key_to_suffix
  - odds_core.agent_wakeup_models.AgentWakeup
  - odds_mcp.server.get_current_odds
  - tests/unit/test_mcp_server.py
  - .mcp.json
mentions:
  - odds_lambda.storage.readers.OddsReader
status: stable
---

# odds-mcp server

`odds_mcp.server` defines `mcp = FastMCP("odds-mcp", ...)`, the tool interface the [betting agent](betting-agent.md) uses. Tools are thin wrappers around `odds_lambda.storage.readers.OddsReader` event queries, price reads through `odds_core.quotes.quotes` ([market tools](mcp-market-tools.md)), job code and the bet service (the agent's bets carry a bankroll; flat-stake candidate bets come from the [run-candidates job](../evaluation/run-candidates-job.md)); they return JSON-safe dicts, open their own sessions with `odds_core.database.async_session_maker()` (on the database the current settings name) and report many failures as `{"error": ...}` dicts. All times are UTC. The `@mcp.tool()` definitions are the source of truth for the toolset (`odds_mcp.server.mcp`).

## Launch

`packages/odds-mcp/pyproject.toml` declares fastmcp, httpx, apscheduler, structlog, sqlalchemy and pydantic besides the workspace packages, each because `odds_mcp` imports it directly.

`.mcp.json` registers a stdio server named `odds` that runs `uv run fastmcp run odds_mcp.server`; running the file directly (`python server.py`) calls `mcp.run()`. Neither path calls `odds_core.logging_setup.configure_logging` (nothing in `odds_mcp.server` does). Unprefixed mounts let a child tool silently shadow a parent tool with the same name, and FastMCP lists both without an error; no startup check catches this, so `tests/unit/test_mcp_server.py` asserts that tool names are unique.

## Tool catalogue (14)

| Tool | Owning page |
|---|---|
| `odds_mcp.server.get_upcoming_games`, `odds_mcp.server.get_current_odds`, `odds_mcp.server.get_odds_history` | [market tools](mcp-market-tools.md) (`odds_mcp.server.get_odds_history` returns only snapshots of the requested market) |
| `odds_mcp.server.find_retail_edges` (sharp price matched on outcome and line) | [market tools](mcp-market-tools.md#retail-edges) |
| `odds_mcp.server.save_brief`, `odds_mcp.server.get_brief`, `odds_mcp.server.get_slate_briefs` | [briefs](briefs.md) |
| `odds_mcp.server.place_bet` (decimal price, optional candidate, sharp reading at placement), `odds_mcp.server.get_portfolio` (bankroll-sized portfolio and open bets, each bet with its selection and line, with candidate summaries, each with its family size k and promote interval, or the registry's error), `odds_mcp.server.settle_bets` | [bets](bets.md) |
| `odds_mcp.server.get_scheduled_jobs`, `odds_mcp.server.schedule_next_wakeup` | [below](#scheduling-tools) |
| `odds_mcp.tools.epl.get_team_context` (EPL), `odds_mcp.tools.mlb.get_probable_pitchers` (MLB) | [sport context tools](mcp-sport-context-tools.md) |

12 tools are defined in `odds_mcp.server` (`odds_mcp.server.find_retail_edges`, which excludes the sharp list and `odds_core.bookmakers.NON_BETTABLE_BOOKMAKERS` (Pinnacle and `odds_core.bookmakers.POLYMARKET_BOOKMAKER`), has its own test in `tests/unit/test_mcp_server.py`) and 2 in `odds_mcp/tools/`. The sharp list the tools default to is `odds_core.bookmakers.SHARP_BOOKMAKERS` (`pinnacle`, `betfair_exchange`), which differs deliberately from the feature default ([code copies](../modelling/sharp-benchmark.md#code-copies)).

## Sport sub-servers

`odds_mcp.tools.epl.epl_mcp` and `odds_mcp.tools.mlb.mlb_mcp` are separate `FastMCP` instances mounted with `mcp.mount(...)` and no namespace, so tool names stay verbatim. Adding a sport tool means a new module mounted the same way.

## Shared vocabulary

Every `event_id` argument is the integer `events.id`. `MarketKey = Literal["h2h", "1x2", "totals", "spreads"]` types the market argument; `league` and `sport` arguments take a `SportKey` ([sport and market keys](../collection/sport-and-market-keys.md#market-key-dialects)). `odds_mcp.server._coerce_bookmaker_list` accepts a JSON-array string or comma-separated string for book lists because Claude Code's MCP client stringifies array parameters (anthropics/claude-code#22394, per the code comment).

## Dependencies

`odds-mcp` declares odds-core, odds-lambda, odds-analytics and fastmcp. Analytics imports are `odds_analytics.utils.per_book_market_holds` for retail screening over shared market-window projections, `odds_analytics.candidate_report` for candidate summaries (the summaries of `odds_analytics.candidate_report.CandidateReport`, which also carry the registry's entry at the version, the report's current estimate and checkpoints and the per-league breakdown; `odds_mcp.server.get_portfolio` returns the registry status and the verdict checkpoint only (its k counts each version by the `leagues` it recorded when it decided, and a name's fixed rule and market), and none of the running score, the breakdown, the delayed-fill scores, or the rule candidates' estimates; the [web UI](../operations/odds-web.md) shows them all; a summary carries no power-devig score or close source, and the tool does not compute the report's book replays, which are a separate field of the report), and `odds_analytics.standings_features` for EPL table ranking ([workspace packages](../foundations/workspace-packages.md)).

## Scheduling tools

Two tools in `odds_mcp.server`. `odds_mcp.server.get_scheduled_jobs` talks to the local APScheduler store through `build_scheduler(role=SchedulerRole.scheduler)`, the Postgres-backed scheduler shared with `odds scheduler start` ([local scheduler](../scheduling/local-scheduler.md)); `odds_mcp.server.schedule_next_wakeup` writes the `agent_wakeups` table. The odds cannot be refreshed on demand: the [OddsPortal collector](../collection/oddsportal-collector.md) is the only OddsPortal client of a host.

**`odds_mcp.server.get_scheduled_jobs(sport=None)`** lists each job's APScheduler schedule, its latest booking (`odds_lambda.scheduling.backends.local.schedules_by_job`), as `job_name`, `next_run_time` and a status field (always `"scheduled"`). The sport filter keeps names ending in `-{suffix}`, where the suffix comes from `odds_lambda.scheduling.jobs.sport_key_to_suffix` (`epl`, `mlb`, `nba`) or falls back to the raw key. A scheduler failure returns an empty list with a message. The tool reads the local APScheduler store whatever `SCHEDULER_BACKEND` says, so it does not see AWS EventBridge rules (use `odds scheduler list-jobs --backend aws`).

**`odds_mcp.server.schedule_next_wakeup(sport, delay_hours, reason)`** upserts the single `agent_wakeups` row for the sport (`uq_agent_wakeup_sport_key`) with `requested_time = now + delay_hours`, clamping the delay to 0.5-168 hours, and resets `consumed_at`. It returns `sport`, `requested_time`, the clamped `delay_hours` and `reason`. The [agent-run job](agent-run-job.md#wake-up-requests) reads and consumes it after the agent exits; any future time, later as well as sooner, overrides the proximity schedule.

## Related

- [The betting agent](betting-agent.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
