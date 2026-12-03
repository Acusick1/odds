---
type: reference
title: MCP sport context tools
description: EPL get_team_context (form, games, standings from ESPN games) and MLB get_probable_pitchers (live read-through with cached fallback), and their data dependencies.
sources:
  - odds_mcp.tools.epl.get_team_context
  - odds_mcp.tools.epl._derive_standings
  - odds_mcp.tools.mlb.get_probable_pitchers
  - odds_mcp.tools.mlb.ProbablePitchersResponse
  - odds_core.mlb_data_models.select_latest_in_window
  - odds_core.team.normalize_team_name
  - odds_analytics.standings_features.TeamRecord
  - odds_analytics.standings_features.rank_table
  - odds_core.job_specs.JOB_SPECS
mentions:
  - odds_core.models.Event
status: stable
---

# MCP sport context tools

Two tools in `packages/odds-mcp/odds_mcp/tools/`, each on its own `FastMCP` sub-server mounted without a namespace ([odds-mcp server](mcp-server.md#sport-sub-servers)). They give the [agent](betting-agent.md) structured context that the odds tools do not carry; the agent still researches lineups and injuries on the web ([data sources](agent-data-sources.md)).

## Team context (EPL)

`get_team_context(team, as_of=None, last_n=5, next_n=5, include_standings=True)` reads the `espn_games` table (rows per team, refreshed daily by `fetch-espn-games`, see [EPL context data](../collection/epl-context-data.md)). That job runs on a daily fixed cron (`0 6 * * *` UTC, the `cron` field of its `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS`, one run per league; the football leagues beyond EPL [create events](../collection/espn-football-schedule.md)) on the production host's scheduler, so the tool goes stale whenever the job fails. `team` goes through `odds_core.team.normalize_team_name`; `as_of` defaults to now (a naive value is taken as UTC); `last_n` and `next_n` are floored at 1.

| Field | Content |
|---|---|
| `last_results` | Up to `last_n` completed Premier League games before `as_of`, newest first, with scores, W/D/L and home/away. Cup results are excluded so form stays league-only |
| `upcoming_games` | Next `next_n` games after `as_of` in all competitions with `days_until_ko`: the rotation-risk signal |
| `standings` | `team_row` and the full `table`, derived on the fly from the season's completed Premier League rows |

Rows with ESPN `state` `in` (live) are skipped from both lists. A row counts as final when `state == "post"`, or, for older rows with no `state`, when its status text is in a short fallback set. Rows with unparseable scores are dropped from results.

## Probable pitchers (MLB)

`get_probable_pitchers(lookahead_hours=48, refresh=True)` is read-only (clamped to 1-168 hours). With `refresh=True` it fetches the MLB Stats API for the dates covering the window (`odds_lambda.mlb_stats_fetcher.dates_for_window` pads one day each side because MLBAM resolves dates in US Eastern) and returns current state without persisting; `fetch_status` is `live`. On an `httpx.HTTPError` it falls back to the cached `mlb_probable_pitchers` snapshots with `stale_db_only`. `refresh=False` reads the cache only (`db_only`). The `fetch-mlb-probables` cron is the only writer of that cache ([MLB probable pitchers](../collection/mlb-probable-pitchers.md#where-it-runs)). Both paths use `odds_core.mlb_data_models.select_latest_in_window`: newest `fetched_at` per `game_pk` inside the window, ordered by kick-off.

Each event carries `home_pitcher_name`/`id` and `away_pitcher_name`/`id`, nullable because MLBAM omits the pitcher until announced (null means "not yet announced"), and `hours_until_commence` (the tool's own kick-off minus now; no such value is stored). The tool cannot tell a starter from an opener; that needs a web search. The cache is written only by the fetch-mlb-probables job, a daily cron on the production host ([MLB probable pitchers](../collection/mlb-probable-pitchers.md)).

## Behaviour to know

- Standings use a simplified tiebreak (points, goal difference, goals for, team name) without the official head-to-head step, so tied positions are approximate. `odds_mcp.tools.epl._derive_standings` tallies each ESPN row into an `odds_analytics.standings_features.TeamRecord` and orders them with `odds_analytics.standings_features.rank_table`, the same records and order the standings features build from `odds_core.models.Event` rows with status FINAL (one per event) ([EPL context features](../modelling/epl-context-features.md)).
- `odds_core.team.normalize_team_name` returns an unknown name unchanged, so a misspelt team yields empty lists and `team_row: null`, not an error.
- The `team` game query is not season-scoped; only standings filter by season label.
- `odds_mcp.tools.epl.get_team_context` exists only for the EPL; MLB has no equivalent form or schedule tool.

## Related

- [Agent prompts](agent-prompts.md), where the agent uses these
- [Betting agent](betting-agent.md)
