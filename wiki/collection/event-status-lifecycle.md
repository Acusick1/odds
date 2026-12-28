---
type: explanation
title: Event status lifecycle
description: The six statuses, which job or command sets each, and what each status gates downstream.
sources:
  - odds_core.models.EventStatus
  - odds_lambda.storage.writers.OddsWriter.update_event_status
  - odds_lambda.jobs.update_status._update_event_statuses
  - odds_lambda.jobs.fetch_scores.update_scores
  - odds_lambda.jobs.fetch_oddsportal_results.process_results
  - odds_lambda.jobs.fetch_mlb_results.process_results
  - odds_lambda.jobs.fetch_espn_games._mark_postponed_events
  - odds_lambda.espn_nba_schedule.sync_games
  - odds_lambda.storage.espn_game_reader.EspnGameReader.get_postponed_home_games
  - odds_lambda.odds_api_events.resolve_odds_api_events
  - odds_core.models.EventStatus.can_become
  - odds_lambda.scheduling.helpers.get_next_kickoff
  - odds_lambda.betting.settle_bets
  - scripts.ingest_football_data_uk._ingest_one_match
status: stable
---

# Event status lifecycle

`odds_core.models.EventStatus` has six values: `scheduled`, `live`, `final`, `cancelled`, `postponed`, `unmatched`. Unmatched marks an MLB event with no game in MLB's schedule; `odds_lambda.storage.event_unmatched.mark_unmatched` sets it, through `odds events mark-unassignable`, and `odds_lambda.storage.event_unmatched.clear_unmatched` returns it to SCHEDULED when the event gets a `gamePk`. New [events](../storage/events.md) default to SCHEDULED. Most transitions go through `odds_lambda.storage.writers.OddsWriter.update_event_status` (the FDUK loader sets FINAL on the event directly, and the resolver functions `odds_lambda.storage.event_unmatched.mark_unmatched` and `odds_lambda.storage.event_unmatched.clear_unmatched` set UNMATCHED and SCHEDULED), which stamps `updated_at`, refuses FINAL without both scores, refuses a move that `odds_core.models.EventStatus.can_become` does not allow, and for FINAL sets `home_score`, `away_score` and `completed_at` ([odds-writer](../storage/odds-writer.md)). Five jobs, the FDUK loader and three commands write status. The jobs themselves are described on [results-jobs](results-jobs.md).

## Allowed moves

`odds_core.models.EventStatus.can_become` is the one definition. A status may always be rewritten to itself.

| From | May become |
|---|---|
| SCHEDULED | LIVE, FINAL, CANCELLED, POSTPONED, UNMATCHED |
| LIVE | SCHEDULED, FINAL, CANCELLED, POSTPONED, UNMATCHED |
| POSTPONED | SCHEDULED, FINAL, CANCELLED, UNMATCHED |
| CANCELLED | FINAL |
| FINAL | nothing else |
| UNMATCHED | SCHEDULED |

A result is the strongest evidence, so every status but FINAL and UNMATCHED can reach FINAL, and FINAL never leaves it. An UNMATCHED event has no game to take a result from, and leaves only for SCHEDULED.

## Who sets what

| Transition | Setter | Rule |
|---|---|---|
| (new) → SCHEDULED | `odds_lambda.storage.event_resolver.resolve_event` (only when no event matches, by `gamePk`, source id or teams, and both teams are canonical teams of the league, [canonical teams](../storage/event-resolver.md#canonical-teams); the database numbers the new event; an MLB game outside the MLB schedule is dropped, not created, and so is a game Odds API ingestion, event sync or `odds discover games` lists already under way), called by the live jobs, Odds API ingestion, the backfill, event sync, `odds discover games` and the NBA ESPN sync (`odds_lambda.espn_nba_schedule.sync_games`) (`odds_lambda.odds_api_events.resolve_odds_api_events`) | default status |
| SCHEDULED → LIVE | `odds_lambda.jobs.update_status._update_event_statuses` | events already past `commence_time` within `odds_lambda.jobs.update_status.STATUS_WINDOW` (four hours), the window the job's run decision also checks; `reader.get_events_by_date_range(status=SCHEDULED)` |
| → FINAL | `odds_lambda.jobs.fetch_scores.update_scores` | Odds API `/scores` ([results-jobs](results-jobs.md#fetch-scores)), only when `completed` and both scores parse, on the event that holds the entry's id as its Odds API external id (`odds_lambda.odds_api_events.find_event_by_odds_api_id`) |
| → FINAL | `odds_lambda.jobs.fetch_oddsportal_results.process_results` | Football leagues: OddsPortal finished events naming the league's canonical teams, for the scheduled job of the current season, for events already past kick-off that are SCHEDULED, LIVE, POSTPONED, or FINAL without scores (`odds_lambda.results_run.awaiting_result`, read by `odds_lambda.results_run.get_pending_events`, which also reads each MLB event's `gamePk` from its `mlb_stats_api` external id); a run that settles nothing alerts ([results-jobs](results-jobs.md#fetch-oddsportal-results)) |
| → CANCELLED | `odds_lambda.jobs.fetch_oddsportal_results.process_results` | Football leagues, in the same runs as → FINAL: OddsPortal results row with status 5 ("Canceled") matched to a pending SCHEDULED or LIVE event; a row naming a team outside the league's canonical teams settles nothing and is a run error ([results-jobs](results-jobs.md#fetch-oddsportal-results)) |
| → FINAL, CANCELLED, POSTPONED | `odds_lambda.jobs.fetch_mlb_results.process_results` | MLB: the state of the game a pending event's `gamePk` names in the MLB Stats API schedule; a run that settles nothing alerts ([results-jobs](results-jobs.md#fetch-mlb-results)) |
| → FINAL, POSTPONED, CANCELLED | `odds_lambda.espn_nba_schedule.sync_games`, from `fetch-espn-games-nba` and `odds events sync-nba-games` | NBA: the status ESPN's scoreboard gives a game (`STATUS_FINAL` with both scores, `STATUS_POSTPONED`, `STATUS_CANCELED`) for the event it resolves, when `odds_core.models.EventStatus.can_become` allows it ([NBA schedule](polymarket-odds-snapshots.md#nba-schedule-from-espn)) |
| → POSTPONED | `odds_lambda.jobs.fetch_espn_games._mark_postponed_events` | a Premier League `espn_games` row with status "Postponed" at the event's kick-off (within the event-matching window), for a SCHEDULED or LIVE event ([EPL context data](epl-context-data.md#espn-games)) |
| POSTPONED → SCHEDULED | `odds_lambda.storage.event_kickoff.move_kickoff` ([Kick-off authority](../storage/kickoff-authority.md)), from the live OddsPortal and Betfair jobs and the Odds API writers (ingestion, the backfill, event sync (`odds_lambda.odds_api_events.resolve_odds_api_events`) and `odds discover games`), `fetch-mlb-results` and `odds events assign-game-pks` / `set-game-pk`, each passing the current time, and `odds merge collected`, which passes the time the collector learned the start ([merging collected data](../operations/howto-merge-collected-data.md#what-it-merges)); the MLB Stats API, and football-data.co.uk for an event no other source has observed, may move to a past start, and the Odds API never moves to a start at or before that time; any other source is also refused a start at or before it on an event with an `odds_core.models.EventPostponement` row | the event moves to a new start on its league's [kick-off authority](../storage/kickoff-authority.md) ([Event matching](../storage/event-matching.md#live-mlb-events)) |
| LIVE → SCHEDULED | `odds_lambda.storage.event_kickoff.move_kickoff`, from the same callers | the event moves to a start after the clock passed to the call, a postponement ([kick-off authority](../storage/kickoff-authority.md#before-and-after-the-stored-kick-off)) |
| → FINAL | `scripts.ingest_football_data_uk._ingest_one_match` | an existing event with no scores, whatever its status (a row matching several events is skipped), gets FDUK's full-time score and FINAL (a new event's kick-off is the CSV time in the league's timezone, UK local time by default, stored as UTC, `scripts.ingest_football_data_uk.parse_kickoff`), in the run that matches its row, whether or not its snapshots change ([historical-ingest-scripts](historical-ingest-scripts.md#matching-ids-and-idempotency)) |
| → UNMATCHED | `odds events mark-unassignable` (`odds_lambda.storage.game_pk_backfill.mark_no_game_pk`, through `odds_lambda.storage.event_unmatched.mark_unmatched`) | an MLB event with no `gamePk` that has no game in MLB's schedule, which settlement and the unsettled-events check then leave out; a FINAL event keeps its status and only its acknowledgement records it |
| UNMATCHED → SCHEDULED | `odds_lambda.storage.event_unmatched.clear_unmatched`, when `odds_lambda.storage.event_resolver.record_game_pk` gives the event a `gamePk` (from `odds_lambda.storage.event_resolver.resolve_event`, for a game of two canonical MLB teams, or `odds_lambda.storage.game_pk_backfill.apply_assignment`) | the acknowledgement is deleted too |
| → FINAL | `odds fetch scores` (`odds_cli.commands.fetch.fetch_scores`), `odds backfill scores` | manual; `backfill scores` sets FINAL from NBA game logs ([odds-api-backfill](odds-api-backfill.md)) |
| → LIVE, FINAL, POSTPONED, CANCELLED | `odds merge collected` (`odds_lambda.merge_collected`) | manual; the status an AWS collector stored, when `odds_core.models.EventStatus.can_become` allows it; any but FINAL only at the same kick-off ([merging collected data](../operations/howto-merge-collected-data.md#what-it-merges)) |

Re-discovery changes a status only through a kick-off move by `odds_lambda.storage.event_kickoff.move_kickoff`, back to SCHEDULED: a POSTPONED event that moves, and a LIVE event that moves to a start in the future. Every other status, and every score and `completed_at`, is left alone by the resolver ([events](../storage/events.md#writing-events)).

Two kinds of orphan have no source signal and stay SCHEDULED or LIVE: an event whose kick-off moved by more than the matching window leaves its old event beside a new one, and an EPL event that neither OddsPortal nor ESPN reports as cancelled or postponed. They age out of the status and scores windows ([results-jobs](results-jobs.md)). ESPN's "Canceled" description and OddsPortal's postponed status id have not been observed in collected data, so neither is mapped.

`update-status` and `fetch-scores` self-schedule with a backward decision. The status job counts only SCHEDULED events as needing work, the scores job any non-FINAL event in its window ([self-scheduling](../scheduling/self-scheduling.md)).

## What each status gates

- Schedule-driven readers filter on SCHEDULED: `odds_lambda.scheduling.helpers.get_next_kickoff`, and three of the MCP tools: `odds_mcp.server.get_upcoming_games` and `odds_mcp.server.get_slate_briefs` list SCHEDULED events only, and `odds_mcp.server.place_bet` rejects an event that is not SCHEDULED, before any sharp reading or candidate check (the run-candidates job filters the same way). The other MCP tools look an event up by its integer id with no status filter. The three depend on update-status running on the production host ([mcp-market-tools](../agent/mcp-market-tools.md)).
- Training, standings and bet settlement read only FINAL events (`odds_lambda.betting.settle_bets`). Bets settle on FINAL, with both scores present (on every [run-candidates](../evaluation/run-candidates-job.md#one-run) run among others), (graded by the market's outcomes, `h2h` or `1x2`, or by the total score against a totals bet's half line, with profit from the bet's decimal price) and are voided on CANCELLED (a POSTPONED event's bets stay open), so stalled results jobs leave bets unsettled ([bets](../agent/bets.md#settlement)).
- Flipping to LIVE removes a started game from pre-game proximity decisions, because the fetch-odds gate keys off SCHEDULED events.
- A status flip is not what stops pre-game fetching: the fetch job's gating is tier-based ([fetch-tier](../storage/fetch-tier.md)), and `odds_lambda.jobs.fetch_odds.main`, which runs for one league (EPL or NBA), has no status check at all (an event-sync failure is logged at error level and alerts once per outage, `event_sync_failed:<job>`; a gated run still writes its heartbeat; [flow](fetch-odds-job.md#flow)). `odds_lambda.jobs.update_status._update_event_statuses` only flips the status; nothing in it stops later odds fetches for a started game.

## Related

- [Results and status jobs](results-jobs.md)
- [Events table](../storage/events.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
- [Job deployment matrix](../scheduling/job-deployment-matrix.md)
