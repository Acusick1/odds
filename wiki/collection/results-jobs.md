---
type: reference
title: Results and status jobs
description: "update-status, fetch-scores, fetch-mlb-results, odds fetch scores and the football results the OddsPortal collector reads: cadence, flow, heartbeats, failure handling."
sources:
  - odds_lambda.jobs.update_status.main
  - odds_lambda.jobs.update_status._update_event_statuses
  - odds_lambda.jobs.update_status._status_decision
  - odds_lambda.jobs.fetch_scores.main
  - odds_lambda.jobs.fetch_scores.update_scores
  - odds_lambda.jobs.fetch_scores.SCORES_WINDOW
  - odds_lambda.oddsportal_results.settle_page
  - odds_lambda.oddsportal_schedule.results_owed
  - odds_lambda.jobs.fetch_mlb_results
  - odds_lambda.pending_results
  - odds_lambda.pending_results.awaiting_result
  - odds_lambda.storage.event_merge.find_match_id
  - odds_cli.commands.fetch.fetch_results
  - odds_cli.commands.events.repair_scores_command
  - odds_lambda.storage.mlb_score_repair.check_scores
  - odds_lambda.storage.mlb_score_repair.repair_scores
  - odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_results
  - odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_game
  - odds_lambda.oddsportal_client.parse_results_page
  - odds_lambda.oddsportal_client.CancelledMatch
  - odds_lambda.oddsportal_client.parse_archive_path
  - odds_lambda.scheduling.decision.decide_backward
  - odds_lambda.scheduling.decision.decide_backward_resilient
  - odds_cli.commands.fetch.fetch_scores
status: stable
---

# Results and status jobs

Three jobs, one command and [the OddsPortal collector](oddsportal-collector.md) move events to LIVE, FINAL, POSTPONED and CANCELLED ([event-status-lifecycle](event-status-lifecycle.md)). The three jobs are in the default local `bootstrap_jobs` and run on the production host ([job-deployment-matrix](../scheduling/job-deployment-matrix.md#where-each-job-runs)); their AWS rules are dormant.

## update-status

`odds_lambda.jobs.update_status.main(ctx)` flips SCHEDULED events whose `commence_time` has passed to LIVE. It is a global job (not per-league): one schedule `update-status` (on AWS the always-created rule `odds-update-status`). It runs for `data_collection.sports` when no league is given.

1. `odds_lambda.jobs.update_status._status_decision` calls `odds_lambda.scheduling.decision.decide_backward_resilient` with a 4-hour window, 1 h active and 6 h idle intervals, counting only `{EventStatus.SCHEDULED}`.
2. Pre-schedule under `update-status`, skip if idle.
3. Inside `job_alert_context("update-status")`, `odds_lambda.jobs.update_status._update_event_statuses` reads SCHEDULED events with `commence_time` within `odds_lambda.jobs.update_status.STATUS_WINDOW` (four hours) and calls `update_event_status(LIVE)` for each that has started, then commits once and logs `event_statuses_updated`.
4. Re-decide and post-schedule.

`odds_lambda.jobs.update_status._update_event_statuses` does not filter by league while the gate does, so when a per-league schedule fires it flips events of every league. Only events that kicked off within that same `odds_lambda.jobs.update_status.STATUS_WINDOW` are eligible, so if the job was down longer, older SCHEDULED events can only reach FINAL through the scores or results jobs.

## fetch-scores

`odds_lambda.jobs.fetch_scores.main(ctx)` is the Odds API `/scores` job. It is per league, and the `sports` allowlist of its `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS` limits its schedules to EPL to save Odds API quota (`fetch-odds` also runs for NBA, on its own key; `fetch-injuries` is NBA-only and spends none), so no scheduled job fetches MLB or NBA scores from the Odds API; NBA events reach FINAL through the [ESPN sync](polymarket-odds-snapshots.md#nba-schedule-from-espn) and MLB events reach FINAL through [fetch-mlb-results](#fetch-mlb-results).

1. Gate with `odds_lambda.scheduling.decision.decide_backward_resilient` using `odds_lambda.jobs.fetch_scores.SCORES_WINDOW` (3 days), `odds_lambda.jobs.fetch_scores.SCORES_ACTIVE_INTERVAL` 6 h and `odds_lambda.jobs.fetch_scores.SCORES_IDLE_INTERVAL` 12 h: it runs while any event that kicked off in the last three days is not FINAL. Any non-FINAL event counts (`odds_lambda.scheduling.decision.decide_backward`), including POSTPONED and CANCELLED ones.
2. Pre-schedule, then skip if idle.
3. `odds_lambda.jobs.fetch_scores.update_scores`: call `TheOddsAPIClient.get_scores(sport, days_from=3)`, and for every `completed` entry with parseable scores find the event the entry's Odds API id names (`odds_lambda.odds_api_events.find_event_by_odds_api_id`: the event holding it as an `odds_api` external id, else none) and call `update_event_status(FINAL, home_score, away_score)` on it, then commit. An entry naming no stored event is logged (`score_event_not_found`) and skipped.
4. Re-decide and post-schedule.

Per-event failures are logged and skipped. A whole-job failure re-raises through [`odds_core.alerts.job_alert_context`](../operations/alerts.md#delivery), which sends the `job_failure:fetch-scores-<suffix>` critical once per outage. Each `/scores` call costs 2 units because the client sends `daysFrom` (#441; [odds-api-client](odds-api-client.md#cost-per-call)). Every run after the pre-schedule, gated ones included, writes `heartbeat:fetch-scores-<suffix>`.

`odds fetch scores` (`odds_cli.commands.fetch.fetch_scores`) runs the same `odds_lambda.jobs.fetch_scores.update_scores` for a required `--sport` (its key pays for the call) over `--days` (default 3) and prints how many listed events it updated; it does not gate, reschedule or alert.

## OddsPortal results

Every football event reaches FINAL through its league's OddsPortal results page: the ESPN schedule sync reads no results ([ESPN football schedule](espn-football-schedule.md#the-job)). [The OddsPortal collector](oddsportal-collector.md#which-request-goes-next) reads the pages, one request per page, while a finished game has no result.

1. **What is owed.** `odds_lambda.pending_results.get_pending_events` gives the league's events of the current season (`odds_core.time.season_start`; the results pages hold no other) that are past kick-off and SCHEDULED, LIVE, POSTPONED, or FINAL without both scores (`odds_lambda.pending_results.awaiting_result`, which `odds quality coverage` also counts as [missing scores](../storage/coverage-checks.md#odds-quality)). `odds_lambda.oddsportal_schedule.results_owed` leaves out games that may still be played, and looks for games of the last day alone while there are any, so one that never gets a result does not make every look read the whole season.
2. **Pages.** The first request finds the address of the league's [results archive](oddsportal-scraper.md#results-archive), which the collector remembers until a page cannot be read. Each later one reads a page, newest first, until a page holds a kick-off more than 2 h before the oldest game owed, nothing is owed, or the pages run out.
3. **Settling.** `odds_lambda.oddsportal_results.settle_page` resolves each finished or cancelled row to the league's canonical names (`odds_core.league_teams.league_team`) and finds its event with `odds_lambda.storage.event_merge.find_match_id` (same teams, within `odds_lambda.storage.event_merge.EVENT_MATCH_WINDOW` of 2 h). A pending event becomes FINAL with the score, or CANCELLED for a cancelled row unless it is already FINAL. Each event commits alone, and one that fails is logged and stays pending.

A row naming another team is logged as `result_team_refused` and settles nothing. A page with rows but no finished or cancelled one, while an event more than 24 h old waits, raises `odds_lambda.oddsportal_client.OddsPortalError`, because its format has probably changed. Either way the event stays pending, and the [unsettled-events check](../operations/health-monitor.md) alerts a day after its kick-off.

No postponed row has been observed on the EPL results page, so a postponed event stays pending until ESPN marks it POSTPONED (the EPL's event sync and the [ESPN football schedule](espn-football-schedule.md#the-job) both do) ([event-status-lifecycle](event-status-lifecycle.md#who-sets-what)).

## fetch-mlb-results

`odds_lambda.jobs.fetch_mlb_results.main(ctx)` settles MLB events from the MLB Stats API schedule by their `gamePk` ([event matching](../storage/event-matching.md#live-mlb-events)). It is one job, not per league (`fetch-mlb-results`, no suffix), and books its runs without a league. `odds_lambda.jobs.fetch_mlb_results.process_results`:

1. **Read**: `odds_lambda.pending_results.get_pending_events` for `baseball_mlb`, as above. Events without a `gamePk` are never touched. One still SCHEDULED or LIVE a day after kick-off is reported by the `unsettled_events:baseball_mlb` check unless it is marked as having no game, which makes it UNMATCHED (`odds events mark-unassignable`) ([health monitor](../operations/health-monitor.md)).
2. **Fetch** (`odds_lambda.jobs.fetch_mlb_results._fetch_slots`): one schedule call with scores (`hydrate=linescore,gameInfo`) (`odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_results`) from the day before the earliest pending event's MLB date (US Eastern) to the day after today, then one `odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_game` call per game with no played slot in that range, which finds a replay booked later than today. A failed call fails the run.
3. **Decide** (`odds_lambda.jobs.fetch_mlb_results.game_outcome`), from all the game's slots: the played slot is the one neither postponed, cancelled nor a resumed continuation (`odds_lambda.mlb_game_resolver.played_slots`).
   - Final (`odds_lambda.mlb_game_resolver.final_scores`): FINAL with MLB's home and away score.
   - A played slot not yet Final (a replay still to come, or a game in progress): no status change.
   - No played slot: CANCELLED when a slot is cancelled, else POSTPONED when one is postponed.
   - The game absent from the schedule: nothing.
4. **Write**, per event in its own transaction (`odds_lambda.jobs.fetch_mlb_results._apply`): the event first follows its game to the played slot (`odds_lambda.storage.event_kickoff.move_kickoff` to `odds_lambda.mlb_game_resolver.PlayedSlot.start_for` on the MLB Stats API's authority at the current time, which may be a past start ([kick-off authority](../storage/kickoff-authority.md#before-and-after-the-stored-kick-off)), the step the live jobs and the `gamePk` backfill take), then takes the status through `odds_lambda.storage.writers.OddsWriter.update_event_status`. A TBD start moves an event only when it is on another date. An event moved to a replay that has not started leaves the pending query until its new start passes.

A postponed slot's event normally reaches the played slot before this job sees it: live ingestion moves the event holding the `gamePk` whenever OddsPortal or Betfair lists the replay ([event matching](../storage/event-matching.md#live-mlb-events)). The job moves it only when no live game did. `odds_lambda.jobs.fetch_mlb_results.ResultsStats` counts FINAL (`events_updated`), CANCELLED, POSTPONED (including events already POSTPONED whose game still has no played slot) and moved events; every other pending event, those without a `gamePk` included, is unresolved. Each settled doubleheader game goes to the event holding its own `gamePk`, so a placeholder TBD start cannot swap the two games' scores.

`odds fetch results [--lookback-days N]` (`odds_cli.commands.fetch.fetch_results`) runs the same settle by hand, over a chosen lookback or every pending event.

## Run, alerts and booking

`odds_lambda.jobs.fetch_mlb_results.main` runs the settle inside `odds_core.alerts.job_alert_context`, then in `finally` books tomorrow 08:00 UTC through `odds_lambda.scheduling.helpers.self_schedule`, ignoring overnight windows. A scheduling failure sends `odds_core.alerts.send_scheduling_failure`, which never raises, so it cannot mask the original exception. The job has no pre-schedule, so a kill before `finally` skips the reschedule and ends the chain (#438). On the local scheduler a run past `odds_lambda.scheduling.runner.JOB_TIMEOUT` is cancelled and alerted, and a failed run that booked nothing is re-booked ([Local scheduler](../scheduling/local-scheduler.md#scheduling-primitives)). The job fails, with a critical alert and no heartbeat, when updating any event in the database raised, after the other events are settled (`odds_lambda.jobs.fetch_mlb_results.ResultsStats.errors`).

`odds_lambda.jobs.fetch_mlb_results.record_run_outcome`, called after each run, writes a `results_settled:baseball_mlb` row to `odds_core.models.AlertHistory` when the run settled events FINAL. When a run settles none, it sends `results_stalled:baseball_mlb` if unresolved events that kicked off after the latest such row are still pending more than 24 h on, so unmatched events from before the job's last settling run stay quiet, and a job with no settling run on record does not warn. `odds_lambda.health_monitor.HealthMonitor.check_unsettled_events` covers single stuck football, MLB and NBA events, reminding every 24 h ([health monitor](../operations/health-monitor.md)).

## Verifying MLB scores

`odds events repair-scores [--apply]` (`odds_cli.commands.events.repair_scores_command`) checks every FINAL `baseball_mlb` event against the game its `gamePk` names. `odds_lambda.storage.mlb_score_repair.repair_scores` reads the linescore schedule over the events' MLB dates, padded a day each side (`odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_results`), and fetches each game not Final in it by `gamePk` (`odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_game`). `odds_lambda.storage.mlb_score_repair.check_scores` compares each event's score with its game's Final score (`odds_lambda.mlb_game_resolver.final_scores`): equal is correct, different (or no stored score) a mismatch. An event without a `gamePk`, or whose game is not Final, is unmatched and never changed.

Without `--apply` it prints a summary line (`FINAL baseball_mlb events: N; correct: …; mismatch: …; unmatched: …`), then one line per mismatch (`  MISMATCH <event id> <start> <away> @ <home>: stored h-a, MLB h-a (game <gamePk>)`) and per unmatched event (`  UNMATCHED <event id> …: <reason>`), and writes nothing. With `--apply` `odds_lambda.storage.mlb_score_repair.repair_scores` writes `home_score` and `away_score` of the mismatches only, in one transaction, bypassing the status guard that a FINAL event cannot be settled again; a second run reports no mismatches. It corrects events settled before MLB was settled by `gamePk`, such as a doubleheader whose games took each other's score, and is re-run after the `gamePk` backfill ([Assign MLB events their gamePk](../storage/howto-assign-mlb-game-pks.md)).

## Heartbeats

`heartbeat:fetch-mlb-results` is expected every 26 h. `update-status` writes `heartbeat:update-status` but has no default expectation, and `fetch-scores` is expected every 13 h per league (the 12 h idle interval plus 1 h; no overnight pause) ([alerting-and-heartbeats](../operations/alerting-and-heartbeats.md#heartbeats)).

## Related

- [Event status lifecycle](event-status-lifecycle.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
- [Odds API ingestion service](odds-ingestion-service.md)
