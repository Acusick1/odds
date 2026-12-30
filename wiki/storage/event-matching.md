---
type: reference
title: Event matching across sources
description: The matcher each ingest path uses to find its events row (window, team comparison, ambiguity rule) and the duplicates and NULL event ids that follow.
sources:
  - odds_lambda.storage.event_resolver.resolve_event
  - odds_lambda.storage.event_merge.find_match_id
  - odds_lambda.storage.event_merge.find_historical_candidates
  - odds_lambda.storage.event_resolver.MatchWindow
  - odds_lambda.odds_api_events
  - odds_lambda.storage.nba_event_match.match_nba_event
  - odds_core.league_teams.NBA_ABBREV_MAP
  - odds_lambda.storage.event_resolver.attach_event
  - odds_lambda.polymarket_sports.PolymarketSportConfig
  - odds_core.team.normalize_team_name
  - odds_core.league_teams.league_team
  - odds_lambda.mlb_game_resolver
  - odds_lambda.live_events.LiveEventFinder
  - odds_lambda.live_events.alert_dropped_games
  - odds_lambda.storage.event_resolver.resolve_unscheduled_mlb_event
  - odds_lambda.live_events.LiveEventFinder.store_listings
mentions:
  - odds_analytics.backfill_executor.BackfillExecutor.execute
  - odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_results
  - odds_lambda.mlb_stats_fetcher.MlbGameResult
status: stable
---

# Event matching across sources

Most odds writers share the [event resolver](event-resolver.md#steps): external ids are checked before normalized team and start-time matching. The database assigns integer event ids; source ids live in [external ids](events.md#external-ids). This page covers the differences between ingest paths; resolver mechanics belong on [Event resolver](event-resolver.md#steps), and schema on [Events table](events.md#columns).

## Matchers

| Ingest path | Source-specific behavior |
|---|---|
| Historical OddsPortal and football-data.co.uk | Use the resolver's historical window; ambiguous events are skipped ([historical matching](event-resolver.md#steps)). |
| Live OddsPortal, Betfair and Odds API | Resolve through `odds_lambda.live_events.LiveEventFinder`; MLB games first resolve to a schedule gamePk ([live MLB events](#live-mlb-events)). |
| NBA ESPN schedule | Resolves events directly with source `espn` ([NBA schedule](../collection/nba-injuries-and-stats.md#nba-schedule-from-espn)). |
| Football ESPN schedule | Resolves upcoming events of the Championship, La Liga, Serie A, the Bundesliga and Ligue 1 directly with source `espn`, after dropping those with a team outside the league's canonical teams ([ESPN football schedule](../collection/espn-football-schedule.md#dropped-games)). |
| Polymarket | Attaches to existing events and creates none ([attaching without creating](event-resolver.md#attaching-without-creating)); NBA team names come from ticker abbreviations. |
| NBA injuries and game logs | Match one team's event in an ET game-day window rather than a two-team game; ambiguous or missing matches leave `event_id` NULL ([NBA event matching](../collection/nba-injuries-and-stats.md#event-matching)). |

## Consequences of the differences

- A resolver miss can create a duplicate; a Polymarket miss writes no snapshot, and an NBA context miss leaves a NULL link. External ids let games with different times reuse one event before team matching.
- Matching never merges existing events. Twins require an explicit [event merge](event-merge.md#kept-event).
- An injury-report team/date pair without a matching event is invisible to per-event readers; the injury job warns about unmatched pairs ([NBA event matching](../collection/nba-injuries-and-stats.md#event-matching)).

## MLB gamePk resolver

`odds_lambda.mlb_game_resolver` maps listed MLB events to their MLB Stats API `gamePk`, the identity an event holds as its `mlb_stats_api` external id ([Events table](events.md#external-ids)). The OddsPortal collector (once per market it stores) and the Betfair job (once per run) call it ([live MLB events](#live-mlb-events)); events created before they did hold no `gamePk` until they are claimed.

`odds_lambda.mlb_game_resolver.resolve_batch` takes `odds_lambda.mlb_game_resolver.GameRow`s (home, away, start, and Betfair's game number when known) and makes one `odds_lambda.mlb_stats_fetcher.MlbStatsFetcher.fetch_results` range request over the MLB dates they span (split into 30-day calls only for longer spans). `odds_lambda.mlb_game_resolver.resolve_game_pks` returns, in input order, an `odds_lambda.mlb_game_resolver.ResolvedGame` (the `gamePk` and the `odds_lambda.mlb_game_resolver.ResolutionRule` that chose it; `schedule` marks a game taken from the schedule itself, as the [MLB season load](../collection/mlb-season-load.md) does) or an `odds_lambda.mlb_game_resolver.UnresolvedGame` with an `odds_lambda.mlb_game_resolver.UnresolvedReason`; `odds_lambda.mlb_game_resolver.resolve_batch` logs `mlb_game_unresolved` for each unresolved row. It raises `odds_lambda.mlb_game_resolver.MlbScheduleUnavailable` when the request still fails after the fetcher's retries, the response is not JSON or has no `dates` list, or it lists no games for a non-empty batch.

Rows and schedule slots are grouped by `odds_core.team.normalize_team_name` team pair and MLB date. A row's MLB date is the US Eastern date of its start (`odds_lambda.mlb_game_resolver.mlb_date`), so a 02:10Z start belongs to the previous day. A slot's date is the `dates[].date` it is listed under (`odds_lambda.mlb_stats_fetcher.MlbGameResult.schedule_date`), because a postponed slot stays under its original date while its `officialDate` moves to the day it is played. Every slot counts, postponed ones included, so a rescheduled game is found under both dates by one `gamePk`; the continuation slot of a resumed suspended game does not count. Within a group the first rule that applies wins:

1. **One game**: that game, unless its start is more than `odds_lambda.mlb_game_resolver.MAX_SINGLE_GAME_GAP` from the row's and is not TBD.
2. **Doubleheader**: the game with the row's game number; without one, when the batch lists as many un-numbered rows for the group as there are games, rows and games paired by start order. Order, not time, is the signal, because a TBD game 2 carries MLB's placeholder start a few minutes after game 1 while OddsPortal lists it at an estimated later time (#612).
3. **Lone row**: when every other game is Live or Final and began more than `odds_lambda.mlb_game_resolver.STARTED_SIBLING_MARGIN` (3 min) before the row's start, the remaining game if it is still Scheduled. Cancelled games and states the resolver does not recognise (`odds_lambda.mlb_stats_fetcher.MlbGameState`) are never taken here.
4. **Start time**: the one game with a slot of any state starting within `odds_lambda.mlb_game_resolver.START_MATCH_WINDOW` (15 min) of the row's start. This covers OddsPortal starts listed a minute after MLB's and a lone game-1 row while game 2 is pending. Two games inside the window, or a TBD placeholder start inside it, leave the row unresolved: a TBD game 2's placeholder sits a few minutes after game 1, so a row there may be either game.
5. Otherwise unresolved.

The same module reads a game's slots for the jobs that follow it after resolution: `odds_lambda.mlb_game_resolver.played_slots` gives each game's played slot (`odds_lambda.mlb_game_resolver.PlayedSlot`, neither postponed, cancelled nor a resumed continuation, preferring a set start over a TBD one), `odds_lambda.mlb_game_resolver.PlayedSlot.start_for` where an event moves to it, and `odds_lambda.mlb_game_resolver.final_scores` each Final game's score. The `gamePk` backfill ([Event merge](event-merge.md#assigning-gamepks)) and [fetch-mlb-results](../collection/results-jobs.md#fetch-mlb-results) use them.

## Live MLB events

`odds_lambda.live_events.LiveEventFinder` is how the live [OddsPortal collector](../collection/oddsportal-collector.md#what-is-stored) and the [Betfair](../collection/betfair-exchange.md) job find the event of each game. `odds_lambda.live_events.LiveEventFinder.for_run` resolves every distinct MLB game of the run with one `odds_lambda.mlb_game_resolver.resolve_batch` call, before they open their database session; Betfair rows carry the doubleheader game number from the event name ([Betfair](../collection/betfair-exchange.md#client-and-adapter)), OddsPortal rows none. Other sports skip the MLB schedule. Each stores its games through `odds_lambda.live_events.LiveEventFinder.store_listings`: in one transaction, in game-lock order (`odds_lambda.live_events.lock_order`), each event and its snapshot in its own savepoint, so a failed event is rolled back alone and the run's other writes stand; `odds_lambda.live_events.ListingWrites.snapshots_stored` sums the snapshots inserted, not the envelopes stored. Per game, `odds_lambda.live_events.LiveEventFinder.resolve` then does one of the following; for other sports it is the resolved case without a `gamePk`. It records the source's id for the event (the OddsPortal event id, the Betfair event id). `odds_lambda.live_events.LiveEventFinder.game_key` gives the same lookup without creating anything: an MLB game's resolved `gamePk` (none when the resolver's rule was `odds_lambda.mlb_game_resolver.ResolutionRule.SIBLING_STARTED`), otherwise the event within ±2 h. The Betfair job uses it to match a book it did not price to a calendar event ([empty-run check](../collection/betfair-exchange.md#the-fetch-betfair-exchange-job)).

- **Resolved**: `odds_lambda.storage.event_resolver.resolve_event` with the `odds_lambda.mlb_game_resolver.ResolvedGame`, whose start is the game's scheduled start (from a slot neither postponed nor TBD) and whose sibling starts are the listed starts of the pair's other games that day. Its anchor time is that start, or the row's listed start when the schedule gives none.
  1. The event holding that `gamePk`.
  2. Else the event holding the source's id for the game, when it holds no `gamePk`.
  3. Else the nearest same-pair event within ±2 h of the anchor (ties go to the one stored first), which takes the `gamePk` when it holds none and no sibling start is nearer to it. An event holding a `gamePk` is never claimed, and a nearer sibling means it is that game's event, so a TBD game 2 listed a few minutes after game 1 does not take game 1's event.
  4. Else a new event created with the `gamePk` at the anchor time.

  When the event found or claimed has a `commence_time` other than the scheduled start (a postponed game replayed in another slot), it moves to that start and a POSTPONED event becomes SCHEDULED (`odds_lambda.storage.event_kickoff.move_kickoff` on the MLB Stats API's authority at the current time, which may move a game to a past start; [a move](kickoff-authority.md#a-move)). A concurrent run resolving the same pair waits on the resolver's game lock until this run commits, so it finds the event holding the `gamePk` ([locks and transactions](event-resolver.md#locks-and-transactions)). The MLB Stats API ranks first for MLB, so `odds_lambda.storage.event_kickoff.move_kickoff` never holds its move back for another source's snapshots.
- **Unresolved**: no event and no snapshot. `odds_lambda.mlb_game_resolver.resolve_batch` has logged `mlb_game_unresolved` with the reason, and the job records an `odds_lambda.live_events.DroppedGame` (counted as `games_unresolved`).
- **Schedule unavailable** (`odds_lambda.mlb_game_resolver.MlbScheduleUnavailable`, logged once per run as `mlb_schedule_unavailable`): `odds_lambda.storage.event_resolver.resolve_unscheduled_mlb_event` attaches the game, under the game lock and recording the source's id, to the event of its pair within ±2 h only when exactly one exists and the row carries no doubleheader game number, since without the schedule either could be another game. Otherwise the game is dropped (`games_skipped_schedule_unavailable`) and no event is created, since a new one could not carry its `gamePk`. The job adds `MLB schedule unavailable: no new events created` to its errors.

When a run drops any game other than one under way, the job sends `games_dropped:<job>` with the count and the matchups (`odds_lambda.live_events.alert_dropped_games`; its `stored` keyword names what the run stores, "odds" or, for the ESPN football schedule, an event; [Alerts](../operations/alerts.md#alert-history)) and still completes with its heartbeat.

`odds_lambda.storage.event_resolver.ListedGame` raises `ValueError` for an MLB game without its `gamePk` or with the historical window, so the resolver never creates one. The historical loaders (`scripts.ingest_oddsportal._ingest_one_game`, which skips an NBA game with a side outside the 30 teams, and `scripts.ingest_football_data_uk._ingest_one_match`, which reads kick-offs in the league's timezone, UK local time by default, `scripts.ingest_football_data_uk.parse_kickoff`) cover NBA and EPL, the FDUK loader also any football league it is given a sport key for and its snapshots of each market (`scripts.ingest_football_data_uk.FdukLeague`), and match with the historical window; their snapshots' tiers follow from each one's time basis and the event's other snapshots ([the tier a snapshot covers](fetch-tier.md#the-tier-a-snapshot-covers)). The Odds API writers resolve an MLB game through its `gamePk` too ([Odds API events](#odds-api-events)); the `sports` allowlist of the `fetch-odds` `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS` limits that job to EPL and NBA, so the scheduler never runs them for MLB; only a manual `odds discover` or `odds fetch` does.

## Refused team names

Every path through the resolver takes a team only by its canonical name in the game's league (`odds_core.league_teams.league_team`, [Event resolver](event-resolver.md#canonical-teams)), reading the league's own aliases before the global map (the Odds API's "Celta Vigo" is Celta B in the Segunda, the La Liga club in La Liga). `odds_lambda.live_events.lock_order` and `odds_lambda.live_events.LiveEventFinder.game_key` name teams the same way, so an Odds API game, its lock and its stored event agree. A game listing any other name is neither matched nor created: `odds_lambda.live_events.LiveEventFinder.resolve` and `odds_lambda.live_events.LiveEventFinder.attach_historical` drop it as `odds_lambda.live_events.SkipReason.UNKNOWN_TEAM`, its detail naming the league and the raw name, and the run sends `games_dropped:<job>` for it with its other drops. Nothing of the game is written, so a spelling with no alias stops its game's prices rather than storing them under a second event. Adding the alias (or, for a promoted club, the club) clears it on the next run ([Add a league](../collection/howto-add-sport.md)).

## Odds API events

Event sync (`odds_lambda.event_sync.EventSyncService.sync_sport`), `odds discover games` and ingestion (`odds_lambda.ingestion.OddsIngestionService.ingest_sport`, which resolves only the games its `keep` predicate accepts) resolve each game the Odds API lists in a response through `odds_lambda.live_events.LiveEventFinder.resolve` with `odds_lambda.odds_api_events.resolve_odds_api_event`; the historical backfill (`odds_analytics.backfill_executor.BackfillExecutor.execute` and `odds_analytics.backfill_executor.BackfillExecutor.probe`, which both store what each call fetches at the source's own snapshot time, on the grid's phase or off it) only attaches games to stored events ([historical games](#historical-odds-api-games)). Its id is recorded as the game's `odds_api` external id; a created event receives a database-assigned integer id ([schema](events.md#external-ids)). Lookup and creation follow the [resolver steps](event-resolver.md#steps). `odds_lambda.odds_api_events.odds_api_finder` makes the finder once per response (the backfill: once per call), so an MLB response reads the MLB schedule once and finds each game by `gamePk` exactly as the live jobs do ([live MLB events](#live-mlb-events)); a game that schedule lacks, and a game listed under way that matches no event, is dropped, logged as `odds_api_game_dropped` and counted by neither the inserted nor the updated count. Ingestion and the backfill report drops through `odds_lambda.live_events.alert_dropped_games`, which leaves out games dropped as under way; a drop is not a failure, but a backfill call that stores none of the events it serves counts toward the run's streak of sparse calls, one of the run's guards ([guards](../collection/odds-api-backfill.md#executing-calls)).

- **Found by id.** The event holding the API's id as an external id, else a team-and-start match (`odds_lambda.storage.event_resolver.resolve_event`, step 3). Its league, teams, status and scores are left as stored, a kick-off the API moves is offered to `odds_lambda.storage.event_kickoff.move_kickoff`, which never takes the API's start of a game under way ([kick-off authority](kickoff-authority.md#before-and-after-the-stored-kick-off)), and an id the API reissues replaces the recorded one ([Event resolver](event-resolver.md#refused-ids)).
- **Never created in play.** The API lists a game already under way at its actual start, not its schedule. In ingestion, event sync and `odds discover games`, a game whose listed start is at or before the response's time matches an event but creates none: it is dropped as `odds_lambda.live_events.SkipReason.UNDER_WAY`. MLB is exempt, because a new MLB event takes the MLB schedule's start rather than the listed one ([live MLB events](#live-mlb-events)). The historical backfill creates no event at all ([historical games](#historical-odds-api-games)). This reverses [#687](https://github.com/Acusick1/odds/issues/687), which created such a game's event at its in-play start; that start is how 40 NBA events came to be stored at their tip-off rather than their schedule ([#784](https://github.com/Acusick1/odds/issues/784)). The OddsPortal collector and the Betfair job refuse a game more than an hour past instead (`odds_lambda.live_events.LIVE_EVENT_STALE_THRESHOLD`).
- **One transaction per batch.** `odds_lambda.odds_api_events.resolve_odds_api_events` resolves a batch in game-lock order, each game in its own savepoint (`odds discover games` commits every 100 games, so a transaction never holds thousands of locks). Ingestion resolves and stores each event in its own session and commit.
- **Lookups the other way.** `odds_lambda.odds_api_events.find_event_by_odds_api_id` finds the event an Odds API id names, for `fetch-scores` and `odds fetch scores`.

### Historical Odds API games

The backfill prices only the FINAL events its manifest was costed against, so it attaches each listed game through `odds_lambda.odds_api_events.attach_historical_odds_api_event` (`odds_lambda.live_events.LiveEventFinder.attach_historical`) and never creates an event or moves a kick-off:

- **Football and NBA.** The game attaches to the stored event of its teams within ±2 h of the kick-off the game gives (`odds_lambda.storage.event_resolver.attach_listing` with `by_listed_start`), and never by its Odds API id. The game's id is then recorded on that event (a reissued id replaces the old one).
- **MLB.** The game attaches to the event holding its `gamePk`, else to the event holding its Odds API id or a match within ±2 h, either holding no `gamePk` ([live MLB events](#live-mlb-events)); no `gamePk` is recorded.
- **No stored event.** The game is dropped with reason `no_event` (`odds_lambda.live_events.SkipReason`; a game naming a team outside its league is dropped as `unknown_team` instead, see [refused team names](#refused-team-names)) and reported with the run's other drops; nothing of it is written. A game outside the loaded events (a Championship play-off, which football-data.co.uk does not list) is dropped this way.
- **Id held by another event.** When the matched event refuses the game's Odds API id because another event holds it (a SCHEDULED event an earlier backfill created at a postponed event's original date), the game is dropped with reason `id_refused`, its detail naming the id, the event holding it and the matched event (`odds_lambda.live_events.describe_refusal`), and the refusal is logged in `data_quality_logs`. Nothing is written.
- **A postponed event.** The event football-data.co.uk loaded sits at the kick-off it was played. A game listed before the postponement gives the original kick-off, so it is dropped; one listed after the new date is set attaches. Because the Odds API id is not a lookup key, a rerun of an earlier call drops the same game again, whatever the event holds by then.

How twins are merged and detected is on [Event merge](event-merge.md). The resolver's lookup order, lock and the ids it records are on [Event resolver](event-resolver.md).

## Related

- [Event merge](event-merge.md)
- [Events table](events.md)
- [OddsWriter](odds-writer.md)
- [Historical ingest scripts](../collection/historical-ingest-scripts.md)
- [OddsReader](odds-reader.md)
