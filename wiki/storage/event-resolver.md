---
type: reference
title: Event resolver
description: How resolve_event finds or creates the one event a source lists (canonical team gate, lock, lookup order, ±2 h match, creation) and records the source's id, and which ids it refuses.
sources:
  - odds_lambda.storage.event_resolver
  - odds_core.league_teams
  - odds_core.models.EventExternalId
  - odds_lambda.storage.event_unmatched
  - odds_lambda.storage.game_pks
mentions:
  - odds_lambda.storage.event_merge.find_historical_candidates
  - odds_lambda.mlb_game_resolver.ResolvedGame
  - odds_lambda.storage.event_merge.find_match_candidates
status: stable
---

# Event resolver

`odds_lambda.storage.event_resolver.resolve_event(session, game)` returns the one [event](events.md) a source lists, creating it only when none matches, and records the source's id for it in `event_external_ids` ([Events table](events.md#external-ids)). The OddsPortal collector, the Betfair job and the live Odds API writers call it through `odds_lambda.live_events.LiveEventFinder.resolve` ([live MLB events](event-matching.md#live-mlb-events)), the NBA ESPN sync (`odds_lambda.espn_nba_schedule.sync_games`) calls it directly with source `espn`, the MLB season load (`odds_lambda.mlb_season_load.load_games`) calls it directly with source `mlb_stats_api` and the schedule's own game ([MLB season load](../collection/mlb-season-load.md)), and the historical OddsPortal and football-data.co.uk ingest scripts call it directly with the historical window ([Historical ingest scripts](../collection/historical-ingest-scripts.md#matching-ids-and-idempotency)); the other writers find events their own way ([Event matching across sources](event-matching.md)). The decision behind it is [ADR-0018](../../docs/adr/0018-surrogate-event-key-with-external-ids.md).

## Input

`odds_lambda.storage.event_resolver.ListedGame` is the event as one source lists it:

- `source` (`odds_core.vocabulary.Source`), `sport_key`, `sport_title`, both teams and `commence_time`.
- `external_id`: the id the source issued for the game, which the resolver records; the event's own id (`odds_core.models.Event.id`) is the database's. Constructing a game with one from a source outside `odds_core.vocabulary.EXTERNAL_ID_SOURCES` (football-data.co.uk) raises `ValueError`.
- `mlb_game`: an MLB game's `odds_lambda.mlb_game_resolver.ResolvedGame`, required for `baseball_mlb` (`ValueError` without it).
- `match_window` (`odds_lambda.storage.event_resolver.MatchWindow`): `live` (the default, ±2 h) or `historical` (±24 h, for rows whose recorded start may be a day off). A historical MLB game raises `ValueError`, since MLB matches by `gamePk`.
- `earliest_created_start`: set by `odds_lambda.live_events.LiveEventFinder.resolve` for every game it resolves. A game starting at or before it matches an event but creates none: `odds_lambda.storage.event_resolver.StaleListing` is raised instead, before anything is written. The OddsPortal collector and the Betfair job set it an hour (`odds_lambda.live_events.LIVE_EVENT_STALE_THRESHOLD`) before the run; ingestion, event sync and `odds discover games` set it to the Odds API response's time for every league but MLB (an MLB Odds API game sets none), so a game listed under way creates nothing and `odds_lambda.odds_api_events.resolve_odds_api_event` drops it ([Odds API events](event-matching.md#odds-api-events)).

The result is an `odds_lambda.storage.event_resolver.ResolvedEvent`: the event and an `odds_lambda.storage.event_resolver.Resolution` saying how it was found (`by_external_id`, `by_game_pk`, `matched` or `created`).

## Canonical teams

Each team name is first resolved to its canonical name in the game's league by `odds_core.league_teams.league_team`: the name normalised by `odds_core.team.league_team_name` (`odds_core.team.normalize_team_name` after the league's own aliases) must be in the league's `odds_core.league_teams.LEAGUE_TEAMS`, the canonical name of every team the league's stored events name, across every season stored (NBA's are the values of `odds_core.league_teams.NBA_ABBREV_MAP`, the ticker abbreviation lookup). Any other name, or a league with no list, raises `odds_core.league_teams.UnknownTeam` naming the league and the raw name, before the lock and before anything is written. An event is therefore created or matched only under its league's canonical names, so one team cannot be stored under two spellings, and a stored event under any other name is never matched. `odds_lambda.storage.event_resolver.resolve_event`, `odds_lambda.storage.event_resolver.attach_listing` (and so `odds_lambda.storage.event_resolver.attach_event`), `odds_lambda.storage.event_resolver.find_event` and `odds_lambda.storage.event_resolver.resolve_unscheduled_mlb_event` all raise it. `odds_lambda.live_events.LiveEventFinder` (which locks and finds events by the same league names, as `odds_lambda.price_rows.expand_envelope` names a stored event's outcomes) turns it into a dropped game, which the run alerts on ([Event matching across sources](event-matching.md#refused-team-names)); the direct callers count it as a per-game error.

A promoted club, or a season before the football lists begin (2021-22), needs its canonical name added to `odds_core.league_teams.LEAGUE_TEAMS`, and each source's spelling of it, the Odds API's included, an alias in `odds_core.team`, before its events can be stored (a backfill-only football league has its list from 2021-22 to 2026-27); a backfill drops every game of a club whose Odds API spelling has no alias ([Add a league](../collection/howto-add-sport.md)). A game the Odds API files under a league that does not play it (Auxerre v Rennes under Ligue 2) stays refused: its clubs are not that league's, and the alias map ignores the league. A spelling that names a different club in one league than elsewhere is an `odds_core.team.LEAGUE_TEAM_ALIASES` entry for that league only: the Odds API's "Celta Vigo" is Celta B ("Celta Fortuna") in the Segunda and the La Liga club everywhere else.

## Steps


1. **Lock.** A transaction advisory lock (`pg_advisory_xact_lock`) on `odds_lambda.storage.event_resolver.event_lock_key` of (sport, home, away), held until the caller's transaction ends. Writers resolving the same event therefore run one after the other, and the second sees the event the first created. The key leaves out the date, so two sources placing one event on different UTC dates take the same lock. See [locks and transactions](#locks-and-transactions) for the order rule.
2. **MLB by `gamePk`.** The event holding the `gamePk` as an `mlb_stats_api` external id (`odds_lambda.storage.game_pks.event_holding_game_pk`).
3. **By source id.** The event holding (`source`, `external_id`). For MLB an event found this way counts only when it holds no `gamePk`, since the `gamePk` is the game's identity.
4. **Match.** For a live game, the nearest event of the same league and teams within ±2 h (`odds_lambda.storage.event_merge.find_match_candidates`) of the game's kick-off: for MLB the schedule's start when it has one, else the listed start. Ties go to the event with the lowest id, the one stored first. For MLB only events holding no `gamePk` count, and none matches when another game of the pair that day (`sibling_starts`) is scheduled nearer to the nearest event, so a doubleheader's second game never takes the first game's event.
5. **Create.** A SCHEDULED event at that kick-off, numbered by the database.

Then it records the ids and moves the kick-off:

- The source's id, when the game has one.
- For MLB, the `gamePk` as an `mlb_stats_api` id (`odds_lambda.storage.event_resolver.record_game_pk`), which also undoes [no game in the schedule](#no-game-in-the-schedule). Readers find an event's `gamePk`, and the event holding a `gamePk`, in `event_external_ids` only (`odds_lambda.storage.game_pks`, whose `odds_lambda.storage.game_pks.events_holding_game_pks_by_pk` looks up many at once).
- `odds_lambda.storage.event_kickoff.move_kickoff` once, with the current time as the clock (the MLB Stats API and football-data.co.uk may move an event to a past start): for MLB with the MLB Stats API and the schedule's start; for other leagues with the source and its listed start. `odds_lambda.storage.event_kickoff.move_kickoff` alone decides whether it moves ([Kick-off authority](kickoff-authority.md#before-and-after-the-stored-kick-off)).

It flushes and never commits ([Commit contract](storage-layer.md#commit-contract)).

A historical game (`odds_lambda.storage.event_resolver.MatchWindow.HISTORICAL`) takes the candidates within ±24 h (`odds_lambda.storage.event_merge.find_historical_candidates`) instead: a lone candidate matches whatever its distance; with several, the nearest within ±2 h matches (ties to the lowest id), and when none is within ±2 h the row is ambiguous: it is logged as `ambiguous_historical_match` and `odds_lambda.storage.event_resolver.AmbiguousHistoricalMatch` is raised before anything is written, so no further event is created for the game; the historical scripts count the row as skipped. Neighbouring events of the same teams (an NBA back-to-back) are therefore never conflated. An OddsPortal historical game cannot move a played event, because `odds_lambda.storage.event_kickoff.move_kickoff` refuses a past start from a source outside `odds_lambda.storage.event_kickoff.PLAYED_START_SOURCES`; football-data.co.uk is in it and moves an event only when no higher-ranked source holds an id on it.

## Attaching without creating

`odds_lambda.storage.event_resolver.attach_listing(session, game)` is for a writer that creates no events (the Odds API backfill, and Polymarket through `odds_lambda.storage.event_resolver.attach_event`). It takes the game lock and looks the game up as `odds_lambda.storage.event_resolver.resolve_event` does (steps 1 to 4), then records the source's id on the event it found. With `by_listed_start` it skips the lookup by the source's id and only matches the teams within the game's window of the listed start, so a game listed at a kick-off more than 2 h from its event's (an original date before a postponement) attaches to nothing; an MLB game, found by `gamePk`, raises `ValueError`. The Odds API backfill passes it for every sport but MLB ([historical games](event-matching.md#historical-odds-api-games)). It returns `None`, creating nothing, when no event matches, and an `odds_lambda.storage.event_resolver.RefusedId` (the event found, the id, and the `odds_lambda.storage.event_resolver.ExternalIdCheck` naming the event that holds it or the event's other id) when the id is [refused](#refused-ids); the caller writes nothing for that game. `odds_lambda.storage.event_resolver.attach_event(session, game)`, which Polymarket calls (through `odds_lambda.polymarket_odds.listed_game`), is the default lookup that returns `None` for a refusal too. A refusal is logged once per event and description, not on every run. It does not offer the listed start to `odds_lambda.storage.event_kickoff.move_kickoff`, since such a source is not a schedule authority. `odds_lambda.storage.event_resolver.attach_events` attaches a batch in lock-key order and answers in input order, as `odds_lambda.storage.event_resolver.resolve_events` does. Both flush and never commit, and the [lock order](#locks-and-transactions) applies.

`odds_lambda.storage.event_resolver.find_event(session, game)` is the same lookup without the lock and without recording anything, for a read-only count of what attaching would do.

## MLB without the schedule

`odds_lambda.storage.event_resolver.resolve_unscheduled_mlb_event` is the lookup for an MLB game listed while the MLB schedule is unavailable. Under the same game lock it matches only the one event of the pair within ±2 h, and only for a row with no doubleheader game number, since without the schedule either game could be another. It records the source's id on that event, never creates one and moves no kick-off; with no match it returns `None`.

## No game in the schedule

`odds_lambda.storage.event_unmatched.mark_unmatched(session, event, reason)` records that an MLB event has no game in MLB's schedule. It sets the status to UNMATCHED and stores `reason` as the event's `missing_mlb_game_pk` acknowledgement (`odds_core.models.HealthCheckAcknowledgement`, [Events table](events.md#health-check-acknowledgements)), replacing an earlier reason. An event whose status cannot become UNMATCHED (`odds_core.models.EventStatus.can_become`, a FINAL one) keeps its status and still gets the acknowledgement. It raises `ValueError` for an empty reason, a non-MLB event or one holding a `gamePk`. `odds_lambda.storage.game_pk_backfill.mark_no_game_pk` (`odds events mark-unassignable`) is its caller. Settlement leaves the event out by its UNMATCHED status (`odds_lambda.storage.unsettled_events.find_unsettled_events` takes only SCHEDULED and LIVE events). The `gamePk` health check and the gamePk planning read the acknowledgement instead (`odds_lambda.storage.event_unmatched.unmatched_reasons`), because a FINAL event keeps its status when marked and would otherwise be listed and planned again on every run. `odds_lambda.storage.event_unmatched.clear_unmatched` undoes it when the event gets a `gamePk` (`odds_lambda.storage.event_resolver.record_game_pk`, called by the resolver and by `odds_lambda.storage.game_pk_backfill.apply_assignment`): the acknowledgement is deleted and an UNMATCHED event becomes SCHEDULED ([Event status lifecycle](../collection/event-status-lifecycle.md)).

## Locks and transactions

The game lock is released only when the caller's transaction commits or rolls back. Two transactions that each hold one game lock and wait for the other's would deadlock, so within one transaction `odds_lambda.storage.event_resolver.resolve_event` takes game locks in ascending key order: a new lock below one the transaction already holds raises `odds_lambda.storage.event_resolver.LockOrderError` before it is requested. Re-taking a held lock is allowed. A caller resolving several events in one transaction passes them to `odds_lambda.storage.event_resolver.resolve_events`, which resolves them in key order and returns the results in input order. A caller that commits after each event can use `odds_lambda.storage.event_resolver.resolve_event` in any order.

Code that changes a stored event's identity outside the resolver takes the same lock with `odds_lambda.storage.event_resolver.lock_game`, under the same order rule, and records an id the event's stored data holds with `odds_lambda.storage.event_resolver.record_external_id`, which applies the rules of [Refused ids](#refused-ids) and logs each refusal once per event and id.

## Refused ids

An id is recorded only when neither the event nor the id is already taken. `odds_lambda.storage.event_resolver.check_external_id` decides, read-only, what recording an id would do (`odds_lambda.storage.event_resolver.IdDecision`), and the resolver acts on it. It refuses the id, logging `external_id_refused` and adding a `data_quality_logs` row through `odds_lambda.storage.data_quality.record_issue`, when:

- the event already holds a different id from that source (except the Odds API, below), or
- another event holds the id.

The Odds API reissues ids, so a different `odds_api` id for an event replaces the stored one: the old row is deleted and `external_id_replaced` is logged with `old_external_id` in the `data_quality_logs` row.

The resolved event is returned either way. The table's unique keys enforce the same rules for any other writer ([Events table](events.md#external-ids)).

## Related

- [Events table](events.md)
- [Event matching across sources](event-matching.md)
- [Kick-off authority](kickoff-authority.md)
