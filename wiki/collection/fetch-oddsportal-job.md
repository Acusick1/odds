---
type: reference
title: The fetch-oddsportal job
description: LEAGUE_SPECS, which match feeds a run asks for and in what order they are served, the crowded kick-offs it serves from the Odds API instead, flow, cadence, alerts, heartbeats and the coverage report of odds_lambda.jobs.fetch_oddsportal.
sources:
  - odds_core.job_specs.JOB_SPECS
  - odds_lambda.jobs.fetch_oddsportal.main
  - odds_lambda.jobs.fetch_oddsportal.LEAGUE_SPECS
  - odds_lambda.jobs.fetch_oddsportal.LeagueSpec
  - odds_lambda.jobs.fetch_oddsportal.CADENCE
  - odds_lambda.jobs.fetch_oddsportal.ROW_CADENCE
  - odds_lambda.jobs.fetch_oddsportal.RUN_BUDGET
  - odds_lambda.oddsportal_feeds
  - odds_lambda.oddsportal_coverage
  - odds_cli.commands.scrape.coverage
  - odds_lambda.jobs.fetch_oddsportal.candidate_scrape_leads
  - odds_lambda.jobs.fetch_oddsportal.crowded_leagues
  - odds_lambda.crowded_kickoffs.assign
  - odds_lambda.crowded_kickoffs.clusters
  - odds_lambda.crowded_kickoffs.crowded_plan
  - odds_lambda.crowded_kickoffs.load_fixtures
  - odds_lambda.crowded_kickoffs.has_spare_units
  - odds_lambda.crowded_kickoffs.serve_moved_games
  - odds_lambda.crowded_kickoffs.CLUSTER_SPAN
  - odds_lambda.crowded_kickoffs.ODDSPORTAL_CLUSTER_CAPACITY
  - odds_lambda.crowded_kickoffs.NEVER_MOVED
  - odds_lambda.crowded_kickoffs.RESERVE_UNITS
  - odds_lambda.crowded_kickoffs.CALL_MARGIN
  - odds_lambda.crowded_kickoffs.KICKOFF_TOLERANCE
  - odds_lambda.crowded_kickoffs.MISSED_LOOKBACK
  - odds_lambda.jobs.fetch_oddsportal.SOURCE
  - odds_lambda.jobs.fetch_oddsportal.collection_source
  - odds_lambda.jobs.fetch_oddsportal.ingest_league
  - odds_lambda.jobs.fetch_oddsportal.scrape_league
  - odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS
  - odds_core.config.AlertConfig.heartbeat_expectations
mentions:
  - odds_core.alerts.job_alert_context
status: stable
---

# The fetch-oddsportal job

`odds_lambda.jobs.fetch_oddsportal.main(ctx)` reads pre-match odds over HTTP ([oddsportal-scraper](oddsportal-scraper.md)), converts them to the canonical shape and stores one snapshot per market with its price rows through `odds_lambda.storage.writers.OddsWriter.store_envelope`, and a snapshot already stored under its key is skipped ([Writing price rows](../storage/price-tables.md#writing-price-rows)). It is in the default local `bootstrap_jobs` and runs on the production host ([job-deployment-matrix](../scheduling/job-deployment-matrix.md#where-each-job-runs)). It has no Terraform rule or Lambda; a rule left in the AWS account from before their removal would scrape alongside the production host, and no code checks for a job enabled in both places. Deployed state: `odds scheduler list-jobs --backend aws`.

## Leagues

`odds_lambda.jobs.fetch_oddsportal.LEAGUE_SPECS` holds `odds_lambda.jobs.fetch_oddsportal.LeagueSpec` rows, each with a 48 h game horizon: six football leagues with market `1x2`, 3 outcomes and overnight 22-06 (EPL `england-premier-league`, listing `/football/england/premier-league/`; Championship `england-championship`, `/football/england/championship/`; La Liga `spain-laliga`, `/football/spain/laliga/`; Serie A `italy-serie-a`, `/football/italy/serie-a/`; Bundesliga `germany-bundesliga`, `/football/germany/bundesliga/`; Ligue 1 `france-ligue-1`, `/football/france/ligue-1/`), MLB (`mlb`, listing `/baseball/usa/mlb/`, market `home_away`, 2 outcomes, overnight 05-14) and NBA (`nba`, listing `/basketball/usa/nba/`, markets `home_away`, `totals_ladder` and `spreads_ladder`, 2 outcomes, overnight 07-15; the ladders store each game's main line and its neighbours as [ladder markets](oddsportal-scraper.md#ladder-markets)). OddsPortal lists NBA games by full team name, which are the canonical names. `ctx.sport` is required and only its spec runs; a missing league raises `ValueError` and an unknown league logs an error and returns. A spec's markets are the ones fetched routinely; a market only a candidate reads, such as EPL totals, is fetched [for its points](#which-feeds-a-run-asks-for) alone. The job reads its overnight window from `odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS` by the spec's league ([decision-engine](../scheduling/decision-engine.md#overnight-windows)). NBA events come from the ESPN NBA schedule (#725), so the NBA job stays dormant until that is scheduled, and the events of the five football leagues other than the EPL come from the [ESPN football schedule](espn-football-schedule.md).

## Flow

Scheduling follows the [shared collector lifecycle](../scheduling/self-scheduling.md#pattern). OddsPortal postbooks after the successful heartbeat.

1. Pre-schedule using `odds_lambda.collection_calendar.decide_collection_run` with `odds_lambda.jobs.fetch_oddsportal.CADENCE`, timed from the events' `commence_time` ([decision-engine](../scheduling/decision-engine.md#cadence)), and the [candidate leads](#input-points). With no event in the stored events or the league's published schedule within 28 days the run is dormant, the same decision for every collector: it books a 6 h check-in (or the moment a known event enters the 28 days), writes its heartbeat and returns without scraping ([dormancy](../scheduling/decision-engine.md#dormancy)). A scheduler restart keeps the pre-scheduled run ([bootstrap](../scheduling/local-scheduler.md#bootstrap-jobs-and-cron-table)).
2. Inside `job_alert_context(compound_name)`, `odds_lambda.jobs.fetch_oddsportal.ingest_league` runs `odds_lambda.jobs.fetch_oddsportal.scrape_league`: the listing and the book context, which [runs share](#request-limits), then the [feeds it is given slots for](#which-feeds-a-run-asks-for) within `odds_lambda.jobs.fetch_oddsportal.RUN_BUDGET` (15 min, which leaves time inside the job timeout for the last one). A deploy smoke waits 10 s at most. Beside it, within the same budget, the run makes the Odds API calls for the league's [crowded kick-offs](#crowded-kick-offs), so an OddsPortal failure does not stop them.
3. Each market is converted by `odds_lambda.oddsportal_adapter.convert_market` ([adapter](oddsportal-scraper.md#adapter)) and stored in its own transaction as it arrives, so a timeout, failure or restart loses only the request in flight and any market held in step 4. A payload archives its envelope, the event resolves through `odds_lambda.live_events.LiveEventFinder` and the [event resolver](../storage/event-resolver.md), which records the OddsPortal event id, and `odds_lambda.storage.writers.OddsWriter.store_envelope` stores the snapshot (source `oddsportal`, time basis `observed`). A game naming a team outside its league's canonical teams is dropped ([refused team names](../storage/event-matching.md#refused-team-names)). For MLB one schedule request per run resolves every listed game to its `gamePk`, and a game left unresolved gets no event or snapshot and is counted in `games_unresolved` ([live MLB events](../storage/event-matching.md#live-mlb-events)).
4. A market whose every book is pulled is held until the run has one with a price. If no market has, across `odds_lambda.jobs.fetch_oddsportal.PULLED_GAMES_FAULT` events or more, the run raises `odds_lambda.oddsportal_client.OddsPortalError` and stores none of them, because a feed marking every price pulled is a fault. Fewer events can be genuinely pulled, so they are stored.
5. A run that dropped MLB games sends the `games_dropped:<job>` warning (`odds_lambda.live_events.alert_dropped_games`, [alerts](../operations/alerts.md#alert-history)), which never fails the run.
6. Post-schedule. The next run is booked for now if this one used its whole budget with a candidate's window still open and not served, an Odds API call for a window that opened during the run falls after it, or the Odds API key reached its reserve during the run. Otherwise it is booked for when the first of the league's own feeds is due again, if that is before the cadence run, but never inside the overnight window. A feed the run got no slot for is due already, so the next run follows after a minute.

## Which feeds a run asks for

Match feeds are scarce ([request limits](#request-limits)). Every match feed request of the process, across leagues and retries, waits in one `odds_lambda.oddsportal_feeds.FeedQueue`, which grants one slot every `odds_lambda.oddsportal_feeds.FeedPaceSettings` `feed_interval_seconds` (`ODDSPORTAL_FEED_INTERVAL_SECONDS`, 105 s). Each slot goes to the waiting request that comes first in this order:

1. **Decisions.** The feed of each [input point](#input-points) whose window opens before the run ends, earliest deadline first, but a request that would [serve more points later](#input-points) after the others. Games with one deadline keep one order, so the games served at a lookback point are the ones served at its decision time.
2. **NBA moneylines.** The feeds that are due of every listed game within 48 h, the one fetched longest ago first. A feed is due again one `odds_lambda.jobs.fetch_oddsportal.ROW_CADENCE` interval after it was fetched (`odds_lambda.jobs.fetch_oddsportal.routine_due_at`).
3. **Everything else:** football, MLB and the NBA's ladder markets, likewise. The ladders are four of an NBA game's five requests, so ahead of football they would leave it none. A ladder's second request goes before the tier's other feeds. A snapshot is stamped with its last request, so a ladder whose requests would be more than `odds_lambda.jobs.fetch_oddsportal.SCOPE_SPREAD` apart is dropped. Events further out are not fetched.

A request waits only inside its window: a decision's until the input would be too late, a routine one until the run or the time before kick-off ends. A refused request goes back in the queue: a decision's behind the others of its deadline, a routine one behind the others of its tier until it gives up after `odds_lambda.jobs.fetch_oddsportal.FEED_ATTEMPTS`. A feed that cannot be read is asked for as often for a decision, and once otherwise. A routine feed that gave up, could not be read or was not stored is left alone for `odds_lambda.jobs.fetch_oddsportal.POSTPONEMENT` (1 h), unless it gave up while the queue was backing off. The queue remembers when it last fetched each feed for two days or until the process restarts. A market that failed to be stored is recorded in the run's errors and does not count as fetched, so a decision that needs it asks again.

### Request limits

OddsPortal answers `notFound` to a client that asks for match feeds faster than about one every 100 s. It also answers HTTP 429 when it gets too many requests of any kind (seen from the AWS collector in December 2026, most often in the hours with the most runs), so the job keeps every other request rare and slows down when told to:

- **Shared pages.** `odds_lambda.oddsportal_feeds.SiteCopies` keeps the last listing of each league for 30 minutes and the book context for 6 hours. When OddsPortal gives no new copy, one up to 6 hours old (2 days for the context) serves instead, so the run and its decisions go on. Until a new copy arrives, a new or moved game is missed. A page that arrives but cannot be read fails the run.
- **`Retry-After`.** When a 429 says how long to wait, no request of the process leaves until then, whichever job or league it is for (`odds_lambda.oddsportal_client.SiteHold`). A run that needs a page meanwhile ends without failing. Waits that add up to an hour with nothing served between them send the `oddsportal_feed_outage` alert. A wait over a day counts as a day, and a restarted scheduler asks once and is told again.
- **Back-off.** After a 429 on a feed or a page, the queue spaces its slots two intervals apart, then four, until it is served a feed it asked for since.
- **No quick retry.** A refused page is not asked for again for 10 minutes while an older copy serves. The [results job](results-jobs.md#fetch-oddsportal-results) waits 1 minute, then 3, or longer when a 429 asks for it, and leaves a wait over 10 minutes to its next run.

### Input points

A [rule candidate](../evaluation/candidate-rules.md#market-state) reads a market at its decision time and at each [lookback point](../evaluation/candidate-rules.md#lookback-points), from a snapshot no older than the maximum input age at that point. `odds_lambda.oddsportal_feeds.input_points` lists those points for every active rule candidate of the league that the live runner runs (one `odds_lambda.candidate_rules.registry.live_refusal` does not refuse), with the market and age, from the process's registry snapshot ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)). A point's window is the time from its maximum input age before it up to the point itself.

- **One fetch can serve several points.** `odds_lambda.oddsportal_feeds.next_decision_window` takes the window of the point due first and marks the part that later points' windows share, if it is at least one queue interval long. The request waits behind other decisions until that part begins, but goes before NBA and routine feeds. A point already served by the last fetch needs no other.
- **A run starts as each window opens.** `odds_lambda.jobs.fetch_oddsportal.candidate_scrape_leads` turns each window into a [lead](../scheduling/decision-engine.md#lead-runs) that still runs late until the window closes, inside the overnight window too. A run also serves the windows that open during it, because a league's job cannot start again while it is running.
- **An unreadable registry** logs `candidate_registry_invalid` and gives no points, so collection keeps its cadence.

## Crowded kick-offs

The queue's pace gives about eight feeds to one decision time, so a cluster of many games kicking off together leaves decisions without inputs. The free tier of the Odds API, on the key the league spends (key 0, shared with [fetch-odds](fetch-odds-job.md) and [fetch-scores](results-jobs.md); [keys](odds-api-client.md#retry-and-keys)), serves the decisions of the games moved off OddsPortal. The candidates read either source unchanged ([market state](../evaluation/candidate-rules.md#market-state)).

- **Which games move.** `odds_lambda.crowded_kickoffs.crowded_plan` reads the stored games of `odds_lambda.jobs.fetch_oddsportal.crowded_leagues` (the football leagues some active rule candidate decides) from 24 h before the run to 48 h after it, postponed and cancelled ones left out (`odds_lambda.crowded_kickoffs.load_fixtures`). `odds_lambda.crowded_kickoffs.clusters` groups them by kick-off: a cluster holds the games within `odds_lambda.crowded_kickoffs.CLUSTER_SPAN` (45 min) of its first game, and a longer gap between games starts a new one, so every run groups the same games alike. While more than `odds_lambda.crowded_kickoffs.ODDSPORTAL_CLUSTER_CAPACITY` (6) of a cluster's games remain on OddsPortal, `odds_lambda.crowded_kickoffs.assign` moves every game of the league with the most games in it, ties broken by league key. The leagues of `odds_lambda.crowded_kickoffs.NEVER_MOVED` (the EPL) stay. On 26 December 2026 that moves the Championship's ten 15:00 games and leaves the four EPL games. Prices and OddsPortal's state play no part. If the plan cannot be read, the run logs `crowded_plan_failed` and OddsPortal serves every game.
- **OddsPortal leaves them alone.** A moved game gets no `1x2` feed for its input points, and a routine one only before its next point's window opens and never inside one, so no later OddsPortal snapshot replaces the Odds API's. Its slots go to other requests.
- **The calls.** `odds_lambda.crowded_kickoffs.serve_moved_games` calls `/odds` for the league with market `h2h` and region `uk`, no named books, at 1 unit a call however many games it lists. It calls `odds_lambda.crowded_kickoffs.CALL_MARGIN` (1 min) before the earliest-closing window still unserved among the moved games' input points, so one snapshot serves every window open then. A window is served by a stored Odds API `1x2` snapshot of the game in it, or by the run's call at a time in it. A call that fails is not repeated for the windows it was due in. Calls due after the run ends wait for the next run. Only the moved games of the response not yet under way are stored, a listed game within `odds_lambda.crowded_kickoffs.KICKOFF_TOLERANCE` (5 min) of a moved game's kick-off counting as it, through `odds_lambda.ingestion.OddsIngestionService.ingest_sport` (source `odds_api`, time basis `observed`, market `1x2`, `betfair_ex_uk` stored as `betfair_exchange`; [ingestion](odds-ingestion-service.md)). The call writes its `fetch_logs` row, so its balance shows in `odds status quota` ([quota](odds-api-quota.md#scheduled-spend)). Each call records an `odds_api_crowded_call:key<N>` row in `alert_history` with its league, units and games.
- **The reserve.** `odds_lambda.crowded_kickoffs.has_spare_units` allows a call only while the key's latest balance ([readings](odds-api-quota.md#where-quota-is-recorded-alerted-and-checked)) is above `odds_lambda.crowded_kickoffs.RESERVE_UNITS` (100); a key with no reading in 31 days has spare units. At or below the reserve no game moves, so every game goes back to OddsPortal's queue at the next run, which is booked for now when a call was stopped. A deploy smoke makes no call and moves no game.
- For the current candidates, eight calls serve the decision times and lookback points of one moved league in a cluster of games sharing a kick-off. Spend by period is in [quota](odds-api-quota.md#scheduled-spend).

## Alerts

- **A failed run** raises inside [`odds_core.alerts.job_alert_context`](../operations/alerts.md#delivery): a critical alert (once per outage) and no heartbeat. The listing or book context failing raises, unless an [older copy](#request-limits) serves, and so does a run that fetched nothing when the feeds of `odds_lambda.jobs.fetch_oddsportal.EMPTY_RUN_GAMES` games or more could not be read, such as one that does not decrypt. A refused feed is not such a fault.
- **No feeds at all.** `odds_lambda.oddsportal_feeds.FeedQueue.outage` reports when no feed has been served for an hour over ten requests or more, and the job sends one `oddsportal_feed_outage` critical for all leagues, repeated at the stale reminder interval.
- **Empty collection.** `odds_lambda.collection_calendar.require_rows_for_games` raises `odds_lambda.collection_calendar.EmptyCollectionError` when an event lies within 48 h and the run stored nothing ([empty collection](../operations/alerting-and-heartbeats.md#empty-collection)). Three runs are left out, and log `oddsportal_empty_run_check_skipped`: one whose listed events have all started, one that had no feed due while feeds of moved games were left to the Odds API, and one that had games to price and got the feeds of fewer than `odds_lambda.jobs.fetch_oddsportal.EMPTY_RUN_GAMES` games, unless as many failed to be stored. Its slots went elsewhere or were refused, its feeds were all fresh, or its one game may have had no prices.
- **Crowded kick-offs.** `odds_api_reserve:key<N>`, a warning, fires once when the key's balance stops a move or a call, and again only after a call has been recorded since. `odds_api_crowded_missed:<sport>`, a warning repeated at the stale reminder interval, fires when calls fail, or when an input window of a moved game closed in the last `odds_lambda.crowded_kickoffs.MISSED_LOOKBACK` (6 h) with no Odds API snapshot. Neither fails the run.
- **Stale data.** The [stale-data check](../operations/health-monitor.md#stale-data-check) expects each routine market at `odds_lambda.jobs.fetch_oddsportal.ROW_CADENCE`, which is slower than the runs because a league's routine feeds wait for every decision and NBA feed.

## Coverage report

`odds scrape coverage --days N` (`odds_cli.commands.scrape.coverage`) prints per UTC day:

- **Decisions with inputs:** how many decisions that fell due, one per rule candidate the live runner runs, event and decision time, had a stored OddsPortal or Odds API snapshot in the window of every point they read, and how many had one from OddsPortal alone and from the Odds API alone (`odds_lambda.oddsportal_coverage.daily_coverage`). Decisions come from the registry as it is now. Odds API snapshots include the EPL's routine [fetch-odds](fetch-odds-job.md) ones.
- **Odds API units:** the units the [crowded kick-off](#crowded-kick-offs) calls spent, from their `alert_history` rows.
- **Feed responses:** how many requests were served, answered `notFound` or failed otherwise. Each run records its counts in `alert_history` under `oddsportal_feeds:<sport>`. A rise in `notFound` shows that the limit has changed.

## Heartbeats

Heartbeats are keyed `heartbeat:fetch-oddsportal-<suffix>`, one per league in the `heartbeats` field of its `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS`: 11 h for each football league and NBA and 12 h for MLB, covering the overnight window. They share the map in `odds_core.config.AlertConfig.heartbeat_expectations` with every other job's ([alerting-and-heartbeats](../operations/alerting-and-heartbeats.md#heartbeats)).

## Related

- [OddsPortal scraper](oddsportal-scraper.md)
- [Results and status jobs](results-jobs.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
