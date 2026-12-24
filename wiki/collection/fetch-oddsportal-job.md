---
type: reference
title: The fetch-oddsportal job
description: LEAGUE_SPECS, which match feeds a run asks for and in what order they are served, flow, cadence, alerts, heartbeats and the coverage report of odds_lambda.jobs.fetch_oddsportal.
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

`odds_lambda.jobs.fetch_oddsportal.main(ctx)` reads pre-match odds over HTTP ([oddsportal-scraper](oddsportal-scraper.md)), converts them to the canonical shape and stores one snapshot per market with its price rows through `odds_lambda.storage.writers.OddsWriter.store_envelope`, and a snapshot already stored under its key is skipped ([Writing price rows](../storage/price-tables.md#writing-price-rows)). It is in the default local `bootstrap_jobs` and runs on the production host ([job-deployment-matrix](../scheduling/job-deployment-matrix.md#where-each-job-runs)). It has no Terraform rule or Lambda; a rule left in the AWS account from before their removal would scrape alongside the production host, and no code checks for a job enabled in both places. Deployed state: `odds scheduler list-jobs --backend aws`. On the production host, one hung run ends the local chains (#485).

## Leagues

`odds_lambda.jobs.fetch_oddsportal.LEAGUE_SPECS` holds `odds_lambda.jobs.fetch_oddsportal.LeagueSpec` rows, each with a 48 h game horizon: six football leagues with market `1x2`, 3 outcomes and overnight 22-06 (EPL `england-premier-league`, listing `/football/england/premier-league/`; Championship `england-championship`, `/football/england/championship/`; La Liga `spain-laliga`, `/football/spain/laliga/`; Serie A `italy-serie-a`, `/football/italy/serie-a/`; Bundesliga `germany-bundesliga`, `/football/germany/bundesliga/`; Ligue 1 `france-ligue-1`, `/football/france/ligue-1/`), MLB (`mlb`, listing `/baseball/usa/mlb/`, market `home_away`, 2 outcomes, overnight 05-14) and NBA (`nba`, listing `/basketball/usa/nba/`, markets `home_away`, `totals_ladder` and `spreads_ladder`, 2 outcomes, overnight 07-15; the ladders store each game's main line and its neighbours as [ladder markets](oddsportal-scraper.md#ladder-markets)). OddsPortal lists NBA games by full team name, which are the canonical names. `ctx.sport` is required and only its spec runs; a missing league raises `ValueError` and an unknown league logs an error and returns. A spec's markets are the ones fetched routinely; a market only a candidate reads, such as EPL totals, is fetched [for its points](#which-feeds-a-run-asks-for) alone. The job reads its overnight window from `odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS` by the spec's league ([decision-engine](../scheduling/decision-engine.md#overnight-windows)). NBA events come from the ESPN NBA schedule (#725), so the NBA job stays dormant until that is scheduled, and the events of the five football leagues other than the EPL come from the [ESPN football schedule](espn-football-schedule.md).

## Flow

Scheduling follows the [shared collector lifecycle](../scheduling/self-scheduling.md#pattern). OddsPortal postbooks after the successful heartbeat.

1. Pre-schedule using `odds_lambda.collection_calendar.decide_collection_run` with `odds_lambda.jobs.fetch_oddsportal.CADENCE`, timed from the events' `commence_time` ([decision-engine](../scheduling/decision-engine.md#cadence)), and the [candidate leads](#input-points). With no event in the stored events or the league's published schedule within 28 days the run is dormant, the same decision for every collector: it books a 6 h check-in (or the moment a known event enters the 28 days), writes its heartbeat and returns without scraping ([dormancy](../scheduling/decision-engine.md#dormancy)). A scheduler restart keeps the pre-scheduled run ([bootstrap](../scheduling/local-scheduler.md#bootstrap-jobs-and-cron-table)).
2. Inside `job_alert_context(compound_name)`, `odds_lambda.jobs.fetch_oddsportal.ingest_league` runs `odds_lambda.jobs.fetch_oddsportal.scrape_league`: the listing, the book context, then the [feeds it is given slots for](#which-feeds-a-run-asks-for) within `odds_lambda.jobs.fetch_oddsportal.RUN_BUDGET` (15 min, which leaves time inside the job timeout for the last one). A deploy smoke waits 10 s at most.
3. Each market is converted by `odds_lambda.oddsportal_adapter.convert_market` ([adapter](oddsportal-scraper.md#adapter)) and stored in its own transaction as it arrives, so a timeout, failure or restart loses only the request in flight and any market held in step 4. A payload archives its envelope, the event resolves through `odds_lambda.live_events.LiveEventFinder` and the [event resolver](../storage/event-resolver.md), which records the OddsPortal event id, and `odds_lambda.storage.writers.OddsWriter.store_envelope` stores the snapshot (source `oddsportal`, time basis `observed`). A game naming a team outside its league's canonical teams is dropped ([refused team names](../storage/event-matching.md#refused-team-names)). For MLB one schedule request per run resolves every listed game to its `gamePk`, and a game left unresolved gets no event or snapshot and is counted in `games_unresolved` ([live MLB events](../storage/event-matching.md#live-mlb-events)).
4. A market whose every book is pulled is held until the run has one with a price. If no market has, across `odds_lambda.jobs.fetch_oddsportal.PULLED_GAMES_FAULT` events or more, the run raises `odds_lambda.oddsportal_client.OddsPortalError` and stores none of them, because a feed marking every price pulled is a fault. Fewer events can be genuinely pulled, so they are stored.
5. A run that dropped MLB games sends the `games_dropped:<job>` warning (`odds_lambda.live_events.alert_dropped_games`, [alerts](../operations/alerts.md#alert-history)), which never fails the run.
6. Post-schedule. If the run used its whole budget with a candidate's window still open and not served, the next run is booked for now.

## Which feeds a run asks for

OddsPortal answers `notFound` to a client that asks for match feeds faster than about one every 100 s. Every match feed request of the process, across leagues and retries, therefore waits in one `odds_lambda.oddsportal_feeds.FeedQueue`, which grants one slot every `odds_lambda.oddsportal_feeds.FeedPaceSettings` `feed_interval_seconds` (`ODDSPORTAL_FEED_INTERVAL_SECONDS`, 105 s). Each slot goes to the waiting request that comes first in this order:

1. **Decisions.** The feed of each [input point](#input-points) whose window opens before the run ends, earliest deadline first, but a request that would [serve more points later](#input-points) after the others. Games with one deadline keep one order, so the games served at a lookback point are the ones served at its decision time.
2. **NBA.** Every listed game within 48 h, all its markets, the one fetched longest ago first. The second request of a ladder market goes before the tier's other feeds. A snapshot is stamped with its last request, so a ladder whose requests would be more than `odds_lambda.jobs.fetch_oddsportal.SCOPE_SPREAD` apart is dropped.
3. **Football and MLB.** Every listed game within 48 h, likewise. Events further out are not fetched.

A request waits only inside its window: a decision's until the input would be too late, a routine one until the run or the time before kick-off ends. A refused request goes back in the queue: a decision's behind the others of its deadline, a routine one behind the others of its tier until it gives up after `odds_lambda.jobs.fetch_oddsportal.FEED_ATTEMPTS`. A feed that cannot be read is asked for as often for a decision, and once otherwise. The queue remembers when it last fetched each feed for two days or until the process restarts. A market that failed to be stored is recorded in the run's errors and does not count as fetched, so the next run asks for it again.

### Input points

A [rule candidate](../evaluation/candidate-rules.md#market-state) reads a market at its decision time and at each [lookback point](../evaluation/candidate-rules.md#lookback-points), from a snapshot no older than the maximum input age at that point. `odds_lambda.oddsportal_feeds.input_points` lists those points for every active rule candidate of the league, with the market and age, from the process's registry snapshot ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)). A point's window is the time from its maximum input age before it up to the point itself.

- **One fetch can serve several points.** `odds_lambda.oddsportal_feeds.next_decision_window` takes the window of the point due first and marks the part that later points' windows share, if it is at least one queue interval long. The request waits behind other decisions until that part begins, but goes before NBA and routine feeds. A point already served by the last fetch needs no other.
- **A run starts as each window opens.** `odds_lambda.jobs.fetch_oddsportal.candidate_scrape_leads` turns each window into a [lead](../scheduling/decision-engine.md#lead-runs) that still runs late until the window closes, inside the overnight window too. A run also serves the windows that open during it, because a league's job cannot start again while it is running.
- **An unreadable registry** logs `candidate_registry_invalid` and gives no points, so collection keeps its cadence.

## Alerts

- **A failed run** raises inside [`odds_core.alerts.job_alert_context`](../operations/alerts.md#delivery): a critical alert (once per outage) and no heartbeat. The listing or book context failing raises, and so does a run that fetched nothing if any of its feeds could not be read, such as one that does not decrypt. A refused feed is not such a fault.
- **No feeds at all.** `odds_lambda.oddsportal_feeds.FeedQueue.outage` reports when no feed has been served for an hour over ten requests or more, and the job sends one `oddsportal_feed_outage` critical for all leagues, repeated at the stale reminder interval.
- **Empty collection.** `odds_lambda.collection_calendar.require_rows_for_games` raises `odds_lambda.collection_calendar.EmptyCollectionError` when an event lies within 48 h and the run stored nothing ([empty collection](../operations/alerting-and-heartbeats.md#empty-collection)). Two runs are left out, and log `oddsportal_empty_run_check_skipped`: one whose listed events have all started, and one that wanted feeds and got those of fewer than `odds_lambda.jobs.fetch_oddsportal.EMPTY_RUN_GAMES` games, unless one of those failed to be stored. Its slots went elsewhere or were refused, or its one game may have had no prices.
- **Stale data.** The [stale-data check](../operations/health-monitor.md#stale-data-check) expects each routine market at `odds_lambda.jobs.fetch_oddsportal.ROW_CADENCE`, which is slower than the runs because a league's routine feeds wait for every decision and NBA feed.

## Coverage report

`odds scrape coverage --days N` (`odds_cli.commands.scrape.coverage`) prints per UTC day:

- **Decisions with inputs:** how many decisions that fell due, one per rule candidate, event and decision time, had a stored OddsPortal snapshot in the window of every point they read (`odds_lambda.oddsportal_coverage.daily_coverage`). Decisions come from the registry as it is now.
- **Feed responses:** how many requests were served, answered `notFound` or failed otherwise. Each run records its counts in `alert_history` under `oddsportal_feeds:<sport>`. A rise in `notFound` shows that the limit has changed.

## Heartbeats

Heartbeats are keyed `heartbeat:fetch-oddsportal-<suffix>`, one per league in the `heartbeats` field of its `odds_core.job_specs.JobSpec` record of `odds_core.job_specs.JOB_SPECS`: 11 h for each football league and NBA and 12 h for MLB, covering the overnight window. They share the map in `odds_core.config.AlertConfig.heartbeat_expectations` with every other job's ([alerting-and-heartbeats](../operations/alerting-and-heartbeats.md#heartbeats)).

## Related

- [OddsPortal scraper](oddsportal-scraper.md)
- [Results and status jobs](results-jobs.md)
- [Self-scheduling](../scheduling/self-scheduling.md)
