---
type: reference
title: The OddsPortal collector
description: The service that sends every OddsPortal request of a host, how it chooses the next one, its pace, what it stores, the crowded kick-offs it leaves to the Odds API, its heartbeat and the coverage report.
sources:
  - odds_lambda.oddsportal_collector
  - odds_lambda.oddsportal_collector.OddsPortalCollector
  - odds_lambda.oddsportal_collector.Pace
  - odds_lambda.oddsportal_collector.store_odds
  - odds_lambda.oddsportal_collector.collect
  - odds_lambda.oddsportal_schedule
  - odds_lambda.oddsportal_schedule.next_request
  - odds_lambda.oddsportal_leagues
  - odds_lambda.oddsportal_leagues.LEAGUE_SPECS
  - odds_lambda.oddsportal_results.settle_page
  - odds_lambda.crowded_kickoffs
  - odds_lambda.oddsportal_coverage
  - odds_cli.commands.scrape.collect
  - odds_cli.commands.scrape.coverage
  - odds-oddsportal.service
mentions:
  - odds_lambda.health_readers.heartbeat_expectations
status: stable
---

# The OddsPortal collector

`odds scrape collect` (`odds_cli.commands.scrape.collect`) runs until it is stopped, as `odds-oddsportal.service`. It sends every request the host makes to OddsPortal, one at a time ([ADR-0031](../../docs/adr/0031-one-collector-per-rate-limited-site.md)):

1. Wait for the [pace](#pace).
2. Choose the [most useful request](#which-request-goes-next).
3. Send it, store the answer, and note how it went.

OddsPortal counts every process of a host against one limit, so a second collector beside the service would exceed it.

## Leagues

`odds_lambda.oddsportal_leagues.LEAGUE_SPECS` holds one `odds_lambda.oddsportal_leagues.LeagueSpec` per league: six football leagues, MLB and NBA. The collector takes those in `data_collection.sports`. A spec names:

- **`market`**, the market kept fresh for every listed game within 48 h (`odds_lambda.oddsportal_leagues.GAME_HORIZON`): `1x2` for football, `h2h` for MLB and NBA.
- **`decision_only`** markets, fetched only when a candidate reads them: football `totals` at 2.5 goals.
- **`settled_here`**, whether the league's final scores come from OddsPortal's results pages. MLB is settled from [the MLB Stats API](results-jobs.md#fetch-mlb-results) and NBA from ESPN.

## Which request goes next

`odds_lambda.oddsportal_schedule.next_request` is a pure function of what the collector knows, the candidates' input points and the time.

**A candidate's input comes first.** An [input point](#input-points) whose window is open and not yet served is asked for, the earliest deadline first. Games with one deadline keep one order, so the games served at a lookback point are the ones served at its decision time.

**Otherwise the most overdue request goes,** measured as the time since it was answered divided by how often it is wanted. A request that was never answered is the most overdue of all. Nothing is sent before it is due.

| Request | Wanted every |
|---|---|
| A game's odds | the interval of `odds_lambda.oddsportal_leagues.ODDS_CADENCE` for its fetch tier: 1.5 h closing, 2 h pregame, 4 h earlier |
| A league's listing | 3 h, or 12 h with no game within 48 h |
| The region, and the book names | 1 day each |
| A league's results | 3 h while a game of the last day that should have finished has no result, or 1 day while only older ones do |

A failed request goes after the others. After `odds_lambda.oddsportal_schedule.PATIENCE` failures in a row it counts as broken: a decision's input then goes after everything else that is due, and any other request is left alone for 15 min, doubled by each further failure up to 6 h. An empty listing is a failure while the last one still has games to come.

### Input points

A [rule candidate](../evaluation/candidate-rules.md#market-state) reads a market at its decision time and at each [lookback point](../evaluation/candidate-rules.md#lookback-points), from a snapshot no older than the maximum input age at that point. `odds_lambda.oddsportal_schedule.input_points` lists those points for every active rule candidate of the league that the live runner runs (`odds_lambda.candidate_rules.registry.live_refusal`), from the process's registry snapshot ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)). A point's window runs from its maximum input age before it up to the point itself. A window that holds another unserved one waits for the inner one, since a fetch there serves both.

An unreadable registry logs `candidate_registry_invalid` and gives no points, so the routine requests go on.

## Crowded kick-offs

At this pace OddsPortal cannot serve every decision of many games kicking off together. The Odds API's free tier serves some of them instead, in a task beside the collector's loop (`odds_lambda.crowded_kickoffs.serve_crowded_kickoffs`). It runs only where the `run-candidates` job does, since elsewhere its units would buy inputs for no decision (`odds_lambda.oddsportal_collector.crowded_points`).

**Which games move.** Every `odds_lambda.crowded_kickoffs.PLAN_INTERVAL` (10 min), `odds_lambda.crowded_kickoffs.crowded_plan` reads the stored games of the football leagues that a candidate decides, from 24 h ago to 48 h ahead.

1. `odds_lambda.crowded_kickoffs.clusters` groups the games within 45 min (`odds_lambda.crowded_kickoffs.CLUSTER_SPAN`) of a cluster's first game. A longer gap starts a new cluster.
2. While more than 6 of a cluster's games (`odds_lambda.crowded_kickoffs.ODDSPORTAL_CLUSTER_CAPACITY`) remain on OddsPortal, `odds_lambda.crowded_kickoffs.assign` moves every game of the league with the most games in it. The EPL never moves (`odds_lambda.crowded_kickoffs.NEVER_MOVED`).

Prices and OddsPortal's state play no part. If the plan cannot be read, or making its calls fails or hangs for 15 min (`odds_lambda.crowded_kickoffs.PASS_TIMEOUT`), `crowded_kickoffs_failed` is logged and OddsPortal serves every game until the next reading.

**What the collector leaves out.** A moved game's `1x2` odds are no candidate's input, and are fetched routinely only while none of its input windows is open. Its totals are still OddsPortal's.

**The calls.** `odds_lambda.crowded_kickoffs.serve_moved_games` asks `/odds` for a league's `h2h` in region `uk`, 1 unit a call however many games it lists. It calls 1 min (`odds_lambda.crowded_kickoffs.CALL_MARGIN`) before the earliest-closing window still unserved, so one snapshot serves every window open then. Only moved games not yet under way are stored, through [the ingestion service](odds-ingestion-service.md). A failed call is made again after the next reading of the plan if a window it was for is still open.

**The reserve.** Calls stop, and the games go back to OddsPortal at once, while the key's latest balance is at or below 100 units (`odds_lambda.crowded_kickoffs.RESERVE_UNITS`, [quota](odds-api-quota.md#scheduled-spend)).

## Pace

`odds_lambda.oddsportal_collector.PACE` is 105 s between the starts of any two requests, whatever their kind. OddsPortal answers `notFound` to a client that asks for match feeds faster than about one every 100 s.

- **HTTP 429** doubles the wait, up to four times the pace, until a request is answered.
- **A `Retry-After`** longer than that is waited out, up to a day.
- **Any other failure** leaves the pace as it is. That includes `notFound`: at this pace it is mostly the answer for one game that has no feed `(inferred)`.
- **A start** waits one pace first, because the process before it may have asked just now.

## What is stored

- **Odds.** `odds_lambda.oddsportal_collector.store_odds` converts one market ([adapter](oddsportal-scraper.md#adapter)) and stores it in its own transaction: a payload with the envelope, the event through `odds_lambda.live_events.LiveEventFinder` and the [event resolver](../storage/event-resolver.md), which records the OddsPortal event id, and a snapshot (source `oddsportal`, time basis `observed`). For MLB one schedule request resolves every listed game to its `gamePk` ([live MLB events](../storage/event-matching.md#live-mlb-events)). A game no book prices stores nothing.
- **Dropped games.** A game that cannot be resolved, such as one naming [a team outside its league](../storage/event-matching.md#refused-team-names), stores nothing and sends the `games_dropped:<name>` warning ([alerts](../operations/alerts.md#alert-history)).
- **Results.** `odds_lambda.oddsportal_results.settle_page` settles events from one page of a league's results ([results](results-jobs.md#oddsportal-results)).
- **Prices that could not be stored** count as a failed request, so they are asked for again.

On a restart the last fetch times come from the stored snapshots of the last two days, so no fresh odds are fetched again. Listings, the region and the book names are held in memory and fetched again, one request each.

## Heartbeat and alerts

The collector records `heartbeat:oddsportal-collector` every 10 minutes, unless at least `odds_lambda.oddsportal_collector.FAULTY_FROM` different requests have been in vain since the last usable answer, not counting games that have kicked off. Odds are usable when they were stored and at least one book's price is not pulled: a feed with every price pulled is a fault. The health check alerts when the heartbeat is over an hour old (`odds_lambda.health_readers.heartbeat_expectations`, [heartbeats](../operations/alerting-and-heartbeats.md#heartbeats)).

The [stale-data check](../operations/health-monitor.md#stale-data-check) expects each league's `market` at the cadence above, and the [unsettled-events check](../operations/health-monitor.md) covers the leagues settled here.

[Crowded kick-offs](#crowded-kick-offs) have two warnings. `odds_api_reserve:key<N>` fires once when the key reaches its reserve, and again only after a later call. `odds_api_crowded_missed:<sport>` fires when calls fail, or when an input window of a moved game closed in the last 6 h without an Odds API snapshot.

An answer that cannot be read or stored fails that request alone. A crash is restarted by systemd. The log names every request and its outcome.

## Coverage report

`odds scrape coverage --days N` (`odds_cli.commands.scrape.coverage`) prints per UTC day:

- **Decisions with inputs:** how many decisions that fell due, one per rule candidate, event and decision time, had a stored OddsPortal or Odds API snapshot in the window of every point they read (`odds_lambda.oddsportal_coverage.daily_coverage`), and how many either source served alone. Decisions come from the registry as it is now.
- **Odds API units** spent on [crowded kick-offs](#crowded-kick-offs).
- **Requests:** how many were served, answered HTTP 429 or failed otherwise, from the counts each heartbeat carries. Heartbeats are kept for `odds_core.config.AlertConfig.heartbeat_retention_days`.

## The service

`odds-oddsportal.service` is part of `odds-scheduler.service`: it starts, stops and restarts with it, also when the scheduler crashes. A crash of the collector leaves the scheduler running. `deploy.sh` checks before it changes anything that the unit is installed and wanted by the scheduler's, and after the scheduler's restart that it stays up. The AWS collector has a unit of the same name ([the AWS collector](../operations/aws-collector.md)).

## Related

- [OddsPortal client](oddsportal-scraper.md)
- [Results and status jobs](results-jobs.md)
- [ADR-0031: one collector service per rate-limited site](../../docs/adr/0031-one-collector-per-rate-limited-site.md)
