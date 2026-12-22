---
type: reference
title: Odds API historical backfill
description: "Acquisition manifests, the causal call planner, the executor that runs its calls, odds discover and odds backfill."
sources:
  - odds_cli.commands.discover
  - odds_cli.commands.backfill
  - odds_analytics.backfill_plan
  - odds_analytics.backfill_checks
  - odds_analytics.backfill_checks.stored_call_window
  - backfills/odds-api-epl-2022-26.yaml
  - backfills/odds-api-la-liga-2024-26.yaml
  - backfills/odds-api-serie-a-2024-26.yaml
  - backfills/odds-api-bundesliga-2024-26.yaml
  - backfills/odds-api-ligue-1-2024-26.yaml
  - backfills/odds-api-championship-2024-26.yaml
  - backfills/odds-api-nba-2024-26.yaml
  - backfills/odds-api-mlb-2024-26.yaml
  - backfills/odds-api-belgian-pro-league-2023-24.yaml
  - backfills/odds-api-belgian-pro-league-2024-26.yaml
  - backfills/odds-api-belgian-pro-league-2026-27.yaml
  - backfills/odds-api-bundesliga-2-2024-26.yaml
  - backfills/odds-api-bundesliga-2-2026-27.yaml
  - backfills/odds-api-bundesliga-2022-24.yaml
  - backfills/odds-api-bundesliga-2024-26-5min.yaml
  - backfills/odds-api-championship-2022-24.yaml
  - backfills/odds-api-championship-2024-26-5min.yaml
  - backfills/odds-api-epl-2022-26-5min.yaml
  - backfills/odds-api-eredivisie-2023-26.yaml
  - backfills/odds-api-eredivisie-2026-27.yaml
  - backfills/odds-api-greek-super-league-2023-24.yaml
  - backfills/odds-api-greek-super-league-2024-26.yaml
  - backfills/odds-api-greek-super-league-2026-27.yaml
  - backfills/odds-api-la-liga-2022-24.yaml
  - backfills/odds-api-la-liga-2024-26-5min.yaml
  - backfills/odds-api-league-one-2023-24.yaml
  - backfills/odds-api-league-one-2024-26.yaml
  - backfills/odds-api-league-one-2026-27.yaml
  - backfills/odds-api-league-two-2024-26.yaml
  - backfills/odds-api-league-two-2026-27.yaml
  - backfills/odds-api-ligue-1-2022-24.yaml
  - backfills/odds-api-ligue-1-2024-26-5min.yaml
  - backfills/odds-api-ligue-2-2024-26.yaml
  - backfills/odds-api-ligue-2-2026-27.yaml
  - backfills/odds-api-mlb-2023.yaml
  - backfills/odds-api-mlb-2024-26-5min.yaml
  - backfills/odds-api-nba-2022-23.yaml
  - backfills/odds-api-nba-2023-24.yaml
  - backfills/odds-api-nba-2024-26-5min.yaml
  - backfills/odds-api-nba-close-sample-2026-27.yaml
  - backfills/odds-api-primeira-liga-2023-24.yaml
  - backfills/odds-api-primeira-liga-2024-26.yaml
  - backfills/odds-api-primeira-liga-2026-27.yaml
  - backfills/odds-api-scottish-premiership-2023-24.yaml
  - backfills/odds-api-scottish-premiership-2024-26.yaml
  - backfills/odds-api-scottish-premiership-2026-27.yaml
  - backfills/odds-api-segunda-2023-24.yaml
  - backfills/odds-api-segunda-2024-26.yaml
  - backfills/odds-api-segunda-2026-27.yaml
  - backfills/odds-api-serie-a-2022-24.yaml
  - backfills/odds-api-serie-a-2024-26-5min.yaml
  - backfills/odds-api-serie-b-2023-24.yaml
  - backfills/odds-api-serie-b-2024-26.yaml
  - backfills/odds-api-serie-b-2026-27.yaml
  - backfills/odds-api-super-lig-2023-24.yaml
  - backfills/odds-api-super-lig-2024-26.yaml
  - backfills/odds-api-super-lig-2026-27.yaml
  - backfills/odds-api-belgian-pro-league-2021-23-10min.yaml
  - backfills/odds-api-belgian-pro-league-2022-23.yaml
  - backfills/odds-api-belgian-pro-league-close-sample-2021-23.yaml
  - backfills/odds-api-bundesliga-2-2023-24.yaml
  - backfills/odds-api-bundesliga-2-close-sample-2021-23.yaml
  - backfills/odds-api-bundesliga-2021-23-10min.yaml
  - backfills/odds-api-bundesliga-2022-23.yaml
  - backfills/odds-api-bundesliga-close-sample-2021-23.yaml
  - backfills/odds-api-bundesliga-totals-2024-26.yaml
  - backfills/odds-api-championship-2021-23-10min.yaml
  - backfills/odds-api-championship-2022-23.yaml
  - backfills/odds-api-championship-close-sample-2021-23.yaml
  - backfills/odds-api-championship-totals-2024-26.yaml
  - backfills/odds-api-epl-2021-23-10min.yaml
  - backfills/odds-api-epl-2022-23.yaml
  - backfills/odds-api-epl-close-sample-2021-23.yaml
  - backfills/odds-api-epl-totals-2024-26.yaml
  - backfills/odds-api-eredivisie-2021-23-10min.yaml
  - backfills/odds-api-eredivisie-2022-23.yaml
  - backfills/odds-api-eredivisie-close-sample-2021-23.yaml
  - backfills/odds-api-greek-super-league-2022-23.yaml
  - backfills/odds-api-greek-super-league-close-sample-2021-23.yaml
  - backfills/odds-api-la-liga-2021-23-10min.yaml
  - backfills/odds-api-la-liga-2022-23.yaml
  - backfills/odds-api-la-liga-close-sample-2021-23.yaml
  - backfills/odds-api-la-liga-totals-2024-26.yaml
  - backfills/odds-api-league-one-2021-23-10min.yaml
  - backfills/odds-api-league-one-2022-23.yaml
  - backfills/odds-api-league-one-close-sample-2021-23.yaml
  - backfills/odds-api-league-two-2021-23-10min.yaml
  - backfills/odds-api-league-two-2022-23.yaml
  - backfills/odds-api-league-two-2023-24.yaml
  - backfills/odds-api-league-two-close-sample-2021-23.yaml
  - backfills/odds-api-ligue-1-2021-23-10min.yaml
  - backfills/odds-api-ligue-1-2022-23.yaml
  - backfills/odds-api-ligue-1-close-sample-2021-23.yaml
  - backfills/odds-api-ligue-1-totals-2024-26.yaml
  - backfills/odds-api-ligue-2-2023-24.yaml
  - backfills/odds-api-ligue-2-close-sample-2021-23.yaml
  - backfills/odds-api-mlb-2021-22.yaml
  - backfills/odds-api-mlb-2022-late.yaml
  - backfills/odds-api-nba-2020-22.yaml
  - backfills/odds-api-primeira-liga-2021-23-10min.yaml
  - backfills/odds-api-primeira-liga-2022-23.yaml
  - backfills/odds-api-primeira-liga-close-sample-2021-23.yaml
  - backfills/odds-api-scottish-premiership-2021-23-10min.yaml
  - backfills/odds-api-scottish-premiership-2022-23.yaml
  - backfills/odds-api-scottish-premiership-close-sample-2021-23.yaml
  - backfills/odds-api-segunda-2021-23-10min.yaml
  - backfills/odds-api-segunda-2022-23.yaml
  - backfills/odds-api-segunda-close-sample-2021-23.yaml
  - backfills/odds-api-serie-a-2021-23-10min.yaml
  - backfills/odds-api-serie-a-2022-23.yaml
  - backfills/odds-api-serie-a-close-sample-2021-23.yaml
  - backfills/odds-api-serie-a-totals-2024-26.yaml
  - backfills/odds-api-serie-b-close-sample-2021-23.yaml
  - backfills/odds-api-super-lig-2021-23-10min.yaml
  - backfills/odds-api-super-lig-2022-23.yaml
  - backfills/odds-api-super-lig-close-sample-2021-23.yaml
  - backfills/odds-api-bundesliga-2-2026-27-topup.yaml
  - backfills/odds-api-bundesliga-2026-27-topup.yaml
  - backfills/odds-api-bundesliga-2026-27.yaml
  - backfills/odds-api-championship-2026-27-topup.yaml
  - backfills/odds-api-championship-2026-27.yaml
  - backfills/odds-api-epl-2026-27-topup.yaml
  - backfills/odds-api-epl-2026-27.yaml
  - backfills/odds-api-eredivisie-2026-27-topup.yaml
  - backfills/odds-api-greek-super-league-2026-27-topup.yaml
  - backfills/odds-api-la-liga-2026-27-topup.yaml
  - backfills/odds-api-la-liga-2026-27.yaml
  - backfills/odds-api-league-one-2026-27-topup.yaml
  - backfills/odds-api-league-two-2026-27-topup.yaml
  - backfills/odds-api-ligue-1-2026-27-topup.yaml
  - backfills/odds-api-ligue-1-2026-27.yaml
  - backfills/odds-api-ligue-2-2026-27-topup.yaml
  - backfills/odds-api-nba-2026-27-topup.yaml
  - backfills/odds-api-nba-2026-27.yaml
  - backfills/odds-api-primeira-liga-2026-27-topup.yaml
  - backfills/odds-api-scottish-premiership-2026-27-topup.yaml
  - backfills/odds-api-segunda-2026-27-topup.yaml
  - backfills/odds-api-serie-a-2026-27-topup.yaml
  - backfills/odds-api-serie-a-2026-27.yaml
  - backfills/odds-api-serie-b-2026-27-topup.yaml
  - backfills/odds-api-super-lig-2026-27-topup.yaml
  - odds_analytics.backfill_executor.BackfillExecutor
  - odds_analytics.backfill_executor.BackfillExecutor.execute
  - odds_analytics.backfill_executor.BackfillExecutor.probe
  - odds_analytics.backfill_executor.BackfillStopped
  - odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_odds
  - odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_event_odds
  - odds_cli.commands.backfill.exchange_totals
  - odds_analytics.exchange_totals
  - odds_analytics.backfill_executor.RATE_LIMIT_ATTEMPTS
  - odds_core.backfill_models.OddsApiSnapshotGap
mentions:
  - odds_lambda.storage.event_resolver.event_lock_key
status: stable
---

# Odds API historical backfill

Fills in historical Odds API snapshots (the paid `/historical/odds` endpoint, 10 units per region per market per call; the free tier has no historical endpoints; [odds-api-client](odds-api-client.md#cost-per-call)) and final scores. A replay backtest needs FINAL events plus snapshots before decision time (`odds_analytics.candidate_backtest.final_events` selects the events, and refuses the sealed holdout days; [replay backtest](../evaluation/candidate-backtest.md)). Code: `packages/odds-cli/odds_cli/commands/{discover,backfill}.py` with logic in odds-analytics. The steps are on [howto-backfill-odds-api-history](howto-backfill-odds-api-history.md). It is separate from the EPL scripts ([historical-ingest-scripts](historical-ingest-scripts.md)); neither is scheduled.

## Acquisition manifests

A manifest in `backfills/` fixes what a historical purchase requests, validated by `odds_analytics.backfill_plan.Manifest`. Its probe's findings correct it before its full run ([#787](https://github.com/Acusick1/odds/issues/787)); after that, a top-up is a new manifest. One manifest covers each league in scope of the purchase ([#774](https://github.com/Acusick1/odds/issues/774)). Every `h2h` manifest requests the `uk` region, which bills as one region and carries Betfair Exchange but not Pinnacle, requires `betfair_ex_uk` on `h2h`, and requests `h2h` only, since the probes found no `betfair_ex_uk` totals in any league or season ([#787](https://github.com/Acusick1/odds/issues/787)). The totals manifests request `totals` only, from Pinnacle and William Hill by name, the only books historical football totals carry ([#527](https://github.com/Acusick1/odds/issues/527)). Which books each request returns, per league, is on [vendor facts](odds-api-facts.md#coverage):

- `odds-api-epl-2022-26.yaml`: EPL from 1 April 2023, the first date the probes found the `betfair_ex_uk` key on EPL `h2h` ([#729](https://github.com/Acusick1/odds/issues/729)), to the end of 2025-26; its 2022-23 window holds only that season's last months. Earlier history carries the exchange under the legacy `betfair` key ([vendor facts](odds-api-facts.md#coverage)).
- `odds-api-la-liga-2024-26.yaml`, `odds-api-serie-a-2024-26.yaml`, `odds-api-bundesliga-2024-26.yaml`, `odds-api-ligue-1-2024-26.yaml`: each league's 2024-25 and 2025-26.
- `odds-api-la-liga-2022-24.yaml`, `odds-api-serie-a-2022-24.yaml`, `odds-api-bundesliga-2022-24.yaml`, `odds-api-ligue-1-2022-24.yaml`, `odds-api-championship-2022-24.yaml`: each league's 2022-23 from 1 April 2023 and its 2023-24, with a 5-minute first band.
- `odds-api-championship-2024-26.yaml`: the Championship's 2024-25 and 2025-26 league seasons, which holds no play-off events.
- `odds-api-<league>-2024-26.yaml` for League One, League Two, the Scottish Premiership, the 2. Bundesliga, Serie B, the Segunda, Ligue 2, Belgian, Portuguese, Turkish and Greek top flights: the backfill-only leagues' 2024-25 and 2025-26. `odds-api-eredivisie-2023-26.yaml` adds the Dutch top flight's 2023-24.
- `odds-api-<league>-2023-24.yaml` for the eleven backfill-only leagues besides the Eredivisie: their 2023-24 ([#1003](https://github.com/Acusick1/odds/issues/1003); League Two, Ligue 2 and the 2. Bundesliga under [#1012](https://github.com/Acusick1/odds/issues/1012)).
- `odds-api-<league>-2026-27.yaml` for the twelve backfill-only leagues: 2026-27 from 2026-07-01 to 2026-12-04 ([#1004](https://github.com/Acusick1/odds/issues/1004)). Eight probe the 2026-10-24 snapshot, since 2026-10-03 fell in an international break that left the exchange with almost no games listed ahead.
- `odds-api-<league>-2021-23-10min.yaml` and `odds-api-<league>-2022-23.yaml` for the EPL, Championship, La Liga, Serie A, Bundesliga, Ligue 1, League One, League Two, Scottish Premiership, Segunda, Eredivisie and the Belgian, Portuguese and Turkish top flights ([#1008](https://github.com/Acusick1/odds/issues/1008)). The `-10min` manifest holds 2021-22 and 2022-23 up to 2022-09-18 12:00Z, on the 10-minute grid; the `-2022-23` manifest holds the rest of 2022-23, to 2023-04-01 for the six leagues whose `2022-24` (EPL `2022-26`) manifest starts there, and to 2023-07-01 otherwise. `odds-api-greek-super-league-2022-23.yaml` holds the Greek top flight from 2023-02-10. The 2. Bundesliga, Serie B and Ligue 2 are not bought for 2021-23.
- `odds-api-<league>-close-sample-2021-23.yaml` for each of those leagues and the 2. Bundesliga, Serie B and Ligue 2: one call per kick-off slot about 5 minutes before kick-off, the substitute-close sample of [#969](https://github.com/Acusick1/odds/issues/969). They have no audit.
- `odds-api-<league>-totals-2024-26.yaml` for the EPL, Championship, La Liga, Serie A, Bundesliga and Ligue 1: Pinnacle's and William Hill's totals at every line they quote, for 2024-25 and 2025-26, on the bands of the 2024-26 `h2h` manifests with their 5-minute top-ups ([#1012](https://github.com/Acusick1/odds/issues/1012)).
- `odds-api-nba-2020-22.yaml` (NBA 2021-22 only), `odds-api-mlb-2021-22.yaml` (MLB 2021 and 2022) and `odds-api-mlb-2022-late.yaml` (MLB from 2022-09-18) ([#1005](https://github.com/Acusick1/odds/issues/1005)).
- `odds-api-nba-2024-26.yaml`: NBA 2024-25 and 2025-26, each window starting at opening night so preseason is excluded. `odds-api-nba-2022-23.yaml` and `odds-api-nba-2023-24.yaml` add the two earlier seasons.
- `odds-api-mlb-2024-26.yaml`: MLB 2024, 2025 and 2026 as calendar years. `odds-api-mlb-2023.yaml` adds 2023.
- `odds-api-<league>-2024-26-5min.yaml` for the EPL (`odds-api-epl-2022-26-5min.yaml`), La Liga, Serie A, the Bundesliga, Ligue 1, the Championship, NBA and MLB: a top-up of the league's 2024-26 manifest that tightens the first band's max age from 10 to 5 minutes, the provider's snapshot interval ([#859](https://github.com/Acusick1/odds/issues/859)). Calls the 10-minute run stored are skipped.
- `odds-api-<league>-2026-27.yaml` for the EPL, La Liga, Serie A, the Bundesliga, Ligue 1 and the Championship, and `odds-api-nba-2026-27.yaml`: 2026-27 to 2026-12-01 (item 6 of [extra purchases](../../backfills/extra-purchases-2026-11.md)).
- `odds-api-<league>-2026-27-topup.yaml` for those six leagues and NBA, from 2026-11-30, and for eleven of the backfill-only leagues, from 2026-12-04: 2026-27 to 2026-12-10 ([#1011](https://github.com/Acusick1/odds/issues/1011)). The Belgian Pro League had no FINAL game in its window and has none.

`backfills/promoted-club-events-2026-27.txt` lists the 29 promoted-club games re-bought with `--events-file` ([#1006](https://github.com/Acusick1/odds/issues/1006)). The options costed but not bought, with a recommendation each, are in [extra purchases](../../backfills/extra-purchases-2026-11.md).

The planner prices every stored FINAL event in a window, so the MLB manifest's cost includes the 2026 All-Star Game. `odds backfill plan --manifest M --cost` prints each manifest's cost ([cost and execute a manifest](howto-backfill-odds-api-history.md#cost-and-execute-a-manifest)).

Each manifest holds:

- **Content:** the league, the seasons as disjoint `[start, end)` kick-off ranges, the markets in the Odds API's keys (`h2h` or `totals`), each once and with no line, since a call stores every line the books return, and either named books or regions, not both, with no two regions that name books by a shared key ([shared keys](sport-and-market-keys.md#odds-api-scope)).
- **Coverage bands:** each band (`odds_analytics.backfill_plan.Band`) is a range of leads before kick-off in whole minutes, from `min_lead_minutes` to `max_lead_minutes` inclusive, with a max input age. It promises that a decision at any whole minute in the range finds a snapshot at most the max age old, so a candidate deciding at any of those leads with at least that max input age has inputs, since it reads the latest snapshot in `[t - max age, t]` at decision time `t`, both ends inclusive (a rule that declares an extra market reads one such snapshot of each market, from one run; `odds_lambda.candidate_rules.market_state.load_market_state`, which counts only prices of the candidate's [book set](../evaluation/candidate-rules.md#book-set)). A candidate that declares lookback points also needs a snapshot at each point, within the point's own max input age, so a band serves a lookback only where it covers the point's lead (`decision lead + minutes before the decision`). Bands do not overlap.
- **Snapshot grid:** steps by date, each a snapshot interval from its start until the next step's start. A step's start carries the provider's phase to the second, so the grid's times are the snapshots' own. A grid time less than 60 s (`odds_analytics.backfill_plan.TIMESTAMP_TOLERANCE`) before the next step's start is not a snapshot time, since the provider's snapshot for it is that step's first: at the provider's switch to 5-minute snapshots, 10-minute 08:15:00Z became 5-minute 08:15:38Z ([vendor facts](odds-api-facts.md#snapshots)). Most manifests have 5-minute snapshots from `2022-09-01T00:00:38Z`, since the probes found each 5-minute snapshot 37 to 42 s past its 5-minute mark, varying by date ([#729](https://github.com/Acusick1/odds/issues/729)). That start is earlier than the provider's switch, at 2022-09-18T08:15:38Z, but on its phase. A grid reaching back to the 10-minute snapshots, at 5, 15, 25 minutes past the hour and so on with no seconds, has two steps: `{start: 2020-06-06T10:05:00Z, step_minutes: 10}` and `{start: 2022-09-18T08:15:38Z, step_minutes: 5}`. The football `-10min` and `-2022-23` manifests (Greek 2022-23 included), the close samples of 2021-23, `odds-api-nba-2020-22.yaml`, `odds-api-mlb-2021-22.yaml` and `odds-api-mlb-2022-late.yaml` use it.
- **Probe:** the snapshot times to request before the full run and what each must return: events at least `min_game_lead_hours` ahead, the `required_bookmakers` on each market, and an `x-requests-last` of the manifest's `odds_analytics.backfill_plan.Manifest.units_per_call`. Validation rejects a lead shorter than the earliest band's farthest lead plus its max age, required markets the manifest does not request, required books its named books leave out (a region's books are known only from a response), and a snapshot outside every season or off the grid. `odds backfill probe` makes these calls and checks each response against the manifest ([probe](#probing-a-manifest)).

The history manifests' bands are a 10-minute max age to KO−2h (5 minutes in the football 2022-24, football and NBA 2026-27, backfill-only, `-2022-23` 5-minute top-up and totals manifests and MLB 2022-late; the football `-10min` manifests, NBA 2021-22 to 2023-24 and MLB 2021 to 2023 keep 10), 1 hour to KO−1d and 6 hours to KO−7d ([#740](https://github.com/Acusick1/odds/issues/740)), each ending at the game horizon the probes found ([#787](https://github.com/Acusick1/odds/issues/787)):

| Manifests | Bands | `min_game_lead_hours` | Farthest event listed |
| --- | --- | --- | --- |
| EPL, La Liga, Serie A, Bundesliga, Ligue 1 | to KO−2h, KO−1d, KO−7d | 174 | La Liga 154 to 346 h |
| Championship | to KO−2h, KO−1d, KO−4d | 102 | 125 to 172 h |
| NBA, MLB | to KO−2h, KO−8h | 9 | NBA 604 to 674 min, MLB 584 to 612 min |
| Backfill-only leagues | to KO−2h, KO−1d, KO−7d | 174 | not probed; each audit gives the leads at which games were first stored |
| 2021-23 football (`-10min`, `-2022-23`) | to KO−2h, then KO−1d and a far band only as far as the exchange listed games ahead at the probe snapshot: KO−2h alone for Scottish 2021-23, no far band for Eredivisie and League Two 2022-23 or Primeira | the season's horizon, 3 to 174 | per manifest on [#1001](https://github.com/Acusick1/odds/issues/1001), measured except Primeira 2021-23's 24 h, assumed for lack of evidence |

The NBA close sample (`backfills/odds-api-nba-close-sample-2026-27.yaml`) has one band, from KO−6 to KO−1 minutes with a 5-minute max age, for the two grid snapshots before tip-off.

The probes confirmed the documented billing, 10 units per market per region, for named books and for `regions=uk` ([vendor facts](odds-api-facts.md#billing)).

## Planning calls

`odds_analytics.backfill_plan.plan` takes a manifest and events and returns the fewest calls, each a `odds_analytics.backfill_plan.Call` with its time and the event bands it serves. One call returns the whole league, so the planner works on decision times, not events: it merges every event's bands into stretches of time, each needing the strictest max age of the bands that cover it. Walking forward through decision minutes, at the first one the last call is too old for, it adds a call at the latest grid snapshot at or before that minute (`odds_analytics.backfill_plan.Manifest.floor_to_grid`). A call's time is that snapshot's time, seconds included, and a decision minute reads it only at or after it, so every decision minute has a call at most its max age old and no later than the decision, and no fewer grid calls achieve that. A call serves a event's band (`odds_analytics.backfill_plan.targets`) when it lies between the band's farthest decision less its max age and its nearest decision. A max age with no grid snapshot inside it, or a decision before the first snapshot, raises `ValueError`.

`odds_analytics.backfill_plan.load_games` reads the season's FINAL events of the manifest's league.

A call costs `odds_analytics.backfill_plan.Manifest.units_per_call`: 10 units per market per region, where each region a manifest names counts once and each group of up to 10 named books counts as one region.

## Commands

- `odds discover games --sport S --start D --end D` calls `odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_events` per day (the snapshot at or before 00:00Z) and resolves each listed game to its event and creates a SCHEDULED one only when none matches (`odds_cli.commands.discover`; [Odds API events](../storage/event-matching.md#odds-api-events)). A game listed with a start at or before the requested time is already under way, and the API lists it at its actual start, so it is skipped and counted as "listed under way"; a game listed on several days keeps its latest pre-game entry. An evening game before 00:00Z is therefore stored from the previous day's snapshot, and only when that day is in the window. The default window is yesterday to today. Events already in the database, stored by any source, keep their id, status, scores, teams, MLB `gamePk` and acknowledgements, and their kick-off once it has passed, since the [kick-off authority](../storage/kickoff-authority.md) refuses a start at or before now after the stored kick-off ([events](../storage/events.md#writing-events)). It prints the events inserted, updated and dropped, and commits every 100 games.
- `odds backfill plan --manifest M [--season S ...] [--cost] [--events-file F]` plans the manifest's calls for each season (`odds_cli.commands.backfill.plan_backfill`) and makes no API call. It prints each call's time and the number of event bands it serves. With `--cost` it prints a table of calls and units per season: one row for all bands, then a row per band with the calls that band adds to all the others, so band rows do not sum to the total. `--events-file F` (here and on `odds backfill execute`) restricts the games to the event ids in `F`, one per line with blank lines and `#` comments ignored (`odds_cli.commands.backfill._read_event_ids`, `odds_analytics.backfill_plan.restrict_games`): the plan is the fewest calls covering those games alone, ids that are not FINAL games of the selected seasons are ignored with a count printed, and none matching is an error. One file can name games of several leagues; each manifest keeps its own.
- `odds backfill probe --manifest M [--dry-run] [--pause S]` requests the manifest's probe snapshots through the acquisition key and judges each response ([probing](#probing-a-manifest)) (`odds_cli.commands.backfill.probe_backfill`). It prints the calls and units, asks for confirmation unless `--dry-run`, exits with an error before the prompt when the acquisition key is not set, and prints a table of checks per snapshot. A dry run lists each call it would make, its request time beside the snapshot it requests, with its units, needs no key and reads no database. It exits non-zero if any check fails, or on a call that errors, printing the error without the table.
- `odds backfill execute --manifest M [--season S ...] [--dry-run] [--no-skip-existing] [--max-units N] [--max-consecutive-gaps N] [--max-consecutive-provider-gaps N] [--pause S] [--events-file F]` plans each selected season and runs the calls with `odds_analytics.backfill_executor.BackfillExecutor` (`odds_cli.commands.backfill.execute_backfill`), which stores prices only on events already in the database. It prints the call count, the units that many calls cost (`odds_analytics.backfill_plan.Manifest.units_per_call` each) and the acquisition key's balance (or that it is unknown), asks for confirmation unless `--dry-run`, exits with an error before the prompt when the acquisition key is not set (a dry run needs no key), shows a progress bar and ends with a summary table. A run stopped by a guard prints the reason and the summary so far and exits non-zero. See [the executor](#executing-calls).
- `odds backfill scores --start D --end D [--dry-run]` fills missing scores from `nba_team_game_logs`, and sets FINAL ([event-status-lifecycle](event-status-lifecycle.md)). Home/away comes from the matchup string (`vs.` home, `@` away). The game logs come from `odds nba-stats fetch` ([nba-injuries-and-stats](nba-injuries-and-stats.md)).
- `odds backfill status` prints counts of events with snapshots and the earliest/latest snapshot time, then every recorded [provider gap](#provider-gaps) with its league, market, planned, returned and next snapshot. It counts all `odds_snapshots`, not only backfilled ones.

## Exchange totals

Betfair Exchange (`betfair_ex_uk`) quotes totals at every line, as `alternate_totals` and its lay side `alternate_totals_lay`, only from 2026-08-25 (the earliest probed snapshot with them is 2026-08-25T13:55Z; 2026-08-22 had none), only for the big five leagues (the Championship's exchange quotes none), and only on the event endpoint `historical/sports/{sport}/events/{id}/odds` (`odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_event_odds`). A lay market is returned only when named. A call bills 10 units per market returned, so one naming both keys bills at most 20 (`odds_analytics.exchange_totals.MAX_UNITS_PER_CALL`) ([billing](odds-api-facts.md)).

`odds backfill exchange-totals` (`odds_cli.commands.backfill.exchange_totals`, `odds_analytics.exchange_totals`) buys them for every FINAL stored event of `odds_analytics.exchange_totals.BIG_FIVE` that has an Odds API id, one call per game and lead before kick-off, at the lead's time exactly, so the API returns the latest snapshot at or before it. The default leads are 60, 30, 5, 120, 360, 40, 50 and 1440 minutes, in the order a capped run buys them (`odds_analytics.exchange_totals.DEFAULT_LEADS_MINUTES`); `--lead` (repeatable) replaces them, and `--start` and `--until` bound the call times. `--dry-run` reads only the database: it prints the games, leads and calls, the plan's upper bound of 20 units a call, and how many calls are not yet stored.

Each response is stored through the writer at its own `timestamp`, as a `source_stamped` Odds API snapshot: `alternate_totals` gives the totals snapshot's `back` rows and `alternate_totals_lay` its `lay` rows, each outcome's `point` as the line ([writing price rows](../storage/price-tables.md#writing-price-rows)), and the response itself is the snapshot's payload, discarded when every snapshot was already stored. Nothing is written outside the database. The snapshot is keyed like any Odds API totals snapshot (event, source, market and time, [storing a snapshot under its key](../storage/price-tables.md#storing-a-snapshot-under-its-key)), so a later Odds API totals response for other books at the same stamp is a key conflict and is not stored, and the reverse; the totals manifests cover only 2024-26, before the exchange quotes totals. A response holding neither market stores nothing. A call is skipped when its game already holds an Odds API totals snapshot with an exchange price in the five minutes up to the call's time (`odds_analytics.exchange_totals.SNAPSHOT_STEP`), which makes a run resumable; a call answered by an older snapshot, at a provider gap, is bought again on a rerun. A 404 or 422 counts as no data and the run goes on; any other error stops it. A run also stops before a call that could pass `--max-units`, after a response stamped later than its call's time (once stored), and after `--max-consecutive-empty` responses holding neither market. It spends the acquisition key like `odds backfill execute`.

## Probing a manifest

`odds_analytics.backfill_executor.BackfillExecutor.probe` requests only the manifest's `probe.snapshots`, one call each at its request time ([fetch](#executing-calls)), and stores what each returns through the same path as a run. `odds_analytics.backfill_checks.check_response` judges each response (`odds_analytics.backfill_checks.ResponseCheck`):

- **Lag.** The returned snapshot is an input to the same whole-minute decisions as the grid snapshot the call requested: it falls within that snapshot's whole minute, or exactly on the next minute. The coverage bands and the skip rule rely on the planned snapshot being the stored one, so any other snapshot fails the probe, and the table prints the lag, the planned time less the returned one.
- **Units.** The billed units (`x-requests-last`) equal `odds_analytics.backfill_plan.Manifest.units_per_call`; a response with no such header fails. A response with no events is billed nothing, which the API does not count against the quota ([vendor facts](odds-api-facts.md#billing)), so it may bill 0 or no header, or the manifest's units.
- **Grid.** The snapshot before the response's is one grid step earlier, the step in force at that earlier snapshot, and the one after is one step later, the step in force at the response's own, each to within 60 s (`odds_analytics.backfill_plan.TIMESTAMP_TOLERANCE`) since the provider's timestamps carry seconds of jitter. The API's `previous_timestamp` and `next_timestamp` give them, and a response without either fails. The table prints the gaps to the second.
- **Lead.** The farthest listed event kicks off at least `probe.min_game_lead_hours` after the snapshot.
- **Books.** Each `probe.required_bookmakers` book, canonicalised with `odds_core.bookmakers.ODDS_API_BOOKMAKER_KEY_MAP` as the response's keys are (so the legacy `betfair` of early history counts for `betfair_ex_uk`), appears on its market (soccer's `h2h` is `1x2` in the response), and the check counts the events carrying it; none fails. The probe judges every listed event.
- **Horizon.** The table prints, per market and required book, the farthest lead (kick-off less snapshot time) of a listed event carrying it, and the probe fails when any is under the horizon within which a run judges books (`odds_analytics.backfill_checks.book_judged_lead`, [below](#executing-calls)).

A response with no snapshot, a null `timestamp` ([provider gaps](#provider-gaps)), fails the lag, grid and lead checks, and the table prints it as "no snapshot".

A call that errors stops the probe, which logs the failed fetch as a run does.

## Executing calls

`odds_analytics.backfill_executor.BackfillExecutor.execute` runs a plan's calls in order. The request comes from the manifest: its league, its markets and its books or regions, whichever it names (`odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_odds` sends only that one). For each call:

- **Skip.** Unless `skip_existing` is off, a call is skipped when a recorded [provider gap](#provider-gaps) covers it, or when any event it serves already has a historical `odds_api` snapshot (time basis `source_stamped`) of a requested market (soccer's `h2h` stored as `1x2`) after the previous grid time's request time and at or before the call's (`odds_analytics.backfill_checks.stored_call_window`; before the first grid time, from one grid step before). The request returns a snapshot in that window unless it is a provider gap, and no earlier call returns one there, since each returns a snapshot at or before its own request time, so an earlier call's off-phase snapshot never skips a later call, even across a step change. One stored event is enough because a served event or market the response omitted is one the API did not list at that time, and fetching again will not change that, so a resume after a failure pays only for the calls it did not store. A live fetch (`observed`) in the window does not satisfy it. With `--events-file` only the named games count, so a call another game stored is made again for them. It proves that a call was stored, not which books or lines: an earlier manifest's snapshot with other books satisfies it, so a top-up manifest cannot rely on the skip.
- **Dry run.** A dry run makes no API call and writes nothing; it counts the calls that would be made.
- **Fetch.** One request half a grid step after the call's snapshot time (`odds_analytics.backfill_plan.Manifest.request_time`). The API returns the latest snapshot at or before the requested time, and a snapshot drifts seconds either side of its grid time, so requesting at the grid time itself would return the snapshot one step earlier. The response carries the provider's own snapshot time and the call's cost from `x-requests-last` (`odds_core.api_models.HistoricalOddsResponse`).
- **Store.** Every returned game that attaches to a stored event is stored, whether or not the plan names it, with source `odds_api`, time basis `source_stamped` and the provider's snapshot time, which marks it as historical rather than a live fetch's `observed` ([Writing price rows](../storage/price-tables.md#writing-price-rows)). A game attaches to the stored event of its teams within ±2 h of its listed kick-off (an MLB game to its `gamePk`'s event); the backfill creates no event and moves no kick-off, so a game with no stored event, such as a postponed event listed at its original date, is dropped ([historical games](../storage/event-matching.md#historical-odds-api-games)). The games attach in game-lock order (`odds_lambda.live_events.lock_order`, keyed on the league's team names), whatever order the API lists them in, through a finder built from the response's games, so an MLB call reads the MLB schedule once; a dropped game (`no_event`, or `id_refused` when another event holds its Odds API id) is collected and reported once at the end through `odds_lambda.live_events.alert_dropped_games` (its default `stored="odds"` words the warning).
- **Log.** Each call writes a `odds_core.models.FetchLog` row with no quota: `fetch_logs` rows name a league, and quota views credit a row's balance to the key that league spends, which is not the acquisition key. The run's last `x-requests-remaining` is in the summary table. A call's rows and fetch log are committed together. A failed call rolls back and writes a failed fetch log, also without a quota, in its own transaction. The call's cost (`x-requests-last`) is not in `fetch_logs`; it is in the structured log (`units_used`) and summed in the run's result.
- **Rerun.** A call's rows commit together, so a rerun after a failure stores the whole call, and with `skip_existing` off a rerun stores nothing new: a snapshot's key is its event, source, market and time, an identical one is skipped and a differing one is kept and logged as `snapshot_key_conflict` ([storing snapshots](../storage/price-tables.md#writing-price-rows)), never merged into the stored one.
- **Pace.** The run waits `--pause` seconds after each paid call (`pause_seconds`, default 0, as is the probe's). The client the executor builds retries a call the API answers with 429 up to `odds_analytics.backfill_executor.RATE_LIMIT_ATTEMPTS` times with jittered exponential backoff ([retry](odds-api-client.md#retry-and-keys)), so a rate limit slows a run rather than stopping it; a 429 is assumed to bill nothing ([vendor facts](odds-api-facts.md#billing)).

Any exception from a call stops the run after it is reported, since every call is paid. Five guards also stop it, raising `odds_analytics.backfill_executor.BackfillStopped` with the reason and the result so far, from the same `odds_analytics.backfill_checks.ResponseCheck` the probe uses:

- **Units.** A fetched call with events whose billed units differ from `odds_analytics.backfill_plan.Manifest.units_per_call`, or are missing, or an empty one billed neither nothing nor those units. The call's rows are stored first, since it is paid.
- **Later snapshot.** A fetched call that returns a snapshot later than its request time or stamped for the next grid time ([where the returned snapshot lies](#where-the-returned-snapshot-lies)). The API returns the latest snapshot at or before the request time, so the request or the manifest's grid is wrong, as when the grid's phase puts the next grid time before the request time. The reason names the planned and the returned snapshot and the request time. The call's rows are stored first, at the provider's time. A snapshot after the request time lies after the call's skip window, so an unchanged rerun pays for the call again and stops again until the manifest's grid is corrected. One stamped for the next grid time at or before the request time lies inside it, so an unchanged rerun skips the call and carries on with the wrong grid.
- **Cap.** With `max_units` set (`--max-units`), the run stops before a call that would take the run's billed units past it. A dry run bills nothing, so it never reaches the cap.
- **Sparse streak.** `max_consecutive_gaps` (`--max-consecutive-gaps`, default 10, at least 1) consecutive fetched calls are sparse, so one sparse snapshot does not stop a run. A call is sparse when it returns no events, when none of the events it serves was stored (an unmatched or dropped game, such as a broken matcher), or when a required book is missing from a market. The books are judged only on the stored events the call serves that kick off within the judged horizon of the snapshot (`odds_analytics.backfill_checks.book_judged_lead`): 24 h, or the probe's `min_game_lead_hours` when shorter, as for NBA and MLB, whose games are listed only hours ahead. Books are not all posted days ahead (inferred; the probe's horizon check tests it), and that is all a call lists across a break (an All-Star or international break); a call serving no such event is not judged on books. A good call resets the streak and a skipped call leaves it unchanged.
- **Gap streak.** `max_consecutive_provider_gaps` (`--max-consecutive-provider-gaps`, default 5, at least 1) consecutive fetched calls are provider gaps. Holes are rare, so a run of them suggests something systematic, such as a grid the provider does not follow (inferred). It counts only consecutive gaps, so it misses gaps interleaved with good calls, and a skipped call inside a known hole does not count. A fetched call that is not a provider gap resets the streak and a skipped call leaves it unchanged. It is a separate streak from the sparse one, since a gap with full data is not sparse and a sparse call is not a gap.

### Where the returned snapshot lies

The API returns the latest snapshot at or before the request time, and the provider sometimes stamps snapshots off the grid's phase, around outages most of all ([vendor facts](odds-api-facts.md#snapshots)). `odds_analytics.backfill_checks.classify_snapshot` (also `odds_analytics.backfill_checks.ResponseCheck.returned`) places the returned snapshot against the planned one and the request time, as an `odds_analytics.backfill_checks.ReturnedSnapshot`:

- **Planned.** It passes the probe's [lag check](#probing-a-manifest) (`odds_analytics.backfill_checks.ResponseCheck.lag_ok`).
- **Off phase.** Otherwise, it lies from 60 s (`odds_analytics.backfill_plan.TIMESTAMP_TOLERANCE`) before the planned snapshot to the request time: the provider's snapshot for the planned grid step, stamped off the grid's phase or across a minute boundary. The run stores it at its own time, counts it, reports it in the call's progress line and continues. Its rows lie in the call's skip window, so a rerun skips the call.
- **Provider gap.** It is earlier still: the provider has nothing from it to the request time ([provider gaps](#provider-gaps)).
- **Later.** It is after the request time, or within 60 s before the grid time after the planned one (`odds_analytics.backfill_checks.next_grid_time`), which stops the run ([guards](#executing-calls)).

Within one step, the request time is half a step after the planned snapshot and a stamp lies within 60 s of its grid time, so only a snapshot after the request time is stamped for the next grid time. Where a shorter step starts within half a step of the planned snapshot, the next grid time can fall at or before the request time, and the second condition catches its snapshot. An off-phase or gap snapshot moves which decision minutes it serves, so those the planned snapshot would have served read an older snapshot, or nothing when it is older than their band's max age. A manifest whose grid's phase is wrong returns off-phase snapshots or gaps on every call, which only the probe's lag check and the gap streak catch (inferred).

### Provider gaps

The provider's history has holes, stretches with no snapshot, where the API returns the latest earlier one ([vendor facts](odds-api-facts.md#snapshots)). A call is a provider gap (`odds_analytics.backfill_checks.ResponseCheck.provider_gap`) when the returned snapshot is more than 60 s before the planned one ([where the returned snapshot lies](#where-the-returned-snapshot-lies)), on the grid's phase or off it. No later purchase can fill a hole, so the run stores the call's rows as usual, at the returned snapshot's time, logs `backfill_provider_gap` with the planned, returned and next snapshot, and continues.

A request earlier than any snapshot the provider holds is a provider gap with no returned snapshot: the response's `timestamp` is null ([vendor facts](odds-api-facts.md#snapshots)), `odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_odds` returns `odds_lambda.data_fetcher.NoHistoricalSnapshot`, and `odds_analytics.backfill_executor.BackfillExecutor` stores no rows, writes a fetch log with no events, logs `backfill_provider_gap` with no returned snapshot and records the gap with a null returned snapshot (`odds_analytics.backfill_executor.BackfillExecutor._record_no_snapshot`). It counts toward the gap streak like any provider gap, and a rerun skips it.

The call records one `odds_core.backfill_models.OddsApiSnapshotGap` row (table `odds_api_snapshot_gaps`) per requested market (soccer's `h2h` as `1x2`), keyed by league, market and planned snapshot, with the returned snapshot (null when the provider holds none that early) and the response's `next_timestamp`, in the same transaction as its rows. Only this classification runs before that commit; the other response checks run after it, so a check that raises fails the call without discarding its paid rows or its gap. Its stored rows mostly lie before the call's skip window, so the stored-snapshot skip cannot see it; instead a rerun skips a call a recorded gap of a requested market covers (`odds_analytics.backfill_checks.gap_covers`): one recorded for its planned snapshot, or one whose returned snapshot would be a provider gap for the call, or is null, and whose next snapshot is later than the call's request time, so the request would return the same earlier snapshot, or none. That second rule also skips, within one run, later calls inside a hole the first call found, and the first call whose request time reaches the next snapshot is made. The provider documents `next_timestamp` as the next available snapshot ([historical odds](https://the-odds-api.com/liveapi/guides/v4/#get-historical-odds)), on the grid's phase or off it, and the rule trusts it only when it is later than the gap call's own request time, as that call's response implies; otherwise only the call for the recorded planned snapshot is skipped. A `next_timestamp` earlier than the true next snapshot costs a call that returns the gap's snapshot again and records the gap anew; a later one would skip calls that have data, which nothing checks. `odds backfill status` lists the gaps, and the [manifest audit](howto-backfill-odds-api-history.md#audit-a-finished-manifest) counts the decisions they leave without an input. The probe records a gap the same way, though it still fails the lag check.

The result counts calls made, skipped and would-be-made, the provider gaps, the off-phase snapshots, the units used (the sum of the responses' `x-requests-last`), the events and snapshots stored, the dropped games (each distinct game once, with the number of calls that listed it, so the summary table and the `games_dropped:odds-backfill` alert count games, not entries) and the last quota remaining (`odds_analytics.backfill_executor.BackfillResult`).

## Limits

- The manifest planner refuses a kick-off between whole minutes (`odds_analytics.backfill_plan.Game`), since it steps decisions a whole minute at a time. No stored kick-off has seconds (production, 2026-11-11).
- Every backfill call spends the acquisition key, the key at `odds_core.config.APIConfig.acquisition_key_index` (`ODDS_API_ACQUISITION_KEY_INDEX`, no default), whatever the manifest's league: `odds_analytics.backfill_executor.BackfillExecutor` builds its client with `odds_core.config.APIConfig.acquisition_key`, which overrides the per-league allocation that live collection keeps and raises `ValueError` when the index is unset, so a real run never falls back to a live key ([keys](odds-api-client.md#retry-and-keys)).
- Manifests of different leagues can run as parallel processes. Game advisory locks are keyed by league and teams (`odds_lambda.storage.event_resolver.event_lock_key`), so runs of different leagues never wait on each other's locks, and each run takes its own in ascending order; their other writes, a payload, snapshots of their own events and a fetch log per call, are inserts that do not conflict.
- `basketball_nba` is still literal in `odds backfill scores` (`odds_cli.commands.backfill`, which reads game logs and spends no units). `odds discover games` requires `--sport`. `odds backfill plan` and `odds backfill execute` take the manifest's league, and `odds backfill plan --cost` and `odds backfill execute` print the acquisition key's balance (the newest quota recorded by live collection for that key index, reported as unknown when none is recent or the key is not set).
- Historical responses for soccer carry the three-way market as `1x2`, relabelled, and book keys renamed to pipeline keys, by `odds_lambda.data_fetcher.TheOddsAPIClient.get_historical_odds` ([sport-and-market-keys](sport-and-market-keys.md#market-key-dialects)).
- Final scores are not available from the Odds API for games older than 3 days (`odds_cli.commands.discover` docstring), hence `backfill scores`.
- `odds validate` reports which fetch tiers a game's snapshots cover, by `odds_lambda.fetch_tier.FetchTier` value (`day_before`, in capitals on the console) (`odds_lambda.storage.tier_validator.TierCoverageValidator`, whose discovery check asks `/scores` for the league's games on a day of the league's calendar; [fetch-tier](../storage/fetch-tier.md#the-tier-a-snapshot-covers)).

## Tests

`tests/integration/test_backfill_guards.py` replays recorded responses that pass and fail each probe check and each run guard, the providers' recorded holes as gaps that are stored, recorded and skipped on rerun (also when a later check raises, and within a hole, ended on the grid's phase or off it, only when its next snapshot is later than the gap call's request time), off-phase snapshots that a run stores and continues past, requests before the provider's first snapshot (a null `timestamp`) that are recorded as gaps and skipped on rerun, and where each returned snapshot lies, and `tests/unit/test_backfill_probe_cli.py` runs a dry-run probe offline. `tests/integration/test_backfill_replay.py` replays a constructed historical response for each manifest file, at calls inside the manifest's first band, in the API's documented shape, through the real client and executor on the test database, with `uk`-region keys stored under their canonical books (`betfair_ex_uk` and `betfair_sb_uk` apart, an unaliased key as given), then the rerun cases and the MLB doubleheader and postponed game; `tests/integration/test_backfill_guards.py` also checks that the legacy `betfair` key satisfies a required `betfair_ex_uk`. `tests/integration/test_historical_game_attach.py` covers matching a game to a stored event.

## Related

- [Backfill Odds API history](howto-backfill-odds-api-history.md)
- [Odds API quota accounting](odds-api-quota.md)
- [Results and status jobs](results-jobs.md)
