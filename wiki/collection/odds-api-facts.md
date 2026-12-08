---
type: reference
title: Odds API vendor facts
description: What The Odds API bills, when its historical snapshots fall, how it rate-limits, which books and events its historical responses carry per league, and how long a backfill call takes, each with its source.
sources:
  - odds_analytics.backfill_plan.UNITS_PER_REGION_MARKET
  - odds_analytics.backfill_plan.BOOKMAKERS_PER_REGION
  - odds_lambda.data_fetcher.RATE_LIMIT_WAIT
  - odds_analytics.backfill_executor.RATE_LIMIT_ATTEMPTS
status: stable
---

# Odds API vendor facts

Facts about The Odds API itself, as its documentation states them or as the acquisition key's calls measured them. "Measured 2026-11-11" marks results of paid historical calls and of a request ramp on the free `/sports` endpoint made that day; issue links mark manifest probes and the paid probes of [#968](https://github.com/Acusick1/odds/issues/968), whose figures that issue records. The client that calls the API is on [the Odds API client](odds-api-client.md), and the backfill that spends most of its units on [Odds API historical backfill](odds-api-backfill.md).

## Billing

- A historical odds call costs `10 x [markets specified] x [regions specified]` units ([historical odds costs](https://the-odds-api.com/liveapi/guides/v4/#usage-quota-costs-8), [historical odds data](https://the-odds-api.com/historical-odds-data/)); `odds_analytics.backfill_plan.UNITS_PER_REGION_MARKET` holds the figure the planner uses.
- "Every group of 10 books is the equivalent of 1 region", so 1 to 10 named books bill as one region and 11 to 20 as two, and when a request gives both `bookmakers` and `regions`, `bookmakers` takes priority ([get odds](https://the-odds-api.com/liveapi/guides/v4/#get-odds)); `odds_analytics.backfill_plan.BOOKMAKERS_PER_REGION` holds the group size.
- The cost is linear in markets, so markets requested together cost the same units as each requested in its own call: splitting markets costs calls, not units ([historical odds costs](https://the-odds-api.com/liveapi/guides/v4/#usage-quota-costs-8)).
- The cost formula counts only markets and regions, so filters such as `eventIds` and the commence-time bounds do not reduce it ([historical odds costs](https://the-odds-api.com/liveapi/guides/v4/#usage-quota-costs-8)).
- `/sports` does not count against the quota ([Get sports](https://the-odds-api.com/liveapi/guides/v4/#get-sports)).
- "Responses with empty data do not count towards the usage quota" ([historical odds, more info](https://the-odds-api.com/liveapi/guides/v4/#more-info-3)). No historical call has measured it.
- The historical odds endpoint (`/historical/sports/{sport}/odds`) bills every market requested, returned or not: `h2h,spreads` for `betfair_ex_uk` on EPL at 2025-09-13T13:55:38Z returned no `spreads` and billed 20 units (probe `bill_unreturned_spreads`, [#968](https://github.com/Acusick1/odds/issues/968)).
- The historical event-odds endpoint (`/historical/sports/{sport}/events/{event}/odds`) bills only the markets returned, as the event-odds endpoints count "unique markets returned" ([event odds costs](https://the-odds-api.com/liveapi/guides/v4/#usage-quota-costs-5)): six markets requested for `betfair_ex_uk` on one EPL event at 2026-11-22T13:55:38Z returned five and billed 50 units (probe `eo_epl_2026_bf`, [#968](https://github.com/Acusick1/odds/issues/968)).
- **Lay markets.** On the historical odds endpoint an exchange's `h2h_lay` comes with `h2h` and is not billed: the backfill manifests request `h2h` without `h2h_lay`, yet every exchange book in the probe responses carries it, and each call bills 10 units per market requested. On the event-odds endpoint a lay market such as `alternate_totals_lay` is returned only when named ([#968](https://github.com/Acusick1/odds/issues/968)).
- Whether a 429 response is billed is unverified; the backfill client retries it on the assumption that it is not (`odds_analytics.backfill_executor.RATE_LIMIT_ATTEMPTS`).
- Observed `x-requests-last` on historical calls (measured 2026-11-11):

| Request | Billed units |
| --- | --- |
| `h2h,totals` with 10 named books | 20 |
| `h2h` with 10 named books | 10 |
| `h2h` with `regions=uk` | 10 |
| `h2h,spreads` with `bookmakers=betfair_ex_uk`, `spreads` not returned ([#968](https://github.com/Acusick1/odds/issues/968)) | 20 |
| Event odds, 6 markets with `bookmakers=betfair_ex_uk`, 5 returned ([#968](https://github.com/Acusick1/odds/issues/968)) | 50 |

## Snapshots

- Historical snapshots are 10 minutes apart from 2020-06-06 and 5 minutes apart from September 2022 ([historical odds data](https://the-odds-api.com/historical-odds-data/)). The switch is on 2022-09-18: 10-minute snapshots run from 2020-06-06T10:05:00Z to 2022-09-18T08:05:00Z, an off-phase snapshot follows at 08:13:47Z, and 5-minute snapshots start at 08:15:38Z ([switch probes](https://github.com/Acusick1/odds/issues/968#issuecomment-7410858481)). The 08:15:38Z snapshot's previous one is therefore the off-phase 08:13:47Z, 1 min 51 s earlier, not one grid step, so a probe at 08:15:38Z fails the grid check ([probe](odds-api-backfill.md#probing-a-manifest)).
- A historical request returns "the closest snapshot equal to or earlier than the provided date" ([historical odds](https://the-odds-api.com/liveapi/guides/v4/#get-historical-odds)). The response carries the snapshot's own `timestamp`, and `previous_timestamp` and `next_timestamp` for its neighbours.
- A historical request earlier than any snapshot the provider holds for the league answers `timestamp: null` and `previous_timestamp: null`, with no games and `next_timestamp` the first snapshot. The call for 2023-02-04T17:58:08Z for Greek Super League (`soccer_greece_super_league`, `uk` region) met it, with `next_timestamp` 2023-02-10T23:55:38Z ([issue 1031](https://github.com/Acusick1/odds/issues/1031)).
- 5-minute snapshots fall 37 to 42 s past each 5-minute mark, varying by date; 10-minute snapshots fall at 5, 15, 25 minutes past the hour and so on, with no seconds ([probe results](https://github.com/Acusick1/odds/issues/527#issuecomment-6798104166)).
- Some snapshots fall off the grid's phase, mostly around outages. After the hole from 2025-10-20T16:31:34Z to 19:32:57Z, snapshots fell at 2 min 57 s past each 5-minute mark for a while (the request for the 19:40:38Z snapshot returned 19:42:57Z), and single off-phase snapshots sit among on-phase ones: 2025-10-03T05:51:42Z where 05:50:38Z was planned, 2024-08-15T18:26:25Z where 18:25:38Z was, and 2025-10-20T09:29:52Z, the next snapshot after a hole at 09:25:38Z (backfill runs, 2026-11-12).
- The history has holes: grid times with no snapshot, where a request returns the latest earlier snapshot, usually on the grid and whole steps back, and the response's `next_timestamp` names the snapshot that ends the hole, on the grid's phase or off it. Backfill runs on 2026-11-11 and 2026-11-12 met these, each planned snapshot followed by the one returned:
  - 2024-02-25T19:25:38Z, 19:10:38Z (EPL);
  - 2024-11-30T02:40:38Z, 02:35:38Z (Ligue 1 and Serie A);
  - 2024-07-21T00:25:38Z, 00:15:37Z (MLB);
  - 2025-04-15T21:25:38Z, 18:00:38Z (Bundesliga);
  - 2025-04-15T18:55:38Z, 18:00:38Z (Championship and La Liga).

## Rate limits

- The documentation states no numeric rate limit: requests are limited "to protect our systems from sudden bursts in traffic", a request over the limit gets HTTP 429, and the advice is to space requests "over several seconds" ([rate limiting](https://the-odds-api.com/liveapi/guides/v4/#rate-limiting-status-code-429)). Responses carry no rate-limit headers (measured 2026-11-11).
- A ramp on `/sports` (measured 2026-11-11) got 2 responses of 429 out of 60 requests at concurrency 20, a burst of about 40 requests per second, and none at a sustained rate of about 20 requests per second.
- The backfill client retries a 429 with jittered exponential backoff (`odds_lambda.data_fetcher.RATE_LIMIT_WAIT`, `odds_analytics.backfill_executor.RATE_LIMIT_ATTEMPTS`); live collection does not retry it ([retry and keys](odds-api-client.md#retry-and-keys)).

## Coverage

Measured on historical `h2h` and `totals` responses.

- **Exchange totals.** No probed league or season carries `betfair_ex_uk` on `totals` ([probe results](https://github.com/Acusick1/odds/issues/527#issuecomment-6798104166)).
- **Football totals.** Historical football `totals` carry only Pinnacle and William Hill ([probe results](https://github.com/Acusick1/odds/issues/527#issuecomment-6798104166)).
- **Exchange from 2020.** `regions=uk` carries the exchange under the legacy key `betfair`, with its `h2h_lay`, from 2020 in every probed league with history then except Primeira Liga 2021-23, where no probe snapshot listed a game the exchange priced, so it is unverified there ([#968 probes](https://github.com/Acusick1/odds/issues/968)). A request naming `betfair_ex_uk` finds that key on EPL `h2h` only from 2023-04-01, absent on 2023-03-25 ([probe results](https://github.com/Acusick1/odds/issues/527#issuecomment-6798104166)).
- **Legacy keys in early history.** Under `regions=uk`, responses before about 2022-23 carry legacy book keys; on EPL 2023-04-01 `betfair` sits beside `betfair_sb_uk`, and by 2023-09-02 the keys are `betfair_ex_uk` and `ladbrokes_uk`. A legacy key gets an entry in `odds_core.bookmakers.ODDS_API_BOOKMAKER_KEY_MAP` only when prices match across the key change; the user accepted `ladbrokes` and `betfred` without that evidence because they already equal the canonical keys ([#967](https://github.com/Acusick1/odds/issues/967)). How a key is stored is on [league, market and book keys](sport-and-market-keys.md). The keys of 2020-23 `uk` responses, with membership of `odds_core.bookmakers.UK_RETAIL_BOOKMAKERS`, the [`uk_retail` book set](../foundations/glossary.md#book-set) ([key check](https://github.com/Acusick1/odds/issues/967#issuecomment-7410858039)):

| Legacy key | Stored as | In `uk_retail` | Evidence |
| --- | --- | --- | --- |
| `betfair` | `betfair_exchange` | no | prices match `betfair_ex_uk` |
| `ladbrokes` | `ladbrokes` | yes | no map entry needed; vig and gap to the exchange steady across the switch |
| `betfred` | `betfred` | yes | no map entry needed; prices match OddsPortal's Betfred far more often than Ladbrokes' do |
| `unibet` | `unibet` | no | no map entry: no `uk` response carries it beside `unibet_uk`, and today's EU `unibet` prices differ from `unibet_uk` |
| `betclic` | `betclic` | no | no map entry |
| `marathonbet` | `marathonbet` | no | no map entry |
| `nordicbet` | `nordicbet` | no | no map entry |

- **The legacy `betfair` is the exchange,** not the sportsbook: its `h2h` prices equal a `bookmakers=betfair_ex_uk` request on the same snapshot for 18 of 26 events and differ by one tick on the rest, and its median vig is 2.1% against about 7% for `betfair_sb_uk` (measured 2026-11-11 on the paid historical endpoint). `odds_core.bookmakers.ODDS_API_BOOKMAKER_KEY_MAP` applies to Odds API responses only; OddsPortal's `betfair` stays the sportsbook ([league and market keys](sport-and-market-keys.md)).
- **Ladbrokes across the key switch.** On the last snapshot within 60 minutes of kick-off, from 2022-07 to 2023-09, Ladbrokes' vig moves by at most 0.8 percentage points between the legacy and modern keys in 15 of 17 leagues (League One −1.5, 2. Bundesliga +1.2), and its mean absolute devigged gap to the exchange by at most 0.2. Monthly vig shows no step ([price check](https://github.com/Acusick1/odds/issues/967#issuecomment-7530951046)).
- **Betfred across the key switch.** Stored Odds API data has Betfred prices near kick-off under the legacy `betfred` key from 2021-04 to 2022-06, and none again until `betfred_uk` from 2026-04, so the legacy key was checked against OddsPortal's Betfred instead. On the last snapshot within 60 minutes of kick-off in 2021-22, its prices equal OddsPortal's Betfred on all outcomes for 13% of NBA and 10% of EPL events, against under 1% for legacy `ladbrokes` on the same comparison ([Betfred check](https://github.com/Acusick1/odds/issues/967#issuecomment-7531132145)). Its football margins are wider now: EPL vig was 3.7% then and is 5.5% now ([price check](https://github.com/Acusick1/odds/issues/967#issuecomment-7530951046)).
- **Game horizon.** How far ahead a snapshot lists events ([probe results](https://github.com/Acusick1/odds/issues/527#issuecomment-6798104166)):

| League | Farthest event listed |
| --- | --- |
| MLB | 584 to 612 min |
| NBA | 604 to 2054 min |
| Championship | 125 to 172 h |
| La Liga | 127 to 346 h |

- **Exchange horizon, 2020-23.** How far ahead a `regions=uk` snapshot listed events carrying the exchange (`betfair`), in hours, with the farthest of any listed event in brackets where it differs ([#968 probes](https://github.com/Acusick1/odds/issues/968)). Several lower leagues listed it only 0 to 101 h ahead, often less far than they listed games. Snapshots fall at 13:55 UTC on 2020-10-17, 2021-10-16 and 2022-10-15 (13:55:39Z) except where a cell gives its own date.

| League | 2020-10-17 | 2021-10-16 | 2022-10-15 |
| --- | --- | --- | --- |
| EPL | 225.1 (10:55:00Z) | 221.1 (2021-09-18) | 221.1 (2022-09-03) |
| La Liga | not probed | 126.1 (2021-09-18) | 221.1 (2022-09-03) |
| Serie A | 195.1 | 196.8 | 220.8 |
| Bundesliga | 192.6 (221.6) | 195.6 | 338.6 (364.6) |
| Ligue 1 | 198.1 | 196.8 | 196.8 |
| Belgian Pro League | 148.8 (221.8) | 148.8 (197.1) | 124.8 |
| Eredivisie | 28.1 (197.1) | 148.1 (196.1) | 28.1 (196.1) |
| 2. Bundesliga | 165.1 (190.6) | 165.6 (189.6) | 21.6 |
| Segunda | 29.1 | 125.1 | 53.1 |
| Championship | 100.8 | 101.1 | 101.1 |
| League One | 76.8 | 76.8 | 53.1 (168.1) |
| League Two | 2.6 | 76.8 | 0.1 |
| Scottish Premiership | 0.1 | 3.1 (189.1) | 148.6 |
| Ligue 2 | 52.8 | 52.8 (220.8) | 52.8 |
| Süper Lig | 51.1 | 51.1 (147.1) | 51.1 |
| Serie B | 2.1 | 28.6 (196.6) | 24.3 |
| Primeira Liga | 53.3 | none (222.3) | none (221.3) |

- **US exchange horizon.** The same probes found the exchange 3.2 h ahead (27.2) on NBA 2020-12-26T23:55:00Z, 171.6 h on NBA 2021-12-18T23:55:00Z and 18.8 h (21.3) on MLB 2022-07-16T22:55:00Z ([#968 probes](https://github.com/Acusick1/odds/issues/968)).
- **Greek Super League.** Its history has no snapshot before 2023-02-10: a request at each probed 2020-22 date returned none ([#968 probes](https://github.com/Acusick1/odds/issues/968)).
- **The `uk` region.** `regions=uk` on historical `h2h` returns these books (measured 2026-11-11). Pinnacle is not in the region.

| League and month | Books |
| --- | --- |
| EPL, 2025-09 | 19: `paddypower`, `smarkets`, `betway`, `sport888`, `williamhill`, `boylesports`, `betfair_ex_uk`, `leovegas`, `virginbet`, `unibet_uk`, `casumo`, `livescorebet`, `grosvenor`, `betvictor`, `coral`, `ladbrokes_uk`, `betfair_sb_uk`, `skybet`, `matchbook` |
| La Liga, 2024-09 | 20: the EPL list and `mrgreen` |
| MLB, 2024-07 | 17 |
| NBA, 2025-01 | 11 |

- **Betfred.** `betfred_uk` appears in no probe response, by name or in the `uk` region (measured 2026-11-11), so 10 named books including it return 8 or 9. The Bundesliga run's `uk` region responses carry it from 2026-04-13 to the season's end, on 45 of 306 2025-26 events, and on no 2024-25 event ([Bundesliga audit](../../backfills/odds-api-bundesliga-2024-26.audit.md#bookmakers-2025-26)).
- How each key is stored is on [league, market and book keys](sport-and-market-keys.md).

## Throughput

A backfill call measured 2026-11-11 took about 2.3 s: 0.5 to 0.8 s of API time, about 0.5 s of storage, and a fixed 1 s pause after the call. The executor pauses after a paid call only for `--pause` seconds ([odds backfill execute](odds-api-backfill.md#commands)), so a call without a pause takes about 1 to 1.3 s `(inferred)`.
