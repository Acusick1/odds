---
type: reference
title: OddsPortal client
description: The OddsPortal HTTP client, one request per call, the adapter that converts its prices, the results archive reader and the shared oddsportal_common helpers.
sources:
  - odds_lambda.oddsportal_client
  - odds_lambda.oddsportal_client.OddsPortalClient
  - odds_lambda.oddsportal_client.parse_listing
  - odds_lambda.oddsportal_client.extract_market
  - odds_lambda.oddsportal_client.decrypt_payload
  - odds_lambda.oddsportal_client.FEED_MARKETS
  - odds_lambda.oddsportal_client.OddsPortalError
  - odds_lambda.oddsportal_client.RequestRefused
  - odds_lambda.oddsportal_client.MAX_FEED_AGE_SECONDS
  - odds_lambda.oddsportal_adapter.convert_market
  - odds_lambda.oddsportal_common.build_envelope
  - odds_lambda.oddsportal_common.event_id_from_match_link
  - odds_lambda.oddsportal_common.BOOKMAKER_KEY_MAP
  - odds_lambda.oddsportal_common.normalize_bookmaker_key
  - odds_core.odds_math.PRICE_DECIMAL_KEY
  - pyproject.toml
status: stable
---

# OddsPortal client

Live pre-match odds from OddsPortal (UK books [the Odds API](odds-api-client.md) lacks) and finished-event results are read over plain HTTP, with no browser and no OddsHarvester dependency (neither the root nor any package `pyproject.toml` declares it); the one browser dependency, Playwright, serves only the NBA game-log fetch. [The OddsPortal collector](oddsportal-collector.md) is the client's one caller. Historical bulk loads use scripts instead ([historical-ingest-scripts](historical-ingest-scripts.md)). The reasons for reading the feed are in [ADR 0009](../../docs/adr/0009-oddsportal-feed-client.md).

## Modules

- `odds_lambda.oddsportal_client`: `odds_lambda.oddsportal_client.OddsPortalClient` (async context manager owning one `aiohttp` session), the pure functions `odds_lambda.oddsportal_client.parse_listing`, `odds_lambda.oddsportal_client.extract_market`, `odds_lambda.oddsportal_client.decrypt_payload`, `odds_lambda.oddsportal_client.parse_archive_path` and `odds_lambda.oddsportal_client.parse_results_page`, and the market table `odds_lambda.oddsportal_client.FEED_MARKETS`.
- `odds_lambda.oddsportal_adapter`: pure conversion of feed prices to the envelope shape (`odds_lambda.oddsportal_adapter.convert_market`).
- `odds_lambda.oddsportal_common`: `odds_lambda.oddsportal_common.BOOKMAKER_KEY_MAP`/`odds_lambda.oddsportal_common.normalize_bookmaker_key`, `odds_lambda.oddsportal_common.build_envelope` (historical records, built from UTC-aware times: `odds_lambda.oddsportal_common.parse_odds_timestamp` reads the history stamps as UTC), `odds_lambda.oddsportal_common.event_id_from_match_link` (the event id a match link ends with, or the fragment of a head-to-head link, else none).

## Requests

Each method of `odds_lambda.oddsportal_client.OddsPortalClient` sends one request, with a desktop Chrome `User-Agent`, and never retries: [the collector](oddsportal-collector.md#pace) keeps the pace and decides what to ask again.

| Method | Address | Gives |
|---|---|---|
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_listing` | the league's listing page | its events |
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_region` | `/proxy/api/home-data` | the caller's region and the hash of the book set it is shown |
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_names` | `/proxy/ajax-providers-bonus-data/0/` | each book id's name |
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_odds` | `/proxy/match-event/1-{sportId}-{eventId}-{bettingType}-{scope}-{hashedBookmakers}.dat?geo={geo}&lang=en&cb={random}` | every book's prices for one market |
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_archive_path` | the league's results page | the address of its [results archive](#results-archive) |
| `odds_lambda.oddsportal_client.OddsPortalClient.fetch_results_page` | `<archive>/page/N/` | one page of results |

The `/proxy/` endpoints also get the site's XHR headers (`X-Requested-With`, `x-client-platform: next-op`, `x-language`), and an odds request the event page as `Referer`. Requests time out after 30 s. The books are whatever OddsPortal shows the caller's region: a UK address, the [AWS collector](../operations/aws-collector.md)'s included, gets 19 UK books with Betfair Exchange among them.

`odds_lambda.oddsportal_client.FEED_MARKETS` gives each stored market its `odds_lambda.oddsportal_client.FeedMarketSpec`: `1x2` (type 1, scope 2), `totals` (type 2, scope 2, handicap 2.5) and `h2h` (type 3, scope 1), with the outcome labels in feed order.

### Failures

- **A refusal** is an `odds_lambda.oddsportal_client.RequestRefused`: a later request may be answered. It covers HTTP 429 (with `odds_lambda.oddsportal_client.RequestRefused.rate_limited` and any `Retry-After`), 5xx, timeouts, connection errors, a stale feed, and a feed whose `d` object holds an `E` key, such as `notFound`.
- **A fault** is any other `odds_lambda.oddsportal_client.OddsPortalError`: another HTTP status, or an answer that cannot be read.
- **A wrapped status.** A `/proxy/` endpoint can answer HTTP 200 with a plain-text body `URL:<path> Status: <code>`. The code is treated like the HTTP status.

### Reading an answer

- **A listing page.** `odds_lambda.oddsportal_client.parse_listing` joins the strings of every `self.__next_f.push([1, ...])` script, reads each `<id>:<json>` line that parses as JSON, and collects every object carrying `encodeEventId`, `home-name`, `away-name`, `date-start-timestamp`, `url` and `sport-id`, deduplicated by event id. Kick-off is the UTC `date-start-timestamp`. When no event is found and the payload carries a `productErrorType`, it logs `oddsportal_listing_empty` and returns an empty list. Between seasons the page redirects to the finished season, such as `/baseball/usa/mlb-2026/`, which also gives an empty list. With neither the page format has drifted, and it raises `odds_lambda.oddsportal_client.OddsPortalError`.
- Responses from the `/proxy/` endpoints are base64 of `ciphertext:ivHex`, AES-256-CBC with a PBKDF2-SHA256 key, optionally gzipped; `odds_lambda.oddsportal_client.decrypt_payload` reverses that and also accepts plain JSON. The password and salt are constants in the site's JavaScript. A body that fails to decrypt raises `odds_lambda.oddsportal_client.OddsPortalError`, so a changed key fails loudly.
- `odds_lambda.oddsportal_client.extract_market` reads `oddsdata.back["E-{type}-{scope}-0-{line}-0"]`. A missing market key, or an `oddsdata` or `back` that is absent or an empty list (no odds posted yet), yields no books. A `d` that is not an object, or an `oddsdata` or `back` of any other type, raises `odds_lambda.oddsportal_client.OddsPortalError`. A book whose `act` flag is false is returned with `pulled` set: the match page shows its row struck through, a price quoted but not open to bets (confirmed on 2026-11-30 against a rendered EPL page, where the one `line-through` row was the one `act: false` book). It skips a book whose id is not in the name map, or whose prices are missing, at or below 1.0 or the wrong length. Prices and volumes arrive either as lists or as dicts keyed by outcome index, and both are accepted. `volume` (Betfair Exchange matched amounts) and the latest `changeTime` are carried through when present.

### CDN cache

OddsPortal serves its pages and `/proxy/` endpoints through a CDN that caches each response for the lifetime its `Cache-Control` gives. The match feed's is 5 hours, while a candidate reads prices at most 10 minutes old, so the client bypasses the cache for the feed and rejects a feed response that still comes from it:

- Each match feed request carries a new `cb` query parameter (a random 32-digit hex string). The CDN keys its cache on every query parameter except `_`, so each request misses the cache and reaches the origin.
- A feed response whose `Age` header is above `odds_lambda.oddsportal_client.MAX_FEED_AGE_SECONDS` (120 s), or is not a number, is refused, and the next request carries a new `cb`. A response without an `Age` header is fresh.

The other endpoints are read through the cache. On 2026-11-13 their `Cache-Control` lifetimes were 30 s for a listing page, 60 s for the book names, 600 s for a results page and 300 s for an archive feed page, `/proxy/api/home-data` was not cached, and the oldest response seen was a listing page about 400 s old. A listing minutes old can only miss a very recent event or kick-off change, and a results page minutes old only delays settlement `(inferred)`.

## Results archive

A results page's RSC payload carries the URL of the paginated archive feed, which `odds_lambda.oddsportal_client.parse_archive_path` returns as a `/proxy/` path. Each page is encrypted like the odds feed and holds up to `onePage` rows (50) plus `total`, in descending kick-off order. A row has team names, a kick-off timestamp, a status id (3 is finished, 5 cancelled) and `homeResult` / `awayResult`. `odds_lambda.oddsportal_client.parse_results_page` turns finished rows into `odds_lambda.oddsportal_client.FinishedMatch` values and cancelled rows into `odds_lambda.oddsportal_client.CancelledMatch` values, and gives the rows it saw, the oldest kick-off and the page count. A real archive page is recorded in `tests/fixtures/oddsportal/mlb_results_feed.json`. The results page lists the current season only ([results](results-jobs.md#oddsportal-results)).

## Adapter

- `odds_lambda.oddsportal_adapter.convert_market` gives an envelope in The Odds API shape with `source: oddsportal_live` and the feed's encoded event id as `oddsportal_event_id`, so a stored snapshot can be traced to its OddsPortal game. Outcome names come from the spec labels (`home` and `away` are the event teams), and totals carry their `point` ([sport-and-market-keys](sport-and-market-keys.md#market-key-dialects)).
- Feed decimal prices are stored unconverted under `price_decimal`, with no `price` key (`odds_core.odds_math.PRICE_DECIMAL_KEY`); `odds_lambda.oddsportal_common.build_envelope` writes the same encoding for historical records, skipping a book with any price at or below 1.0 ([odds-math](../foundations/odds-math.md)). Each book's `last_update` is its latest feed change time, capped at the fetch time, or the fetch time when the feed gives none. Books with volumes get a `betfair_matched` entry keyed by the spec outcome labels. A pulled book's market element carries `pulled: true`, so its prices are stored in `quarantined_prices`, not `prices` ([Quarantined prices](../storage/price-tables.md#quarantined-prices)).
- Events resolve through the [event resolver](../storage/event-resolver.md), which records the `oddsportal_event_id` as the OddsPortal external id (nothing merges): for MLB the event holding the game's MLB `gamePk`, else the event holding the OddsPortal id, else the nearest event within ±2 h ([event-matching](../storage/event-matching.md#live-mlb-events)). The historical ingest resolves through the same resolver with a ±24 h window and records the id its match link ends with (`odds_lambda.oddsportal_common.event_id_from_match_link`) ([historical-ingest-scripts](historical-ingest-scripts.md#matching-ids-and-idempotency)).

## Related

- [The OddsPortal collector](oddsportal-collector.md)
- [Sport, market and book keys](sport-and-market-keys.md)
- [Betfair Exchange client and job](betfair-exchange.md)
- [ADR 0009: read OddsPortal live odds from its JSON feed](../../docs/adr/0009-oddsportal-feed-client.md)
