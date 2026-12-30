---
status: accepted
---

# One collector service per rate-limited site

This amends two decisions. [ADR-0008](0008-mini-pc-is-production.md) runs every collection as a scheduled job; sources that suit one keep it. [ADR-0015](0015-oddsportal-results-over-http.md) reads football results over HTTP in a job, `fetch-oddsportal-results`; the collector reads the same pages instead.

## Context

- OddsPortal serves about one match feed every 100 s to one client, and answers `notFound` or HTTP 429 beyond that. It sees every league and every process on a host as one client.
- The collection was a scheduled job per league, plus a results job per league. Each woke, fetched everything and stopped. That suited requests that cost nothing.
- Pacing was added on top (#1048, #1059): a queue shared by the jobs, run budgets, leads, rebooking and tiers. The job and its queue grew from 488 to 1,108 lines, most of them making fourteen jobs take turns.

## Decision

Agreed with the user on #1065.

- **One service sends every request a host makes to OddsPortal.** It waits for the pace, sends the most useful request, stores the answer and repeats. No other command or tool sends live requests there.
- **The choice of request is a pure function** of the games, the last fetch times, the candidates' input points and the time. An open input of a decision goes first; otherwise the request that is most overdue for how often it is wanted.
- **The site sets the limit.** An HTTP 429 slows every request, and a `Retry-After` is waited out. The limit is not worked around with other addresses or identities.
- **The scheduler keeps the other sources.** Betfair, the Odds API, Polymarket, ESPN and the MLB Stats API answer a scheduled job's requests at once, so a run that fetches everything suits them. A source with a limit this tight gets a collector of its own.

Alternatives considered: keeping the jobs with a shared queue, which is the design above; and one scheduled job for all leagues, which still needs a budget and a rebooking to outlive its own time limit.

## Consequences

- There is no refresh on demand: `refresh_scrape`, `get_scrape_status` and `odds scrape upcoming` are gone.
- The NBA has no place of its own in the order, and NBA totals and spreads are not collected from OddsPortal. They took four of an NBA game's five requests, and no candidate reads them.
- A host has one more service to run. Its unit is part of the scheduler's, so a deploy handles both together.
- The collector is not a job, so the health check expects its heartbeat by name.
- The two retired job records stay in `odds_core.job_specs` until the registered rules can be re-hashed against the production database.

## Evidence

- Issues: #1065 (design), #1048 (measured pace), #1059 (live refusals).
- Code: `odds_lambda.oddsportal_collector`, `odds_lambda.oddsportal_schedule`.
