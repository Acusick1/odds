---
status: accepted
---

# Extend the backtest substitute close to every football league, NBA and MLB `h2h`

[ADR-0023](0023-odds-api-betfair-substitute-close-for-epl-backtests.md) gave EPL `1x2` backtests a substitute close where [ADR-0012](0012-retail-ev-against-betfair-exchange-close.md)'s close order has none: the Odds API's historical `betfair_exchange` back price at most `odds_core.close.SUBSTITUTE_CLOSE_AGE` before kick-off. This extends the same substitute, unchanged, to the other seventeen football leagues' `1x2`, to NBA `h2h` and to MLB `h2h`, and gives MLB `h2h` a live close. It supersedes ADR-0023's "EPL `1x2` only" and [ADR-0019](0019-nba-h2h-close-betfair-with-polymarket-fallback.md)'s "MLB `h2h` has no close"; the rest of both stands.

## Context

ADR-0023 confined the substitute to EPL because #730's pre-set test had run only there. The test is: `Δp = p_oddsapi_bfe − p_reference`, both devigged proportionally; every outcome has `|mean Δp| ≤ 0.3 pp` and `sd ≤ 1.0 pp`, and every probability band (< 0.25, 0.25–0.5, ≥ 0.5) with at least 50 rows has `|mean Δp| ≤ 0.5 pp`. It has since run on every league and sport that holds a bought Odds API season:

- **La Liga, Serie A, the Bundesliga, Ligue 1 and the Championship** (reference: FDUK's Betfair close), on each league's 2024-25, 2026-11-26: per-outcome mean Δp ≤ 0.04 pp, sd ≤ 0.50 pp, every band passes ([#859](https://github.com/Acusick1/odds/issues/859) step 10).
- **The twelve backfill-only football leagues** (League One, League Two, the Scottish Premiership, the 2. Bundesliga, Serie B, the Segunda, Ligue 2, the Eredivisie, the Belgian Pro League, the Primeira Liga, the Süper Lig and the Greek Super League; reference: FDUK's Betfair close), on 2024-25 and 2025-26, 2026-12-03: all 24 league-seasons pass. Outcome `|mean Δp|` ≤ 0.04 pp, sd 0.29 to 0.75 pp; every band ≤ 0.08 pp with at least 83 rows. The Odds API price is a median 4.4 minutes before kick-off. Ligue 2 2024-25 is the noisiest (sd about 0.75 pp, 11 events with an outcome more than 2 pp apart). FDUK's close overround has a median of 0.56% to 1.05% per league-season and a maximum of 3.97% ([#958](https://github.com/Acusick1/odds/issues/958)).
- **NBA `h2h`** (reference: the live Betfair close), 2026-11-23, 164 games of 2026-27 with both prices, all 4.4 minutes before tip-off: per-outcome mean Δp ±0.001 pp, sd 0.162 pp; bands < 0.25 n 50 +0.007 pp, 0.25–0.5 n 114 +0.013 pp, ≥ 0.5 n 164 −0.011 pp. Accepted by the user 2026-11-26 (#859 step 9).
- **MLB `h2h`** (reference: the live Betfair close), 2026-12-03, on 2026's 618 games with both prices: home −0.01 pp sd 0.26 pp, away +0.01 pp sd 0.26 pp; bands 0.25–0.5 n 616 +0.00 pp, ≥ 0.5 n 620 −0.00 pp, < 0.25 n 0.

## Decision

Made by the user on 2026-11-26 (the five leagues, NBA) and 2026-12-03 (the twelve leagues, MLB).

- **The substitute closes backtests of `1x2` in every league in `odds_core.close.FDUK_CLOSED_LEAGUES`, NBA `h2h` and MLB `h2h`** (`odds_core.close.SUBSTITUTE_CLOSED`). The price, its 10-minute age cap and its overround cap are ADR-0023's.
- **The twelve backfill-only leagues' `1x2` and totals take ADR-0012's close**, whose order names no league: the live Betfair close, else FDUK's Betfair closing price (`odds_core.close.FDUK_CLOSED_LEAGUES`). That needs no decision of its own; the twelve-league comparison above is its evidence that FDUK's close there is a usable exchange price. FDUK's totals 2.5 close is stored for 2024-26 but cannot be compared, as the Odds API has no exchange totals; it is accepted on the same basis as the six collected leagues' totals.
- **It comes last.** The backtest close order is the live Betfair close, then the sport's fallback (FDUK's close for football, Polymarket for NBA under [ADR-0019](0019-nba-h2h-close-betfair-with-polymarket-fallback.md)), then the substitute.
- **The substitute is for backtests only.** The live forward test, the candidate report on paper trades and the retail-EV target never read it.
- **MLB's empty < 0.25 band is not applicable.** No outcome of the 618 games was priced below 0.25: a two-way MLB moneyline rarely has a favourite above 0.75. The user accepted the test on the two bands that fill.
- **MLB `h2h` has a live close:** the live Betfair close of ADR-0012, with no fallback (`odds_core.close.CLOSES`), so an MLB candidate's forward-test bets are scored by EV, not reported on P&L alone. MLB totals still have no close.
- **Football totals get no substitute**, because the Odds API has no Betfair Exchange totals price (#859).

## Considered options

- **The substitute before Polymarket for NBA.** Its evidence (164 games) is larger than Polymarket's (11 games, ADR-0019). Polymarket's history begins 2026-10-21, after the bought 2022-26 seasons end, so the order changes none of their games; it matters only for the 2026-27 games bought since, where both can exist. Keeping the fallback first leaves the backtest's order the forward test's plus one step `(inferred)`.
- **A substitute for MLB without a live close.** A backtest-only close would let MLB ideas screen, but their forward tests would have no close to score EV against, so they could never be promoted or killed by EV.

## Consequences

- The five leagues' 2022-24 (bought under #859 item 1), the twelve leagues' 2024-26 and the Eredivisie's 2023-24, NBA 2022-26 and MLB 2023-26 can be scored in a backtest, as can any earlier season bought later whose snapshots carry the exchange. Under `regions=uk` the Odds API returns it (as the legacy `betfair` key, which `odds_core.bookmakers.ODDS_API_BOOKMAKER_KEY_MAP` maps to `betfair_exchange`) from 2020-06 in every football league probed on 2026-12-04, except the Greek Super League before 2023-02; the user decided that day to buy 2021-23 for all eighteen football leagues, scored by this substitute. The comparisons measured the current `betfair_ex_uk` key on 2024-26 (football) and 2026 (NBA, MLB); agreement in earlier seasons is assumed, not measured `(inferred)`. The football substitute was measured against FDUK's close, NBA's and MLB's against the live Betfair close.
- The live Betfair job collected MLB only from late April to mid July 2026: 619 of 2026's 2,470 games have a live close. An MLB forward test is scored only on games the job collects, so a gap in that job is a gap in the verdict. This is a live-collection risk, not a scoring one.
- The retail-EV target, which reads `odds_core.close.CLOSES`, gains rows for MLB `h2h` and for the twelve leagues' events with a close.
- The MLB missing-close alert does not exist: `odds_lambda.health_monitor.BETFAIR_CLOSE_SPORTS` covers the three-way market only.
- The comparisons for the twelve leagues and MLB were read-only scratch adaptations of `scripts/compare_substitute_close.py`, not committed. They read the twelve leagues' 2025-26 and MLB 2026, which [ADR-0029](0029-seal-the-twelve-leagues-nba-and-mlb.md) then seals; they compared two prices of the same close, not a strategy.

## Evidence

- Issues: #730 (thresholds), #859 (steps 9 and 10), #958 (the twelve leagues), #787 (MLB inherits the NBA sample).
- Code: `odds_core.close.SUBSTITUTE_CLOSED`, `odds_core.close.CLOSES`, `odds_core.close.backtest_close`.
