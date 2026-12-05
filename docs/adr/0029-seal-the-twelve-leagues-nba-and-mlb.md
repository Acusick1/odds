---
status: accepted
---

# Seal the twelve backfill-only leagues' 2025-26, NBA 2025-26 and MLB 2026

[ADR-0021](0021-sealed-holdout-and-one-shot-gate.md) sealed a holdout, and [ADR-0024](0024-epl-2022-24-is-development-data.md) narrowed it to the five leagues' 2025-26. With [ADR-0028](0028-substitute-close-for-every-league-backtest.md), the twelve backfill-only football leagues, NBA and MLB have bought seasons that a backtest can score. This seals one season of each, under ADR-0021's rules. It adds to ADR-0021 and does not supersede it.

## Decision

Made by the user on 2026-12-03.

- **Sealed, in addition to the five leagues' 2025-26:**
  - the twelve backfill-only leagues' 2025-26, 2025-08-01 to 2026-07-31, the football season ADR-0021 uses;
  - NBA 2025-26, 2025-10-21 to 2026-06-30, the season `backfills/odds-api-nba-2024-26.yaml` buys;
  - MLB 2026, 2026-01-01 to 2026-12-31, the calendar year the MLB manifests buy.
- **Development data:** the twelve leagues' 2024-25 and the Eredivisie's 2023-24, and any earlier football season bought later (such as 2021-23); NBA 2022-25 and 2026-27 to date; MLB 2023-25.
- **The seal is `odds_analytics.holdout.holdout_windows`,** so every replay path refuses those windows as it refuses the five leagues' (ADR-0021).
- **Replication on unseen development data is information only.** Replaying round 1's survivors on data their screens never saw (the five leagues' 2022-24, the twelve leagues' 2024-25) is reported, and never kills a registered candidate. The forward test decides a registered candidate (ADR-0021).

## Consequences

- A pre-registration listing any of these leagues runs its holdout there too; one listing none of the sealed sports has no holdout run.
- NBA's offseason, 2026-07-01 to 2026-10-20, falls outside every window and holds no games.
- A league whose season starts before 1 August has its first matchdays in development data: the Belgian Pro League's 2025-26 opened 2025-07-25 to 27 (8 events), before its window.
- Cell selection's development blocks (`odds_analytics.cell_selection.DEVELOPMENT_BLOCKS`) are round 1's, the EPL and the five leagues only. A grid over the twelve leagues, NBA or MLB has no block of its own to select its cell on until a round sets them.
- MLB 2026 is the current season. A development replay of MLB stops at 2025-12-31 until 2027 begins, and the forward test (paper trades, not replays) is unaffected.
- Some prices in these windows have been read, but not by a strategy screen: the backfill audits (coverage, ages, near-kick-off exchange presence) and ADR-0028's close comparisons, which compare two prices of the same close. No idea's grid or cell was chosen on them `(inferred)`.

## Evidence

- Issues: #820 (ADR-0021's decision), #859 (the bought seasons), #958 (the twelve leagues' close).
- Data: `backfills/odds-api-nba-2024-26.yaml`, `backfills/odds-api-mlb-2024-26.yaml`, and the twelve leagues' `backfills/odds-api-*-2024-26.yaml`.
- Code: `odds_analytics.holdout.holdout_windows`, `odds_core.close.BACKFILL_FOOTBALL_LEAGUES`.
