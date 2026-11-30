## 2024-25

### Fixtures, 2024-25

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| totals | before KO | 17 | 17 |
| none | after KO | 52 | 31 |
| none | before KO | 39 | 38 |

### Bookmakers, 2024-25

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 99,642 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 82.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 45.9% | UK retail | `betfair_sb_uk` |
| `betvictor` | 100.0% | 84.9% | UK retail | none |
| `betway` | 100.0% | 98.0% | UK retail | none |
| `boylesports` | 100.0% | 77.0% | UK retail | none |
| `casumo` | 100.0% | 84.7% | neither | none |
| `coral` | 100.0% | 91.1% | UK retail | none |
| `grosvenor` | 100.0% | 84.7% | neither | none |
| `ladbrokes` | 100.0% | 91.1% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 84.7% | neither | none |
| `matchbook` | 100.0% | 41.9% | exchange | none |
| `paddypower` | 100.0% | 99.7% | UK retail | none |
| `skybet` | 100.0% | 96.1% | UK retail | none |
| `unibet_uk` | 100.0% | 84.7% | UK retail | none |
| `williamhill` | 100.0% | 94.6% | UK retail | none |
| `livescorebet` | 88.6% | 74.9% | neither | none |
| `virginbet` | 88.6% | 74.9% | neither | none |
| `smarkets` | 73.5% | 71.2% | exchange | none |
| `888sport` | 61.8% | 57.8% | UK retail | `sport888` |
| `mrgreen` | 29.4% | 17.8% | neither | none |
| `pinnacle` | 5.6% | 0.0% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 100.0% | 0 | 0 | 0 | 306/306 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 98.6% | 34,556 | 1,845 | 0 | 281/306 | 96.7% |

Fixtures first stored less than 174 h before kick-off: 19, first stored at leads (h: fixtures) 122: 9, 128: 1, 147: 5, 150: 1, 168: 1, 171: 1, 173: 1.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 306/306 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2025-04-15T21:25:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |
| 2025-05-11T23:25:38Z | 2025-05-11T19:40:37Z | 2025-05-12T06:15:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 6,742; stored 6,739; covered by a recorded gap 3; missing 0. Distinct stored snapshot times, any market: 6,742, × 10 units = 67,420 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 2.

## 2025-26

### Fixtures, 2025-26

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 3.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| FC St. Pauli | RB Leipzig | 2026-01-10T14:30:00Z | 339 |
| Werder Bremen | TSG Hoffenheim | 2026-01-10T14:30:00Z | 338 |
| Hamburger SV | Bayer Leverkusen | 2026-01-13T19:30:00Z | 297 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 13 | 7 |
| h2h | before KO | 364 | 24 |
| totals | before KO | 17 | 17 |
| none | after KO | 48 | 39 |
| none | before KO | 22 | 22 |

### Bookmakers, 2025-26

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 104,467 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 93.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 45.2% | UK retail | `betfair_sb_uk` |
| `betvictor` | 100.0% | 68.3% | UK retail | none |
| `betway` | 100.0% | 96.2% | UK retail | none |
| `boylesports` | 100.0% | 92.3% | UK retail | none |
| `casumo` | 100.0% | 92.6% | neither | none |
| `coral` | 100.0% | 91.9% | UK retail | none |
| `grosvenor` | 100.0% | 92.6% | neither | none |
| `ladbrokes` | 100.0% | 92.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 92.5% | neither | none |
| `matchbook` | 100.0% | 47.6% | exchange | none |
| `paddypower` | 100.0% | 89.1% | UK retail | none |
| `skybet` | 100.0% | 81.2% | UK retail | none |
| `smarkets` | 100.0% | 97.4% | exchange | none |
| `unibet_uk` | 100.0% | 92.0% | UK retail | none |
| `williamhill` | 100.0% | 96.7% | UK retail | none |
| `livescorebet` | 97.1% | 89.8% | neither | none |
| `virginbet` | 97.1% | 89.8% | neither | none |
| `888sport` | 67.3% | 64.1% | UK retail | `sport888` |
| `betfred` | 14.7% | 10.0% | UK retail | `betfred_uk` |
| `pinnacle` | 5.6% | 0.0% | neither | none |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 1 | 305/306 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 99.3% | 16,451 | 1,440 | 0 | 281/306 | 99.2% |

Fixtures first stored less than 174 h before kick-off: 19, first stored at leads (h: fixtures) 126: 1, 145: 5, 148: 1, 151: 1, 158: 8, 168: 1, 169: 1, 171: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min, counted and aged only: this season is sealed ([ADR-0021](../docs/adr/0021-sealed-holdout-and-one-shot-gate.md)), so no price-derived statistic is reported. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T09:25:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2026-05-08T04:26:09Z).

### Calls, 2025-26

Planned 6,924; stored 6,923; covered by a recorded gap 1; missing 0. Distinct stored snapshot times, any market: 6,925, × 10 units = 69,250 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

