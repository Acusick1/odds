## 2022-23

### Fixtures, 2022-23

80 FINAL fixtures; 80 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 3.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| SC Freiburg | Hertha Berlin | 2023-04-01T13:30:00Z | 1 |
| Hertha Berlin | RB Leipzig | 2023-04-08T16:30:00Z | 1 |
| Bayer Leverkusen | FC Koln | 2023-05-07T13:30:00Z | 159 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| none | before KO | 8 | 8 |

### Bookmakers, 2022-23

Share of the 80 fixtures with the book in any snapshot at or before kick-off, and of the 26,295 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.8% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 99.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 61.2% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 97.3% | UK retail | none |
| `boylesports` | 100.0% | 38.1% | UK retail | none |
| `casumo` | 100.0% | 76.7% | neither | none |
| `coral` | 100.0% | 73.6% | UK retail | none |
| `ladbrokes` | 100.0% | 73.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 77.1% | neither | none |
| `livescorebet` | 100.0% | 98.4% | neither | none |
| `matchbook` | 100.0% | 59.4% | exchange | none |
| `mrgreen` | 100.0% | 76.7% | neither | none |
| `paddypower` | 100.0% | 98.0% | UK retail | none |
| `skybet` | 100.0% | 90.4% | UK retail | none |
| `unibet_uk` | 100.0% | 76.6% | UK retail | none |
| `virginbet` | 100.0% | 98.4% | neither | none |
| `williamhill` | 100.0% | 85.4% | UK retail | none |
| `betvictor` | 78.8% | 76.2% | UK retail | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 9,600 | 100.0% | 0 | 0 | 0 | 80/80 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 105,600 | 100.0% | 0 | 0 | 2 | 79/80 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 691,200 | 99.8% | 0 | 0 | 1,380 | 79/80 | 99.8% |

Fixtures first stored less than 174 h before kick-off: 7, first stored at leads (h: fixtures) 168: 5, 170: 1, 171: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 80/80 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 80/80 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2023-05-11T22:27:23Z, 2023-05-11T23:27:57Z, 2023-05-12T00:27:53Z).

### Calls, 2022-23

Planned 1,637; stored 1,637; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 1,638, × 10 units = 16,380 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2023-24

### Fixtures, 2023-24

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 5.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Borussia Monchengladbach | Bayer Leverkusen | 2023-08-26T16:30:00Z | 12 |
| SV Darmstadt 98 | Borussia Monchengladbach | 2023-09-17T15:30:00Z | 1 |
| VfB Stuttgart | SV Darmstadt 98 | 2023-09-22T18:30:00Z | 1 |
| Bayern Munich | Union Berlin | 2023-12-02T14:30:00Z | 311 |
| FSV Mainz 05 | Union Berlin | 2024-01-19T19:30:00Z | 221 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 2 | 1 |
| h2h | before KO | 41 | 39 |
| none | after KO | 6 | 5 |
| none | before KO | 28 | 28 |

### Bookmakers, 2023-24

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 106,399 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 96.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 94.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 92.0% | UK retail | none |
| `betway` | 100.0% | 94.9% | UK retail | none |
| `boylesports` | 100.0% | 69.5% | UK retail | none |
| `casumo` | 100.0% | 82.3% | neither | none |
| `coral` | 100.0% | 78.6% | UK retail | none |
| `ladbrokes` | 100.0% | 78.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 81.1% | neither | none |
| `livescorebet` | 100.0% | 92.7% | neither | none |
| `matchbook` | 100.0% | 47.6% | exchange | none |
| `mrgreen` | 100.0% | 82.3% | neither | none |
| `paddypower` | 100.0% | 97.6% | UK retail | none |
| `skybet` | 100.0% | 90.1% | UK retail | none |
| `unibet_uk` | 100.0% | 82.3% | UK retail | none |
| `virginbet` | 100.0% | 92.8% | neither | none |
| `williamhill` | 100.0% | 90.0% | UK retail | none |
| `grosvenor` | 79.4% | 66.8% | neither | none |
| `betfair_sportsbook` | 22.5% | 14.4% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 99.7% | 9,144 | 0 | 0 | 297/306 | 99.5% |

Fixtures first stored less than 174 h before kick-off: 10, first stored at leads (h: fixtures) 151: 9, 168: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 306/306 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 6,798; stored 6,798; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 6,799, × 10 units = 67,990 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

