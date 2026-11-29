## 2024-25

### Fixtures, 2024-25

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 34.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Le Havre | Paris Saint Germain | 2024-08-18T15:00:00Z | 5 |
| Lille | Angers | 2024-08-25T15:00:00Z | 1 |
| Lyon | AS Monaco | 2024-08-25T15:00:00Z | 91 |
| Saint Etienne | Le Havre | 2024-08-25T15:00:00Z | 64 |
| Auxerre | AS Monaco | 2024-09-15T15:00:00Z | 233 |
| Marseille | Nice | 2024-09-15T15:00:00Z | 233 |
| Paris Saint Germain | Brest | 2024-09-15T15:00:00Z | 233 |
| RC Lens | Lyon | 2024-09-15T15:00:00Z | 233 |
| Saint Etienne | Lille | 2024-09-15T15:00:00Z | 233 |
| Auxerre | Lille | 2025-01-12T16:00:00Z | 78 |
| Brest | Lyon | 2025-01-12T16:00:00Z | 78 |
| Nantes | AS Monaco | 2025-01-12T16:00:00Z | 58 |
| Paris Saint Germain | Saint Etienne | 2025-01-12T16:00:00Z | 55 |
| Rennes | Marseille | 2025-01-12T16:00:00Z | 78 |
| Stade de Reims | Nice | 2025-01-12T16:00:00Z | 78 |
| AS Monaco | Auxerre | 2025-02-02T16:00:00Z | 11 |
| Lille | Saint Etienne | 2025-02-02T16:00:00Z | 11 |
| Montpellier | RC Lens | 2025-02-02T16:00:00Z | 11 |
| Nantes | Brest | 2025-02-08T18:00:00Z | 70 |
| Lille | Le Havre | 2025-02-09T16:00:00Z | 262 |
| Nantes | Brest | 2025-02-09T16:00:00Z | 262 |
| AS Monaco | Nantes | 2025-02-16T16:00:00Z | 2 |
| Brest | Auxerre | 2025-02-16T16:00:00Z | 2 |
| Marseille | Saint Etienne | 2025-02-16T16:00:00Z | 2 |
| Rennes | Lille | 2025-02-16T16:00:00Z | 2 |
| Toulouse | Paris Saint Germain | 2025-02-16T16:00:00Z | 2 |
| Auxerre | Marseille | 2025-02-23T16:00:00Z | 1 |
| Lille | AS Monaco | 2025-02-23T16:00:00Z | 1 |
| Lyon | Paris Saint Germain | 2025-02-23T16:00:00Z | 1 |
| Rennes | Stade de Reims | 2025-02-23T16:00:00Z | 1 |
| Saint Etienne | Angers | 2025-02-23T16:00:00Z | 1 |
| Stade de Reims | Auxerre | 2025-03-08T16:00:00Z | 4 |
| Nice | Lyon | 2025-03-09T16:00:00Z | 2 |
| Nantes | Paris Saint Germain | 2025-04-13T15:00:00Z | 261 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 4 | 4 |
| totals | before KO | 17 | 17 |
| none | after KO | 24 | 19 |
| none | before KO | 8 | 8 |

### Bookmakers, 2024-25

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 122,870 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 69.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 43.3% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 98.8% | UK retail | none |
| `boylesports` | 100.0% | 85.5% | UK retail | none |
| `casumo` | 100.0% | 93.6% | neither | none |
| `coral` | 100.0% | 95.5% | UK retail | none |
| `grosvenor` | 100.0% | 93.6% | neither | none |
| `ladbrokes` | 100.0% | 95.5% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 93.6% | neither | none |
| `matchbook` | 100.0% | 44.4% | exchange | none |
| `paddypower` | 100.0% | 98.7% | UK retail | none |
| `skybet` | 100.0% | 93.5% | UK retail | none |
| `unibet_uk` | 100.0% | 93.6% | UK retail | none |
| `williamhill` | 100.0% | 95.4% | UK retail | none |
| `betvictor` | 86.6% | 72.6% | UK retail | none |
| `livescorebet` | 85.3% | 82.1% | neither | none |
| `virginbet` | 85.3% | 82.1% | neither | none |
| `smarkets` | 70.6% | 71.3% | exchange | none |
| `888sport` | 61.1% | 55.4% | UK retail | `sport888` |
| `mrgreen` | 32.4% | 20.7% | neither | none |
| `pinnacle` | 5.6% | 0.0% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 100.0% | 0 | 0 | 0 | 306/306 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 15 | 0 | 303/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 99.7% | 6,606 | 400 | 0 | 290/306 | 92.0% |

Fixtures first stored less than 174 h before kick-off: 10, first stored at leads (h: fixtures) 118: 1, 142: 1, 146: 1, 161: 1, 165: 2, 168: 2, 169: 2.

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
| 2024-11-30T02:40:38Z | 2024-11-30T02:35:38Z | 2024-11-30T02:50:38Z |
| 2025-04-15T18:40:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 8,237; stored 8,235; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 8,528, × 10 units = 85,280 units. `1x2` snapshot times matching no planned call (gap returns, probes): 293. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 30.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Auxerre | AS Monaco | 2025-09-14T15:00:00Z | 78 |
| Marseille | Lorient | 2025-09-14T15:00:00Z | 78 |
| Nice | Nantes | 2025-09-14T15:00:00Z | 78 |
| Rennes | Lyon | 2025-09-14T15:00:00Z | 78 |
| Lyon | Angers | 2025-09-21T13:00:00Z | 11 |
| Brest | Nice | 2025-09-21T15:00:00Z | 78 |
| Lyon | Angers | 2025-09-21T15:00:00Z | 78 |
| Marseille | Paris Saint Germain | 2025-09-21T15:00:00Z | 78 |
| Nantes | Rennes | 2025-09-21T15:00:00Z | 78 |
| RC Lens | Lille | 2025-09-21T15:00:00Z | 78 |
| Marseille | Paris Saint Germain | 2025-09-21T18:45:00Z | 474 |
| Marseille | Paris Saint Germain | 2025-09-22T18:00:00Z | 16 |
| Le Havre | Nantes | 2025-11-08T20:05:00Z | 122 |
| Rennes | Brest | 2025-12-14T15:45:00Z | 3 |
| AS Monaco | Nantes | 2026-02-15T16:00:00Z | 222 |
| Lille | Brest | 2026-02-15T16:00:00Z | 230 |
| Lyon | Nice | 2026-02-15T16:00:00Z | 230 |
| Marseille | Strasbourg | 2026-02-15T16:00:00Z | 231 |
| Paris FC | RC Lens | 2026-02-15T16:00:00Z | 230 |
| Rennes | Paris Saint Germain | 2026-02-15T16:00:00Z | 222 |
| Brest | Marseille | 2026-02-22T16:00:00Z | 4 |
| Paris Saint Germain | Metz | 2026-02-22T16:00:00Z | 4 |
| RC Lens | AS Monaco | 2026-02-22T16:00:00Z | 4 |
| Strasbourg | Lyon | 2026-02-22T16:00:00Z | 4 |
| Toulouse | Paris FC | 2026-02-22T16:00:00Z | 4 |
| Paris Saint Germain | Nantes | 2026-03-15T16:00:00Z | 149 |
| RC Lens | Paris Saint Germain | 2026-04-11T15:00:00Z | 282 |
| Brest | Strasbourg | 2026-04-12T15:15:00Z | 358 |
| Nantes | Marseille | 2026-05-01T18:45:00Z | 7 |
| RC Lens | Paris Saint Germain | 2026-05-12T17:00:00Z | 2 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 10 | 7 |
| h2h | before KO | 1466 | 71 |
| totals | before KO | 16 | 16 |
| none | after KO | 25 | 20 |
| none | before KO | 36 | 34 |

### Bookmakers, 2025-26

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 128,320 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 88.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 44.3% | UK retail | `betfair_sb_uk` |
| `betvictor` | 100.0% | 68.3% | UK retail | none |
| `betway` | 100.0% | 95.0% | UK retail | none |
| `boylesports` | 100.0% | 91.7% | UK retail | none |
| `casumo` | 100.0% | 90.3% | neither | none |
| `coral` | 100.0% | 50.6% | UK retail | none |
| `grosvenor` | 100.0% | 90.3% | neither | none |
| `ladbrokes` | 100.0% | 50.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 90.3% | neither | none |
| `matchbook` | 100.0% | 47.9% | exchange | none |
| `paddypower` | 100.0% | 89.4% | UK retail | none |
| `smarkets` | 100.0% | 96.8% | exchange | none |
| `unibet_uk` | 100.0% | 86.1% | UK retail | none |
| `williamhill` | 100.0% | 93.8% | UK retail | none |
| `skybet` | 99.7% | 82.6% | UK retail | none |
| `livescorebet` | 94.1% | 87.3% | neither | none |
| `virginbet` | 94.1% | 87.4% | neither | none |
| `888sport` | 61.4% | 62.1% | UK retail | `sport888` |
| `betfred` | 15.7% | 11.8% | UK retail | `betfred_uk` |
| `pinnacle` | 5.2% | 0.0% | neither | none |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 99.7% | 0 | 0 | 123 | 302/306 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 64 | 305/306 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 98.9% | 28,009 | 1,476 | 0 | 274/306 | 97.2% |

Fixtures first stored less than 174 h before kick-off: 29, first stored at leads (h: fixtures) 31: 1, 94: 1, 127: 1, 129: 1, 147: 2, 148: 1, 149: 2, 151: 3, 153: 1, 159: 1, 168: 3, 169: 1, 170: 1, 171: 7, 173: 3.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min, counted and aged only: this season is sealed ([ADR-0021](../docs/adr/0021-sealed-holdout-and-one-shot-gate.md)), so no price-derived statistic is reported. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 305/306 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T18:40:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:40:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2025-10-20T16:31:34Z, 2026-01-17T15:01:03Z, 2026-01-17T19:31:03Z, 2026-04-03T18:01:01Z).

### Calls, 2025-26

Planned 8,009; stored 8,007; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 8,522, × 10 units = 85,220 units. `1x2` snapshot times matching no planned call (gap returns, probes): 515. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

