## 2024-25

### Fixtures, 2024-25

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Salernitana | Pisa | 2024-09-15T13:00:00Z | 178 |
| Cosenza | Salernitana | 2024-11-02T16:15:00Z | 62 |
| Pisa | Mantova | 2025-03-15T16:15:00Z | 136 |
| Südtirol | Bari | 2025-04-21T10:30:00Z | 11 |
| Brescia | Reggiana | 2025-04-21T13:00:00Z | 11 |
| Cittadella | Salernitana | 2025-04-21T13:00:00Z | 11 |
| Juve Stabia | Sampdoria | 2025-04-21T13:00:00Z | 11 |
| Mantova | US Catanzaro 1929 | 2025-04-21T13:00:00Z | 11 |
| Palermo | Carrarese | 2025-04-21T13:00:00Z | 11 |
| Sassuolo | Frosinone | 2025-04-21T13:00:00Z | 11 |
| Spezia | Cosenza | 2025-04-21T13:00:00Z | 11 |
| Modena | Cesena FC | 2025-04-21T15:30:00Z | 11 |
| Pisa | Cremonese | 2025-04-21T18:30:00Z | 11 |
| Südtirol | Juve Stabia | 2025-04-26T13:00:00Z | 142 |
| US Catanzaro 1929 | Palermo | 2025-04-26T15:15:00Z | 142 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 8 | 8 |
| none | after KO | 19 | 19 |
| none | before KO | 99 | 43 |

### Bookmakers, 2024-25

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 56,957 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 71.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 73.9% | UK retail | `betfair_sb_uk` |
| `casumo` | 100.0% | 81.2% | neither | none |
| `grosvenor` | 100.0% | 81.2% | neither | none |
| `leovegas` | 100.0% | 81.2% | neither | none |
| `paddypower` | 100.0% | 98.6% | UK retail | none |
| `unibet_uk` | 100.0% | 81.2% | UK retail | none |
| `williamhill` | 100.0% | 78.8% | UK retail | none |
| `betvictor` | 99.7% | 88.3% | UK retail | none |
| `betway` | 99.7% | 95.1% | UK retail | none |
| `boylesports` | 99.7% | 75.3% | UK retail | none |
| `matchbook` | 96.6% | 66.3% | exchange | none |
| `skybet` | 89.7% | 82.6% | UK retail | none |
| `coral` | 88.4% | 83.9% | UK retail | none |
| `livescorebet` | 86.8% | 71.9% | neither | none |
| `virginbet` | 86.8% | 71.9% | neither | none |
| `ladbrokes` | 86.6% | 82.1% | UK retail | `ladbrokes_uk` |
| `888sport` | 78.2% | 70.1% | UK retail | `sport888` |
| `smarkets` | 68.4% | 70.5% | exchange | none |
| `mrgreen` | 31.6% | 22.1% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 99.8% | 96 | 0 | 0 | 379/380 | 99.8% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 99.7% | 1,320 | 0 | 0 | 379/380 | 99.5% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 80.9% | 627,444 | 0 | 10 | 65/380 | 30.9% |

Fixtures first stored less than 174 h before kick-off: 320, first stored at leads (h: fixtures) 0: 1, 25: 1, 30: 4, 54: 3, 62: 1, 66: 2, 69: 2, 71: 4, 72: 9, 74: 3, 78: 7, 85: 4, 87: 2, 88: 1, 90: 15, 91: 1, 93: 1, 95: 3, 111: 2, 115: 2, 117: 2, 118: 2, 119: 1, 120: 5, 121: 1, 124: 1, 125: 12, 132: 1, 133: 1, 136: 14, 137: 1, 138: 10, 139: 1, 140: 2, 141: 4, 142: 6, 143: 12, 144: 37, 145: 4, 146: 6, 147: 2, 148: 2, 149: 8, 151: 2, 153: 1, 155: 1, 160: 6, 161: 1, 162: 12, 163: 2, 164: 9, 165: 9, 166: 4, 167: 22, 168: 38, 170: 3, 171: 6, 173: 1.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 380/380 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 380/380 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-08-15T18:26:25Z).

### Calls, 2024-25

Planned 6,523; stored 6,522; covered by a recorded gap 0; missing 1. Distinct stored snapshot times, any market: 6,522, × 10 units = 65,220 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 1.

Missing calls: 2025-04-18T10:25:38Z

## 2025-26

### Fixtures, 2025-26

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 2.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Juve Stabia | Bari | 2025-10-29T19:30:00Z | 307 |
| US Catanzaro 1929 | Modena | 2026-03-17T19:00:00Z | 276 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 29 | 13 |
| h2h | before KO | 35 | 24 |
| none | after KO | 8 | 8 |
| none | before KO | 63 | 31 |

### Bookmakers, 2025-26

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 88,348 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 68.4% | UK retail | `sport888` |
| `boylesports` | 100.0% | 67.0% | UK retail | none |
| `matchbook` | 100.0% | 50.7% | exchange | none |
| `paddypower` | 100.0% | 85.1% | UK retail | none |
| `smarkets` | 100.0% | 84.0% | exchange | none |
| `unibet_uk` | 100.0% | 80.9% | UK retail | none |
| `williamhill` | 100.0% | 68.3% | UK retail | none |
| `betvictor` | 99.7% | 45.5% | UK retail | none |
| `betway` | 99.7% | 80.6% | UK retail | none |
| `casumo` | 99.7% | 93.6% | neither | none |
| `grosvenor` | 99.7% | 93.6% | neither | none |
| `leovegas` | 99.7% | 93.6% | neither | none |
| `coral` | 99.5% | 81.6% | UK retail | none |
| `skybet` | 99.2% | 79.2% | UK retail | none |
| `betfair_exchange` | 97.4% | 49.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `livescorebet` | 97.1% | 91.9% | neither | none |
| `virginbet` | 97.1% | 91.9% | neither | none |
| `ladbrokes` | 96.1% | 78.6% | UK retail | `ladbrokes_uk` |
| `betfair_sportsbook` | 92.9% | 48.4% | UK retail | `betfair_sb_uk` |
| `betfred` | 10.8% | 6.4% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 100.0% | 0 | 0 | 1 | 379/380 | 97.0% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 99.9% | 0 | 500 | 10 | 360/380 | 96.5% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 96.8% | 105,358 | 540 | 0 | 76/380 | 36.2% |

Fixtures first stored less than 174 h before kick-off: 321, first stored at leads (h: fixtures) 100: 1, 108: 1, 120: 1, 122: 3, 124: 1, 125: 1, 131: 1, 133: 1, 134: 3, 136: 4, 140: 2, 141: 1, 143: 5, 144: 7, 145: 3, 146: 1, 147: 2, 148: 1, 149: 1, 150: 1, 155: 1, 160: 1, 162: 22, 163: 22, 164: 18, 165: 18, 166: 8, 167: 33, 168: 149, 169: 2, 170: 3, 172: 2, 173: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 369/380 | 97.1% | 97.1% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 369/380 | 97.1% | 97.1% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2025-08-15T18:25:38Z | 2025-06-22T21:00:37Z | 2025-08-16T20:45:38Z |
| 2025-10-20T17:25:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:55:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2025-10-20T16:31:34Z, 2026-01-17T15:01:03Z, 2026-05-08T04:26:09Z).

### Calls, 2025-26

Planned 7,619; stored 7,612; covered by a recorded gap 7; missing 0. Distinct stored snapshot times, any market: 7,614, × 10 units = 76,140 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 5.

