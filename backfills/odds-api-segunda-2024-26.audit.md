## 2024-25

### Fixtures, 2024-25

462 FINAL fixtures; 462 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 16.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Almería | Córdoba | 2024-11-03T15:15:00Z | 227 |
| CD Castellón | Racing de Ferrol | 2024-11-03T17:30:00Z | 157 |
| CD Eldense | SD Huesca | 2024-11-03T20:00:00Z | 203 |
| Levante | Málaga | 2024-11-04T19:30:00Z | 180 |
| Tenerife | Levante | 2024-11-10T17:30:00Z | 244 |
| Tenerife | Deportivo La Coruña | 2024-12-15T20:00:00Z | 308 |
| Granada CF | Burgos CF | 2025-01-11T15:15:00Z | 7 |
| SD Huesca | CD Mirandés | 2025-01-11T17:30:00Z | 8 |
| Racing de Ferrol | Burgos CF | 2025-01-26T17:30:00Z | 260 |
| Almería | Racing de Ferrol | 2025-04-28T18:30:00Z | 274 |
| Tenerife | Oviedo | 2025-05-25T00:00:00Z | 37 |
| Albacete | Racing de Ferrol | 2025-05-25T18:00:00Z | 13 |
| Racing de Ferrol | Sporting Gijón | 2025-06-01T14:15:00Z | 4 |
| SD Huesca | CD Eldense | 2025-06-01T14:15:00Z | 37 |
| CD Castellón | Zaragoza | 2025-06-01T16:30:00Z | 2 |
| Racing de Ferrol | Sporting Gijón | 2025-06-01T16:30:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 24 | 24 |
| none | after KO | 38 | 29 |
| none | before KO | 85 | 40 |

### Bookmakers, 2024-25

Share of the 462 fixtures with the book in any snapshot at or before kick-off, and of the 112,555 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 81.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 95.3% | UK retail | none |
| `boylesports` | 100.0% | 76.7% | UK retail | none |
| `casumo` | 100.0% | 80.4% | neither | none |
| `grosvenor` | 100.0% | 80.5% | neither | none |
| `leovegas` | 100.0% | 80.5% | neither | none |
| `matchbook` | 100.0% | 61.2% | exchange | none |
| `paddypower` | 100.0% | 99.3% | UK retail | none |
| `unibet_uk` | 100.0% | 80.4% | UK retail | none |
| `williamhill` | 100.0% | 80.8% | UK retail | none |
| `betfair_sportsbook` | 99.8% | 60.5% | UK retail | `betfair_sb_uk` |
| `coral` | 99.8% | 85.6% | UK retail | none |
| `ladbrokes` | 99.8% | 85.6% | UK retail | `ladbrokes_uk` |
| `skybet` | 99.8% | 88.9% | UK retail | none |
| `betvictor` | 98.1% | 84.3% | UK retail | none |
| `livescorebet` | 88.1% | 71.4% | neither | none |
| `virginbet` | 88.1% | 71.4% | neither | none |
| `smarkets` | 69.9% | 67.4% | exchange | none |
| `888sport` | 52.2% | 50.4% | UK retail | `sport888` |
| `mrgreen` | 30.1% | 20.3% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 55,440 | 100.0% | 0 | 0 | 1 | 461/462 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 609,840 | 99.8% | 1,256 | 0 | 1 | 460/462 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 3,991,680 | 84.2% | 625,573 | 275 | 6,480 | 68/462 | 64.6% |

Fixtures first stored less than 174 h before kick-off: 418, first stored at leads (h: fixtures) 3: 1, 52: 1, 59: 1, 69: 2, 71: 2, 72: 1, 73: 2, 74: 3, 76: 1, 77: 2, 78: 1, 79: 2, 80: 1, 91: 2, 93: 2, 95: 1, 97: 2, 98: 2, 99: 1, 102: 2, 103: 2, 106: 1, 108: 1, 110: 4, 114: 1, 115: 1, 116: 1, 118: 1, 119: 4, 120: 12, 121: 6, 122: 6, 123: 7, 124: 9, 125: 7, 126: 5, 127: 5, 129: 3, 130: 1, 133: 3, 134: 1, 136: 5, 138: 5, 139: 3, 140: 5, 141: 12, 142: 8, 143: 13, 144: 13, 145: 19, 146: 25, 147: 10, 148: 14, 149: 3, 150: 3, 151: 6, 153: 2, 154: 3, 155: 1, 160: 7, 162: 18, 163: 4, 164: 5, 165: 26, 166: 10, 167: 44, 168: 23, 171: 1, 172: 4, 173: 9, 174: 4.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 462/462 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 462/462 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2024-11-18T01:55:38Z | 2024-11-17T22:10:38Z | 2024-11-18T06:15:38Z |
| 2025-04-15T18:25:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2024-08-15T18:26:25Z, 2025-02-03T15:56:33Z).

### Calls, 2024-25

Planned 12,153; stored 12,151; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 12,153, × 10 units = 121,530 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 1.

## 2025-26

### Fixtures, 2025-26

462 FINAL fixtures; 462 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Real Sociedad B | SD Huesca | 2025-10-18T19:00:00Z | 288 |
| AD Ceuta FC | Almería | 2025-11-09T15:15:00Z | 374 |
| Deportivo La Coruña | Real Sociedad B | 2025-12-14T13:00:00Z | 176 |
| Andorra CF | Cultural Leonesa | 2026-01-10T15:15:00Z | 292 |
| Cádiz CF | Almería | 2026-02-07T20:00:00Z | 310 |
| AD Ceuta FC | Córdoba | 2026-02-08T15:15:00Z | 310 |
| Almería | Andorra CF | 2026-02-15T18:00:00Z | 12 |
| Burgos CF | Cádiz CF | 2026-02-15T18:00:00Z | 13 |
| Sporting Gijón | Leganés | 2026-03-01T15:15:00Z | 352 |
| Sporting Gijón | Leganés | 2026-03-01T15:16:00Z | 10 |
| Albacete | Real Sociedad B | 2026-05-24T16:30:00Z | 64 |
| Andorra CF | AD Ceuta FC | 2026-05-24T16:30:00Z | 64 |
| Córdoba | SD Huesca | 2026-05-31T16:30:00Z | 2 |
| Leganés | CD Mirandés | 2026-05-31T16:30:00Z | 2 |
| Real Sociedad B | Cultural Leonesa | 2026-05-31T16:30:00Z | 3 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 36 | 17 |
| h2h | before KO | 94 | 56 |
| none | after KO | 21 | 13 |
| none | before KO | 7 | 7 |

### Bookmakers, 2025-26

Share of the 462 fixtures with the book in any snapshot at or before kick-off, and of the 138,129 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_sportsbook` | 100.0% | 54.2% | UK retail | `betfair_sb_uk` |
| `paddypower` | 100.0% | 85.7% | UK retail | none |
| `smarkets` | 100.0% | 92.1% | exchange | none |
| `betfair_exchange` | 99.8% | 70.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `boylesports` | 99.6% | 71.7% | UK retail | none |
| `coral` | 99.6% | 74.7% | UK retail | none |
| `ladbrokes` | 99.6% | 74.7% | UK retail | `ladbrokes_uk` |
| `matchbook` | 99.6% | 52.3% | exchange | none |
| `betway` | 99.4% | 79.5% | UK retail | none |
| `casumo` | 99.4% | 95.8% | neither | none |
| `grosvenor` | 99.4% | 95.8% | neither | none |
| `leovegas` | 99.4% | 95.8% | neither | none |
| `williamhill` | 99.4% | 74.3% | UK retail | none |
| `skybet` | 99.1% | 82.6% | UK retail | none |
| `livescorebet` | 94.6% | 92.7% | neither | none |
| `virginbet` | 94.6% | 92.7% | neither | none |
| `betvictor` | 94.4% | 56.6% | UK retail | none |
| `unibet_uk` | 26.0% | 21.3% | UK retail | none |
| `betfred` | 16.9% | 11.5% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 55,440 | 99.4% | 0 | 4 | 352 | 457/462 | 99.0% |
| KO−121m..KO−1440m, max age 60m | 609,840 | 99.5% | 1,503 | 25 | 1,625 | 453/462 | 98.2% |
| KO−1441m..KO−10080m, max age 360m | 3,991,680 | 96.6% | 132,543 | 44 | 3,554 | 61/462 | 72.9% |

Fixtures first stored less than 174 h before kick-off: 422, first stored at leads (h: fixtures) 2: 1, 22: 1, 23: 1, 54: 1, 97: 1, 101: 3, 103: 1, 123: 2, 124: 2, 125: 2, 126: 1, 127: 1, 138: 1, 139: 2, 140: 2, 141: 3, 144: 1, 145: 1, 146: 3, 147: 5, 148: 1, 149: 6, 150: 1, 152: 1, 153: 2, 157: 1, 158: 1, 160: 1, 162: 19, 163: 2, 165: 3, 166: 7, 167: 89, 168: 235, 169: 1, 170: 2, 171: 1, 172: 6, 173: 5, 174: 3.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 459/462 | 99.1% | 99.1% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 459/462 | 99.1% | 99.1% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T06:55:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T16:35:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:10:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2025-10-20T16:31:34Z, 2026-01-17T15:01:03Z, 2026-01-17T19:31:03Z, 2026-05-08T04:26:09Z).

### Calls, 2025-26

Planned 12,596; stored 12,568; covered by a recorded gap 28; missing 0. Distinct stored snapshot times, any market: 12,570, × 10 units = 125,700 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

