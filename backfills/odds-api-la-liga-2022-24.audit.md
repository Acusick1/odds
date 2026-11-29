## 2022-23

### Fixtures, 2022-23

119 FINAL fixtures; 119 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 1.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Real Madrid | Rayo Vallecano | 2023-05-25T20:00:00Z | 387 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 3 | 3 |
| none | before KO | 2 | 2 |

### Bookmakers, 2022-23

Share of the 119 fixtures with the book in any snapshot at or before kick-off, and of the 58,924 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 93.8% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 91.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 54.8% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 91.4% | UK retail | none |
| `boylesports` | 100.0% | 34.9% | UK retail | none |
| `casumo` | 100.0% | 67.6% | neither | none |
| `coral` | 100.0% | 54.0% | UK retail | none |
| `ladbrokes` | 100.0% | 54.8% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 76.1% | neither | none |
| `livescorebet` | 100.0% | 97.2% | neither | none |
| `matchbook` | 100.0% | 62.6% | exchange | none |
| `mrgreen` | 100.0% | 67.6% | neither | none |
| `paddypower` | 100.0% | 100.0% | UK retail | none |
| `skybet` | 100.0% | 87.7% | UK retail | none |
| `unibet_uk` | 100.0% | 67.6% | UK retail | none |
| `virginbet` | 100.0% | 97.2% | neither | none |
| `williamhill` | 100.0% | 83.0% | UK retail | none |
| `betvictor` | 89.9% | 81.6% | UK retail | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,280 | 100.0% | 0 | 0 | 0 | 119/119 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 157,080 | 100.0% | 0 | 0 | 2 | 118/119 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,028,160 | 96.1% | 36,446 | 50 | 3,600 | 98/119 | 95.8% |

Fixtures first stored less than 174 h before kick-off: 24, first stored at leads (h: fixtures) 82: 1, 99: 1, 121: 1, 123: 6, 127: 1, 128: 1, 162: 5, 164: 5, 168: 1, 170: 1, 173: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 119/119 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 119/119 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2023-05-28T22:55:38Z | 2023-05-28T22:50:38Z | 2023-05-29T06:05:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2023-05-11T23:57:33Z, 2023-05-12T00:57:50Z).

### Calls, 2022-23

Planned 3,030; stored 3,028; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 3,029, × 10 units = 30,290 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2023-24

### Fixtures, 2023-24

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 32.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Las Palmas | Mallorca | 2023-08-13T19:00:00Z | 6 |
| Mallorca | Villarreal | 2023-08-20T15:30:00Z | 46 |
| Cádiz CF | Almería | 2023-08-27T17:00:00Z | 1 |
| Rayo Vallecano | Atlético Madrid | 2023-08-27T19:00:00Z | 290 |
| Girona | Las Palmas | 2023-09-02T12:00:00Z | 66 |
| Real Sociedad | Granada CF | 2023-09-03T12:00:00Z | 72 |
| Atlético Madrid | Sevilla | 2023-09-03T16:30:00Z | 707 |
| Real Madrid | Real Sociedad | 2023-09-16T14:15:00Z | 176 |
| Valencia | Atlético Madrid | 2023-09-17T19:00:00Z | 341 |
| Real Betis | Valencia | 2023-10-01T16:30:00Z | 154 |
| Mallorca | Cádiz CF | 2023-11-12T13:00:00Z | 507 |
| Granada CF | Athletic Bilbao | 2023-12-10T15:15:00Z | 736 |
| Granada CF | Athletic Bilbao | 2023-12-10T15:15:32Z | 17 |
| Cádiz CF | Real Sociedad | 2023-12-20T19:00:00Z | 8 |
| Granada CF | Atlético Madrid | 2024-01-20T15:15:00Z | 199 |
| Villarreal | Mallorca | 2024-01-22T20:00:00Z | 18 |
| Sevilla | CA Osasuna | 2024-01-27T15:15:00Z | 300 |
| Atlético Madrid | Valencia | 2024-01-28T15:15:00Z | 68 |
| Las Palmas | Real Madrid | 2024-01-28T17:30:00Z | 306 |
| Cádiz CF | Athletic Bilbao | 2024-01-28T20:00:00Z | 68 |
| Barcelona | CA Osasuna | 2024-01-30T20:00:00Z | 270 |
| CA Osasuna | Celta Vigo | 2024-02-03T15:15:00Z | 115 |
| Granada CF | Las Palmas | 2024-02-04T15:15:00Z | 111 |
| Cádiz CF | Real Betis | 2024-02-11T19:00:00Z | 166 |
| Granada CF | Valencia | 2024-02-24T13:00:00Z | 406 |
| Almería | Getafe | 2024-04-26T19:00:00Z | 181 |
| Barcelona | Valencia | 2024-04-27T12:00:00Z | 407 |
| Alavés | Celta Vigo | 2024-04-27T14:15:00Z | 123 |
| Atlético Madrid | Athletic Bilbao | 2024-04-27T16:30:00Z | 121 |
| Real Sociedad | Real Madrid | 2024-04-27T19:00:00Z | 163 |
| Las Palmas | Girona | 2024-04-29T19:00:00Z | 257 |
| Alavés | Getafe | 2024-05-19T17:00:00Z | 88 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 7 | 7 |
| none | after KO | 4 | 4 |
| none | before KO | 10 | 10 |

### Bookmakers, 2023-24

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 205,526 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `casumo` | 100.0% | 85.4% | neither | none |
| `mrgreen` | 100.0% | 85.4% | neither | none |
| `unibet_uk` | 100.0% | 85.4% | UK retail | none |
| `betfair_exchange` | 99.7% | 93.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 99.7% | 90.3% | UK retail | none |
| `betway` | 99.7% | 96.9% | UK retail | none |
| `boylesports` | 99.7% | 74.2% | UK retail | none |
| `livescorebet` | 99.7% | 92.8% | neither | none |
| `paddypower` | 99.7% | 99.6% | UK retail | none |
| `virginbet` | 99.7% | 92.8% | neither | none |
| `williamhill` | 99.7% | 93.5% | UK retail | none |
| `coral` | 98.7% | 71.9% | UK retail | none |
| `ladbrokes` | 98.7% | 71.7% | UK retail | `ladbrokes_uk` |
| `leovegas` | 97.4% | 81.0% | neither | none |
| `matchbook` | 89.7% | 47.7% | exchange | none |
| `skybet` | 89.7% | 83.4% | UK retail | none |
| `888sport` | 89.5% | 88.6% | UK retail | `sport888` |
| `grosvenor` | 76.6% | 66.7% | neither | none |
| `betfair_sportsbook` | 25.0% | 16.1% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 99.6% | 116 | 5 | 41 | 377/380 | 99.6% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 99.7% | 1,320 | 5 | 40 | 378/380 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 99.0% | 33,201 | 0 | 0 | 358/380 | 98.9% |

Fixtures first stored less than 174 h before kick-off: 24, first stored at leads (h: fixtures) 0: 1, 101: 1, 116: 1, 126: 1, 127: 1, 133: 1, 135: 1, 138: 1, 140: 1, 151: 1, 157: 1, 159: 2, 164: 9, 168: 1, 171: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 379/380 | 99.5% | 99.5% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 379/380 | 99.5% | 99.5% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2024-02-25T19:15:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 11,776; stored 11,767; covered by a recorded gap 9; missing 0. Distinct stored snapshot times, any market: 11,767, × 10 units = 117,670 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

