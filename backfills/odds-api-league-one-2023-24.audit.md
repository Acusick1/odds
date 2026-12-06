## 2023-24

### Games, 2023-24

552 FINAL games; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 28.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Fleetwood Town | Blackpool | 2023-09-09T14:00:00Z | 12 |
| Lincoln City | Oxford United | 2023-09-09T14:00:00Z | 12 |
| Port Vale | Burton Albion | 2023-09-09T14:00:00Z | 12 |
| Wigan Athletic | Charlton Athletic | 2023-09-09T14:00:00Z | 12 |
| Wycombe Wanderers | Cambridge United | 2023-09-09T14:00:00Z | 12 |
| Leyton Orient | Lincoln City | 2023-10-03T18:45:00Z | 69 |
| Port Vale | Fleetwood Town | 2023-10-14T14:00:00Z | 92 |
| Reading | Oxford United | 2023-10-14T14:00:00Z | 75 |
| Barnsley | Carlisle United | 2023-11-18T15:00:00Z | 9 |
| Bristol Rovers | Fleetwood Town | 2023-11-18T15:00:00Z | 2 |
| Exeter City | Peterborough United | 2023-11-18T15:00:00Z | 3 |
| Port Vale | Leyton Orient | 2023-11-18T15:00:00Z | 3 |
| Wigan Athletic | Wycombe Wanderers | 2023-11-18T15:00:00Z | 3 |
| Stevenage | Cambridge United | 2023-12-29T19:45:00Z | 142 |
| Bristol Rovers | Cambridge United | 2024-01-06T15:00:00Z | 11 |
| Leyton Orient | Blackpool | 2024-01-06T15:00:00Z | 11 |
| Lincoln City | Shrewsbury Town | 2024-01-06T15:00:00Z | 11 |
| Stevenage | Reading | 2024-01-06T15:00:00Z | 11 |
| Bolton | Cheltenham | 2024-01-13T15:00:00Z | 183 |
| Reading | Port Vale | 2024-01-13T15:00:00Z | 183 |
| Cheltenham | Carlisle United | 2024-01-20T15:00:00Z | 132 |
| Oxford United | Northampton Town | 2024-01-20T15:00:00Z | 147 |
| Port Vale | Wycombe Wanderers | 2024-01-20T15:00:00Z | 130 |
| Stevenage | Barnsley | 2024-01-20T15:00:00Z | 173 |
| Burton Albion | Cheltenham | 2024-02-06T19:45:00Z | 60 |
| Cambridge United | Bolton | 2024-02-06T19:45:00Z | 61 |
| Burton Albion | Carlisle United | 2024-02-13T19:45:00Z | 59 |
| Peterborough United | Port Vale | 2024-02-13T19:45:00Z | 52 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 2 | 2 |
| h2h | before KO | 1 | 1 |
| none | after KO | 1 | 1 |
| none | before KO | 14 | 14 |

### Bookmakers, 2023-24

Share of the 552 games with the book in any snapshot at or before kick-off, and of the 67,183 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.9% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 76.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 95.0% | UK retail | none |
| `betway` | 100.0% | 93.5% | UK retail | none |
| `boylesports` | 100.0% | 71.9% | UK retail | none |
| `casumo` | 100.0% | 85.0% | neither | none |
| `ladbrokes` | 100.0% | 79.8% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 85.0% | neither | none |
| `livescorebet` | 100.0% | 66.6% | neither | none |
| `matchbook` | 100.0% | 50.5% | exchange | none |
| `mrgreen` | 100.0% | 85.0% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 82.9% | UK retail | none |
| `unibet_uk` | 100.0% | 85.0% | UK retail | none |
| `virginbet` | 100.0% | 66.5% | neither | none |
| `williamhill` | 100.0% | 82.7% | UK retail | none |
| `coral` | 93.5% | 68.4% | UK retail | none |
| `grosvenor` | 74.6% | 66.9% | neither | none |
| `betfair_sportsbook` | 8.9% | 7.7% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 4,769,280 | 83.2% | 801,672 | 280 | 0 | 165/552 | 55.4% |

Games first stored less than 174 h before kick-off: 442, first stored at leads (h: games) 71: 24, 77: 18, 78: 19, 79: 9, 80: 6, 81: 11, 82: 1, 83: 2, 91: 1, 92: 2, 95: 1, 99: 1, 101: 1, 102: 13, 115: 12, 119: 3, 126: 1, 138: 19, 142: 3, 143: 12, 144: 33, 148: 1, 149: 1, 150: 4, 154: 1, 156: 2, 159: 1, 160: 9, 161: 1, 162: 173, 166: 1, 167: 1, 168: 21, 169: 5, 170: 7, 171: 20, 172: 2.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 552/552 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2023-10-12T18:55:38Z | 2023-10-12T17:45:42Z | 2023-10-12T19:55:41Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 4,421; stored 4,420; covered by a recorded gap 1; missing 0. Distinct stored historical-odds snapshot times, any market: 4,421, × 10 units = 44,210 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

