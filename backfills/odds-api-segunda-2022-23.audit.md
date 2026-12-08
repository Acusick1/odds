## 2022-23

### Games, 2022-23

401 FINAL games; 401 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 12.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Las Palmas | Granada CF | 2022-09-25T19:00:00Z | 186 |
| Leganés | Andorra CF | 2023-05-20T16:30:00Z | 122 |
| Oviedo | Real Racing Club de Santander | 2023-05-20T16:30:00Z | 122 |
| Tenerife | Burgos CF | 2023-05-20T16:30:00Z | 143 |
| UD Ibiza | Zaragoza | 2023-05-20T16:30:00Z | 131 |
| Albacete | CD Mirandés | 2023-05-27T19:00:00Z | 11 |
| Burgos CF | Lugo | 2023-05-27T19:00:00Z | 11 |
| Málaga | UD Ibiza | 2023-05-27T19:00:00Z | 11 |
| Sporting Gijón | SD Ponferradina | 2023-05-27T19:00:00Z | 11 |
| Zaragoza | Tenerife | 2023-05-27T19:00:00Z | 11 |
| SD Eibar | Alavés | 2023-06-03T16:30:00Z | 18 |
| Albacete | Levante | 2023-06-03T19:00:00Z | 18 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 35 | 35 |
| none | after KO | 4 | 4 |
| none | before KO | 15 | 15 |

### Bookmakers, 2022-23

Share of the 401 games with the book in any snapshot at or before kick-off, and of the 106,689 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 83.3% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 87.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 70.4% | neither | none |
| `leovegas` | 100.0% | 70.3% | neither | none |
| `livescorebet` | 100.0% | 85.4% | neither | none |
| `mrgreen` | 100.0% | 70.4% | neither | none |
| `paddypower` | 100.0% | 99.0% | UK retail | none |
| `virginbet` | 100.0% | 85.4% | neither | none |
| `williamhill` | 100.0% | 97.7% | UK retail | none |
| `ladbrokes` | 99.8% | 81.1% | UK retail | `ladbrokes_uk` |
| `coral` | 97.5% | 79.2% | UK retail | none |
| `matchbook` | 96.5% | 55.9% | exchange | none |
| `skybet` | 96.5% | 85.4% | UK retail | none |
| `betway` | 86.0% | 69.2% | UK retail | none |
| `unibet_uk` | 85.3% | 60.6% | UK retail | none |
| `betvictor` | 73.6% | 60.6% | UK retail | none |
| `betfair_sportsbook` | 46.6% | 37.9% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 25.9% | 20.5% | neither | none |
| `betclic` | 18.5% | 16.0% | neither | none |
| `unibet` | 15.0% | 9.6% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 48,120 | 100.0% | 0 | 0 | 0 | 401/401 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 529,320 | 100.0% | 0 | 0 | 2 | 400/401 | 99.3% |
| KO−1441m..KO−2520m, max age 360m | 433,080 | 100.0% | 26 | 0 | 0 | 400/401 | 99.2% |

Games first stored less than 48 h before kick-off: 5, first stored at leads (h: games) 42: 3, 44: 1, 47: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 401/401 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 401/401 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2023-05-11T23:57:33Z, 2023-05-12T00:57:50Z).

### Calls, 2022-23

Planned 10,415; stored 10,415; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 10,546, × 10 units = 105,460 units. `1x2` snapshot times matching no planned call (gap returns, probes): 131. Planned calls that serve only games not yet stored at that time (not listed): 0.

