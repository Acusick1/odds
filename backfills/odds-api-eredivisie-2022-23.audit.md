## 2022-23

### Games, 2022-23

246 FINAL games; 245 with a stored `1x2` snapshot at or before kick-off; 1 without.

| Game | Kick-off |
|---|---|
| Groningen v NEC Nijmegen | 2023-04-25T13:00:00Z |

Listings in stored responses that attached to no event: 5.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| RKC Waalwijk | Go Ahead Eagles | 2023-01-21T20:00:00Z | 224 |
| Go Ahead Eagles | RKC Waalwijk | 2023-03-10T19:00:00Z | 216 |
| Go Ahead Eagles | RKC Waalwijk | 2023-03-10T19:45:00Z | 1 |
| Groningen | NEC Nijmegen | 2023-04-22T18:00:00Z | 365 |
| Groningen | NEC Nijmegen | 2023-04-22T18:00:49Z | 9 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 36 | 23 |
| none | before KO | 6 | 6 |

### Bookmakers, 2022-23

Share of the 246 games with the book in any snapshot at or before kick-off, and of the 66,362 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 99.6% | 98.1% | UK retail | `sport888` |
| `betfair_exchange` | 99.6% | 68.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 99.6% | 79.6% | UK retail | none |
| `boylesports` | 99.6% | 45.5% | UK retail | none |
| `casumo` | 99.6% | 96.4% | neither | none |
| `leovegas` | 99.6% | 97.0% | neither | none |
| `livescorebet` | 99.6% | 79.0% | neither | none |
| `mrgreen` | 99.6% | 96.4% | neither | none |
| `virginbet` | 99.6% | 79.0% | neither | none |
| `williamhill` | 99.6% | 81.8% | UK retail | none |
| `coral` | 98.4% | 70.3% | UK retail | none |
| `skybet` | 95.1% | 56.2% | UK retail | none |
| `unibet_uk` | 87.4% | 77.1% | UK retail | none |
| `betvictor` | 67.1% | 39.1% | UK retail | none |
| `betfair_sportsbook` | 54.1% | 31.3% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 26.8% | 21.7% | neither | none |
| `betclic` | 16.3% | 18.6% | neither | none |
| `unibet` | 15.9% | 19.0% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 29,520 | 99.6% | 120 | 0 | 0 | 245/246 | 99.6% |
| KO−121m..KO−1440m, max age 60m | 324,720 | 99.6% | 1,320 | 0 | 2 | 244/246 | 99.6% |

Games first stored less than 25 h before kick-off: 18, first stored at leads (h: games) 24: 18.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 245/246 | 99.6% | 99.6% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 245/246 | 99.6% | 99.6% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2023-04-24T12:55:38Z | 2023-04-23T20:10:39Z | 2023-04-25T13:45:39Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2023-05-11T23:57:33Z, 2023-05-12T00:57:50Z).

### Calls, 2022-23

Planned 5,883; stored 5,836; covered by a recorded gap 47; missing 0. Distinct stored historical-odds snapshot times, any market: 6,129, × 10 units = 61,290 units. `1x2` snapshot times matching no planned call (gap returns, probes): 292. Planned calls that serve only games not yet stored at that time (not listed): 47.

