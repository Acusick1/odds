## 2022-23

### Games, 2022-23

228 FINAL games; 228 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Anderlecht | Union Saint-Gilloise | 2023-01-06T15:15:00Z | 28 |
| Cercle Brugge KSV | Westerlo | 2023-01-06T15:15:00Z | 28 |
| Eupen | Charleroi | 2023-01-06T15:15:00Z | 28 |
| Genk | Club Brugge | 2023-01-06T15:15:00Z | 28 |
| Leuven | KV Kortrijk | 2023-01-06T15:15:00Z | 28 |
| Oostende | Seraing United | 2023-01-06T15:15:00Z | 28 |
| Royal Antwerp | Gent | 2023-01-06T15:15:00Z | 28 |
| Standard Liege | Sint Truiden | 2023-01-06T15:15:00Z | 28 |
| SV Zulte-Waregem | KV Mechelen | 2023-01-06T15:15:00Z | 28 |
| Eupen | Sint Truiden | 2023-01-13T19:45:00Z | 77 |
| Westerlo | Leuven | 2023-01-14T17:15:00Z | 13 |
| Eupen | Genk | 2023-01-20T19:45:00Z | 216 |
| Eupen | Westerlo | 2023-02-03T15:15:00Z | 37 |
| Seraing United | Leuven | 2023-02-03T15:15:00Z | 38 |
| Seraing United | Westerlo | 2023-04-23T16:30:00Z | 2 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 6 | 6 |
| none | after KO | 6 | 5 |
| none | before KO | 3 | 3 |

### Bookmakers, 2022-23

Share of the 228 games with the book in any snapshot at or before kick-off, and of the 87,116 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 63.6% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 59.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 99.1% | neither | none |
| `coral` | 100.0% | 72.1% | UK retail | none |
| `ladbrokes` | 100.0% | 72.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 99.1% | neither | none |
| `livescorebet` | 100.0% | 70.7% | neither | none |
| `matchbook` | 100.0% | 36.6% | exchange | none |
| `mrgreen` | 100.0% | 99.1% | neither | none |
| `paddypower` | 100.0% | 61.0% | UK retail | none |
| `virginbet` | 100.0% | 70.7% | neither | none |
| `betvictor` | 89.0% | 51.2% | UK retail | none |
| `williamhill` | 89.0% | 62.7% | UK retail | none |
| `betway` | 88.6% | 64.6% | UK retail | none |
| `unibet_uk` | 86.8% | 82.2% | UK retail | none |
| `betfair_sportsbook` | 43.9% | 22.7% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 32.9% | 26.7% | neither | none |
| `betclic` | 28.9% | 21.8% | neither | none |
| `unibet` | 17.1% | 16.8% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 27,360 | 100.0% | 0 | 0 | 0 | 228/228 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 300,960 | 100.0% | 0 | 0 | 0 | 228/228 | 100.0% |
| KO−1441m..KO−6840m, max age 360m | 1,231,200 | 99.9% | 941 | 0 | 0 | 227/228 | 99.2% |

Games first stored less than 120 h before kick-off: 8, first stored at leads (h: games) 98: 1, 114: 2, 116: 2, 118: 1, 120: 2.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 228/228 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 228/228 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 6,358; stored 6,358; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 6,642, × 10 units = 66,420 units. `1x2` snapshot times matching no planned call (gap returns, probes): 284. Planned calls that serve only games not yet stored at that time (not listed): 0.

