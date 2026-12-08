## 2022-23

### Games, 2022-23

187 FINAL games; 187 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 4.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Hibernian | Rangers | 2022-12-15T20:00:00Z | 1 |
| Livingston | Dundee United | 2022-12-17T15:00:00Z | 121 |
| Motherwell | St Mirren | 2022-12-17T15:00:00Z | 74 |
| Livingston | Dundee United | 2023-01-18T19:45:00Z | 159 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 12 | 12 |
| none | before KO | 1 | 1 |

### Bookmakers, 2022-23

Share of the 187 games with the book in any snapshot at or before kick-off, and of the 27,787 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 87.0% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 87.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 83.1% | UK retail | none |
| `boylesports` | 100.0% | 71.7% | UK retail | none |
| `casumo` | 100.0% | 68.8% | neither | none |
| `coral` | 100.0% | 76.1% | UK retail | none |
| `ladbrokes` | 100.0% | 76.2% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 68.8% | neither | none |
| `livescorebet` | 100.0% | 82.3% | neither | none |
| `matchbook` | 100.0% | 48.9% | exchange | none |
| `mrgreen` | 100.0% | 68.8% | neither | none |
| `paddypower` | 100.0% | 99.8% | UK retail | none |
| `virginbet` | 100.0% | 82.3% | neither | none |
| `williamhill` | 100.0% | 93.6% | UK retail | none |
| `skybet` | 99.5% | 83.1% | UK retail | none |
| `unibet_uk` | 88.2% | 59.7% | UK retail | none |
| `betvictor` | 62.6% | 35.8% | UK retail | none |
| `betfair_sportsbook` | 49.2% | 38.8% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 27.8% | 21.3% | neither | none |
| `betclic` | 18.2% | 14.9% | neither | none |
| `unibet` | 11.8% | 8.9% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 22,440 | 100.0% | 0 | 0 | 5 | 186/187 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 246,840 | 100.0% | 0 | 0 | 0 | 187/187 | 100.0% |
| KO−1441m..KO−8280m, max age 360m | 1,279,080 | 96.8% | 36,582 | 1,440 | 2,448 | 171/187 | 93.4% |

Games first stored less than 144 h before kick-off: 54, first stored at leads (h: games) 44: 1, 47: 2, 59: 1, 71: 1, 73: 1, 85: 2, 131: 2, 136: 1, 138: 28, 141: 14, 144: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 187/187 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 187/187 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2023-01-08T21:55:38Z | 2023-01-08T17:25:38Z | 2023-01-09T08:25:38Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 3,908; stored 3,906; covered by a recorded gap 2; missing 0. Distinct stored historical-odds snapshot times, any market: 3,929, × 10 units = 39,290 units. `1x2` snapshot times matching no planned call (gap returns, probes): 23. Planned calls that serve only games not yet stored at that time (not listed): 0.

