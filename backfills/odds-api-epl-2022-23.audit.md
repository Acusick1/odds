## 2022-23

### Games, 2022-23

204 FINAL games; 204 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Fulham | Chelsea | 2022-09-10T11:30:00Z | 29 |
| Bournemouth | Brighton and Hove Albion | 2022-09-10T14:00:00Z | 29 |
| Leicester City | Aston Villa | 2022-09-10T14:00:00Z | 29 |
| Liverpool | Wolverhampton Wanderers | 2022-09-10T14:00:00Z | 29 |
| Southampton | Brentford | 2022-09-10T14:00:00Z | 29 |
| Manchester City | Tottenham Hotspur | 2022-09-10T16:30:00Z | 29 |
| Arsenal | Everton | 2022-09-11T13:00:00Z | 29 |
| West Ham United | Newcastle United | 2022-09-11T13:00:00Z | 29 |
| Crystal Palace | Manchester United | 2022-09-11T15:30:00Z | 29 |
| Leeds United | Nottingham Forest | 2022-09-12T19:00:00Z | 29 |
| Brighton and Hove Albion | Crystal Palace | 2022-09-17T14:00:00Z | 29 |
| Manchester United | Leeds United | 2022-09-18T13:00:00Z | 46 |
| Chelsea | Liverpool | 2022-09-18T15:30:00Z | 46 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 7 | 3 |
| h2h | before KO | 16 | 16 |
| none | before KO | 9 | 9 |

### Bookmakers, 2022-23

Share of the 204 games with the book in any snapshot at or before kick-off, and of the 85,049 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 96.4% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 98.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 92.3% | UK retail | none |
| `boylesports` | 100.0% | 47.2% | UK retail | none |
| `casumo` | 100.0% | 89.7% | neither | none |
| `coral` | 100.0% | 83.0% | UK retail | none |
| `ladbrokes` | 100.0% | 83.5% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 89.7% | neither | none |
| `livescorebet` | 100.0% | 97.9% | neither | none |
| `matchbook` | 100.0% | 55.9% | exchange | none |
| `mrgreen` | 100.0% | 89.7% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 91.9% | UK retail | none |
| `virginbet` | 100.0% | 97.8% | neither | none |
| `williamhill` | 100.0% | 92.2% | UK retail | none |
| `betvictor` | 90.2% | 82.8% | UK retail | none |
| `unibet_uk` | 84.8% | 71.6% | UK retail | none |
| `marathonbet` | 44.1% | 34.2% | neither | none |
| `betfair_sportsbook` | 34.8% | 14.8% | UK retail | `betfair_sb_uk` |
| `betclic` | 34.3% | 26.2% | neither | none |
| `unibet` | 24.5% | 17.7% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 24,480 | 100.0% | 0 | 0 | 3 | 202/204 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 269,280 | 100.0% | 0 | 0 | 0 | 204/204 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,762,560 | 100.0% | 779 | 0 | 0 | 200/204 | 99.9% |

Games first stored less than 174 h before kick-off: 5, first stored at leads (h: games) 163: 1, 165: 1, 166: 2, 168: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 204/204 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 204/204 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2022-12-30T17:46:30Z, 2022-12-30T18:06:58Z).

### Calls, 2022-23

Planned 4,565; stored 4,565; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 4,730, × 10 units = 47,300 units. `1x2` snapshot times matching no planned call (gap returns, probes): 165. Planned calls that serve only games not yet stored at that time (not listed): 0.

