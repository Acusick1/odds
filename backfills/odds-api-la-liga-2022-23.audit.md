## 2022-23

### Games, 2022-23

206 FINAL games; 206 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 27.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Real Betis | Girona | 2022-09-18T12:00:00Z | 236 |
| CA Osasuna | Getafe | 2022-09-18T16:30:00Z | 303 |
| Cádiz CF | Espanyol | 2022-10-09T17:00:00Z | 12 |
| CA Osasuna | Valencia | 2022-10-09T17:00:00Z | 9 |
| Elche CF | Mallorca | 2022-10-09T17:00:00Z | 12 |
| Getafe | Real Madrid | 2022-10-09T17:00:00Z | 12 |
| Sevilla | Athletic Bilbao | 2022-10-09T17:00:00Z | 9 |
| Athletic Bilbao | Atlético Madrid | 2022-10-16T17:00:00Z | 151 |
| Celta Vigo | Real Sociedad | 2022-10-16T17:00:00Z | 151 |
| Girona | Cádiz CF | 2022-10-16T17:00:00Z | 151 |
| Mallorca | Sevilla | 2022-10-16T17:00:00Z | 151 |
| Rayo Vallecano | Getafe | 2022-10-16T17:00:00Z | 201 |
| Valencia | Elche CF | 2022-10-16T17:00:00Z | 151 |
| Villarreal | CA Osasuna | 2022-10-16T17:00:00Z | 151 |
| Atlético Madrid | Elche CF | 2022-12-31T17:00:00Z | 165 |
| Barcelona | Espanyol | 2022-12-31T17:00:00Z | 168 |
| Cádiz CF | Almería | 2022-12-31T17:00:00Z | 168 |
| Celta Vigo | Sevilla | 2022-12-31T17:00:00Z | 168 |
| Getafe | Mallorca | 2022-12-31T17:00:00Z | 168 |
| Girona | Rayo Vallecano | 2022-12-31T17:00:00Z | 168 |
| Real Betis | Athletic Bilbao | 2022-12-31T17:00:00Z | 168 |
| Valladolid | Real Madrid | 2022-12-31T17:00:00Z | 165 |
| Barcelona | Getafe | 2023-01-21T19:00:00Z | 181 |
| Espanyol | Real Betis | 2023-01-21T19:00:00Z | 13 |
| Athletic Bilbao | Real Madrid | 2023-01-22T17:00:00Z | 72 |
| Espanyol | Real Betis | 2023-01-22T17:00:00Z | 238 |
| Real Madrid | Elche CF | 2023-02-15T17:00:00Z | 102 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 14 | 14 |
| none | before KO | 13 | 13 |

### Bookmakers, 2022-23

Share of the 206 games with the book in any snapshot at or before kick-off, and of the 121,349 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 88.9% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 89.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 94.2% | UK retail | none |
| `boylesports` | 100.0% | 36.1% | UK retail | none |
| `casumo` | 100.0% | 80.4% | neither | none |
| `coral` | 100.0% | 63.6% | UK retail | none |
| `ladbrokes` | 100.0% | 63.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 80.4% | neither | none |
| `livescorebet` | 100.0% | 96.3% | neither | none |
| `matchbook` | 100.0% | 54.9% | exchange | none |
| `mrgreen` | 100.0% | 80.4% | neither | none |
| `paddypower` | 100.0% | 99.7% | UK retail | none |
| `skybet` | 100.0% | 86.5% | UK retail | none |
| `virginbet` | 100.0% | 96.3% | neither | none |
| `williamhill` | 100.0% | 86.7% | UK retail | none |
| `betvictor` | 89.8% | 81.9% | UK retail | none |
| `unibet_uk` | 83.5% | 63.5% | UK retail | none |
| `marathonbet` | 41.3% | 38.5% | neither | none |
| `betclic` | 36.4% | 29.3% | neither | none |
| `betfair_sportsbook` | 35.4% | 16.6% | UK retail | `betfair_sb_uk` |
| `unibet` | 22.3% | 16.7% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 24,720 | 100.0% | 0 | 0 | 4 | 204/206 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 271,920 | 100.0% | 0 | 0 | 0 | 206/206 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,779,840 | 99.7% | 6,200 | 0 | 0 | 204/206 | 99.6% |

Games first stored less than 174 h before kick-off: 5, first stored at leads (h: games) 114: 1, 119: 1, 168: 1, 170: 1, 173: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 206/206 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 206/206 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2022-12-30T17:46:30Z, 2022-12-30T18:06:58Z).

### Calls, 2022-23

Planned 6,551; stored 6,551; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 6,963, × 10 units = 69,630 units. `1x2` snapshot times matching no planned call (gap returns, probes): 412. Planned calls that serve only games not yet stored at that time (not listed): 0.

