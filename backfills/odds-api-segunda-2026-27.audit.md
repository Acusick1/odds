## 2026-27

### Games, 2026-27

173 FINAL games; 173 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 20.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Celta Vigo | Andorra CF | 2026-08-24T17:00:00Z | 53 |
| Andorra CF | Real Sociedad B | 2026-09-13T12:00:00Z | 203 |
| Córdoba | Almería | 2026-09-13T19:00:00Z | 50 |
| Sabadell FC | Andorra CF | 2026-10-03T16:30:00Z | 311 |
| Tenerife | Andorra CF | 2026-11-01T20:00:00Z | 273 |
| CD Castellón | SD Eibar | 2026-11-06T19:30:00Z | 348 |
| Granada CF | Tenerife | 2026-11-07T20:00:00Z | 319 |
| Andorra CF | Mallorca | 2026-11-08T13:00:00Z | 299 |
| Las Palmas | CD Eldense | 2026-11-08T17:30:00Z | 301 |
| Real Sociedad B | Leganés | 2026-12-05T13:00:00Z | 235 |
| Sabadell FC | SD Eibar | 2026-12-05T15:15:00Z | 210 |
| Andorra CF | Oviedo | 2026-12-05T17:30:00Z | 185 |
| Tenerife | CD Eldense | 2026-12-05T20:00:00Z | 160 |
| Celta Fortuna | Mallorca | 2026-12-06T13:00:00Z | 121 |
| CD Castellón | Almería | 2026-12-06T15:15:00Z | 96 |
| AD Ceuta FC | Albacete | 2026-12-06T17:30:00Z | 71 |
| Sporting Gijón | Granada CF | 2026-12-06T17:30:00Z | 71 |
| Girona FC | Real Valladolid CF | 2026-12-06T20:00:00Z | 46 |
| Burgos CF | Cádiz CF | 2026-12-07T15:15:00Z | 27 |
| Córdoba | Las Palmas | 2026-12-07T17:30:00Z | 23 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 28 | 13 |
| h2h | before KO | 113 | 29 |
| none | after KO | 52 | 15 |
| none | before KO | 11 | 6 |

### Bookmakers, 2026-27

Share of the 173 games with the book in any snapshot at or before kick-off, and of the 50,275 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfred` | 100.0% | 83.3% | UK retail | `betfred_uk` |
| `casumo` | 100.0% | 91.2% | neither | none |
| `grosvenor` | 100.0% | 95.4% | neither | none |
| `livescorebet` | 100.0% | 95.3% | neither | none |
| `matchbook` | 100.0% | 57.8% | exchange | none |
| `virginbet` | 100.0% | 95.3% | neither | none |
| `williamhill` | 100.0% | 80.5% | UK retail | none |
| `betfair_exchange` | 99.4% | 71.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 99.4% | 72.8% | UK retail | none |
| `betway` | 99.4% | 61.8% | UK retail | none |
| `boylesports` | 99.4% | 73.3% | UK retail | none |
| `paddypower` | 99.4% | 82.3% | UK retail | none |
| `skybet` | 99.4% | 79.2% | UK retail | none |
| `smarkets` | 99.4% | 82.0% | exchange | none |
| `betano_uk` | 98.3% | 71.5% | neither | none |
| `betfair_sportsbook` | 96.5% | 62.1% | UK retail | `betfair_sb_uk` |
| `coral` | 90.8% | 68.7% | UK retail | none |
| `ladbrokes` | 90.8% | 68.7% | UK retail | `ladbrokes_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 20,760 | 100.0% | 0 | 0 | 2 | 171/173 | 99.4% |
| KO−121m..KO−1440m, max age 60m | 228,360 | 99.1% | 2,028 | 0 | 0 | 170/173 | 98.4% |
| KO−1441m..KO−10080m, max age 360m | 1,494,720 | 94.1% | 88,758 | 0 | 0 | 32/173 | 69.5% |

Games first stored less than 174 h before kick-off: 156, first stored at leads (h: games) 9: 2, 21: 1, 99: 1, 102: 1, 106: 1, 117: 1, 119: 2, 121: 3, 122: 1, 123: 1, 124: 1, 125: 1, 127: 1, 141: 2, 142: 1, 143: 1, 144: 1, 146: 1, 147: 2, 148: 2, 150: 1, 154: 1, 162: 2, 166: 6, 167: 27, 168: 80, 169: 2, 171: 4, 172: 3, 174: 3.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 172/173 | 99.4% | 99.4% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 172/173 | 99.4% | 99.4% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2026-09-04T18:01:01Z, 2026-10-03T16:01:44Z).

### Calls, 2026-27

Planned 5,047; stored 5,047; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 5,047, × 10 units = 50,470 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

