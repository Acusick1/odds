## 2026-27-topup

### Games, 2026-27-topup

14 FINAL games; 14 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 18.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| SD Eibar | Burgos CF | 2026-11-28T17:30:00Z | 1 |
| Real Valladolid CF | Real Sociedad B | 2026-11-28T20:00:00Z | 1 |
| Granada CF | AD Ceuta FC | 2026-11-29T13:00:00Z | 4 |
| Mallorca | CD Castellón | 2026-11-29T15:15:00Z | 4 |
| Cádiz CF | Córdoba | 2026-11-29T17:30:00Z | 5 |
| Almería | Sporting Gijón | 2026-11-29T20:00:00Z | 5 |
| Oviedo | Celta Fortuna | 2026-11-30T19:30:00Z | 9 |
| Almería | Albacete | 2026-12-11T19:30:00Z | 347 |
| Leganés | AD Ceuta FC | 2026-12-12T13:00:00Z | 307 |
| Cádiz CF | Sabadell FC | 2026-12-12T15:15:00Z | 282 |
| Oviedo | Real Sociedad B | 2026-12-12T17:30:00Z | 257 |
| Las Palmas | Celta Fortuna | 2026-12-12T20:00:00Z | 232 |
| SD Eibar | Sporting Gijón | 2026-12-13T13:00:00Z | 191 |
| Granada CF | Girona FC | 2026-12-13T15:15:00Z | 168 |
| Córdoba | CD Castellón | 2026-12-13T17:30:00Z | 143 |
| Mallorca | Burgos CF | 2026-12-13T17:30:00Z | 143 |
| Real Valladolid CF | Tenerife | 2026-12-13T20:00:00Z | 118 |
| CD Eldense | Andorra CF | 2026-12-14T19:30:00Z | 53 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 6 | 3 |
| h2h | before KO | 2 | 2 |

### Bookmakers, 2026-27-topup

Share of the 14 games with the book in any snapshot at or before kick-off, and of the 2,832 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betano_uk` | 100.0% | 97.1% | neither | none |
| `betfair_exchange` | 100.0% | 78.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 71.5% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 98.4% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 97.1% | UK retail | none |
| `betway` | 100.0% | 95.8% | UK retail | none |
| `boylesports` | 100.0% | 84.0% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `grosvenor` | 100.0% | 86.2% | neither | none |
| `livescorebet` | 100.0% | 86.2% | neither | none |
| `matchbook` | 100.0% | 81.6% | exchange | none |
| `paddypower` | 100.0% | 79.0% | UK retail | none |
| `skybet` | 100.0% | 79.0% | UK retail | none |
| `smarkets` | 100.0% | 99.4% | exchange | none |
| `virginbet` | 100.0% | 86.2% | neither | none |
| `williamhill` | 100.0% | 19.1% | UK retail | none |
| `coral` | 92.9% | 94.5% | UK retail | none |
| `ladbrokes` | 92.9% | 94.7% | UK retail | `ladbrokes_uk` |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,680 | 100.0% | 0 | 0 | 0 | 14/14 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 18,480 | 100.0% | 0 | 0 | 0 | 14/14 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 120,960 | 87.1% | 15,619 | 0 | 0 | 0/14 | 57.6% |

Games first stored less than 174 h before kick-off: 14, first stored at leads (h: games) 94: 3, 162: 2, 163: 2, 164: 3, 167: 4.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 14/14 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 14/14 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 378; stored 377; covered by a recorded gap 0; missing 1. Distinct stored historical-odds snapshot times, any market: 377, × 10 units = 3,770 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2026-11-28T12:55:38Z

