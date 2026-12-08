## 2023-24

### Games, 2023-24

379 FINAL games; 379 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 30.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Sochaux | EA Guingamp | 2023-08-05T17:00:00Z | 24 |
| Angers | Sochaux | 2023-08-12T17:00:00Z | 111 |
| Concarneau | Pau FC | 2023-11-04T18:00:00Z | 139 |
| Concarneau | Amiens | 2023-11-25T18:00:00Z | 3 |
| Auxerre | Bordeaux | 2024-01-13T18:00:00Z | 9 |
| Paris Saint Germain | Saint Etienne | 2024-03-02T14:00:00Z | 52 |
| Paris Saint Germain | Saint Etienne | 2024-03-02T14:00:13Z | 4 |
| Auxerre | Rennes | 2024-03-02T18:00:00Z | 78 |
| EA Guingamp | Troyes | 2024-03-02T18:00:00Z | 61 |
| Pau FC | SM Caen | 2024-03-02T18:00:00Z | 61 |
| AC Ajaccio | Saint Etienne | 2024-04-13T20:00:00Z | 51 |
| Bordeaux | SC Bastia | 2024-04-13T20:00:00Z | 51 |
| Caen | Rodez AF | 2024-04-13T20:00:00Z | 51 |
| Concarneau | Amiens | 2024-04-13T20:00:00Z | 51 |
| Grenoble | Angers | 2024-04-13T20:00:00Z | 48 |
| Stade Lavallois | Annecy FC | 2024-04-13T20:00:00Z | 51 |
| Troyes | Paris FC | 2024-04-13T20:00:00Z | 48 |
| USL Dunkerque | Guingamp | 2024-04-13T20:00:00Z | 51 |
| US Quevilly-Rouen | Auxerre | 2024-04-13T20:00:00Z | 48 |
| Valenciennes | Pau FC | 2024-04-13T20:00:00Z | 51 |
| AC Ajaccio | Caen | 2024-04-20T20:00:00Z | 16 |
| Amiens | USL Dunkerque | 2024-04-20T20:00:00Z | 16 |
| Concarneau | US Quevilly-Rouen | 2024-04-20T20:00:00Z | 15 |
| Guingamp | SC Bastia | 2024-04-20T20:00:00Z | 16 |
| Paris FC | Valenciennes | 2024-04-20T20:00:00Z | 16 |
| Pau FC | Stade Lavallois | 2024-04-20T20:00:00Z | 16 |
| Rodez AF | Auxerre | 2024-04-20T20:00:00Z | 16 |
| Saint Etienne | Bordeaux | 2024-04-20T20:00:00Z | 16 |
| Troyes | Valenciennes | 2024-05-03T18:00:00Z | 109 |
| Troyes | Valenciennes | 2024-05-03T18:00:02Z | 2 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 6 | 4 |
| none | before KO | 3 | 3 |

### Bookmakers, 2023-24

Share of the 379 games with the book in any snapshot at or before kick-off, and of the 47,316 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.1% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 65.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 79.9% | neither | none |
| `leovegas` | 100.0% | 78.2% | neither | none |
| `livescorebet` | 100.0% | 83.3% | neither | none |
| `matchbook` | 100.0% | 58.3% | exchange | none |
| `mrgreen` | 100.0% | 79.9% | neither | none |
| `unibet_uk` | 100.0% | 79.9% | UK retail | none |
| `virginbet` | 100.0% | 83.8% | neither | none |
| `coral` | 99.7% | 84.9% | UK retail | none |
| `williamhill` | 99.7% | 89.6% | UK retail | none |
| `paddypower` | 99.2% | 98.4% | UK retail | none |
| `betway` | 97.9% | 91.9% | UK retail | none |
| `boylesports` | 97.4% | 66.5% | UK retail | none |
| `skybet` | 95.8% | 80.8% | UK retail | none |
| `ladbrokes` | 91.6% | 77.0% | UK retail | `ladbrokes_uk` |
| `betvictor` | 74.1% | 39.9% | UK retail | none |
| `grosvenor` | 73.6% | 57.3% | neither | none |
| `betfair_sportsbook` | 19.8% | 13.7% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,480 | 99.4% | 0 | 0 | 271 | 376/379 | 99.4% |
| KO−121m..KO−1440m, max age 60m | 500,280 | 99.2% | 0 | 30 | 3,904 | 375/379 | 99.0% |
| KO−1441m..KO−10080m, max age 360m | 3,274,560 | 83.9% | 514,007 | 0 | 12,739 | 105/379 | 45.2% |

Games first stored less than 174 h before kick-off: 324, first stored at leads (h: games) 25: 1, 29: 1, 44: 1, 56: 9, 68: 18, 82: 10, 83: 1, 84: 2, 88: 16, 90: 1, 100: 1, 103: 1, 108: 2, 112: 9, 114: 1, 118: 3, 125: 1, 126: 3, 130: 7, 138: 3, 139: 6, 140: 2, 142: 1, 144: 3, 149: 1, 150: 7, 155: 1, 156: 1, 157: 1, 158: 8, 159: 1, 160: 1, 161: 7, 162: 116, 163: 6, 165: 1, 166: 12, 167: 6, 168: 6, 172: 46.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 377/379 | 99.5% | 99.5% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 377/379 | 99.5% | 99.5% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2024-02-25T19:40:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 4,534; stored 4,532; covered by a recorded gap 1; missing 1. Distinct stored historical-odds snapshot times, any market: 4,534, × 10 units = 45,340 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2023-12-09T13:55:38Z

