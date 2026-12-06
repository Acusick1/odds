## 2023-24

### Games, 2023-24

312 FINAL games; 311 with a stored `1x2` snapshot at or before kick-off; 1 without.

| Game | Kick-off |
|---|---|
| RWD Molenbeek v Eupen | 2024-01-24T14:00:00Z |

Listings in stored responses that attached to no event: 14.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Cercle Brugge KSV | Genk | 2023-08-12T18:45:00Z | 100 |
| Genk | Charleroi | 2023-08-19T16:15:00Z | 9 |
| Royal Antwerp | Gent | 2023-08-26T14:00:00Z | 101 |
| Club Brugge | Genk | 2023-08-27T11:30:00Z | 190 |
| RWD Molenbeek | Union Saint-Gilloise | 2023-08-28T16:00:00Z | 76 |
| Union Saint-Gilloise | KV Kortrijk | 2023-11-11T18:00:00Z | 2 |
| KV Mechelen | Sint Truiden | 2023-12-02T15:00:00Z | 2 |
| RWD Molenbeek | Charleroi | 2023-12-03T15:00:00Z | 5 |
| RWD Molenbeek | Eupen | 2024-01-21T18:15:00Z | 252 |
| Anderlecht | KV Kortrijk | 2024-03-17T17:30:00Z | 104 |
| Royal Antwerp | Union Saint-Gilloise | 2024-03-17T17:30:00Z | 10 |
| Sint Truiden | Club Brugge | 2024-03-17T17:30:00Z | 6 |
| Standard Liege | Eupen | 2024-03-17T17:30:00Z | 6 |
| Standard Liege | Westerlo | 2024-05-10T18:45:00Z | 56 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 26 | 26 |
| none | after KO | 24 | 20 |
| none | before KO | 22 | 22 |

### Bookmakers, 2023-24

Share of the 312 games with the book in any snapshot at or before kick-off, and of the 69,450 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 99.7% | 98.6% | UK retail | `sport888` |
| `betfair_exchange` | 99.7% | 84.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 99.7% | 83.0% | neither | none |
| `coral` | 99.7% | 85.3% | UK retail | none |
| `ladbrokes` | 99.7% | 85.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 99.7% | 81.2% | neither | none |
| `matchbook` | 99.7% | 65.3% | exchange | none |
| `mrgreen` | 99.7% | 82.9% | neither | none |
| `paddypower` | 99.7% | 98.6% | UK retail | none |
| `unibet_uk` | 99.7% | 82.9% | UK retail | none |
| `virginbet` | 99.7% | 82.0% | neither | none |
| `livescorebet` | 99.4% | 81.8% | neither | none |
| `skybet` | 98.7% | 82.9% | UK retail | none |
| `boylesports` | 94.6% | 62.4% | UK retail | none |
| `williamhill` | 86.5% | 74.0% | UK retail | none |
| `betvictor` | 78.5% | 60.5% | UK retail | none |
| `grosvenor` | 74.0% | 56.6% | neither | none |
| `betfair_sportsbook` | 20.8% | 15.0% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 37,440 | 99.7% | 120 | 0 | 2 | 310/312 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 411,840 | 99.7% | 1,320 | 0 | 0 | 311/312 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 2,695,680 | 88.5% | 309,189 | 0 | 360 | 81/312 | 81.7% |

Games first stored less than 174 h before kick-off: 242, first stored at leads (h: games) 66: 1, 68: 1, 71: 7, 73: 3, 74: 1, 75: 1, 76: 2, 78: 1, 82: 1, 85: 2, 88: 1, 91: 1, 94: 1, 96: 2, 97: 1, 99: 1, 101: 1, 102: 1, 103: 1, 116: 3, 117: 1, 119: 1, 120: 1, 121: 1, 122: 2, 123: 2, 124: 2, 125: 3, 127: 1, 131: 1, 133: 1, 135: 4, 136: 1, 137: 4, 138: 1, 139: 2, 140: 2, 141: 1, 142: 2, 143: 4, 144: 2, 145: 2, 146: 10, 147: 6, 148: 4, 149: 1, 151: 4, 156: 1, 159: 3, 160: 2, 161: 3, 162: 18, 163: 4, 164: 4, 165: 16, 166: 13, 167: 35, 168: 38, 169: 2, 170: 2, 171: 1, 173: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 311/312 | 99.7% | 99.7% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 311/312 | 99.7% | 99.7% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2024-05-26T22:25:38Z | 2024-05-26T18:40:38Z | 2024-05-27T12:20:38Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 9,622; stored 9,619; covered by a recorded gap 3; missing 0. Distinct stored historical-odds snapshot times, any market: 9,620, × 10 units = 96,200 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 3.

