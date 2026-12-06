## 2023-24

### Games, 2023-24

462 FINAL games; 462 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 9.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Zaragoza | CD Eldense | 2023-09-04T19:00:00Z | 17 |
| Zaragoza | CD Mirandés | 2023-10-01T14:15:00Z | 247 |
| Zaragoza | Andorra CF | 2024-01-19T19:30:00Z | 157 |
| Alcorcón | Zaragoza | 2024-01-28T19:00:00Z | 41 |
| Levante | Andorra CF | 2024-02-24T20:00:00Z | 120 |
| Alcorcón | Burgos CF | 2024-06-02T16:30:00Z | 1 |
| Andorra CF | Racing de Ferrol | 2024-06-02T16:30:00Z | 1 |
| SD Huesca | Levante | 2024-06-02T16:30:00Z | 1 |
| Zaragoza | Albacete | 2024-06-02T16:30:00Z | 1 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 3 | 2 |
| h2h | before KO | 39 | 39 |
| none | after KO | 22 | 20 |
| none | before KO | 30 | 30 |

### Bookmakers, 2023-24

Share of the 462 games with the book in any snapshot at or before kick-off, and of the 129,451 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 100.0% | UK retail | `sport888` |
| `betfair_exchange` | 99.8% | 73.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 99.8% | 89.8% | UK retail | none |
| `boylesports` | 99.8% | 66.8% | UK retail | none |
| `casumo` | 99.8% | 69.6% | neither | none |
| `leovegas` | 99.8% | 67.9% | neither | none |
| `livescorebet` | 99.8% | 75.4% | neither | none |
| `matchbook` | 99.8% | 56.3% | exchange | none |
| `mrgreen` | 99.8% | 69.6% | neither | none |
| `paddypower` | 99.8% | 99.7% | UK retail | none |
| `skybet` | 99.8% | 79.7% | UK retail | none |
| `unibet_uk` | 99.8% | 69.6% | UK retail | none |
| `virginbet` | 99.8% | 76.2% | neither | none |
| `williamhill` | 99.8% | 85.1% | UK retail | none |
| `ladbrokes` | 99.6% | 85.2% | UK retail | `ladbrokes_uk` |
| `coral` | 99.4% | 85.1% | UK retail | none |
| `betvictor` | 85.5% | 65.2% | UK retail | none |
| `grosvenor` | 73.6% | 50.6% | neither | none |
| `betfair_sportsbook` | 20.3% | 13.7% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 55,440 | 99.7% | 111 | 5 | 39 | 460/462 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 609,840 | 99.8% | 1,320 | 61 | 40 | 459/462 | 99.8% |
| KO−1441m..KO−10080m, max age 360m | 3,991,680 | 90.5% | 378,264 | 0 | 0 | 127/462 | 75.1% |

Games first stored less than 174 h before kick-off: 369, first stored at leads (h: games) 0: 1, 69: 1, 72: 2, 74: 4, 75: 1, 76: 1, 78: 1, 79: 2, 94: 1, 96: 1, 98: 2, 99: 2, 100: 3, 101: 3, 103: 1, 104: 2, 114: 1, 116: 1, 119: 1, 120: 1, 121: 1, 122: 3, 123: 3, 124: 3, 125: 5, 126: 3, 128: 2, 129: 2, 130: 1, 133: 2, 136: 5, 138: 3, 139: 2, 141: 6, 142: 4, 143: 9, 144: 11, 145: 9, 146: 10, 147: 3, 148: 11, 149: 2, 150: 4, 151: 5, 152: 4, 154: 9, 155: 2, 157: 2, 158: 2, 159: 4, 160: 7, 161: 2, 162: 22, 163: 12, 164: 10, 165: 36, 166: 14, 167: 44, 168: 31, 169: 7, 170: 5, 171: 6, 172: 4, 173: 2, 174: 3.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 461/462 | 99.6% | 99.6% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 461/462 | 99.6% | 99.6% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2023-10-12T18:55:38Z | 2023-10-12T17:45:42Z | 2023-10-12T19:55:41Z |
| 2024-02-25T19:15:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 12,183; stored 12,173; covered by a recorded gap 10; missing 0. Distinct stored historical-odds snapshot times, any market: 12,174, × 10 units = 121,740 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

