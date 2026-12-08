## 2023-24

### Games, 2023-24

306 FINAL games; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 2.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Hamburger SV | 1. FC Magdeburg | 2023-07-29T11:00:00Z | 1 |
| VfL Osnabrück | FC Schalke 04 | 2024-05-04T11:00:00Z | 37 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | before KO | 4 | 4 |

### Bookmakers, 2023-24

Share of the 306 games with the book in any snapshot at or before kick-off, and of the 58,237 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 74.5% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 71.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 62.8% | neither | none |
| `coral` | 100.0% | 74.0% | UK retail | none |
| `ladbrokes` | 100.0% | 74.0% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 67.7% | neither | none |
| `matchbook` | 100.0% | 54.7% | exchange | none |
| `mrgreen` | 100.0% | 62.8% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 75.3% | UK retail | none |
| `unibet_uk` | 100.0% | 62.8% | UK retail | none |
| `virginbet` | 100.0% | 67.7% | neither | none |
| `williamhill` | 100.0% | 79.0% | UK retail | none |
| `betway` | 99.7% | 91.2% | UK retail | none |
| `leovegas` | 99.3% | 60.4% | neither | none |
| `betvictor` | 82.4% | 75.5% | UK retail | none |
| `grosvenor` | 73.5% | 45.4% | neither | none |
| `betfair_sportsbook` | 20.3% | 11.9% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 100.0% | 0 | 0 | 2 | 305/306 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 92.7% | 192,593 | 0 | 360 | 152/306 | 87.2% |

Games first stored less than 174 h before kick-off: 166, first stored at leads (h: games) 85: 1, 95: 2, 101: 1, 109: 1, 113: 1, 114: 3, 119: 13, 121: 1, 127: 1, 128: 1, 137: 1, 138: 27, 141: 6, 144: 3, 145: 9, 146: 1, 149: 8, 153: 1, 155: 2, 159: 3, 160: 6, 161: 3, 162: 36, 164: 9, 166: 1, 167: 12, 168: 8, 170: 3, 173: 2.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 99.7% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 306/306 | 99.7% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2023-07-30T17:25:38Z | 2023-07-30T13:30:40Z | 2023-07-31T13:10:39Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 5,835; stored 5,831; covered by a recorded gap 4; missing 0. Distinct stored historical-odds snapshot times, any market: 5,832, × 10 units = 58,320 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 4.

