## 2026-27

### Games, 2026-27

117 FINAL games; 117 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 9.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Arminia Bielefeld | Dynamo Dresden | 2026-12-04T17:30:00Z | 140 |
| FC Energie Cottbus | VfL Osnabrück | 2026-12-04T17:30:00Z | 110 |
| 1. FC Kaiserslautern | Greuther Fürth | 2026-12-05T12:00:00Z | 138 |
| 1. FC Nürnberg | VfL Bochum | 2026-12-05T12:00:00Z | 138 |
| Karlsruher SC | Holstein Kiel | 2026-12-05T12:00:00Z | 138 |
| Hannover 96 | Hertha Berlin | 2026-12-05T19:30:00Z | 108 |
| FC St. Pauli | 1. FC Heidenheim | 2026-12-06T12:30:00Z | 69 |
| SV Darmstadt 98 | Eintracht Braunschweig | 2026-12-06T12:30:00Z | 69 |
| VfL Wolfsburg | 1. FC Magdeburg | 2026-12-06T12:30:00Z | 69 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 5 | 5 |
| h2h | before KO | 181 | 19 |

### Bookmakers, 2026-27

Share of the 117 games with the book in any snapshot at or before kick-off, and of the 18,080 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 83.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 91.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 97.7% | UK retail | `betfred_uk` |
| `casumo` | 100.0% | 96.5% | neither | none |
| `coral` | 100.0% | 91.2% | UK retail | none |
| `grosvenor` | 100.0% | 95.8% | neither | none |
| `ladbrokes` | 100.0% | 91.2% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 98.6% | neither | none |
| `livescorebet` | 100.0% | 95.8% | neither | none |
| `matchbook` | 100.0% | 69.8% | exchange | none |
| `paddypower` | 100.0% | 92.7% | UK retail | none |
| `skybet` | 100.0% | 90.7% | UK retail | none |
| `smarkets` | 100.0% | 94.2% | exchange | none |
| `unibet_uk` | 100.0% | 94.8% | UK retail | none |
| `virginbet` | 100.0% | 95.8% | neither | none |
| `williamhill` | 100.0% | 83.7% | UK retail | none |
| `betano_uk` | 97.4% | 71.2% | neither | none |
| `betvictor` | 97.4% | 71.2% | UK retail | none |
| `betfair_sportsbook` | 88.9% | 74.7% | UK retail | `betfair_sb_uk` |
| `betway` | 15.4% | 12.5% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,040 | 99.9% | 0 | 0 | 12 | 113/117 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 154,440 | 100.0% | 0 | 0 | 0 | 117/117 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,010,880 | 95.4% | 46,544 | 0 | 0 | 38/117 | 89.4% |

Games first stored less than 174 h before kick-off: 85, first stored at leads (h: games) 101: 3, 114: 1, 120: 5, 127: 1, 144: 2, 149: 1, 162: 19, 163: 3, 166: 2, 167: 42, 168: 6.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2026-09-04T15:02:56Z, 2026-09-04T15:58:05Z, 2026-09-04T16:02:38Z, 2026-11-20T16:01:38Z).

### Calls, 2026-27

Planned 2,280; stored 2,280; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,281, × 10 units = 22,810 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

