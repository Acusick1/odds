## 2026-27-topup

### Games, 2026-27-topup

9 FINAL games; 9 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| 1. FC Heidenheim | 1. FC Nürnberg | 2026-11-27T17:30:00Z | 1 |
| VfL Bochum | SV Darmstadt 98 | 2026-11-27T17:30:00Z | 1 |
| Dynamo Dresden | FC St. Pauli | 2026-11-28T12:00:00Z | 4 |
| Hertha Berlin | Karlsruher SC | 2026-11-28T12:00:00Z | 4 |
| Holstein Kiel | 1. FC Kaiserslautern | 2026-11-28T12:00:00Z | 4 |
| VfL Osnabrück | Hannover 96 | 2026-11-28T19:30:00Z | 5 |
| 1. FC Magdeburg | FC Energie Cottbus | 2026-11-29T12:30:00Z | 8 |
| Eintracht Braunschweig | VfL Wolfsburg | 2026-11-29T12:30:00Z | 8 |
| Greuther Fürth | Arminia Bielefeld | 2026-11-29T12:30:00Z | 8 |
| 1. FC Magdeburg | 1. FC Nürnberg | 2026-12-11T17:30:00Z | 110 |
| Arminia Bielefeld | 1. FC Kaiserslautern | 2026-12-11T17:30:00Z | 110 |
| Eintracht Braunschweig | Karlsruher SC | 2026-12-12T12:00:00Z | 69 |
| Hertha Berlin | SV Darmstadt 98 | 2026-12-12T12:00:00Z | 69 |
| Holstein Kiel | Hannover 96 | 2026-12-12T12:00:00Z | 69 |
| Dynamo Dresden | FC Energie Cottbus | 2026-12-12T19:30:00Z | 39 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 4 | 2 |

### Bookmakers, 2026-27-topup

Share of the 9 games with the book in any snapshot at or before kick-off, and of the 1,149 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 95.6% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 100.0% | neither | none |
| `betfair_exchange` | 100.0% | 98.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 100.0% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 100.0% | UK retail | none |
| `betway` | 100.0% | 97.5% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 98.4% | UK retail | none |
| `grosvenor` | 100.0% | 97.5% | neither | none |
| `ladbrokes` | 100.0% | 98.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 100.0% | neither | none |
| `livescorebet` | 100.0% | 97.5% | neither | none |
| `matchbook` | 100.0% | 84.9% | exchange | none |
| `paddypower` | 100.0% | 99.1% | UK retail | none |
| `skybet` | 100.0% | 99.1% | UK retail | none |
| `smarkets` | 100.0% | 100.0% | exchange | none |
| `unibet_uk` | 100.0% | 98.4% | UK retail | none |
| `virginbet` | 100.0% | 97.5% | neither | none |
| `williamhill` | 100.0% | 12.5% | UK retail | none |
| `betfair_sportsbook` | 88.9% | 91.7% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,080 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 11,880 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 77,760 | 99.5% | 356 | 0 | 0 | 8/9 | 94.2% |

Games first stored less than 174 h before kick-off: 2, first stored at leads (h: games) 162: 1, 168: 1.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 9/9 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 9/9 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 181; stored 181; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 181, × 10 units = 1,810 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

