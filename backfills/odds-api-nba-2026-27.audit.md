## 2026-27

### Games, 2026-27

293 FINAL games; 293 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `h2h`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 45 | 18 |
| none | before KO | 2928 | 39 |

### Bookmakers, 2026-27

Share of the 293 games with the book in any snapshot at or before kick-off, and of the 21,187 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.0% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 94.1% | neither | none |
| `betfair_exchange` | 100.0% | 85.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 94.1% | UK retail | none |
| `boylesports` | 100.0% | 95.3% | UK retail | none |
| `coral` | 100.0% | 88.4% | UK retail | none |
| `ladbrokes` | 100.0% | 88.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 89.9% | neither | none |
| `livescorebet` | 100.0% | 92.4% | neither | none |
| `paddypower` | 100.0% | 97.9% | UK retail | none |
| `skybet` | 100.0% | 84.4% | UK retail | none |
| `smarkets` | 100.0% | 99.0% | exchange | none |
| `unibet_uk` | 100.0% | 95.9% | UK retail | none |
| `virginbet` | 100.0% | 92.4% | neither | none |
| `williamhill` | 100.0% | 98.9% | UK retail | none |
| `betfair_sportsbook` | 93.9% | 76.1% | UK retail | `betfair_sb_uk` |
| `matchbook` | 79.5% | 65.7% | exchange | none |
| `betfred` | 71.0% | 67.2% | UK retail | `betfred_uk` |
| `betway` | 57.0% | 43.8% | UK retail | none |
| `casumo` | 43.0% | 40.0% | neither | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 35,160 | 100.0% | 0 | 0 | 7 | 286/293 | 100.0% |
| KO−121m..KO−480m, max age 60m | 105,480 | 100.0% | 0 | 0 | 0 | 293/293 | 100.0% |

Games first stored less than 9 h before kick-off: 36, first stored at leads (h: games) 8: 20, 9: 16.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 293/293 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 293/293 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2026-11-07T00:01:40Z, 2026-11-07T02:01:41Z).

### Calls, 2026-27

Planned 2,707; stored 2,707; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,707, × 10 units = 27,070 units. `h2h` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

