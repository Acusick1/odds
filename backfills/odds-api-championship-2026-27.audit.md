## 2026-27

### Games, 2026-27

216 FINAL games; 216 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 6 | 5 |
| h2h | before KO | 529 | 43 |
| none | after KO | 2 | 2 |

### Bookmakers, 2026-27

Share of the 216 games with the book in any snapshot at or before kick-off, and of the 43,989 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 83.3% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 71.0% | neither | none |
| `betfair_exchange` | 100.0% | 86.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 84.0% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 71.1% | UK retail | none |
| `betway` | 100.0% | 84.7% | UK retail | none |
| `boylesports` | 100.0% | 79.7% | UK retail | none |
| `casumo` | 100.0% | 92.3% | neither | none |
| `coral` | 100.0% | 79.2% | UK retail | none |
| `grosvenor` | 100.0% | 92.4% | neither | none |
| `leovegas` | 100.0% | 99.3% | neither | none |
| `livescorebet` | 100.0% | 92.3% | neither | none |
| `matchbook` | 100.0% | 64.3% | exchange | none |
| `paddypower` | 100.0% | 87.3% | UK retail | none |
| `skybet` | 100.0% | 86.7% | UK retail | none |
| `smarkets` | 100.0% | 94.8% | exchange | none |
| `unibet_uk` | 100.0% | 86.0% | UK retail | none |
| `virginbet` | 100.0% | 92.3% | neither | none |
| `williamhill` | 100.0% | 83.3% | UK retail | none |
| `betfair_sportsbook` | 98.1% | 48.1% | UK retail | `betfair_sb_uk` |
| `ladbrokes` | 95.4% | 75.5% | UK retail | `ladbrokes_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 25,920 | 99.9% | 0 | 0 | 25 | 195/216 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 285,120 | 100.0% | 0 | 0 | 0 | 216/216 | 100.0% |
| KO−1441m..KO−5760m, max age 360m | 933,120 | 99.1% | 8,218 | 0 | 0 | 208/216 | 94.8% |

Games first stored less than 102 h before kick-off: 20, first stored at leads (h: games) 79: 8, 96: 4, 99: 8.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 216/216 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 216/216 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2026-09-02T18:02:14Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z, 2026-11-04T18:01:37Z).

### Calls, 2026-27

Planned 2,545; stored 2,545; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,776, × 10 units = 27,760 units. `1x2` snapshot times matching no planned call (gap returns, probes): 231. Planned calls that serve only games not yet stored at that time (not listed): 0.

