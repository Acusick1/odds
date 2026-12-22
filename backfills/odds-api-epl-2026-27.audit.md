## 2026-27

### Games, 2026-27

120 FINAL games; 120 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 30 | 13 |
| h2h | before KO | 115 | 13 |
| totals | before KO | 7523 | 110 |
| none | before KO | 3 | 3 |

### Bookmakers, 2026-27

Share of the 120 games with the book in any snapshot at or before kick-off, and of the 49,191 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 95.4% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 63.9% | neither | none |
| `betfair_exchange` | 100.0% | 95.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 99.4% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 63.9% | UK retail | none |
| `betway` | 100.0% | 81.0% | UK retail | none |
| `boylesports` | 100.0% | 87.0% | UK retail | none |
| `casumo` | 100.0% | 76.5% | neither | none |
| `coral` | 100.0% | 52.7% | UK retail | none |
| `grosvenor` | 100.0% | 86.4% | neither | none |
| `ladbrokes` | 100.0% | 52.7% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 96.4% | neither | none |
| `livescorebet` | 100.0% | 86.4% | neither | none |
| `matchbook` | 100.0% | 51.1% | exchange | none |
| `paddypower` | 100.0% | 96.2% | UK retail | none |
| `skybet` | 100.0% | 95.2% | UK retail | none |
| `smarkets` | 100.0% | 93.8% | exchange | none |
| `unibet_uk` | 100.0% | 95.4% | UK retail | none |
| `virginbet` | 100.0% | 86.4% | neither | none |
| `williamhill` | 100.0% | 95.4% | UK retail | none |
| `betfair_sportsbook` | 99.2% | 41.9% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,400 | 99.9% | 0 | 0 | 11 | 109/120 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 158,400 | 100.0% | 0 | 0 | 21 | 113/120 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,036,800 | 99.8% | 1,908 | 0 | 0 | 117/120 | 99.8% |

Games first stored less than 174 h before kick-off: 4, first stored at leads (h: games) 146: 1, 162: 1, 165: 1, 168: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 120/120 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 120/120 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2026-09-04T15:58:05Z, 2026-09-04T18:01:01Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z).

### Calls, 2026-27

Planned 2,770; stored 2,770; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,773, × 10 units = 27,730 units. `1x2` snapshot times matching no planned call (gap returns, probes): 3. Planned calls that serve only games not yet stored at that time (not listed): 0.

