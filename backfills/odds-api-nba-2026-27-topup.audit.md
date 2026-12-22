## 2026-27-topup

### Games, 2026-27-topup

48 FINAL games; 48 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `h2h`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 5 | 5 |

### Bookmakers, 2026-27-topup

Share of the 48 games with the book in any snapshot at or before kick-off, and of the 5,332 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 85.8% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 68.4% | neither | none |
| `betfair_exchange` | 100.0% | 95.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 68.5% | UK retail | none |
| `betway` | 100.0% | 56.6% | UK retail | none |
| `boylesports` | 100.0% | 76.0% | UK retail | none |
| `casumo` | 100.0% | 99.8% | neither | none |
| `leovegas` | 100.0% | 66.8% | neither | none |
| `livescorebet` | 100.0% | 96.6% | neither | none |
| `paddypower` | 100.0% | 99.8% | UK retail | none |
| `skybet` | 100.0% | 70.6% | UK retail | none |
| `smarkets` | 100.0% | 96.7% | exchange | none |
| `unibet_uk` | 100.0% | 90.2% | UK retail | none |
| `virginbet` | 100.0% | 96.6% | neither | none |
| `williamhill` | 100.0% | 85.7% | UK retail | none |
| `betfair_sportsbook` | 97.9% | 70.9% | UK retail | `betfair_sb_uk` |
| `betfred` | 95.8% | 68.7% | UK retail | `betfred_uk` |
| `coral` | 95.8% | 67.7% | UK retail | none |
| `ladbrokes` | 95.8% | 68.2% | UK retail | `ladbrokes_uk` |
| `matchbook` | 87.5% | 48.1% | exchange | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 5,760 | 100.0% | 0 | 0 | 0 | 48/48 | 100.0% |
| KO−121m..KO−480m, max age 60m | 17,280 | 100.0% | 0 | 0 | 0 | 48/48 | 100.0% |

Games first stored less than 9 h before kick-off: 7, first stored at leads (h: games) 8: 4, 9: 3.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 48/48 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 48/48 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 625; stored 625; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 753, × 10 units = 7,530 units. `h2h` snapshot times matching no planned call (gap returns, probes): 128. Planned calls that serve only games not yet stored at that time (not listed): 0.

