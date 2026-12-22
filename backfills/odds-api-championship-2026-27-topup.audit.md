## 2026-27-topup

### Games, 2026-27-topup

24 FINAL games; 24 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 2 | 2 |
| h2h | before KO | 215 | 3 |

### Bookmakers, 2026-27-topup

Share of the 24 games with the book in any snapshot at or before kick-off, and of the 4,783 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 67.3% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 68.8% | neither | none |
| `betfair_exchange` | 100.0% | 76.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 42.3% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 88.3% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 68.8% | UK retail | none |
| `betway` | 100.0% | 87.1% | UK retail | none |
| `boylesports` | 100.0% | 74.5% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 57.8% | UK retail | none |
| `grosvenor` | 100.0% | 99.2% | neither | none |
| `leovegas` | 100.0% | 99.4% | neither | none |
| `livescorebet` | 100.0% | 99.2% | neither | none |
| `matchbook` | 100.0% | 58.7% | exchange | none |
| `paddypower` | 100.0% | 77.0% | UK retail | none |
| `skybet` | 100.0% | 77.0% | UK retail | none |
| `smarkets` | 100.0% | 98.8% | exchange | none |
| `unibet_uk` | 100.0% | 82.8% | UK retail | none |
| `virginbet` | 100.0% | 99.2% | neither | none |
| `williamhill` | 100.0% | 29.8% | UK retail | none |
| `ladbrokes` | 91.7% | 53.7% | UK retail | `ladbrokes_uk` |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 2,880 | 100.0% | 0 | 0 | 0 | 24/24 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 31,680 | 100.0% | 0 | 0 | 0 | 24/24 | 100.0% |
| KO−1441m..KO−5760m, max age 360m | 103,680 | 100.0% | 0 | 0 | 0 | 24/24 | 99.0% |

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 24/24 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 24/24 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 270; stored 270; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 377, × 10 units = 3,770 units. `1x2` snapshot times matching no planned call (gap returns, probes): 107. Planned calls that serve only games not yet stored at that time (not listed): 0.

