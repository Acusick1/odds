## 2026-27-topup

### Games, 2026-27-topup

9 FINAL games; 9 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 2.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Marseille | Le Mans FC | 2026-11-22T19:45:00Z | 5 |
| Le Mans FC | Lille | 2026-11-28T19:45:00Z | 5 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 4 | 2 |
| totals | before KO | 607 | 9 |

### Bookmakers, 2026-27-topup

Share of the 9 games with the book in any snapshot at or before kick-off, and of the 3,316 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 100.0% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 41.9% | neither | none |
| `betfair_exchange` | 100.0% | 99.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 58.2% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 96.0% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 41.9% | UK retail | none |
| `betway` | 100.0% | 100.0% | UK retail | none |
| `boylesports` | 100.0% | 95.7% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 73.5% | UK retail | none |
| `grosvenor` | 100.0% | 98.9% | neither | none |
| `ladbrokes` | 100.0% | 73.5% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 100.0% | neither | none |
| `livescorebet` | 100.0% | 98.9% | neither | none |
| `paddypower` | 100.0% | 100.0% | UK retail | none |
| `skybet` | 100.0% | 99.8% | UK retail | none |
| `smarkets` | 100.0% | 100.0% | exchange | none |
| `unibet_uk` | 100.0% | 79.8% | UK retail | none |
| `virginbet` | 100.0% | 98.9% | neither | none |
| `williamhill` | 100.0% | 64.9% | UK retail | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,080 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 11,880 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 77,760 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |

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

Planned 232; stored 232; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 465, × 10 units = 4,650 units. `1x2` snapshot times matching no planned call (gap returns, probes): 233. Planned calls that serve only games not yet stored at that time (not listed): 0.

