## 2026-27

### Games, 2026-27

211 FINAL games; 211 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 9.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Crawley Town | Barnet | 2026-09-26T11:30:00Z | 16 |
| Port Vale | Northampton Town | 2026-09-26T14:00:00Z | 15 |
| Colchester United | Port Vale | 2026-10-03T14:00:00Z | 39 |
| Northampton Town | Oldham Athletic | 2026-10-03T14:00:00Z | 19 |
| Walsall | Crawley Town | 2026-10-03T14:00:00Z | 115 |
| Rotherham United | Crawley Town | 2026-11-14T15:00:00Z | 19 |
| Walsall | Barnet | 2026-11-14T15:00:00Z | 23 |
| Tranmere Rovers | Salford City | 2026-12-01T19:45:00Z | 5 |
| Tranmere Rovers | Salford City | 2026-12-05T15:00:00Z | 50 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 6 | 2 |
| h2h | before KO | 2 | 2 |
| none | after KO | 3 | 1 |

### Bookmakers, 2026-27

Share of the 211 games with the book in any snapshot at or before kick-off, and of the 22,982 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betano_uk` | 100.0% | 83.3% | neither | none |
| `betfair_exchange` | 100.0% | 85.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 90.3% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 84.2% | UK retail | none |
| `betway` | 100.0% | 79.5% | UK retail | none |
| `casumo` | 100.0% | 92.1% | neither | none |
| `coral` | 100.0% | 84.4% | UK retail | none |
| `grosvenor` | 100.0% | 91.0% | neither | none |
| `ladbrokes` | 100.0% | 84.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 99.6% | neither | none |
| `livescorebet` | 100.0% | 91.0% | neither | none |
| `matchbook` | 100.0% | 66.4% | exchange | none |
| `paddypower` | 100.0% | 92.2% | UK retail | none |
| `skybet` | 100.0% | 90.5% | UK retail | none |
| `smarkets` | 100.0% | 92.0% | exchange | none |
| `unibet_uk` | 100.0% | 90.7% | UK retail | none |
| `virginbet` | 100.0% | 91.0% | neither | none |
| `888sport` | 99.1% | 90.2% | UK retail | `sport888` |
| `boylesports` | 99.1% | 87.0% | UK retail | none |
| `williamhill` | 99.1% | 90.2% | UK retail | none |
| `betfair_sportsbook` | 92.4% | 58.5% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 25,320 | 99.9% | 0 | 0 | 20 | 191/211 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 278,520 | 100.0% | 0 | 0 | 0 | 211/211 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,823,040 | 88.3% | 212,612 | 0 | 0 | 24/211 | 70.8% |

Games first stored less than 174 h before kick-off: 209, first stored at leads (h: games) 71: 14, 114: 11, 115: 1, 119: 12, 126: 1, 144: 1, 148: 1, 150: 2, 160: 23, 161: 2, 162: 92, 163: 9, 165: 4, 167: 14, 168: 3, 171: 18, 173: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 211/211 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 211/211 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z).

### Calls, 2026-27

Planned 1,816; stored 1,816; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 1,816, × 10 units = 18,160 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

