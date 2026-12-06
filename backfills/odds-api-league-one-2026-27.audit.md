## 2026-27

### Games, 2026-27

203 FINAL games; 203 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 24.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Oxford United | Reading | 2026-09-08T18:45:00Z | 193 |
| Bradford City | Barnsley | 2026-09-26T14:00:00Z | 23 |
| Doncaster Rovers | Oxford United | 2026-09-26T14:00:00Z | 16 |
| Huddersfield Town | Luton | 2026-09-26T14:00:00Z | 16 |
| Mansfield Town | Leyton Orient | 2026-09-26T14:00:00Z | 23 |
| Milton Keynes Dons | Bromley FC | 2026-09-26T14:00:00Z | 23 |
| Notts County | Blackpool | 2026-09-26T14:00:00Z | 23 |
| Stevenage | Sheffield Wednesday | 2026-09-26T14:00:00Z | 23 |
| Barnsley | Milton Keynes Dons | 2026-10-03T14:00:00Z | 19 |
| Blackpool | Leicester City | 2026-10-03T14:00:00Z | 21 |
| Bromley FC | Wycombe Wanderers | 2026-10-03T14:00:00Z | 19 |
| Luton | Doncaster Rovers | 2026-10-03T14:00:00Z | 19 |
| Peterborough United | Notts County | 2026-10-03T14:00:00Z | 19 |
| Sheffield Wednesday | Cambridge United | 2026-10-03T14:00:00Z | 2 |
| Wigan Athletic | Mansfield Town | 2026-10-03T14:00:00Z | 19 |
| Wimbledon | Stevenage | 2026-10-03T14:00:00Z | 19 |
| Bromley FC | Notts County | 2026-11-14T15:00:00Z | 24 |
| Doncaster Rovers | Leyton Orient | 2026-11-14T15:00:00Z | 26 |
| Leicester City | Bradford City | 2026-11-14T15:00:00Z | 24 |
| Luton | Cambridge United | 2026-11-14T15:00:00Z | 28 |
| Peterborough United | Oxford United | 2026-11-14T15:00:00Z | 9 |
| Stevenage | Mansfield Town | 2026-11-14T15:00:00Z | 26 |
| Wycombe Wanderers | Huddersfield Town | 2026-11-14T15:00:00Z | 26 |
| Peterborough United | Oxford United | 2026-12-05T15:00:00Z | 67 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 6 | 3 |
| h2h | before KO | 10 | 8 |

### Bookmakers, 2026-27

Share of the 203 games with the book in any snapshot at or before kick-off, and of the 29,940 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 84.6% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 76.3% | neither | none |
| `betfair_exchange` | 100.0% | 81.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 80.6% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 76.6% | UK retail | none |
| `betway` | 100.0% | 71.0% | UK retail | none |
| `boylesports` | 100.0% | 80.7% | UK retail | none |
| `casumo` | 100.0% | 92.6% | neither | none |
| `coral` | 100.0% | 75.4% | UK retail | none |
| `grosvenor` | 100.0% | 93.5% | neither | none |
| `ladbrokes` | 100.0% | 75.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 98.9% | neither | none |
| `livescorebet` | 100.0% | 93.5% | neither | none |
| `matchbook` | 100.0% | 59.9% | exchange | none |
| `paddypower` | 100.0% | 85.8% | UK retail | none |
| `skybet` | 100.0% | 85.2% | UK retail | none |
| `smarkets` | 100.0% | 87.1% | exchange | none |
| `unibet_uk` | 100.0% | 84.0% | UK retail | none |
| `virginbet` | 100.0% | 93.5% | neither | none |
| `williamhill` | 100.0% | 84.6% | UK retail | none |
| `betfair_sportsbook` | 94.1% | 51.9% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 24,360 | 99.9% | 0 | 0 | 29 | 179/203 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 267,960 | 100.0% | 0 | 0 | 0 | 203/203 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,753,920 | 92.7% | 124,084 | 0 | 3,401 | 33/203 | 73.5% |

Games first stored less than 174 h before kick-off: 186, first stored at leads (h: games) 71: 1, 72: 1, 73: 1, 74: 6, 76: 1, 97: 3, 98: 2, 119: 1, 145: 1, 160: 4, 162: 94, 163: 8, 164: 9, 167: 21, 168: 24, 171: 9.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 203/203 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 203/203 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2026-09-02T18:02:14Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z, 2026-11-04T18:01:37Z).

### Calls, 2026-27

Planned 2,159; stored 2,159; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,159, × 10 units = 21,590 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

