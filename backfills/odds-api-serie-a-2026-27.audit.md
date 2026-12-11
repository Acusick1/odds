## 2026-27

### Games, 2026-27

130 FINAL games; 130 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 4.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Sassuolo | Juventus | 2026-09-12T16:00:00Z | 114 |
| Torino | AS Roma | 2026-09-13T10:30:00Z | 270 |
| Como | Parma | 2026-09-13T13:00:00Z | 272 |
| Lazio | AC Milan | 2026-09-13T18:45:00Z | 19 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 22 | 11 |
| h2h | before KO | 43 | 27 |
| totals | before KO | 8133 | 120 |
| none | after KO | 1 | 1 |

### Bookmakers, 2026-27

Share of the 130 games with the book in any snapshot at or before kick-off, and of the 56,476 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 95.5% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 61.1% | neither | none |
| `betfair_exchange` | 100.0% | 82.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 97.6% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 61.1% | UK retail | none |
| `betway` | 100.0% | 89.8% | UK retail | none |
| `boylesports` | 100.0% | 94.0% | UK retail | none |
| `casumo` | 100.0% | 86.0% | neither | none |
| `coral` | 100.0% | 62.6% | UK retail | none |
| `grosvenor` | 100.0% | 90.5% | neither | none |
| `ladbrokes` | 100.0% | 62.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 98.7% | neither | none |
| `livescorebet` | 100.0% | 90.5% | neither | none |
| `matchbook` | 100.0% | 61.5% | exchange | none |
| `paddypower` | 100.0% | 81.8% | UK retail | none |
| `skybet` | 100.0% | 80.0% | UK retail | none |
| `smarkets` | 100.0% | 97.9% | exchange | none |
| `unibet_uk` | 100.0% | 93.5% | UK retail | none |
| `virginbet` | 100.0% | 90.5% | neither | none |
| `williamhill` | 100.0% | 95.5% | UK retail | none |
| `betfair_sportsbook` | 99.2% | 47.8% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 15,600 | 100.0% | 0 | 0 | 3 | 127/130 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 171,600 | 100.0% | 0 | 0 | 0 | 130/130 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,123,200 | 98.0% | 22,432 | 0 | 0 | 113/130 | 94.7% |

Games first stored less than 174 h before kick-off: 25, first stored at leads (h: games) 124: 1, 129: 1, 132: 1, 135: 1, 138: 1, 146: 3, 147: 2, 150: 1, 153: 1, 154: 1, 156: 2, 159: 1, 162: 1, 168: 2, 169: 1, 170: 2, 171: 2, 172: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 130/130 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 130/130 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2026-09-04T18:01:01Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z).

### Calls, 2026-27

Planned 3,644; stored 3,625; covered by a recorded gap 0; missing 19. Distinct stored historical-odds snapshot times, any market: 3,669, × 10 units = 36,690 units. `1x2` snapshot times matching no planned call (gap returns, probes): 44. Planned calls that serve only games not yet stored at that time (not listed): 0.

Missing calls: 2026-11-29T20:40:38Z, 2026-11-29T21:40:38Z, 2026-11-29T22:40:38Z, 2026-11-29T23:40:38Z, 2026-11-30T00:40:38Z, 2026-11-30T01:40:38Z, 2026-11-30T02:40:38Z, 2026-11-30T03:40:38Z, 2026-11-30T04:40:38Z, 2026-11-30T05:40:38Z, 2026-11-30T06:40:38Z, 2026-11-30T07:40:38Z, 2026-11-30T08:40:38Z, 2026-11-30T09:40:38Z, 2026-11-30T10:40:38Z, 2026-11-30T11:40:38Z, 2026-11-30T12:40:38Z, 2026-11-30T13:40:38Z, 2026-11-30T14:40:38Z

