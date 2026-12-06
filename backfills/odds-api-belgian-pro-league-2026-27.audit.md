## 2026-27

### Games, 2026-27

117 FINAL games; 117 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 1.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| KV Kortrijk | KV Mechelen | 2026-10-23T18:45:00Z | 29 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 17 | 8 |
| h2h | before KO | 277 | 11 |
| none | after KO | 3 | 2 |

### Bookmakers, 2026-27

Share of the 117 games with the book in any snapshot at or before kick-off, and of the 25,887 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 81.6% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 84.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 76.5% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 87.9% | UK retail | `betfred_uk` |
| `casumo` | 100.0% | 94.4% | neither | none |
| `grosvenor` | 100.0% | 94.6% | neither | none |
| `livescorebet` | 100.0% | 94.6% | neither | none |
| `matchbook` | 100.0% | 63.5% | exchange | none |
| `paddypower` | 100.0% | 86.3% | UK retail | none |
| `skybet` | 100.0% | 85.6% | UK retail | none |
| `virginbet` | 100.0% | 94.6% | neither | none |
| `boylesports` | 99.1% | 78.7% | UK retail | none |
| `betano_uk` | 97.4% | 68.4% | neither | none |
| `betvictor` | 97.4% | 68.4% | UK retail | none |
| `smarkets` | 97.4% | 83.2% | exchange | none |
| `coral` | 94.0% | 80.6% | UK retail | none |
| `ladbrokes` | 94.0% | 79.4% | UK retail | `ladbrokes_uk` |
| `williamhill` | 88.9% | 73.6% | UK retail | none |
| `unibet_uk` | 85.5% | 72.3% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,040 | 100.0% | 0 | 0 | 6 | 112/117 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 154,440 | 100.0% | 0 | 0 | 0 | 117/117 | 99.8% |
| KO−1441m..KO−10080m, max age 360m | 1,010,880 | 94.8% | 52,903 | 0 | 0 | 34/117 | 81.1% |

Games first stored less than 174 h before kick-off: 86, first stored at leads (h: games) 74: 1, 79: 1, 85: 1, 98: 2, 120: 1, 122: 2, 123: 2, 128: 1, 137: 1, 144: 1, 147: 1, 149: 1, 157: 1, 162: 9, 163: 1, 164: 1, 165: 1, 166: 2, 167: 21, 168: 35.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 5 (2026-09-02T18:02:14Z, 2026-09-04T18:01:01Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z, 2026-11-04T18:01:37Z).

### Calls, 2026-27

Planned 3,354; stored 3,353; covered by a recorded gap 0; missing 1. Distinct stored historical-odds snapshot times, any market: 3,354, × 10 units = 33,540 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2026-10-17T13:55:38Z

