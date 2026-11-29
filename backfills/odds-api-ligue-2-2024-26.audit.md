## 2024-25

### Fixtures, 2024-25

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 11.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| FC Martigues | Lorient | 2024-08-17T17:00:00Z | 4 |
| Pau FC | Caen | 2024-08-24T17:00:00Z | 16 |
| Stade Lavallois | Guingamp | 2024-08-24T17:00:00Z | 16 |
| Grenoble | Pau FC | 2024-08-31T17:00:00Z | 2 |
| USL Dunkerque | Rodez AF | 2024-08-31T17:00:00Z | 2 |
| AC Ajaccio | FC Martigues | 2024-10-04T18:00:00Z | 177 |
| Pau FC | SC Bastia | 2024-10-04T18:00:00Z | 177 |
| AC Ajaccio | SC Bastia | 2024-10-26T18:00:00Z | 170 |
| SC Bastia | AC Ajaccio | 2025-01-10T19:00:00Z | 135 |
| Bordeaux | Annecy FC | 2025-01-18T18:00:00Z | 5 |
| Guingamp | FC Martigues | 2025-04-26T17:00:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 19 | 19 |
| none | before KO | 46 | 16 |

### Bookmakers, 2024-25

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 37,859 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_sportsbook` | 100.0% | 92.2% | UK retail | `betfair_sb_uk` |
| `paddypower` | 100.0% | 98.6% | UK retail | none |
| `betfair_exchange` | 99.7% | 61.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 99.7% | 92.7% | UK retail | none |
| `boylesports` | 99.7% | 69.4% | UK retail | none |
| `casumo` | 99.7% | 76.3% | neither | none |
| `grosvenor` | 99.7% | 76.4% | neither | none |
| `leovegas` | 99.7% | 76.4% | neither | none |
| `skybet` | 99.7% | 81.4% | UK retail | none |
| `unibet_uk` | 99.7% | 76.3% | UK retail | none |
| `coral` | 99.3% | 77.6% | UK retail | none |
| `ladbrokes` | 99.3% | 77.6% | UK retail | `ladbrokes_uk` |
| `matchbook` | 99.0% | 50.6% | exchange | none |
| `williamhill` | 99.0% | 72.1% | UK retail | none |
| `livescorebet` | 87.9% | 68.0% | neither | none |
| `virginbet` | 87.9% | 68.1% | neither | none |
| `888sport` | 87.6% | 66.6% | UK retail | `sport888` |
| `betvictor` | 79.1% | 63.0% | UK retail | none |
| `smarkets` | 65.0% | 66.8% | exchange | none |
| `mrgreen` | 35.0% | 21.6% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 99.7% | 0 | 0 | 120 | 305/306 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 99.3% | 1,432 | 0 | 1,320 | 303/306 | 99.3% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 82.4% | 460,954 | 360 | 4,684 | 69/306 | 39.7% |

Fixtures first stored less than 174 h before kick-off: 270, first stored at leads (h: fixtures) 4: 1, 20: 1, 48: 2, 66: 6, 72: 1, 74: 6, 77: 3, 84: 1, 89: 2, 90: 1, 95: 1, 96: 16, 97: 1, 99: 4, 100: 4, 101: 3, 102: 3, 104: 1, 105: 2, 106: 3, 107: 1, 110: 1, 112: 2, 113: 1, 114: 1, 117: 2, 118: 1, 119: 4, 120: 1, 121: 1, 124: 2, 125: 1, 127: 1, 128: 1, 132: 3, 137: 1, 138: 19, 144: 4, 147: 1, 148: 4, 149: 21, 153: 2, 156: 7, 162: 28, 163: 3, 165: 1, 166: 5, 167: 55, 168: 29, 169: 1, 171: 1, 172: 1, 173: 2.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 305/306 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 305/306 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2024-09-06T17:55:38Z | 2024-08-31T14:35:38Z | 2024-09-06T21:55:38Z |
| 2025-04-15T18:40:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |
| 2025-05-03T14:55:38Z | 2025-05-02T20:05:38Z | 2025-05-03T16:30:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 5,048; stored 5,040; covered by a recorded gap 3; missing 5. Distinct stored snapshot times, any market: 5,048, × 10 units = 50,480 units. `1x2` snapshot times matching no planned call (gap returns, probes): 8. Planned calls that serve only fixtures not yet stored at that time (not listed): 6.

Missing calls: 2024-11-26T18:25:38Z, 2024-11-27T00:25:38Z, 2024-11-27T06:25:38Z, 2024-11-27T12:25:38Z, 2024-11-29T12:25:38Z

## 2025-26

### Fixtures, 2025-26

305 FINAL fixtures; 305 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 4.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Guingamp | Montpellier | 2025-09-12T19:00:00Z | 58 |
| SC Bastia | Stade Lavallois | 2025-10-24T18:00:00Z | 151 |
| Le Mans FC | USL Dunkerque | 2026-01-23T20:00:00Z | 10 |
| Le Mans FC | Pau FC | 2026-04-03T19:00:00Z | 22 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 5 | 5 |
| h2h | before KO | 19 | 19 |
| none | after KO | 1 | 1 |

### Bookmakers, 2025-26

Share of the 305 fixtures with the book in any snapshot at or before kick-off, and of the 46,128 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 76.4% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 55.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 82.4% | UK retail | `betfair_sb_uk` |
| `boylesports` | 100.0% | 70.0% | UK retail | none |
| `casumo` | 100.0% | 90.6% | neither | none |
| `grosvenor` | 100.0% | 90.6% | neither | none |
| `leovegas` | 100.0% | 90.6% | neither | none |
| `paddypower` | 100.0% | 90.8% | UK retail | none |
| `unibet_uk` | 100.0% | 85.9% | UK retail | none |
| `williamhill` | 100.0% | 76.4% | UK retail | none |
| `matchbook` | 98.4% | 44.2% | exchange | none |
| `smarkets` | 98.4% | 88.5% | exchange | none |
| `betvictor` | 97.0% | 54.2% | UK retail | none |
| `skybet` | 97.0% | 84.6% | UK retail | none |
| `betway` | 95.1% | 80.8% | UK retail | none |
| `coral` | 95.1% | 68.6% | UK retail | none |
| `ladbrokes` | 95.1% | 68.6% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 93.8% | 84.1% | neither | none |
| `virginbet` | 93.8% | 84.0% | neither | none |
| `betfred` | 12.1% | 8.8% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,600 | 99.7% | 0 | 1 | 120 | 303/305 | 99.4% |
| KO−121m..KO−1440m, max age 60m | 402,600 | 100.0% | 0 | 10 | 120 | 304/305 | 99.8% |
| KO−1441m..KO−10080m, max age 360m | 2,635,200 | 94.4% | 146,363 | 387 | 1,680 | 72/305 | 48.7% |

Fixtures first stored less than 174 h before kick-off: 252, first stored at leads (h: fixtures) 29: 1, 36: 1, 66: 1, 77: 2, 84: 2, 89: 2, 90: 1, 95: 1, 101: 1, 105: 1, 113: 1, 119: 1, 120: 1, 121: 1, 122: 3, 125: 2, 128: 2, 138: 5, 149: 7, 156: 2, 161: 1, 162: 41, 163: 11, 164: 9, 167: 132, 168: 17, 173: 2, 174: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 304/305 | 98.0% | 98.0% | 4.4 | 4.4 | 4.4 | 19.4 |
| Usable | 304/305 | 98.0% | 98.0% | 4.4 | 4.4 | 4.4 | 19.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 4.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-10T17:55:38Z | 2025-10-04T20:15:38Z | 2025-10-10T18:05:39Z |
| 2025-10-20T06:55:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T16:40:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:40:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2025-10-20T16:31:34Z, 2026-01-17T19:31:03Z).

### Calls, 2025-26

Planned 5,307; stored 5,277; covered by a recorded gap 30; missing 0. Distinct stored snapshot times, any market: 5,281, × 10 units = 52,810 units. `1x2` snapshot times matching no planned call (gap returns, probes): 3. Planned calls that serve only fixtures not yet stored at that time (not listed): 1.

