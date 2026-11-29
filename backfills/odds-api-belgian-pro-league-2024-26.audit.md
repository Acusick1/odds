## 2024-25

### Fixtures, 2024-25

312 FINAL fixtures; 312 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 2.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Royal Antwerp | Union Saint-Gilloise | 2024-09-14T18:45:00Z | 7 |
| Standard Liege | Royal Antwerp | 2025-03-16T17:30:00Z | 3 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 29 | 29 |
| none | after KO | 16 | 15 |
| none | before KO | 105 | 46 |

### Bookmakers, 2024-25

Share of the 312 fixtures with the book in any snapshot at or before kick-off, and of the 57,924 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 88.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 94.1% | UK retail | none |
| `boylesports` | 100.0% | 82.4% | UK retail | none |
| `casumo` | 100.0% | 88.8% | neither | none |
| `coral` | 100.0% | 98.2% | UK retail | none |
| `grosvenor` | 100.0% | 88.8% | neither | none |
| `ladbrokes` | 100.0% | 98.2% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 88.8% | neither | none |
| `matchbook` | 100.0% | 72.4% | exchange | none |
| `paddypower` | 100.0% | 99.5% | UK retail | none |
| `skybet` | 100.0% | 95.2% | UK retail | none |
| `unibet_uk` | 100.0% | 88.8% | UK retail | none |
| `betfair_sportsbook` | 88.5% | 69.7% | UK retail | `betfair_sb_uk` |
| `williamhill` | 88.1% | 76.5% | UK retail | none |
| `livescorebet` | 82.4% | 67.7% | neither | none |
| `virginbet` | 82.4% | 67.8% | neither | none |
| `smarkets` | 66.7% | 64.1% | exchange | none |
| `888sport` | 51.3% | 51.6% | UK retail | `sport888` |
| `mrgreen` | 33.3% | 29.1% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 37,440 | 100.0% | 0 | 0 | 0 | 312/312 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 411,840 | 100.0% | 0 | 10 | 0 | 310/312 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 2,695,680 | 86.8% | 357,010 | 0 | 0 | 33/312 | 65.0% |

Fixtures first stored less than 174 h before kick-off: 283, first stored at leads (h: fixtures) 51: 1, 68: 1, 69: 1, 70: 1, 71: 2, 73: 1, 74: 1, 76: 1, 88: 2, 91: 3, 92: 1, 93: 3, 95: 2, 96: 1, 98: 3, 99: 1, 100: 1, 113: 2, 114: 2, 116: 8, 119: 1, 120: 1, 122: 4, 123: 1, 124: 5, 127: 6, 135: 9, 137: 9, 138: 3, 140: 6, 141: 6, 143: 3, 144: 3, 146: 18, 148: 10, 150: 1, 151: 4, 156: 4, 159: 12, 161: 8, 162: 33, 163: 11, 165: 8, 166: 6, 167: 44, 168: 29.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 312/312 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 312/312 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2024-11-15T19:40:38Z | 2024-11-10T20:20:37Z | 2024-11-16T02:25:38Z |
| 2024-11-30T02:40:38Z | 2024-11-30T02:35:38Z | 2024-11-30T02:50:38Z |
| 2025-01-03T19:40:38Z | 2024-12-27T21:55:38Z | 2025-01-03T22:10:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 9,588; stored 9,584; covered by a recorded gap 4; missing 0. Distinct stored snapshot times, any market: 9,587, × 10 units = 95,870 units. `1x2` snapshot times matching no planned call (gap returns, probes): 3. Planned calls that serve only fixtures not yet stored at that time (not listed): 3.

## 2025-26

### Fixtures, 2025-26

311 FINAL fixtures; 310 with a stored `1x2` snapshot at or before kick-off; 1 without.

| Fixture | Kick-off |
|---|---|
| Standard Liege v Royal Antwerp | 2025-10-20T13:00:00Z |

Listings in stored responses that attached to no event: 12.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Club Brugge | Westerlo | 2025-08-23T14:00:00Z | 9 |
| Genk | Charleroi | 2025-08-23T14:00:00Z | 14 |
| Genk | Charleroi | 2025-08-23T23:00:00Z | 2 |
| Anderlecht | Gent | 2025-08-24T14:00:00Z | 49 |
| Standard Liege | Royal Antwerp | 2025-10-17T18:45:00Z | 30 |
| Standard Liege | Royal Antwerp | 2025-10-17T18:47:00Z | 2 |
| Patro Eisden Maasmechelen | Beerschot Wilrijk | 2026-04-23T18:30:00Z | 28 |
| Patro Eisden Maasmechelen | Beerschot Wilrijk | 2026-04-23T18:32:00Z | 1 |
| Beerschot Wilrijk | Patro Eisden Maasmechelen | 2026-04-27T18:30:00Z | 3 |
| Dender | RAAL La Louvière | 2026-05-03T17:15:00Z | 497 |
| Lommel SK | Dender | 2026-05-17T14:00:00Z | 121 |
| Dender | Lommel SK | 2026-05-23T16:15:00Z | 42 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 17 | 7 |
| h2h | before KO | 85 | 29 |
| none | after KO | 35 | 26 |
| none | before KO | 32 | 7 |

### Bookmakers, 2025-26

Share of the 311 fixtures with the book in any snapshot at or before kick-off, and of the 106,445 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 99.7% | 55.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 99.7% | 47.1% | UK retail | `betfair_sb_uk` |
| `boylesports` | 99.7% | 55.4% | UK retail | none |
| `casumo` | 99.7% | 99.0% | neither | none |
| `grosvenor` | 99.7% | 99.0% | neither | none |
| `leovegas` | 99.7% | 99.0% | neither | none |
| `matchbook` | 99.7% | 38.5% | exchange | none |
| `paddypower` | 99.7% | 65.9% | UK retail | none |
| `betvictor` | 99.4% | 39.9% | UK retail | none |
| `skybet` | 99.4% | 64.0% | UK retail | none |
| `smarkets` | 99.4% | 66.2% | exchange | none |
| `coral` | 97.1% | 58.9% | UK retail | none |
| `ladbrokes` | 97.1% | 58.9% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 95.5% | 95.9% | neither | none |
| `virginbet` | 95.5% | 95.9% | neither | none |
| `unibet_uk` | 91.0% | 57.9% | UK retail | none |
| `williamhill` | 87.8% | 45.7% | UK retail | none |
| `888sport` | 61.1% | 31.8% | UK retail | `sport888` |
| `betfred` | 17.7% | 8.5% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 37,320 | 99.7% | 120 | 0 | 2 | 308/311 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 410,520 | 99.7% | 1,320 | 35 | 0 | 309/311 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 2,687,040 | 97.7% | 60,018 | 1,152 | 56 | 263/311 | 79.2% |

Fixtures first stored less than 174 h before kick-off: 48, first stored at leads (h: fixtures) 74: 1, 116: 2, 117: 2, 122: 1, 123: 1, 125: 1, 128: 2, 137: 1, 138: 1, 140: 1, 141: 2, 143: 2, 146: 2, 148: 1, 155: 1, 159: 1, 161: 1, 162: 6, 163: 1, 165: 3, 167: 4, 168: 7, 170: 3, 173: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 310/311 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 310/311 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T07:10:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T18:55:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:40:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2025-10-20T16:31:34Z, 2026-01-17T19:31:03Z, 2026-04-03T18:01:01Z).

### Calls, 2025-26

Planned 9,515; stored 9,510; covered by a recorded gap 5; missing 0. Distinct stored snapshot times, any market: 9,513, × 10 units = 95,130 units. `1x2` snapshot times matching no planned call (gap returns, probes): 3. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

