## 2022-23

### Fixtures, 2022-23

110 FINAL fixtures; 110 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 1.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Manchester City | Leeds United | 2023-05-07T13:00:00Z | 30 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| none | before KO | 1 | 1 |

### Bookmakers, 2022-23

Share of the 110 fixtures with the book in any snapshot at or before kick-off, and of the 44,108 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.0% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 97.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 44.5% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 70.1% | UK retail | none |
| `boylesports` | 100.0% | 33.1% | UK retail | none |
| `casumo` | 100.0% | 58.0% | neither | none |
| `coral` | 100.0% | 87.6% | UK retail | none |
| `ladbrokes` | 100.0% | 86.9% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 58.0% | neither | none |
| `livescorebet` | 100.0% | 72.5% | neither | none |
| `matchbook` | 100.0% | 40.7% | exchange | none |
| `mrgreen` | 100.0% | 58.0% | neither | none |
| `paddypower` | 100.0% | 99.4% | UK retail | none |
| `skybet` | 100.0% | 92.0% | UK retail | none |
| `unibet_uk` | 100.0% | 58.0% | UK retail | none |
| `virginbet` | 100.0% | 72.5% | neither | none |
| `williamhill` | 100.0% | 90.7% | UK retail | none |
| `betvictor` | 90.0% | 83.7% | UK retail | none |
| `pinnacle` | 49.1% | 25.6% | neither | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 13,200 | 100.0% | 0 | 0 | 0 | 110/110 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 145,200 | 100.0% | 0 | 0 | 0 | 110/110 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 950,400 | 99.5% | 4,820 | 0 | 22 | 89/110 | 95.0% |

Fixtures first stored less than 174 h before kick-off: 24, first stored at leads (h: fixtures) 148: 1, 150: 2, 165: 7, 168: 1, 171: 5, 173: 8.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 110/110 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 110/110 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2023-05-12T00:57:50Z).

### Calls, 2022-23

Planned 2,252; stored 2,252; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 2,280, × 10 units = 22,800 units. `1x2` snapshot times matching no planned call (gap returns, probes): 28. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2023-24

### Fixtures, 2023-24

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Everton | Arsenal | 2023-09-16T16:30:00Z | 258 |
| Newcastle United | Brentford | 2023-09-17T15:30:00Z | 256 |
| Bournemouth | Luton | 2023-12-16T15:00:00Z | 379 |
| Bournemouth | Luton | 2023-12-16T15:00:24Z | 21 |
| Manchester City | Brentford | 2023-12-23T15:00:00Z | 3 |
| Burnley | Luton | 2024-01-15T19:45:00Z | 281 |
| Arsenal | Chelsea | 2024-03-16T12:30:00Z | 129 |
| Crystal Palace | Newcastle United | 2024-03-16T15:00:00Z | 128 |
| Manchester United | Sheffield United | 2024-03-16T15:00:00Z | 128 |
| Wolverhampton Wanderers | Bournemouth | 2024-03-16T15:00:00Z | 129 |
| Everton | Liverpool | 2024-03-17T14:00:00Z | 129 |
| Brighton and Hove Albion | Manchester City | 2024-03-17T16:30:00Z | 129 |
| Tottenham Hotspur | Nottingham Forest | 2024-04-08T19:00:00Z | 19 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 8 | 2 |
| h2h | before KO | 46 | 46 |
| none | after KO | 8 | 4 |
| none | before KO | 32 | 32 |

### Bookmakers, 2023-24

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 160,192 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.3% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 93.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 87.5% | UK retail | none |
| `betway` | 100.0% | 93.4% | UK retail | none |
| `boylesports` | 100.0% | 67.2% | UK retail | none |
| `casumo` | 100.0% | 80.8% | neither | none |
| `coral` | 100.0% | 83.6% | UK retail | none |
| `ladbrokes` | 100.0% | 83.8% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 87.3% | neither | none |
| `matchbook` | 100.0% | 51.8% | exchange | none |
| `mrgreen` | 100.0% | 80.8% | neither | none |
| `paddypower` | 100.0% | 99.2% | UK retail | none |
| `skybet` | 100.0% | 87.8% | UK retail | none |
| `unibet_uk` | 100.0% | 80.8% | UK retail | none |
| `virginbet` | 100.0% | 87.4% | neither | none |
| `williamhill` | 100.0% | 87.4% | UK retail | none |
| `leovegas` | 99.2% | 77.8% | neither | none |
| `grosvenor` | 78.9% | 64.2% | neither | none |
| `betfair_sportsbook` | 21.1% | 13.6% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 100.0% | 0 | 0 | 2 | 379/380 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 100.0% | 0 | 15 | 0 | 379/380 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 99.9% | 4,204 | 0 | 0 | 371/380 | 99.8% |

Fixtures first stored less than 174 h before kick-off: 22, first stored at leads (h: fixtures) 114: 1, 164: 1, 165: 1, 166: 3, 167: 2, 168: 6, 169: 4, 171: 1, 172: 1, 173: 1, 174: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 380/380 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 380/380 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2024-02-25T19:25:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 8,440; stored 8,437; covered by a recorded gap 1; missing 2. Distinct stored snapshot times, any market: 8,630, × 10 units = 86,300 units. `1x2` snapshot times matching no planned call (gap returns, probes): 193. Planned calls that serve only fixtures not yet stored at that time (not listed): 2.

Missing calls: 2024-01-05T19:40:38Z, 2024-01-06T01:40:38Z

## 2024-25

### Fixtures, 2024-25

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 11.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Manchester United | Leicester City | 2024-11-09T15:00:00Z | 12 |
| Everton | Liverpool | 2024-12-07T12:30:00Z | 319 |
| Crystal Palace | Arsenal | 2024-12-10T12:00:00Z | 1 |
| Ipswich Town | Everton | 2024-12-10T12:00:00Z | 1 |
| Liverpool | West Ham United | 2024-12-10T12:00:00Z | 1 |
| Leicester City | Crystal Palace | 2025-01-14T19:45:00Z | 90 |
| Nottingham Forest | Brentford | 2025-04-26T14:00:00Z | 248 |
| West Ham United | Tottenham Hotspur | 2025-05-03T14:00:00Z | 287 |
| Aston Villa | Tottenham Hotspur | 2025-05-18T13:15:00Z | 46 |
| Crystal Palace | Wolverhampton Wanderers | 2025-05-18T14:00:00Z | 212 |
| Manchester City | Bournemouth | 2025-05-18T18:00:00Z | 35 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 24 | 24 |
| none | after KO | 52 | 40 |
| none | before KO | 56 | 49 |

### Bookmakers, 2024-25

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 153,166 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 91.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 77.4% | UK retail | none |
| `betway` | 100.0% | 95.4% | UK retail | none |
| `boylesports` | 100.0% | 80.2% | UK retail | none |
| `casumo` | 100.0% | 86.3% | neither | none |
| `coral` | 100.0% | 81.9% | UK retail | none |
| `grosvenor` | 100.0% | 86.3% | neither | none |
| `ladbrokes` | 100.0% | 81.9% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 86.3% | neither | none |
| `matchbook` | 100.0% | 52.8% | exchange | none |
| `paddypower` | 100.0% | 94.7% | UK retail | none |
| `skybet` | 100.0% | 92.6% | UK retail | none |
| `unibet_uk` | 100.0% | 86.3% | UK retail | none |
| `williamhill` | 100.0% | 88.3% | UK retail | none |
| `betfair_sportsbook` | 99.5% | 33.9% | UK retail | `betfair_sb_uk` |
| `888sport` | 97.4% | 87.8% | UK retail | `sport888` |
| `livescorebet` | 89.5% | 75.0% | neither | none |
| `virginbet` | 89.5% | 75.0% | neither | none |
| `smarkets` | 73.9% | 72.6% | exchange | none |
| `mrgreen` | 28.9% | 18.9% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 100.0% | 0 | 0 | 0 | 380/380 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 100.0% | 0 | 25 | 181 | 378/380 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 99.9% | 4,601 | 0 | 0 | 359/380 | 99.8% |

Fixtures first stored less than 174 h before kick-off: 22, first stored at leads (h: fixtures) 162: 1, 163: 3, 164: 10, 165: 4, 167: 2, 168: 2.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 380/380 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 380/380 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2025-04-15T18:25:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-02-03T15:56:33Z).

### Calls, 2024-25

Planned 7,892; stored 7,888; covered by a recorded gap 4; missing 0. Distinct stored snapshot times, any market: 8,073, × 10 units = 80,730 units. `1x2` snapshot times matching no planned call (gap returns, probes): 185. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

380 FINAL fixtures; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 8.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Bournemouth | Newcastle United | 2025-09-20T14:00:00Z | 93 |
| Crystal Palace | Newcastle United | 2026-04-11T14:00:00Z | 371 |
| Nottingham Forest | Aston Villa | 2026-04-11T14:00:00Z | 365 |
| Aston Villa | Sunderland | 2026-04-18T14:00:00Z | 102 |
| Manchester City | Arsenal | 2026-04-18T14:00:00Z | 101 |
| Nottingham Forest | Burnley | 2026-04-18T14:00:00Z | 103 |
| Bournemouth | Crystal Palace | 2026-05-02T14:00:00Z | 282 |
| Aston Villa | Liverpool | 2026-05-17T11:30:00Z | 81 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 22 | 12 |
| h2h | before KO | 65 | 42 |
| totals | before KO | 20 | 20 |
| none | after KO | 61 | 44 |
| none | before KO | 30 | 30 |

### Bookmakers, 2025-26

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 160,511 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 95.8% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 95.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 57.5% | UK retail | none |
| `betway` | 100.0% | 94.7% | UK retail | none |
| `boylesports` | 100.0% | 85.7% | UK retail | none |
| `casumo` | 100.0% | 85.1% | neither | none |
| `coral` | 100.0% | 53.7% | UK retail | none |
| `grosvenor` | 100.0% | 85.1% | neither | none |
| `ladbrokes` | 100.0% | 53.5% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 85.1% | neither | none |
| `paddypower` | 100.0% | 98.9% | UK retail | none |
| `skybet` | 100.0% | 85.3% | UK retail | none |
| `smarkets` | 100.0% | 96.8% | exchange | none |
| `unibet_uk` | 100.0% | 91.5% | UK retail | none |
| `williamhill` | 100.0% | 95.8% | UK retail | none |
| `betfair_sportsbook` | 99.7% | 35.8% | UK retail | `betfair_sb_uk` |
| `matchbook` | 99.5% | 36.9% | exchange | none |
| `livescorebet` | 94.7% | 80.6% | neither | none |
| `virginbet` | 94.7% | 80.6% | neither | none |
| `betfred` | 16.3% | 14.3% | UK retail | `betfred_uk` |
| `pinnacle` | 5.3% | 0.0% | neither | none |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 99.7% | 0 | 1 | 119 | 379/380 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 100.0% | 0 | 60 | 120 | 378/380 | 99.8% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 99.3% | 20,806 | 240 | 1,200 | 339/380 | 99.2% |

Fixtures first stored less than 174 h before kick-off: 38, first stored at leads (h: fixtures) 126: 1, 130: 1, 147: 1, 148: 1, 152: 3, 153: 6, 154: 2, 156: 1, 163: 3, 164: 3, 165: 2, 166: 5, 167: 2, 168: 6, 170: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 379/380 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 379/380 | 99.7% | 99.7% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T06:55:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T16:55:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:55:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-10-20T16:31:34Z).

### Calls, 2025-26

Planned 8,324; stored 8,295; covered by a recorded gap 29; missing 0. Distinct stored snapshot times, any market: 8,463, × 10 units = 84,630 units. `1x2` snapshot times matching no planned call (gap returns, probes): 168. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

