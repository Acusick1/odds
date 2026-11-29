## 2024-25

### Fixtures, 2024-25

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 20.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Stockport County FC | Wycombe Wanderers | 2024-10-12T14:00:00Z | 8 |
| Birmingham City | Stevenage | 2024-11-16T15:00:00Z | 7 |
| Charlton Athletic | Peterborough United | 2024-11-16T15:00:00Z | 7 |
| Leyton Orient | Mansfield Town | 2024-11-16T15:00:00Z | 7 |
| Reading | Shrewsbury Town | 2024-11-16T15:00:00Z | 7 |
| Rotherham United | Bolton Wanderers | 2024-11-16T15:00:00Z | 7 |
| Wigan Athletic | Burton Albion | 2024-11-16T15:00:00Z | 7 |
| Wycombe Wanderers | Huddersfield Town | 2024-11-16T15:00:00Z | 7 |
| Blackpool | Rotherham United | 2024-12-07T15:00:00Z | 154 |
| Bristol Rovers | Bolton Wanderers | 2024-12-07T15:00:00Z | 132 |
| Crawley Town | Stevenage | 2024-12-07T15:00:00Z | 146 |
| Crawley Town | Charlton Athletic | 2025-01-01T15:00:00Z | 133 |
| Wigan Athletic | Huddersfield Town | 2025-01-01T15:00:00Z | 133 |
| Blackpool | Cambridge United | 2025-01-11T15:00:00Z | 112 |
| Northampton Town | Barnsley | 2025-01-11T15:00:00Z | 74 |
| Peterborough United | Exeter City | 2025-01-11T15:00:00Z | 64 |
| Shrewsbury Town | Huddersfield Town | 2025-01-11T15:00:00Z | 74 |
| Stevenage | Burton Albion | 2025-01-11T15:00:00Z | 112 |
| Exeter City | Mansfield Town | 2025-01-14T19:45:00Z | 54 |
| Mansfield Town | Leyton Orient | 2025-03-22T15:00:00Z | 64 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 9 | 9 |
| none | after KO | 13 | 10 |
| none | before KO | 30 | 24 |

### Bookmakers, 2024-25

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 70,182 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 78.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 91.5% | UK retail | none |
| `betway` | 100.0% | 96.6% | UK retail | none |
| `boylesports` | 100.0% | 82.8% | UK retail | none |
| `casumo` | 100.0% | 92.5% | neither | none |
| `coral` | 100.0% | 75.3% | UK retail | none |
| `grosvenor` | 100.0% | 92.5% | neither | none |
| `ladbrokes` | 100.0% | 75.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 92.5% | neither | none |
| `matchbook` | 100.0% | 59.9% | exchange | none |
| `paddypower` | 100.0% | 98.7% | UK retail | none |
| `skybet` | 100.0% | 90.3% | UK retail | none |
| `unibet_uk` | 100.0% | 92.4% | UK retail | none |
| `williamhill` | 100.0% | 84.9% | UK retail | none |
| `betfair_sportsbook` | 93.8% | 53.5% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 88.6% | 83.1% | neither | none |
| `virginbet` | 88.6% | 83.1% | neither | none |
| `888sport` | 72.3% | 67.7% | UK retail | `sport888` |
| `smarkets` | 71.9% | 72.8% | exchange | none |
| `mrgreen` | 28.8% | 22.2% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 4,769,280 | 83.2% | 799,452 | 2,760 | 0 | 78/552 | 51.6% |

Fixtures first stored less than 174 h before kick-off: 493, first stored at leads (h: fixtures) 66: 1, 71: 53, 72: 3, 73: 1, 74: 14, 77: 5, 79: 6, 80: 4, 95: 3, 97: 2, 103: 6, 112: 2, 113: 2, 114: 7, 115: 9, 117: 1, 119: 2, 130: 1, 132: 3, 137: 1, 138: 11, 142: 1, 143: 6, 144: 11, 145: 10, 146: 2, 148: 13, 151: 1, 156: 1, 159: 2, 160: 29, 161: 12, 162: 162, 163: 12, 164: 7, 165: 47, 166: 4, 167: 2, 168: 24, 169: 1, 170: 9.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 552/552 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2025-04-15T19:55:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 5,242; stored 5,241; covered by a recorded gap 1; missing 0. Distinct stored snapshot times, any market: 5,242, × 10 units = 52,420 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 38.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Rotherham United | Burton Albion | 2025-08-19T18:45:00Z | 88 |
| Blackpool | Luton | 2025-09-06T14:00:00Z | 17 |
| Cardiff City | Burton Albion | 2025-09-06T14:00:00Z | 22 |
| Reading | Northampton Town | 2025-09-06T14:00:00Z | 15 |
| Stevenage | Barnsley | 2025-09-06T14:00:00Z | 15 |
| Barnsley | Cardiff City | 2025-10-11T14:00:00Z | 23 |
| Bradford City | Lincoln City | 2025-10-11T14:00:00Z | 19 |
| Luton | Huddersfield Town | 2025-10-11T14:00:00Z | 23 |
| Mansfield Town | Plymouth Argyle | 2025-10-11T14:00:00Z | 23 |
| Peterborough United | Stevenage | 2025-10-11T14:00:00Z | 23 |
| Barnsley | Northampton Town | 2025-11-15T15:00:00Z | 21 |
| Cardiff City | Huddersfield Town | 2025-11-15T15:00:00Z | 3 |
| Mansfield Town | Peterborough United | 2025-11-15T15:00:00Z | 23 |
| Plymouth Argyle | Bradford City | 2025-11-15T15:00:00Z | 15 |
| Stevenage | Bolton Wanderers | 2025-11-15T15:00:00Z | 23 |
| Wigan Athletic | Reading | 2025-11-15T15:00:00Z | 23 |
| Wimbledon | Stockport County FC | 2025-11-15T15:00:00Z | 21 |
| Exeter City | Burton Albion | 2025-11-22T12:30:00Z | 89 |
| Port Vale | Bradford City | 2025-12-09T19:45:00Z | 143 |
| Doncaster Rovers | Luton | 2026-01-04T15:00:00Z | 180 |
| Port Vale | Barnsley | 2026-01-04T15:00:00Z | 180 |
| Rotherham United | Mansfield Town | 2026-01-04T15:00:00Z | 180 |
| Stevenage | Leyton Orient | 2026-01-04T15:00:00Z | 180 |
| Bradford City | Rotherham United | 2026-01-10T15:00:00Z | 159 |
| Burton Albion | Doncaster Rovers | 2026-01-10T15:00:00Z | 112 |
| Exeter City | Lincoln City | 2026-01-10T15:00:00Z | 89 |
| Mansfield Town | Reading | 2026-01-10T15:00:00Z | 134 |
| Wimbledon | Blackpool | 2026-01-10T15:00:00Z | 84 |
| Port Vale | Wimbledon | 2026-01-27T19:45:00Z | 163 |
| Stevenage | Barnsley | 2026-02-10T19:45:00Z | 135 |
| Doncaster Rovers | Port Vale | 2026-02-14T15:00:00Z | 87 |
| Doncaster Rovers | Luton | 2026-02-24T19:45:00Z | 82 |
| Peterborough United | Port Vale | 2026-03-07T15:00:00Z | 69 |
| Stockport County FC | Mansfield Town | 2026-03-07T15:00:00Z | 69 |
| Port Vale | Bradford City | 2026-03-10T19:45:00Z | 123 |
| Bradford City | Plymouth Argyle | 2026-03-28T15:00:00Z | 58 |
| Cardiff City | Port Vale | 2026-04-03T14:00:00Z | 3 |
| Bradford City | Plymouth Argyle | 2026-04-14T18:45:00Z | 6 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 4 | 2 |
| h2h | before KO | 96 | 17 |
| none | after KO | 25 | 19 |
| none | before KO | 8 | 8 |

### Bookmakers, 2025-26

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 86,371 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 73.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 57.2% | UK retail | none |
| `betway` | 100.0% | 82.8% | UK retail | none |
| `boylesports` | 100.0% | 76.6% | UK retail | none |
| `casumo` | 100.0% | 94.6% | neither | none |
| `coral` | 100.0% | 66.8% | UK retail | none |
| `grosvenor` | 100.0% | 94.6% | neither | none |
| `ladbrokes` | 100.0% | 66.8% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 94.6% | neither | none |
| `matchbook` | 100.0% | 52.1% | exchange | none |
| `paddypower` | 100.0% | 83.8% | UK retail | none |
| `smarkets` | 100.0% | 90.7% | exchange | none |
| `williamhill` | 100.0% | 75.6% | UK retail | none |
| `unibet_uk` | 99.8% | 78.5% | UK retail | none |
| `skybet` | 99.5% | 80.3% | UK retail | none |
| `betfair_sportsbook` | 95.3% | 48.4% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 93.3% | 87.7% | neither | none |
| `virginbet` | 93.3% | 87.7% | neither | none |
| `888sport` | 64.9% | 48.7% | UK retail | `sport888` |
| `betfred` | 9.6% | 7.9% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 56 | 3 | 551/552 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 4,769,280 | 94.4% | 251,532 | 1,260 | 12,326 | 57/552 | 63.0% |

Fixtures first stored less than 174 h before kick-off: 511, first stored at leads (h: fixtures) 70: 1, 71: 7, 73: 1, 74: 1, 85: 2, 88: 1, 90: 3, 95: 1, 97: 1, 99: 1, 101: 3, 103: 1, 112: 1, 119: 1, 120: 1, 122: 1, 124: 1, 126: 2, 138: 2, 146: 1, 160: 3, 162: 269, 163: 7, 164: 3, 165: 19, 166: 6, 167: 102, 168: 60, 169: 9.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 97.8% | 100.0% | 4.4 | 4.4 | 4.4 | 5.4 |
| Usable | 552/552 | 97.8% | 100.0% | 4.4 | 4.4 | 4.4 | 5.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T07:55:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T18:55:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:40:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2025-10-20T16:31:34Z, 2025-10-20T19:58:06Z).

### Calls, 2025-26

Planned 5,580; stored 5,577; covered by a recorded gap 3; missing 0. Distinct stored snapshot times, any market: 5,580, × 10 units = 55,800 units. `1x2` snapshot times matching no planned call (gap returns, probes): 3. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

