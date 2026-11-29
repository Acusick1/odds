## 2024-25

### Fixtures, 2024-25

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 22.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Wimbledon | Accrington Stanley | 2024-09-28T14:00:00Z | 173 |
| Tranmere Rovers | Fleetwood Town | 2024-11-16T15:00:00Z | 7 |
| Walsall | Gillingham | 2024-11-16T15:00:00Z | 7 |
| Bradford City | Accrington Stanley | 2024-11-23T15:00:00Z | 167 |
| Fleetwood Town | Milton Keynes Dons | 2024-11-23T15:00:00Z | 173 |
| Salford City | Bromley FC | 2024-11-23T15:00:00Z | 173 |
| Carlisle United | Crewe Alexandra | 2024-12-03T19:45:00Z | 56 |
| Barrow | Milton Keynes Dons | 2024-12-07T15:00:00Z | 152 |
| Newport County | Carlisle United | 2024-12-07T15:00:00Z | 122 |
| Notts County | Colchester United | 2024-12-07T15:00:00Z | 150 |
| Tranmere Rovers | Accrington Stanley | 2024-12-26T15:00:00Z | 182 |
| Cheltenham Town | Walsall | 2025-01-04T12:30:00Z | 168 |
| Chesterfield FC | Gillingham | 2025-01-05T15:00:00Z | 244 |
| Fleetwood Town | Wimbledon | 2025-01-05T15:00:00Z | 244 |
| Newport County | Morecambe | 2025-01-05T15:00:00Z | 269 |
| Grimsby Town | Notts County | 2025-01-11T12:30:00Z | 131 |
| Carlisle United | Milton Keynes Dons | 2025-01-11T15:00:00Z | 74 |
| Gillingham | Fleetwood Town | 2025-01-11T15:00:00Z | 137 |
| Port Vale | Barrow | 2025-01-11T15:00:00Z | 74 |
| Wimbledon | Cheltenham Town | 2025-01-11T15:00:00Z | 137 |
| Colchester United | Port Vale | 2025-01-28T19:45:00Z | 55 |
| Salford City | Doncaster Rovers | 2025-03-22T15:00:00Z | 90 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 16 | 16 |
| none | after KO | 7 | 6 |
| none | before KO | 58 | 22 |

### Bookmakers, 2024-25

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 74,477 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 71.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 90.2% | UK retail | none |
| `betway` | 100.0% | 96.9% | UK retail | none |
| `boylesports` | 100.0% | 83.3% | UK retail | none |
| `casumo` | 100.0% | 87.9% | neither | none |
| `coral` | 100.0% | 78.0% | UK retail | none |
| `grosvenor` | 100.0% | 87.9% | neither | none |
| `ladbrokes` | 100.0% | 78.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 87.9% | neither | none |
| `matchbook` | 100.0% | 61.3% | exchange | none |
| `paddypower` | 100.0% | 99.3% | UK retail | none |
| `skybet` | 100.0% | 88.2% | UK retail | none |
| `unibet_uk` | 100.0% | 87.9% | UK retail | none |
| `williamhill` | 100.0% | 84.9% | UK retail | none |
| `betfair_sportsbook` | 94.7% | 54.6% | UK retail | `betfair_sb_uk` |
| `888sport` | 91.8% | 81.2% | UK retail | `sport888` |
| `livescorebet` | 87.3% | 78.7% | neither | none |
| `virginbet` | 87.3% | 78.7% | neither | none |
| `smarkets` | 70.5% | 71.1% | exchange | none |
| `mrgreen` | 29.5% | 21.0% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 99.9% | 0 | 5 | 34 | 551/552 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 4,769,280 | 85.6% | 687,651 | 120 | 840 | 74/552 | 40.8% |

Fixtures first stored less than 174 h before kick-off: 498, first stored at leads (h: fixtures) 71: 67, 79: 2, 81: 4, 83: 2, 85: 4, 95: 1, 97: 1, 104: 1, 109: 1, 119: 6, 126: 3, 127: 2, 128: 1, 131: 1, 132: 2, 134: 1, 137: 2, 138: 11, 139: 5, 143: 9, 149: 11, 151: 1, 154: 1, 156: 1, 159: 3, 160: 43, 161: 9, 162: 244, 163: 1, 165: 8, 166: 6, 167: 11, 168: 14, 170: 3, 171: 15, 173: 1.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 99.8% | 99.8% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 552/552 | 99.8% | 99.8% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2025-04-15T18:05:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2024-25

Planned 5,571; stored 5,563; covered by a recorded gap 8; missing 0. Distinct stored snapshot times, any market: 5,563, × 10 units = 55,630 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 23.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Accrington Stanley | Tranmere Rovers | 2025-08-19T18:45:00Z | 84 |
| Swindon Town | Notts County | 2025-09-21T18:45:00Z | 1 |
| Swindon Town | Notts County | 2025-10-11T14:00:00Z | 57 |
| Barnet | Crewe Alexandra | 2026-01-04T15:00:00Z | 158 |
| Barrow | Bristol Rovers | 2026-01-04T15:00:00Z | 158 |
| Bromley FC | Oldham Athletic | 2026-01-04T15:00:00Z | 137 |
| Cambridge United | Grimsby Town | 2026-01-04T15:00:00Z | 158 |
| Colchester United | Accrington Stanley | 2026-01-04T15:00:00Z | 158 |
| Harrogate Town | Swindon Town | 2026-01-04T15:00:00Z | 137 |
| Newport County | Tranmere Rovers | 2026-01-04T15:00:00Z | 158 |
| Notts County | Gillingham | 2026-01-04T15:00:00Z | 137 |
| Salford City | Shrewsbury Town | 2026-01-04T15:00:00Z | 133 |
| Walsall | Fleetwood Town | 2026-01-04T15:00:00Z | 118 |
| Gillingham | Milton Keynes Dons | 2026-01-10T12:30:00Z | 63 |
| Accrington Stanley | Barnet | 2026-01-10T15:00:00Z | 73 |
| Chesterfield FC | Colchester United | 2026-01-10T15:00:00Z | 63 |
| Fleetwood Town | Cheltenham Town | 2026-01-10T15:00:00Z | 79 |
| Oldham Athletic | Notts County | 2026-01-10T15:00:00Z | 83 |
| Grimsby Town | Salford City | 2026-01-20T19:45:00Z | 87 |
| Barrow | Oldham Athletic | 2026-01-27T19:45:00Z | 140 |
| Cheltenham Town | Gillingham | 2026-01-27T19:45:00Z | 140 |
| Cambridge United | Grimsby Town | 2026-03-24T19:45:00Z | 132 |
| Chesterfield FC | Grimsby Town | 2026-03-28T15:00:00Z | 58 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 2 | 2 |
| h2h | before KO | 57 | 29 |
| none | after KO | 10 | 10 |
| none | before KO | 30 | 18 |

### Bookmakers, 2025-26

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 76,985 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 75.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 65.4% | UK retail | none |
| `betway` | 100.0% | 86.0% | UK retail | none |
| `boylesports` | 100.0% | 79.1% | UK retail | none |
| `casumo` | 100.0% | 94.6% | neither | none |
| `coral` | 100.0% | 73.2% | UK retail | none |
| `grosvenor` | 100.0% | 94.6% | neither | none |
| `ladbrokes` | 100.0% | 73.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 94.6% | neither | none |
| `matchbook` | 100.0% | 56.5% | exchange | none |
| `paddypower` | 100.0% | 88.6% | UK retail | none |
| `smarkets` | 100.0% | 94.6% | exchange | none |
| `unibet_uk` | 100.0% | 84.0% | UK retail | none |
| `williamhill` | 100.0% | 80.9% | UK retail | none |
| `888sport` | 99.8% | 80.8% | UK retail | `sport888` |
| `skybet` | 99.3% | 83.6% | UK retail | none |
| `betfair_sportsbook` | 94.7% | 50.3% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 93.7% | 88.0% | neither | none |
| `virginbet` | 93.7% | 88.0% | neither | none |
| `betfred` | 7.6% | 6.7% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 56 | 2 | 551/552 | 99.8% |
| KO−1441m..KO−10080m, max age 360m | 4,769,280 | 94.9% | 237,091 | 910 | 3,600 | 68/552 | 58.1% |

Fixtures first stored less than 174 h before kick-off: 527, first stored at leads (h: fixtures) 71: 14, 95: 1, 101: 2, 119: 1, 126: 8, 127: 1, 132: 1, 143: 2, 146: 1, 156: 1, 157: 1, 159: 2, 160: 8, 161: 10, 162: 251, 163: 1, 165: 13, 166: 12, 167: 80, 168: 84, 169: 11, 170: 10, 171: 11, 174: 1.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 97.8% | 100.0% | 4.4 | 4.4 | 4.4 | 5.4 |
| Usable | 552/552 | 97.8% | 100.0% | 4.4 | 4.4 | 4.4 | 5.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T07:55:38Z | 2025-10-20T06:45:38Z | 2025-10-20T09:29:52Z |
| 2025-10-20T18:40:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2025-10-20T16:31:34Z, 2025-10-20T19:42:57Z).

### Calls, 2025-26

Planned 5,162; stored 5,160; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 5,162, × 10 units = 51,620 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

