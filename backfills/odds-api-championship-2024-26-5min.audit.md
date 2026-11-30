## 2024-25

### Fixtures, 2024-25

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 6.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Sheffield United | Swansea City | 2024-10-01T18:45:00Z | 2 |
| Norwich City | Leeds United | 2024-10-02T18:45:00Z | 1 |
| Blackburn Rovers | Portsmouth | 2024-11-23T15:00:00Z | 186 |
| Portsmouth | Millwall | 2024-11-27T19:45:00Z | 222 |
| Cardiff City | Watford | 2024-12-07T15:00:00Z | 110 |
| Plymouth Argyle | Oxford United | 2024-12-07T15:00:00Z | 82 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 6 | 6 |
| totals | before KO | 11 | 11 |
| none | after KO | 15 | 13 |
| none | before KO | 40 | 32 |

### Bookmakers, 2024-25

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 116,096 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 85.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 89.9% | UK retail | none |
| `betway` | 100.0% | 92.5% | UK retail | none |
| `boylesports` | 100.0% | 82.7% | UK retail | none |
| `casumo` | 100.0% | 83.7% | neither | none |
| `coral` | 100.0% | 88.3% | UK retail | none |
| `grosvenor` | 100.0% | 83.7% | neither | none |
| `ladbrokes` | 100.0% | 88.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 83.7% | neither | none |
| `matchbook` | 100.0% | 62.9% | exchange | none |
| `paddypower` | 100.0% | 97.5% | UK retail | none |
| `unibet_uk` | 100.0% | 83.7% | UK retail | none |
| `williamhill` | 100.0% | 79.9% | UK retail | none |
| `skybet` | 91.8% | 80.8% | UK retail | none |
| `livescorebet` | 89.1% | 76.6% | neither | none |
| `virginbet` | 89.1% | 76.6% | neither | none |
| `betfair_sportsbook` | 84.1% | 42.4% | UK retail | `betfair_sb_uk` |
| `888sport` | 76.1% | 74.1% | UK retail | `sport888` |
| `smarkets` | 71.7% | 70.4% | exchange | none |
| `mrgreen` | 28.3% | 19.6% | neither | none |
| `pinnacle` | 2.0% | 0.0% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 0 | 1 | 551/552 | 100.0% |
| KO−1441m..KO−5760m, max age 360m | 2,384,640 | 98.2% | 43,161 | 660 | 0 | 499/552 | 95.4% |

Fixtures first stored less than 102 h before kick-off: 69, first stored at leads (h: fixtures) 71: 1, 75: 7, 76: 5, 77: 12, 79: 3, 82: 10, 83: 2, 93: 1, 96: 2, 97: 8, 99: 4, 100: 5, 101: 7, 102: 2.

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
| 2025-04-15T18:55:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-02-03T15:56:33Z).

### Calls, 2024-25

Planned 7,170; stored 7,169; covered by a recorded gap 1; missing 0. Distinct stored snapshot times, any market: 7,730, × 10 units = 77,300 units. `1x2` snapshot times matching no planned call (gap returns, probes): 561. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 19.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Charlton Athletic | Millwall | 2025-09-13T11:30:00Z | 2 |
| Oxford United | Leicester City | 2025-09-13T11:30:00Z | 2 |
| Preston North End | Middlesbrough | 2025-09-13T11:30:00Z | 2 |
| Coventry City | Norwich City | 2025-09-13T14:00:00Z | 2 |
| Sheffield Wednesday | Bristol City | 2025-09-13T14:00:00Z | 2 |
| Stoke City | Birmingham City | 2025-09-13T14:00:00Z | 2 |
| Swansea City | Hull City | 2025-09-13T14:00:00Z | 2 |
| Watford | Blackburn Rovers | 2025-09-13T14:00:00Z | 2 |
| West Bromwich Albion | Derby County | 2025-09-13T14:00:00Z | 2 |
| Wrexham AFC | Queens Park Rangers | 2025-09-13T14:00:00Z | 2 |
| Southampton | Portsmouth | 2025-09-14T11:00:00Z | 2 |
| Blackburn Rovers | Ipswich Town | 2025-09-20T14:00:00Z | 266 |
| Charlton Athletic | Portsmouth | 2025-12-06T12:30:00Z | 251 |
| Blackburn Rovers | Sheffield Wednesday | 2025-12-06T15:00:00Z | 268 |
| Sheffield United | Oxford United | 2026-01-04T12:00:00Z | 159 |
| Hull City | Watford | 2026-01-04T15:00:00Z | 184 |
| Portsmouth | Ipswich Town | 2026-01-04T15:00:00Z | 184 |
| Portsmouth | Ipswich Town | 2026-02-03T19:45:00Z | 175 |
| Ipswich Town | Hull City | 2026-02-14T15:00:00Z | 22 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 26 | 14 |
| h2h | before KO | 90 | 31 |
| totals | before KO | 11 | 11 |
| none | after KO | 37 | 30 |
| none | before KO | 31 | 22 |

### Bookmakers, 2025-26

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 135,024 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 77.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 58.1% | UK retail | none |
| `betway` | 100.0% | 82.7% | UK retail | none |
| `boylesports` | 100.0% | 75.6% | UK retail | none |
| `casumo` | 100.0% | 95.0% | neither | none |
| `coral` | 100.0% | 75.2% | UK retail | none |
| `grosvenor` | 100.0% | 95.0% | neither | none |
| `ladbrokes` | 100.0% | 75.2% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 95.0% | neither | none |
| `matchbook` | 100.0% | 55.1% | exchange | none |
| `paddypower` | 100.0% | 81.6% | UK retail | none |
| `smarkets` | 100.0% | 86.8% | exchange | none |
| `williamhill` | 100.0% | 68.5% | UK retail | none |
| `skybet` | 99.8% | 76.7% | UK retail | none |
| `unibet_uk` | 99.8% | 80.9% | UK retail | none |
| `betfair_sportsbook` | 98.4% | 40.6% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 95.7% | 92.3% | neither | none |
| `virginbet` | 95.7% | 92.3% | neither | none |
| `888sport` | 63.0% | 46.6% | UK retail | `sport888` |
| `betfred` | 9.1% | 4.8% | UK retail | `betfred_uk` |
| `pinnacle` | 2.0% | 0.0% | neither | none |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 1 | 551/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 99.9% | 0 | 433 | 16 | 544/552 | 99.8% |
| KO−1441m..KO−5760m, max age 360m | 2,384,640 | 99.7% | 4,405 | 0 | 1,582 | 545/552 | 95.6% |

Fixtures first stored less than 102 h before kick-off: 43, first stored at leads (h: fixtures) 81: 3, 82: 2, 96: 7, 97: 1, 99: 13, 100: 10, 101: 7.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min, counted and aged only: this season is sealed ([ADR-0021](../docs/adr/0021-sealed-holdout-and-one-shot-gate.md)), so no price-derived statistic is reported. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 97.8% | 100.0% | 4.4 | 4.4 | 4.4 | 5.4 |

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T18:40:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |
| 2026-05-01T06:40:38Z | 2026-05-01T06:05:37Z | 2026-05-01T07:20:38Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 4 (2025-10-03T05:51:42Z, 2025-10-20T16:31:34Z, 2025-10-20T19:42:57Z, 2026-04-03T18:01:01Z).

### Calls, 2025-26

Planned 6,753; stored 6,751; covered by a recorded gap 2; missing 0. Distinct stored snapshot times, any market: 7,323, × 10 units = 73,230 units. `1x2` snapshot times matching no planned call (gap returns, probes): 572. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

