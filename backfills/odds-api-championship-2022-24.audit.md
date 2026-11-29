## 2022-23

### Fixtures, 2022-23

98 FINAL fixtures; 98 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 10.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Preston North End | Blackpool | 2023-04-01T11:30:00Z | 1 |
| Bristol City | Reading | 2023-04-01T14:00:00Z | 1 |
| Huddersfield Town | Middlesbrough | 2023-04-01T14:00:00Z | 1 |
| Hull City | Rotherham United | 2023-04-01T14:00:00Z | 1 |
| Wigan Athletic | Queens Park Rangers | 2023-04-01T14:00:00Z | 1 |
| Rotherham United | West Bromwich | 2023-04-07T12:00:00Z | 1 |
| Blackpool | Cardiff City | 2023-04-07T14:00:00Z | 1 |
| Reading | Birmingham City | 2023-04-07T14:00:00Z | 1 |
| Sheffield United | Wigan Athletic | 2023-04-07T14:00:00Z | 1 |
| Watford | Huddersfield Town | 2023-04-07T14:00:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 1 | 1 |
| none | after KO | 1 | 1 |
| none | before KO | 1 | 1 |

### Bookmakers, 2022-23

Share of the 98 fixtures with the book in any snapshot at or before kick-off, and of the 20,732 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 96.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 95.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 48.7% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 93.6% | UK retail | none |
| `boylesports` | 100.0% | 57.7% | UK retail | none |
| `casumo` | 100.0% | 64.3% | neither | none |
| `coral` | 100.0% | 79.4% | UK retail | none |
| `ladbrokes` | 100.0% | 80.1% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 64.3% | neither | none |
| `livescorebet` | 100.0% | 79.3% | neither | none |
| `mrgreen` | 100.0% | 64.3% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 82.3% | UK retail | none |
| `unibet_uk` | 100.0% | 64.3% | UK retail | none |
| `virginbet` | 100.0% | 79.3% | neither | none |
| `williamhill` | 100.0% | 95.5% | UK retail | none |
| `betvictor` | 81.6% | 68.5% | UK retail | none |
| `matchbook` | 64.3% | 19.3% | exchange | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 11,760 | 100.0% | 0 | 0 | 5 | 97/98 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 129,360 | 100.0% | 0 | 0 | 0 | 98/98 | 100.0% |
| KO−1441m..KO−5760m, max age 360m | 423,360 | 100.0% | 0 | 0 | 0 | 98/98 | 100.0% |

Fixtures first stored less than 102 h before kick-off: 12, first stored at leads (h: fixtures) 96: 2, 98: 1, 99: 9.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 98/98 | 100.0% | 100.0% | 4.3 | 4.3 | 4.3 | 4.4 |
| Usable | 98/98 | 100.0% | 100.0% | 4.3 | 4.3 | 4.3 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 1,252; stored 1,252; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 1,252, × 10 units = 12,520 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2023-24

### Fixtures, 2023-24

552 FINAL fixtures; 552 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 10.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Huddersfield Town | Rotherham United | 2023-09-16T14:00:00Z | 1 |
| Huddersfield Town | Stoke City | 2023-09-20T18:45:00Z | 1 |
| Millwall | Rotherham United | 2023-09-20T18:45:00Z | 1 |
| Rotherham United | Ipswich Town | 2023-10-20T16:20:00Z | 1 |
| Rotherham United | Ipswich Town | 2023-10-20T19:00:00Z | 18 |
| West Bromwich | Stoke City | 2023-12-16T15:00:00Z | 107 |
| Queens Park Rangers | Watford | 2024-01-13T15:00:00Z | 237 |
| Birmingham City | Middlesbrough | 2024-01-27T15:00:00Z | 111 |
| Southampton | Preston North End | 2024-03-06T19:45:00Z | 192 |
| Leicester City | Southampton | 2024-03-15T20:00:00Z | 117 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 2 | 2 |
| h2h | before KO | 11 | 11 |
| none | after KO | 1 | 1 |
| none | before KO | 24 | 24 |

### Bookmakers, 2023-24

Share of the 552 fixtures with the book in any snapshot at or before kick-off, and of the 123,053 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.4% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 85.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 93.0% | UK retail | none |
| `betway` | 100.0% | 93.2% | UK retail | none |
| `boylesports` | 100.0% | 66.9% | UK retail | none |
| `casumo` | 100.0% | 69.3% | neither | none |
| `coral` | 100.0% | 75.6% | UK retail | none |
| `leovegas` | 100.0% | 69.2% | neither | none |
| `livescorebet` | 100.0% | 81.6% | neither | none |
| `matchbook` | 100.0% | 59.3% | exchange | none |
| `mrgreen` | 100.0% | 69.3% | neither | none |
| `paddypower` | 100.0% | 99.7% | UK retail | none |
| `skybet` | 100.0% | 83.8% | UK retail | none |
| `unibet_uk` | 100.0% | 69.3% | UK retail | none |
| `virginbet` | 100.0% | 81.6% | neither | none |
| `williamhill` | 100.0% | 85.7% | UK retail | none |
| `ladbrokes` | 99.1% | 74.9% | UK retail | `ladbrokes_uk` |
| `grosvenor` | 76.1% | 55.0% | neither | none |
| `betfair_sportsbook` | 12.5% | 8.6% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 66,240 | 100.0% | 0 | 0 | 0 | 552/552 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 728,640 | 100.0% | 0 | 0 | 60 | 551/552 | 100.0% |
| KO−1441m..KO−5760m, max age 360m | 2,384,640 | 100.0% | 131 | 0 | 0 | 551/552 | 98.8% |

Fixtures first stored less than 102 h before kick-off: 13, first stored at leads (h: fixtures) 94: 1, 96: 2, 99: 10.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 552/552 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 552/552 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 6,581; stored 6,581; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 6,581, × 10 units = 65,810 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

