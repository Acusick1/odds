## 2024-25

### Fixtures, 2024-25

1321 FINAL fixtures; 1321 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 10.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| New York Knicks | Atlanta Hawks | 2024-12-10T22:00:00Z | 2 |
| Brooklyn Nets | Oklahoma City Thunder | 2025-02-26T00:30:00Z | 4 |
| New York Knicks | Detroit Pistons | 2025-04-19T17:10:00Z | 56 |
| Indiana Pacers | Milwaukee Bucks | 2025-04-19T23:10:00Z | 11 |
| Miami Heat | Cleveland Cavaliers | 2025-04-29T02:00:00Z | 17 |
| Milwaukee Bucks | Indiana Pacers | 2025-05-03T02:00:00Z | 3 |
| Cleveland Cavaliers | Indiana Pacers | 2025-05-03T23:00:00Z | 11 |
| Denver Nuggets | Los Angeles Clippers | 2025-05-04T01:35:00Z | 25 |
| Cleveland Cavaliers | Indiana Pacers | 2025-05-04T17:00:00Z | 56 |
| Cleveland Cavaliers | Indiana Pacers | 2025-05-05T23:00:00Z | 10 |

Odds API historical snapshots of these fixtures outside `h2h`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| totals | before KO | 6 | 6 |
| none | after KO | 185 | 123 |
| none | before KO | 10577 | 637 |

### Bookmakers, 2024-25

Share of the 1321 fixtures with the book in any snapshot at or before kick-off, and of the 158,135 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 68.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 73.2% | UK retail | none |
| `paddypower` | 100.0% | 77.3% | UK retail | none |
| `williamhill` | 100.0% | 76.2% | UK retail | none |
| `coral` | 99.9% | 62.3% | UK retail | none |
| `ladbrokes` | 99.9% | 62.3% | UK retail | `ladbrokes_uk` |
| `888sport` | 94.9% | 78.0% | UK retail | `sport888` |
| `matchbook` | 94.9% | 47.4% | exchange | none |
| `smarkets` | 91.3% | 67.2% | exchange | none |
| `boylesports` | 84.0% | 38.3% | UK retail | none |
| `betfair_sportsbook` | 74.2% | 33.2% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 66.4% | 44.3% | neither | none |
| `virginbet` | 66.4% | 44.3% | neither | none |
| `unibet_uk` | 66.2% | 44.3% | UK retail | none |
| `leovegas` | 66.2% | 44.2% | neither | none |
| `casumo` | 43.8% | 30.1% | neither | none |
| `grosvenor` | 43.8% | 30.1% | neither | none |
| `betvictor` | 1.5% | 0.6% | UK retail | none |
| `pinnacle` | 0.5% | 0.0% | neither | none |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 158,520 | 99.9% | 0 | 20 | 86 | 1316/1321 | 99.9% |
| KO−121m..KO−480m, max age 60m | 475,560 | 99.9% | 0 | 50 | 304 | 1319/1321 | 99.9% |

Fixtures first stored less than 9 h before kick-off: 41, first stored at leads (h: fixtures) 8: 29, 9: 12.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 1321/1321 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 1321/1321 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 3.

| Planned | Returned | Next |
|---|---|---|
| 2024-11-30T02:45:38Z | 2024-11-30T02:35:38Z | 2024-11-30T02:50:38Z |
| 2025-01-19T01:35:38Z | 2025-01-19T01:25:38Z | 2025-01-19T01:40:37Z |
| 2025-04-15T18:25:38Z | 2025-04-15T18:00:38Z | 2025-04-15T22:25:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-02-03T15:56:33Z).

### Calls, 2024-25

Planned 14,249; stored 14,229; covered by a recorded gap 19; missing 1. Distinct stored snapshot times, any market: 14,231, × 10 units = 142,310 units. `h2h` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

Missing calls: 2024-11-30T02:35:38Z

## 2025-26

### Fixtures, 2025-26

1322 FINAL fixtures; 1322 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 8.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Philadelphia 76ers | Orlando Magic | 2025-10-27T23:00:00Z | 1 |
| Charlotte Hornets | San Antonio Spurs | 2026-01-31T20:10:00Z | 5 |
| San Antonio Spurs | Orlando Magic | 2026-02-01T21:10:00Z | 43 |
| Charlotte Hornets | New Orleans Pelicans | 2026-02-03T00:10:00Z | 51 |
| Memphis Grizzlies | Minnesota Timberwolves | 2026-02-03T02:40:00Z | 48 |
| Boston Celtics | Minnesota Timberwolves | 2026-04-01T00:13:00Z | 3 |
| Charlotte Hornets | Miami Heat | 2026-04-15T23:40:00Z | 3 |
| Oklahoma City Thunder | New York Knicks | 2026-06-04T00:40:00Z | 93 |

Odds API historical snapshots of these fixtures outside `h2h`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| totals | before KO | 10 | 10 |
| none | after KO | 260 | 158 |
| none | before KO | 5441 | 103 |

### Bookmakers, 2025-26

Share of the 1322 fixtures with the book in any snapshot at or before kick-off, and of the 130,570 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 76.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 62.5% | UK retail | none |
| `boylesports` | 100.0% | 82.2% | UK retail | none |
| `coral` | 100.0% | 72.2% | UK retail | none |
| `ladbrokes` | 100.0% | 72.2% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 80.1% | neither | none |
| `virginbet` | 100.0% | 80.1% | neither | none |
| `williamhill` | 100.0% | 86.5% | UK retail | none |
| `betvictor` | 99.9% | 54.8% | UK retail | none |
| `paddypower` | 99.9% | 90.4% | UK retail | none |
| `leovegas` | 99.8% | 79.6% | neither | none |
| `smarkets` | 99.7% | 79.2% | exchange | none |
| `unibet_uk` | 98.9% | 92.7% | UK retail | none |
| `betfair_sportsbook` | 96.4% | 66.4% | UK retail | `betfair_sb_uk` |
| `matchbook` | 94.7% | 64.8% | exchange | none |
| `skybet` | 84.9% | 76.7% | UK retail | none |
| `888sport` | 77.2% | 70.9% | UK retail | `sport888` |
| `pinnacle` | 0.2% | 0.0% | neither | none |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 158,640 | 100.0% | 0 | 0 | 32 | 1295/1322 | 100.0% |
| KO−121m..KO−480m, max age 60m | 475,920 | 100.0% | 141 | 0 | 0 | 1321/1322 | 99.9% |

Fixtures first stored less than 9 h before kick-off: 62, first stored at leads (h: fixtures) 6: 1, 8: 40, 9: 21.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 1322/1322 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 1322/1322 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 8 (2026-01-06T00:01:01Z, 2026-01-07T00:01:02Z, 2026-01-08T00:01:04Z, 2026-01-15T00:01:10Z, 2026-01-17T00:01:06Z, 2026-01-20T00:01:02Z, 2026-04-03T23:01:02Z, 2026-04-04T00:01:05Z).

### Calls, 2025-26

Planned 14,771; stored 14,771; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 14,772, × 10 units = 147,720 units. `h2h` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

