## 2022-23

### Fixtures, 2022-23

1320 FINAL fixtures; 1320 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 14.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Memphis Grizzlies | Boston Celtics | 2022-11-08T02:10:00Z | 12 |
| Denver Nuggets | New York Knicks | 2022-11-17T03:10:00Z | 4 |
| Sacramento Kings | Washington Wizards | 2022-12-24T03:00:00Z | 5 |
| Cleveland Cavaliers | Phoenix Suns | 2023-01-05T00:00:00Z | 3 |
| Washington Wizards | Chicago Bulls | 2023-01-12T00:00:00Z | 1 |
| Utah Jazz | Dallas Mavericks | 2023-02-07T02:00:00Z | 13 |
| Sacramento Kings | Dallas Mavericks | 2023-02-12T03:10:00Z | 1 |
| Atlanta Hawks | Charlotte Hornets | 2023-02-14T00:00:00Z | 6 |
| Philadelphia 76ers | Houston Rockets | 2023-02-14T00:00:00Z | 18 |
| Orlando Magic | Milwaukee Bucks | 2023-03-08T00:00:00Z | 10 |
| Orlando Magic | Milwaukee Bucks | 2023-03-08T00:10:00Z | 3 |
| Boston Celtics | San Antonio Spurs | 2023-03-26T22:00:00Z | 13 |
| Indiana Pacers | Dallas Mavericks | 2023-03-27T23:00:00Z | 17 |
| Minnesota Timberwolves | New Orleans Pelicans | 2023-04-09T19:30:00Z | 17 |

Odds API historical snapshots of these fixtures outside `h2h`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| none | after KO | 49 | 27 |
| none | before KO | 50 | 38 |

### Bookmakers, 2022-23

Share of the 1320 fixtures with the book in any snapshot at or before kick-off, and of the 68,349 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 71.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 66.4% | neither | none |
| `ladbrokes` | 100.0% | 71.8% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 66.5% | neither | none |
| `livescorebet` | 100.0% | 96.9% | neither | none |
| `paddypower` | 100.0% | 85.3% | UK retail | none |
| `unibet_uk` | 100.0% | 66.4% | UK retail | none |
| `virginbet` | 100.0% | 96.9% | neither | none |
| `williamhill` | 99.8% | 76.2% | UK retail | none |
| `matchbook` | 99.5% | 69.4% | exchange | none |
| `coral` | 97.1% | 63.5% | UK retail | none |
| `888sport` | 85.2% | 67.4% | UK retail | `sport888` |
| `betvictor` | 75.5% | 75.8% | UK retail | none |
| `nordicbet` | 44.5% | 29.3% | neither | none |
| `betfair_sportsbook` | 42.4% | 31.8% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 13.3% | 9.6% | neither | none |
| `boylesports` | 0.1% | 0.0% | UK retail | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 158,400 | 100.0% | 0 | 0 | 4 | 1319/1320 | 100.0% |
| KO−121m..KO−480m, max age 60m | 475,200 | 100.0% | 0 | 0 | 0 | 1320/1320 | 99.9% |

Fixtures first stored less than 9 h before kick-off: 74, first stored at leads (h: fixtures) 8: 47, 9: 27.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 1320/1320 | 99.5% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 1320/1320 | 99.5% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 9 (2023-05-11T22:27:23Z, 2023-05-11T23:27:57Z, 2023-05-11T23:57:33Z, 2023-05-12T00:07:27Z, 2023-05-12T00:17:32Z, 2023-05-12T00:27:53Z, 2023-05-12T00:37:37Z, 2023-05-12T00:47:54Z, 2023-05-12T00:57:50Z).

### Calls, 2022-23

Planned 7,973; stored 7,973; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 7,973, × 10 units = 79,730 units. `h2h` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

