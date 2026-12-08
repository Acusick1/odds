## 2021-22

### Games, 2021-22

1319 FINAL games; 1319 with a stored `h2h` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 26.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Houston Rockets | Boston Celtics | 2021-10-24T23:10:00Z | 8 |
| Philadelphia 76ers | Chicago Bulls | 2021-11-03T23:10:00Z | 2 |
| Utah Jazz | New Orleans Pelicans | 2021-11-28T02:00:00Z | 43 |
| Sacramento Kings | Memphis Grizzlies | 2021-12-18T03:10:00Z | 3 |
| Philadelphia 76ers | New Orleans Pelicans | 2021-12-20T00:10:00Z | 3 |
| Atlanta Hawks | Cleveland Cavaliers | 2021-12-20T00:40:00Z | 12 |
| Brooklyn Nets | Denver Nuggets | 2021-12-20T00:40:00Z | 3 |
| Philadelphia 76ers | New Orleans Pelicans | 2021-12-20T01:10:00Z | 11 |
| Chicago Bulls | Toronto Raptors | 2021-12-23T01:10:00Z | 17 |
| Phoenix Suns | Golden State Warriors | 2021-12-25T22:00:00Z | 2368 |
| Los Angeles Lakers | Brooklyn Nets | 2021-12-26T01:00:00Z | 2364 |
| Utah Jazz | Dallas Mavericks | 2021-12-26T03:30:00Z | 2396 |
| San Antonio Spurs | Miami Heat | 2021-12-30T01:40:00Z | 30 |
| Denver Nuggets | Golden State Warriors | 2021-12-31T02:40:00Z | 14 |
| Cleveland Cavaliers | Brooklyn Nets | 2022-01-17T20:10:00Z | 36 |
| Cleveland Cavaliers | Brooklyn Nets | 2022-01-17T20:10:27Z | 10 |
| Memphis Grizzlies | Utah Jazz | 2022-01-29T01:10:00Z | 5 |
| New Orleans Pelicans | Denver Nuggets | 2022-01-29T01:10:00Z | 3 |
| Phoenix Suns | Minnesota Timberwolves | 2022-01-29T02:10:00Z | 13 |
| Sacramento Kings | Minnesota Timberwolves | 2022-02-10T03:10:00Z | 37 |
| Miami Heat | Golden State Warriors | 2022-03-23T23:40:00Z | 6 |
| Portland Trail Blazers | Houston Rockets | 2022-03-27T02:00:00Z | 43 |
| Memphis Grizzlies | Phoenix Suns | 2022-04-02T00:10:00Z | 10 |
| Milwaukee Bucks | Chicago Bulls | 2022-04-17T17:00:00Z | 32 |
| Milwaukee Bucks | Chicago Bulls | 2022-04-18T02:00:00Z | 32 |
| Milwaukee Bucks | Chicago Bulls | 2022-04-28T02:00:00Z | 48 |

Odds API historical snapshots of these games outside `h2h`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | before KO | 127 | 55 |

### Bookmakers, 2021-22

Share of the 1319 games with the book in any snapshot at or before kick-off, and of the 68,401 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 86.2% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 84.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `coral` | 100.0% | 76.8% | UK retail | none |
| `ladbrokes` | 100.0% | 72.6% | UK retail | `ladbrokes_uk` |
| `matchbook` | 100.0% | 63.5% | exchange | none |
| `unibet` | 100.0% | 87.3% | neither | none |
| `williamhill` | 100.0% | 71.3% | UK retail | none |
| `nordicbet` | 99.9% | 66.0% | neither | none |
| `marathonbet` | 99.5% | 70.9% | neither | none |
| `paddypower` | 98.9% | 84.9% | UK retail | none |
| `betvictor` | 73.5% | 73.3% | UK retail | none |
| `virginbet` | 72.6% | 54.3% | neither | none |
| `livescorebet` | 72.4% | 54.2% | neither | none |
| `leovegas` | 40.3% | 25.6% | neither | none |
| `mrgreen` | 37.2% | 26.7% | neither | none |
| `casumo` | 29.9% | 21.3% | neither | none |
| `betfred` | 10.4% | 5.9% | UK retail | `betfred_uk` |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 158,280 | 100.0% | 0 | 0 | 0 | 1319/1319 | 100.0% |
| KO−121m..KO−480m, max age 60m | 474,840 | 100.0% | 55 | 0 | 0 | 1318/1319 | 100.0% |

Games first stored less than 9 h before kick-off: 123, first stored at leads (h: games) 7: 1, 8: 70, 9: 52.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 1319/1319 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |
| Usable | 1319/1319 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 8,008; stored 8,008; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 8,008, × 10 units = 80,080 units. `h2h` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

