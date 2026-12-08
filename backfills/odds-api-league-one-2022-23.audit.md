## 2022-23

### Games, 2022-23

444 FINAL games; 444 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 24.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Derby County | Cheltenham | 2022-09-24T14:00:00Z | 56 |
| Lincoln City | Milton Keynes Dons | 2022-09-24T14:00:00Z | 56 |
| Oxford United | Fleetwood Town | 2022-09-24T14:00:00Z | 42 |
| Portsmouth | Bolton | 2022-09-24T14:00:00Z | 56 |
| Shrewsbury Town | Lincoln City | 2022-12-03T15:00:00Z | 86 |
| Accrington Stanley | Portsmouth | 2022-12-10T15:00:00Z | 162 |
| Morecambe | Charlton Athletic | 2022-12-10T15:00:00Z | 159 |
| Oxford United | Barnsley | 2022-12-10T15:00:00Z | 173 |
| Cheltenham | Lincoln City | 2022-12-17T15:00:00Z | 104 |
| Fleetwood Town | Cambridge United | 2022-12-17T15:00:00Z | 105 |
| Peterborough United | Shrewsbury Town | 2022-12-17T15:00:00Z | 83 |
| Port Vale | Accrington Stanley | 2022-12-17T15:00:00Z | 86 |
| Cambridge United | Morecambe | 2023-01-14T15:00:00Z | 74 |
| Bristol Rovers | Wycombe Wanderers | 2023-01-21T15:00:00Z | 86 |
| Lincoln City | Burton Albion | 2023-01-21T15:00:00Z | 101 |
| Morecambe | Port Vale | 2023-01-21T15:00:00Z | 101 |
| Peterborough United | Charlton Athletic | 2023-01-21T15:00:00Z | 128 |
| Burton Albion | Peterborough United | 2023-01-24T19:45:00Z | 73 |
| Cheltenham | Sheffield Wednesday | 2023-01-24T19:45:00Z | 73 |
| Exeter City | Barnsley | 2023-01-24T19:45:00Z | 76 |
| Barnsley | Ipswich Town | 2023-03-25T15:00:00Z | 60 |
| Burton Albion | Cambridge United | 2023-03-25T15:00:00Z | 53 |
| Oxford United | Cheltenham | 2023-03-25T15:00:00Z | 103 |
| Shrewsbury Town | Bristol Rovers | 2023-03-25T15:00:00Z | 64 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | before KO | 12 | 12 |

### Bookmakers, 2022-23

Share of the 444 games with the book in any snapshot at or before kick-off, and of the 59,241 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 93.6% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 75.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `boylesports` | 100.0% | 59.1% | UK retail | none |
| `casumo` | 100.0% | 85.7% | neither | none |
| `coral` | 100.0% | 74.1% | UK retail | none |
| `ladbrokes` | 100.0% | 75.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 85.6% | neither | none |
| `mrgreen` | 100.0% | 85.7% | neither | none |
| `paddypower` | 100.0% | 99.7% | UK retail | none |
| `skybet` | 100.0% | 75.2% | UK retail | none |
| `virginbet` | 100.0% | 75.1% | neither | none |
| `williamhill` | 100.0% | 83.3% | UK retail | none |
| `betway` | 99.3% | 82.4% | UK retail | none |
| `matchbook` | 99.3% | 45.4% | exchange | none |
| `livescorebet` | 98.0% | 73.1% | neither | none |
| `betvictor` | 91.0% | 77.0% | UK retail | none |
| `unibet_uk` | 88.7% | 75.7% | UK retail | none |
| `betfair_sportsbook` | 44.6% | 24.5% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 22.7% | 18.7% | neither | none |
| `betclic` | 19.6% | 14.1% | neither | none |
| `unibet` | 14.2% | 9.8% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 53,280 | 100.0% | 0 | 0 | 4 | 442/444 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 586,080 | 100.0% | 0 | 0 | 0 | 444/444 | 100.0% |
| KO−1441m..KO−2520m, max age 360m | 479,520 | 100.0% | 0 | 0 | 0 | 444/444 | 99.8% |

Games first stored less than 48 h before kick-off: 1, first stored at leads (h: games) 42: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 444/444 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 444/444 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2022-12-30T17:46:30Z, 2022-12-30T18:06:58Z).

### Calls, 2022-23

Planned 3,530; stored 3,530; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 3,572, × 10 units = 35,720 units. `1x2` snapshot times matching no planned call (gap returns, probes): 42. Planned calls that serve only games not yet stored at that time (not listed): 0.

