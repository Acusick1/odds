## 2021-22

### Games, 2021-22

380 FINAL games; 380 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 27.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Burnley | Tottenham Hotspur | 2021-11-28T14:00:00Z | 239 |
| Brighton and Hove Albion | Tottenham Hotspur | 2021-12-12T14:00:00Z | 190 |
| Brentford | Manchester United | 2021-12-14T19:30:00Z | 217 |
| Burnley | Watford | 2021-12-15T19:30:00Z | 269 |
| Leicester City | Tottenham Hotspur | 2021-12-16T19:30:00Z | 300 |
| Manchester United | Brighton and Hove Albion | 2021-12-18T12:30:00Z | 96 |
| Aston Villa | Burnley | 2021-12-18T15:00:00Z | 136 |
| Southampton | Brentford | 2021-12-18T15:00:00Z | 107 |
| Watford | Crystal Palace | 2021-12-18T15:00:00Z | 107 |
| West Ham United | Norwich City | 2021-12-18T15:00:00Z | 107 |
| Everton | Leicester City | 2021-12-19T12:00:00Z | 108 |
| Liverpool | Leeds United | 2021-12-26T12:30:00Z | 111 |
| Wolverhampton Wanderers | Watford | 2021-12-26T12:30:00Z | 111 |
| Burnley | Everton | 2021-12-26T15:00:00Z | 115 |
| Arsenal | Wolverhampton Wanderers | 2021-12-28T12:30:00Z | 86 |
| Leeds United | Aston Villa | 2021-12-28T17:30:00Z | 87 |
| Everton | Newcastle United | 2021-12-30T19:30:00Z | 163 |
| Leicester City | Norwich City | 2022-01-01T15:00:00Z | 195 |
| Southampton | Newcastle United | 2022-01-02T14:00:00Z | 200 |
| Everton | Leicester City | 2022-01-11T20:00:00Z | 101 |
| Burnley | Leicester City | 2022-01-15T15:00:00Z | 312 |
| Tottenham Hotspur | Arsenal | 2022-01-16T16:30:00Z | 372 |
| Burnley | Watford | 2022-01-18T19:30:00Z | 215 |
| Arsenal | Burnley | 2022-01-22T15:00:00Z | 73 |
| Tottenham Hotspur | West Ham United | 2022-03-20T14:00:00Z | 10 |
| Everton | Brentford | 2022-05-15T13:00:00Z | 66 |
| West Ham United | Manchester City | 2022-05-15T15:30:00Z | 66 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 7 | 7 |
| none | after KO | 1 | 1 |
| none | before KO | 2 | 2 |

### Bookmakers, 2021-22

Share of the 380 games with the book in any snapshot at or before kick-off, and of the 99,213 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 93.6% | UK retail | `sport888` |
| `betclic` | 100.0% | 96.1% | neither | none |
| `betfair_exchange` | 100.0% | 97.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 48.2% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 81.0% | UK retail | none |
| `ladbrokes` | 100.0% | 82.5% | UK retail | `ladbrokes_uk` |
| `marathonbet` | 100.0% | 97.4% | neither | none |
| `matchbook` | 100.0% | 62.3% | exchange | none |
| `paddypower` | 100.0% | 99.4% | UK retail | none |
| `skybet` | 100.0% | 93.4% | UK retail | none |
| `unibet` | 100.0% | 92.1% | neither | none |
| `williamhill` | 100.0% | 94.5% | UK retail | none |
| `coral` | 92.1% | 77.3% | UK retail | none |
| `livescorebet` | 60.8% | 61.2% | neither | none |
| `virginbet` | 60.8% | 61.2% | neither | none |
| `boylesports` | 48.9% | 28.1% | UK retail | none |
| `leovegas` | 43.7% | 38.5% | neither | none |
| `mrgreen` | 41.1% | 37.2% | neither | none |
| `betway` | 33.9% | 9.0% | UK retail | none |
| `casumo` | 32.4% | 28.0% | neither | none |
| `kwiff` | 23.9% | 2.7% | neither | none |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 45,600 | 100.0% | 0 | 9 | 9 | 379/380 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 100.0% | 0 | 0 | 0 | 380/380 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 99.3% | 24,420 | 0 | 0 | 350/380 | 99.1% |

Games first stored less than 174 h before kick-off: 31, first stored at leads (h: games) 134: 1, 137: 3, 139: 2, 140: 1, 150: 4, 152: 1, 155: 1, 160: 5, 162: 2, 164: 10, 168: 1.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 380/380 | 93.4% | 100.0% | 5.0 | 5.0 | 5.0 | 10.0 |
| Usable | 380/380 | 93.4% | 100.0% | 5.0 | 5.0 | 5.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2021-09-11T15:55:00Z | 2021-09-11T15:45:00Z | 2021-09-11T16:05:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 5,772; stored 5,771; covered by a recorded gap 1; missing 0. Distinct stored historical-odds snapshot times, any market: 5,771, × 10 units = 57,710 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

## 2022-23-early

### Games, 2022-23-early

66 FINAL games; 66 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 16.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Liverpool | Crystal Palace | 2022-08-13T14:00:00Z | 2 |
| Chelsea | West Ham United | 2022-09-03T00:00:00Z | 14 |
| Chelsea | West Ham United | 2022-09-04T13:00:00Z | 22 |
| Fulham | Chelsea | 2022-09-10T11:30:00Z | 158 |
| Bournemouth | Brighton and Hove Albion | 2022-09-10T14:00:00Z | 159 |
| Leicester City | Aston Villa | 2022-09-10T14:00:00Z | 158 |
| Liverpool | Wolverhampton Wanderers | 2022-09-10T14:00:00Z | 159 |
| Southampton | Brentford | 2022-09-10T14:00:00Z | 158 |
| Manchester City | Tottenham Hotspur | 2022-09-10T16:30:00Z | 145 |
| Arsenal | Everton | 2022-09-11T13:00:00Z | 159 |
| West Ham United | Newcastle United | 2022-09-11T13:00:00Z | 159 |
| Crystal Palace | Manchester United | 2022-09-11T15:30:00Z | 158 |
| Leeds United | Nottingham Forest | 2022-09-12T19:00:00Z | 140 |
| Brighton and Hove Albion | Crystal Palace | 2022-09-17T14:00:00Z | 29 |
| Manchester United | Leeds United | 2022-09-18T13:00:00Z | 46 |
| Chelsea | Liverpool | 2022-09-18T15:30:00Z | 46 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 3 | 3 |

### Bookmakers, 2022-23-early

Share of the 66 games with the book in any snapshot at or before kick-off, and of the 13,791 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 94.4% | UK retail | `sport888` |
| `betclic` | 100.0% | 97.2% | neither | none |
| `betfair_exchange` | 100.0% | 98.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 59.0% | UK retail | none |
| `boylesports` | 100.0% | 63.4% | UK retail | none |
| `casumo` | 100.0% | 94.5% | neither | none |
| `coral` | 100.0% | 96.0% | UK retail | none |
| `ladbrokes` | 100.0% | 95.9% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 89.0% | neither | none |
| `livescorebet` | 100.0% | 96.5% | neither | none |
| `marathonbet` | 100.0% | 94.7% | neither | none |
| `matchbook` | 100.0% | 66.6% | exchange | none |
| `mrgreen` | 100.0% | 94.5% | neither | none |
| `paddypower` | 100.0% | 99.5% | UK retail | none |
| `skybet` | 100.0% | 95.3% | UK retail | none |
| `unibet` | 100.0% | 94.2% | neither | none |
| `virginbet` | 100.0% | 96.5% | neither | none |
| `williamhill` | 100.0% | 96.5% | UK retail | none |
| `betvictor` | 89.4% | 84.4% | UK retail | none |

### Leads, 2022-23-early

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 7,920 | 100.0% | 0 | 0 | 0 | 66/66 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 87,120 | 99.9% | 0 | 54 | 0 | 60/66 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 570,240 | 97.8% | 12,685 | 0 | 0 | 57/66 | 97.5% |

Games first stored less than 174 h before kick-off: 12, first stored at leads (h: games) 119: 1, 143: 1, 144: 2, 145: 1, 146: 3, 167: 1, 168: 2, 169: 1.

### Near kick-off `betfair_exchange`, 2022-23-early

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 66/66 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |
| Usable | 66/66 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23-early

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2022-08-05T20:55:00Z | 2022-08-05T20:45:00Z | 2022-08-05T21:05:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23-early

Planned 949; stored 948; covered by a recorded gap 1; missing 0. Distinct stored historical-odds snapshot times, any market: 1,005, × 10 units = 10,050 units. `1x2` snapshot times matching no planned call (gap returns, probes): 57. Planned calls that serve only games not yet stored at that time (not listed): 0.

