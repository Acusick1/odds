## 2022-late

### Games, 2022-late

290 FINAL games; 289 with a stored `h2h` snapshot at or before kick-off; 1 without.

| Game | Kick-off |
|---|---|
| Baltimore Orioles v Toronto Blue Jays | 2022-10-05T16:35:00Z |

Listings in stored responses that attached to no event: 26.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Washington Nationals | Philadelphia Phillies | 2022-09-30T23:05:00Z | 4 |
| Washington Nationals | Philadelphia Phillies | 2022-09-30T23:06:00Z | 66 |
| New York Yankees | Baltimore Orioles | 2022-10-01T17:06:00Z | 93 |
| New York Yankees | Baltimore Orioles | 2022-10-01T19:06:00Z | 1 |
| New York Yankees | Baltimore Orioles | 2022-10-01T19:30:00Z | 4 |
| New York Yankees | Baltimore Orioles | 2022-10-02T17:36:00Z | 21 |
| New York Mets | Washington Nationals | 2022-10-03T23:11:00Z | 42 |
| New York Mets | Washington Nationals | 2022-10-03T23:41:00Z | 4 |
| New York Mets | Washington Nationals | 2022-10-03T23:45:00Z | 5 |
| Seattle Mariners | Detroit Tigers | 2022-10-04T22:11:00Z | 138 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-04T23:05:00Z | 1 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-04T23:06:00Z | 74 |
| New York Mets | Washington Nationals | 2022-10-04T23:11:00Z | 16 |
| New York Mets | Washington Nationals | 2022-10-05T00:11:00Z | 9 |
| New York Mets | Washington Nationals | 2022-10-05T00:11:09Z | 22 |
| Seattle Mariners | Detroit Tigers | 2022-10-05T02:11:00Z | 5 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-05T16:35:00Z | 25 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-05T16:37:02Z | 21 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-05T20:00:17Z | 1 |
| Baltimore Orioles | Toronto Blue Jays | 2022-10-05T20:02:00Z | 7 |
| New York Mets | San Diego Padres | 2022-10-07T17:01:00Z | 23 |
| Toronto Blue Jays | Seattle Mariners | 2022-10-07T17:01:00Z | 23 |
| Toronto Blue Jays | Seattle Mariners | 2022-10-09T18:08:00Z | 14 |
| Houston Astros | Seattle Mariners | 2022-10-11T16:00:00Z | 28 |
| New York Yankees | Cleveland Guardians | 2022-10-11T16:00:00Z | 27 |
| New York Yankees | Cleveland Guardians | 2022-10-13T23:37:00Z | 62 |

Odds API historical snapshots of these games outside `h2h`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 105 | 31 |
| none | before KO | 41 | 22 |

### Bookmakers, 2022-late

Share of the 290 games with the book in any snapshot at or before kick-off, and of the 29,632 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 99.7% | 70.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `ladbrokes` | 99.7% | 95.7% | UK retail | `ladbrokes_uk` |
| `marathonbet` | 99.7% | 79.9% | neither | none |
| `nordicbet` | 99.7% | 93.9% | neither | none |
| `paddypower` | 99.7% | 95.5% | UK retail | none |
| `williamhill` | 99.7% | 73.5% | UK retail | none |
| `888sport` | 99.3% | 68.8% | UK retail | `sport888` |
| `casumo` | 99.3% | 68.8% | neither | none |
| `coral` | 99.3% | 77.3% | UK retail | none |
| `mrgreen` | 99.3% | 68.8% | neither | none |
| `betclic` | 97.6% | 94.2% | neither | none |
| `unibet` | 93.8% | 66.5% | neither | none |
| `unibet_uk` | 5.5% | 2.2% | UK retail | none |

### Leads, 2022-late

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 34,800 | 99.0% | 166 | 0 | 166 | 285/290 | 99.0% |
| KO−121m..KO−480m, max age 60m | 104,400 | 96.4% | 2,997 | 0 | 721 | 271/290 | 94.8% |

Games first stored less than 9 h before kick-off: 43, first stored at leads (h: games) -3: 1, 1: 1, 2: 1, 3: 3, 4: 2, 5: 2, 7: 3, 8: 19, 9: 11.

### Near kick-off `betfair_exchange`, 2022-late

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 288/290 | 98.3% | 98.3% | 4.3 | 4.3 | 4.4 | 6.3 |
| Usable | 288/290 | 98.3% | 98.3% | 4.3 | 4.3 | 4.4 | 6.3 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-late

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-late

Planned 2,917; stored 2,911; covered by a recorded gap 0; missing 6. Distinct stored historical-odds snapshot times, any market: 2,943, × 10 units = 29,430 units. `h2h` snapshot times matching no planned call (gap returns, probes): 32. Planned calls that serve only games not yet stored at that time (not listed): 5.

Missing calls: 2022-09-18T08:05:00Z, 2022-10-04T10:00:38Z, 2022-10-05T02:10:38Z, 2022-10-05T08:30:38Z, 2022-10-05T09:30:38Z, 2022-10-05T10:30:38Z

