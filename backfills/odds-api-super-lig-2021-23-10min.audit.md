## 2021-22

### Games, 2021-22

380 FINAL games; 378 with a stored `1x2` snapshot at or before kick-off; 2 without.

| Game | Kick-off |
|---|---|
| Çaykur Rizespor v Antalyaspor | 2022-01-20T14:00:00Z |
| Gazişehir Gaziantep v Yeni Malatyaspor | 2022-02-23T14:00:00Z |

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Çaykur Rizespor | Alanyaspor | 2021-12-19T10:30:00Z | 16 |
| Alanyaspor | Kayserispor | 2021-12-23T14:00:00Z | 9 |
| Basaksehir | Torku Konyaspor | 2022-01-15T16:00:00Z | 81 |
| Gazişehir Gaziantep | Yeni Malatyaspor | 2022-01-18T14:00:00Z | 172 |
| Torku Konyaspor | Adana Demirspor | 2022-01-18T14:00:00Z | 25 |
| Gazişehir Gaziantep | Yeni Malatyaspor | 2022-01-18T14:01:48Z | 6 |
| Çaykur Rizespor | Antalyaspor | 2022-01-19T14:00:00Z | 216 |
| Çaykur Rizespor | Antalyaspor | 2022-01-19T14:01:18Z | 1 |
| Yeni Malatyaspor | Besiktas JK | 2022-01-21T17:00:00Z | 108 |
| Antalyaspor | Gazişehir Gaziantep | 2022-01-22T10:30:00Z | 152 |
| Gazişehir Gaziantep | Yeni Malatyaspor | 2022-02-23T17:00:00Z | 140 |
| Basaksehir | Antalyaspor | 2022-03-13T13:00:00Z | 106 |
| Gazişehir Gaziantep | Trabzonspor | 2022-04-08T17:30:00Z | 28 |
| Basaksehir | Hatayspor | 2022-04-24T10:00:00Z | 8 |
| Yeni Malatyaspor | Fenerbahce | 2022-05-22T13:00:00Z | 18 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 9 | 9 |
| none | after KO | 1 | 1 |
| none | before KO | 8 | 7 |

### Bookmakers, 2021-22

Share of the 380 games with the book in any snapshot at or before kick-off, and of the 56,279 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 99.5% | 73.2% | UK retail | `sport888` |
| `betfair_exchange` | 99.5% | 88.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `marathonbet` | 99.5% | 90.0% | neither | none |
| `unibet` | 99.5% | 72.5% | neither | none |
| `paddypower` | 98.4% | 95.3% | UK retail | none |
| `matchbook` | 97.6% | 60.8% | exchange | none |
| `skybet` | 95.3% | 93.5% | UK retail | none |
| `coral` | 91.3% | 73.5% | UK retail | none |
| `ladbrokes` | 88.9% | 70.8% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 60.0% | 57.1% | neither | none |
| `virginbet` | 60.0% | 57.1% | neither | none |
| `leovegas` | 38.9% | 28.1% | neither | none |
| `mrgreen` | 37.1% | 27.5% | neither | none |
| `casumo` | 28.9% | 18.7% | neither | none |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 45,600 | 99.4% | 240 | 9 | 18 | 375/380 | 99.4% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 99.5% | 2,695 | 0 | 0 | 377/380 | 99.5% |
| KO−1441m..KO−2520m, max age 360m | 410,400 | 99.2% | 3,240 | 0 | 0 | 377/380 | 99.2% |

Games first stored less than 48 h before kick-off: 23, first stored at leads (h: games) -1: 1, 23: 1, 42: 13, 43: 1, 45: 6, 48: 1.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 378/380 | 92.4% | 99.5% | 5.0 | 5.0 | 5.0 | 10.0 |
| Usable | 378/380 | 92.4% | 99.5% | 5.0 | 5.0 | 5.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2021-08-16T17:15:00Z | 2021-08-16T17:05:00Z | 2021-08-16T17:25:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 6,003; stored 5,970; covered by a recorded gap 1; missing 32. Distinct stored historical-odds snapshot times, any market: 6,002, × 10 units = 60,020 units. `1x2` snapshot times matching no planned call (gap returns, probes): 32. Planned calls that serve only games not yet stored at that time (not listed): 31.

Missing calls: 2022-02-06T14:45:00Z, 2022-02-22T17:55:00Z, 2022-02-22T18:55:00Z, 2022-02-22T19:55:00Z, 2022-02-22T20:55:00Z, 2022-02-22T21:55:00Z, 2022-02-22T22:55:00Z, 2022-02-22T23:55:00Z, 2022-02-23T00:55:00Z, 2022-02-23T01:55:00Z, 2022-02-23T02:55:00Z, 2022-02-23T03:55:00Z, 2022-02-23T04:55:00Z, 2022-02-23T05:55:00Z, 2022-02-23T06:55:00Z, 2022-02-23T07:55:00Z, 2022-02-23T08:55:00Z, 2022-02-23T09:55:00Z, 2022-02-23T10:55:00Z, 2022-02-23T11:55:00Z

## 2022-23-early

### Games, 2022-23-early

59 FINAL games; 59 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 11.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Antalyaspor | Trabzonspor | 2022-08-21T13:00:00Z | 6 |
| Basaksehir | Kayserispor | 2022-08-21T13:00:00Z | 1 |
| Besiktas JK | Fatih Karagümrük | 2022-08-21T13:00:00Z | 1 |
| Giresunspor | Kasimpasa SK | 2022-08-21T13:00:00Z | 6 |
| Hatayspor | Gazişehir Gaziantep | 2022-08-21T13:00:00Z | 20 |
| Gazişehir Gaziantep | Ümraniyespor | 2022-09-10T17:00:00Z | 1 |
| Adana Demirspor | Trabzonspor | 2022-09-11T13:00:00Z | 20 |
| Besiktas JK | Basaksehir | 2022-09-11T13:00:00Z | 20 |
| Fatih Karagümrük | Giresunspor | 2022-09-11T13:00:00Z | 20 |
| Kasimpasa SK | Galatasaray | 2022-09-11T13:00:00Z | 20 |
| Kayserispor | Antalyaspor | 2022-09-11T13:00:00Z | 20 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 4 | 4 |

### Bookmakers, 2022-23-early

Share of the 59 games with the book in any snapshot at or before kick-off, and of the 7,804 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 85.6% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 91.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 85.6% | neither | none |
| `leovegas` | 100.0% | 76.4% | neither | none |
| `livescorebet` | 100.0% | 90.6% | neither | none |
| `marathonbet` | 100.0% | 83.5% | neither | none |
| `matchbook` | 100.0% | 68.3% | exchange | none |
| `mrgreen` | 100.0% | 85.6% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 88.7% | UK retail | none |
| `unibet` | 100.0% | 85.5% | neither | none |
| `virginbet` | 100.0% | 90.5% | neither | none |
| `coral` | 93.2% | 73.6% | UK retail | none |
| `ladbrokes` | 89.8% | 71.8% | UK retail | `ladbrokes_uk` |

### Leads, 2022-23-early

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 7,080 | 100.0% | 0 | 0 | 0 | 59/59 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 77,880 | 100.0% | 0 | 0 | 0 | 59/59 | 100.0% |
| KO−1441m..KO−2520m, max age 360m | 63,720 | 100.0% | 0 | 0 | 0 | 59/59 | 100.0% |

Games first stored less than 48 h before kick-off: 4, first stored at leads (h: games) 42: 4.

### Near kick-off `betfair_exchange`, 2022-23-early

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 59/59 | 33.9% | 100.0% | 10.0 | 10.0 | 10.0 | 10.0 |
| Usable | 59/59 | 33.9% | 100.0% | 10.0 | 10.0 | 10.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23-early

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23-early

Planned 1,084; stored 1,084; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 1,086, × 10 units = 10,860 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only games not yet stored at that time (not listed): 0.

