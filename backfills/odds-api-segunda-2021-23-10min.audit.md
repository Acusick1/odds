## 2021-22

### Games, 2021-22

462 FINAL games; 462 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| CD Mirandés | Alcorcón | 2021-09-11T16:15:00Z | 153 |
| SD Amorebieta | Burgos CF | 2021-09-11T19:00:00Z | 138 |
| SD Ponferradina | Málaga | 2021-09-19T19:00:00Z | 1 |
| CF Fuenlabrada | Leganés | 2021-10-10T19:00:00Z | 108 |
| Real Sociedad B | Oviedo | 2021-10-18T19:00:00Z | 56 |
| Lugo | Almería | 2021-12-20T20:00:00Z | 320 |
| SD Amorebieta | Oviedo | 2022-02-06T17:15:00Z | 194 |
| CD Mirandés | Tenerife | 2022-02-27T17:00:00Z | 14 |
| Las Palmas | Lugo | 2022-02-27T17:00:00Z | 14 |
| Málaga | FC Cartagena | 2022-02-27T17:00:00Z | 14 |
| Oviedo | Real Sociedad B | 2022-02-27T17:00:00Z | 14 |
| UD Ibiza | SD Huesca | 2022-02-27T17:00:00Z | 14 |
| Zaragoza | Lugo | 2022-05-21T19:00:00Z | 13 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 26 | 26 |
| none | after KO | 2 | 2 |
| none | before KO | 13 | 13 |

### Bookmakers, 2021-22

Share of the 462 games with the book in any snapshot at or before kick-off, and of the 109,720 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 57.3% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 62.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `skybet` | 100.0% | 73.8% | UK retail | none |
| `unibet` | 100.0% | 57.1% | neither | none |
| `paddypower` | 99.8% | 98.0% | UK retail | none |
| `matchbook` | 98.1% | 46.4% | exchange | none |
| `marathonbet` | 95.0% | 82.6% | neither | none |
| `ladbrokes` | 92.9% | 75.7% | UK retail | `ladbrokes_uk` |
| `coral` | 90.5% | 73.8% | UK retail | none |
| `betvictor` | 89.8% | 63.8% | UK retail | none |
| `betclic` | 86.1% | 83.6% | neither | none |
| `livescorebet` | 54.8% | 59.3% | neither | none |
| `virginbet` | 54.8% | 59.3% | neither | none |
| `leovegas` | 40.0% | 20.5% | neither | none |
| `mrgreen` | 38.1% | 19.8% | neither | none |
| `casumo` | 31.0% | 16.1% | neither | none |
| `williamhill` | 19.0% | 17.9% | UK retail | none |
| `betway` | 4.1% | 1.6% | UK retail | none |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 55,440 | 99.9% | 0 | 10 | 27 | 460/462 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 609,840 | 100.0% | 0 | 0 | 59 | 461/462 | 99.8% |
| KO−1441m..KO−6840m, max age 360m | 2,494,800 | 98.0% | 49,150 | 0 | 0 | 431/462 | 97.5% |

Games first stored less than 120 h before kick-off: 36, first stored at leads (h: games) 54: 1, 55: 1, 68: 1, 69: 1, 70: 2, 72: 1, 75: 1, 76: 2, 78: 1, 79: 1, 80: 1, 89: 1, 90: 2, 91: 1, 94: 1, 96: 1, 99: 1, 100: 3, 101: 1, 102: 2, 104: 2, 106: 1, 111: 2, 114: 1, 116: 1, 118: 2, 119: 1.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 462/462 | 73.2% | 100.0% | 5.0 | 10.0 | 10.0 | 10.0 |
| Usable | 462/462 | 73.2% | 100.0% | 5.0 | 10.0 | 10.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2021-09-11T15:45:00Z | 2021-09-11T15:35:00Z | 2021-09-11T16:05:00Z |
| 2022-05-23T00:55:00Z | 2022-05-21T22:05:00Z | 2022-05-23T19:25:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 7,779; stored 7,772; covered by a recorded gap 6; missing 1. Distinct stored historical-odds snapshot times, any market: 7,774, × 10 units = 77,740 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only games not yet stored at that time (not listed): 4.

Missing calls: 2021-09-11T14:55:00Z

## 2022-23-early

### Games, 2022-23-early

61 FINAL games; 61 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 2 | 2 |

### Bookmakers, 2022-23-early

Share of the 61 games with the book in any snapshot at or before kick-off, and of the 9,618 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 82.9% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 94.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `casumo` | 100.0% | 82.8% | neither | none |
| `coral` | 100.0% | 89.4% | UK retail | none |
| `ladbrokes` | 100.0% | 89.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 72.0% | neither | none |
| `livescorebet` | 100.0% | 94.3% | neither | none |
| `marathonbet` | 100.0% | 85.9% | neither | none |
| `mrgreen` | 100.0% | 82.8% | neither | none |
| `paddypower` | 100.0% | 99.5% | UK retail | none |
| `unibet` | 100.0% | 82.7% | neither | none |
| `virginbet` | 100.0% | 94.3% | neither | none |
| `williamhill` | 100.0% | 99.6% | UK retail | none |
| `betclic` | 91.8% | 90.1% | neither | none |
| `matchbook` | 91.8% | 54.1% | exchange | none |
| `skybet` | 91.8% | 85.4% | UK retail | none |
| `betvictor` | 77.0% | 70.9% | UK retail | none |

### Leads, 2022-23-early

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 7,320 | 100.0% | 0 | 0 | 0 | 61/61 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 80,520 | 100.0% | 0 | 0 | 0 | 61/61 | 100.0% |
| KO−1441m..KO−6840m, max age 360m | 329,400 | 99.8% | 595 | 0 | 0 | 60/61 | 98.9% |

Games first stored less than 120 h before kick-off: 4, first stored at leads (h: games) 104: 1, 114: 1, 119: 2.

### Near kick-off `betfair_exchange`, 2022-23-early

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 61/61 | 90.2% | 100.0% | 5.0 | 5.0 | 5.0 | 10.0 |
| Usable | 61/61 | 90.2% | 100.0% | 5.0 | 5.0 | 5.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23-early

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23-early

Planned 1,180; stored 1,180; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 1,182, × 10 units = 11,820 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only games not yet stored at that time (not listed): 0.

