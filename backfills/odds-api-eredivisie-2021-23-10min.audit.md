## 2021-22

### Games, 2021-22

306 FINAL games; 305 with a stored `1x2` snapshot at or before kick-off; 1 without.

| Game | Kick-off |
|---|---|
| Vitesse Arnhem v Sparta Rotterdam | 2022-04-19T18:00:00Z |

Listings in stored responses that attached to no event: 19.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Vitesse Arnhem | Willem II | 2021-08-22T12:30:00Z | 156 |
| AZ Alkmaar | Fortuna Sittard | 2021-08-22T14:45:00Z | 299 |
| Sparta Rotterdam | Fortuna Sittard | 2021-09-11T19:00:00Z | 144 |
| Feyenoord | Heracles Almelo | 2021-09-12T12:30:00Z | 232 |
| RKC Waalwijk | Vitesse Arnhem | 2021-09-12T12:30:00Z | 144 |
| Groningen | Heerenveen | 2021-09-12T14:45:00Z | 144 |
| Vitesse Arnhem | FC Twente Enschede | 2021-09-19T12:30:00Z | 3 |
| SC Cambuur | FC Zwolle | 2022-02-12T20:00:00Z | 12 |
| Go Ahead Eagles | AZ Alkmaar | 2022-02-13T15:45:00Z | 145 |
| Fortuna Sittard | Sparta Rotterdam | 2022-02-18T19:00:00Z | 229 |
| Vitesse Arnhem | Sparta Rotterdam | 2022-03-04T19:00:00Z | 191 |
| Vitesse Arnhem | Sparta Rotterdam | 2022-03-04T19:00:39Z | 3 |
| PSV Eindhoven | Heracles Almelo | 2022-03-05T15:30:00Z | 29 |
| NEC Nijmegen | AZ Alkmaar | 2022-03-05T17:45:00Z | 29 |
| Willem II | Heerenveen | 2022-03-06T11:15:00Z | 29 |
| FC Twente Enschede | Sparta Rotterdam | 2022-04-23T12:30:00Z | 58 |
| Fortuna Sittard | Feyenoord | 2022-05-01T12:30:00Z | 16 |
| Feyenoord | PSV Eindhoven | 2022-05-08T12:30:00Z | 145 |
| AZ Alkmaar | Ajax | 2022-05-08T14:45:00Z | 12 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 2 | 1 |
| h2h | before KO | 5 | 5 |
| none | after KO | 35 | 16 |
| none | before KO | 4 | 4 |

### Bookmakers, 2021-22

Share of the 306 games with the book in any snapshot at or before kick-off, and of the 72,239 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 99.7% | 99.4% | UK retail | `sport888` |
| `betclic` | 99.7% | 96.2% | neither | none |
| `betfair_exchange` | 99.7% | 57.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `marathonbet` | 99.7% | 66.9% | neither | none |
| `unibet` | 99.7% | 98.1% | neither | none |
| `skybet` | 99.3% | 51.6% | UK retail | none |
| `betvictor` | 91.5% | 42.7% | UK retail | none |
| `coral` | 91.2% | 54.1% | UK retail | none |
| `betfred` | 76.8% | 28.1% | UK retail | `betfred_uk` |
| `livescorebet` | 55.6% | 38.4% | neither | none |
| `virginbet` | 55.6% | 38.4% | neither | none |
| `boylesports` | 46.4% | 17.9% | UK retail | none |
| `leovegas` | 40.8% | 37.2% | neither | none |
| `paddypower` | 40.5% | 32.5% | UK retail | none |
| `mrgreen` | 37.9% | 35.9% | neither | none |
| `betway` | 34.0% | 8.0% | UK retail | none |
| `casumo` | 29.4% | 27.6% | neither | none |
| `williamhill` | 18.0% | 9.8% | UK retail | none |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 36,720 | 99.6% | 120 | 0 | 18 | 303/306 | 99.6% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 99.7% | 1,320 | 0 | 0 | 305/306 | 99.7% |
| KO−1441m..KO−8280m, max age 360m | 2,093,040 | 99.3% | 15,675 | 0 | 0 | 299/306 | 95.5% |

Games first stored less than 144 h before kick-off: 23, first stored at leads (h: games) 68: 1, 120: 1, 122: 2, 124: 2, 138: 2, 140: 2, 142: 12, 143: 1.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 305/306 | 72.2% | 99.7% | 5.0 | 10.0 | 10.0 | 10.0 |
| Usable | 305/306 | 72.2% | 99.7% | 5.0 | 10.0 | 10.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 4,960; stored 4,958; covered by a recorded gap 0; missing 2. Distinct stored historical-odds snapshot times, any market: 4,958, × 10 units = 49,580 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

Missing calls: 2021-08-14T18:25:00Z, 2021-09-11T18:25:00Z

## 2022-23-early

### Games, 2022-23-early

60 FINAL games; 60 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 9.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Go Ahead Eagles | PSV Eindhoven | 2022-08-13T16:45:00Z | 93 |
| PSV Eindhoven | FC Volendam | 2022-08-20T18:00:00Z | 138 |
| Groningen | Go Ahead Eagles | 2022-08-21T10:15:00Z | 88 |
| AZ Alkmaar | NEC Nijmegen | 2022-08-21T12:30:00Z | 229 |
| PSV Eindhoven | RKC Waalwijk | 2022-09-10T19:00:00Z | 23 |
| AZ Alkmaar | FC Twente Enschede | 2022-09-11T12:30:00Z | 23 |
| AZ Alkmaar | FC Twente Enschede | 2022-09-11T14:45:00Z | 194 |
| Feyenoord | Sparta Rotterdam | 2022-09-11T14:45:00Z | 23 |
| Feyenoord | Sparta Rotterdam | 2022-09-11T18:00:00Z | 194 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| none | after KO | 13 | 4 |

### Bookmakers, 2022-23-early

Share of the 60 games with the book in any snapshot at or before kick-off, and of the 15,182 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 100.0% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 56.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 46.0% | UK retail | none |
| `boylesports` | 100.0% | 45.7% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 56.3% | UK retail | none |
| `leovegas` | 100.0% | 86.3% | neither | none |
| `livescorebet` | 100.0% | 60.1% | neither | none |
| `marathonbet` | 100.0% | 55.8% | neither | none |
| `mrgreen` | 100.0% | 100.0% | neither | none |
| `unibet` | 100.0% | 98.7% | neither | none |
| `virginbet` | 100.0% | 60.1% | neither | none |
| `williamhill` | 100.0% | 66.4% | UK retail | none |
| `skybet` | 91.7% | 42.4% | UK retail | none |
| `betclic` | 90.0% | 84.1% | neither | none |
| `betvictor` | 71.7% | 34.0% | UK retail | none |

### Leads, 2022-23-early

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 7,200 | 99.8% | 0 | 18 | 0 | 58/60 | 99.8% |
| KO−121m..KO−1440m, max age 60m | 79,200 | 99.9% | 0 | 0 | 118 | 58/60 | 99.9% |
| KO−1441m..KO−8280m, max age 360m | 410,400 | 100.0% | 0 | 0 | 0 | 60/60 | 96.1% |

Games first stored less than 144 h before kick-off: 1, first stored at leads (h: games) 138: 1.

### Near kick-off `betfair_exchange`, 2022-23-early

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 60/60 | 73.3% | 100.0% | 5.0 | 9.5 | 10.0 | 10.0 |
| Usable | 60/60 | 73.3% | 100.0% | 5.0 | 9.5 | 10.0 | 10.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23-early

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2022-08-06T16:05:00Z | 2022-08-06T15:55:00Z | 2022-08-06T16:15:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23-early

Planned 1,128; stored 1,127; covered by a recorded gap 1; missing 0. Distinct stored historical-odds snapshot times, any market: 1,164, × 10 units = 11,640 units. `1x2` snapshot times matching no planned call (gap returns, probes): 37. Planned calls that serve only games not yet stored at that time (not listed): 0.

