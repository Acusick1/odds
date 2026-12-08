## 2021-22

### Games, 2021-22

306 FINAL games; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 10.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| RB Leipzig | Bayern Munich | 2021-09-11T16:30:00Z | 201 |
| Eintracht Frankfurt | Union Berlin | 2021-11-28T14:30:00Z | 144 |
| RB Leipzig | Bayer Leverkusen | 2021-11-28T16:30:00Z | 144 |
| Borussia Monchengladbach | Augsburg | 2022-02-12T14:30:00Z | 142 |
| Eintracht Frankfurt | VfL Wolfsburg | 2022-02-12T14:30:00Z | 142 |
| Greuther Fürth | Hertha Berlin | 2022-02-12T14:30:00Z | 170 |
| SC Freiburg | FSV Mainz 05 | 2022-02-12T14:30:00Z | 172 |
| VfL Bochum | Bayern Munich | 2022-02-12T14:30:00Z | 142 |
| FSV Mainz 05 | Borussia Dortmund | 2022-03-06T14:30:00Z | 212 |
| Augsburg | FSV Mainz 05 | 2022-03-12T14:30:00Z | 173 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 5 | 5 |
| none | after KO | 7 | 1 |
| none | before KO | 4 | 4 |

### Bookmakers, 2021-22

Share of the 306 games with the book in any snapshot at or before kick-off, and of the 73,011 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.8% | UK retail | `sport888` |
| `betclic` | 100.0% | 96.8% | neither | none |
| `betfair_exchange` | 100.0% | 93.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `ladbrokes` | 100.0% | 78.3% | UK retail | `ladbrokes_uk` |
| `marathonbet` | 100.0% | 93.8% | neither | none |
| `paddypower` | 100.0% | 96.4% | UK retail | none |
| `unibet` | 100.0% | 90.9% | neither | none |
| `williamhill` | 100.0% | 91.7% | UK retail | none |
| `skybet` | 98.4% | 82.0% | UK retail | none |
| `coral` | 91.2% | 71.1% | UK retail | none |
| `betvictor` | 85.3% | 71.6% | UK retail | none |
| `betway` | 79.4% | 37.0% | UK retail | none |
| `betfred` | 71.2% | 26.3% | UK retail | `betfred_uk` |
| `livescorebet` | 58.8% | 54.5% | neither | none |
| `virginbet` | 58.8% | 54.5% | neither | none |
| `matchbook` | 55.9% | 30.3% | exchange | none |
| `boylesports` | 46.7% | 25.9% | UK retail | none |
| `leovegas` | 40.8% | 34.7% | neither | none |
| `mrgreen` | 38.2% | 33.5% | neither | none |
| `casumo` | 29.4% | 25.6% | neither | none |

### Leads, 2021-22

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 36,720 | 99.8% | 0 | 10 | 47 | 303/306 | 99.8% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 99.6% | 9,205 | 0 | 152 | 291/306 | 98.8% |

Games first stored less than 174 h before kick-off: 9, first stored at leads (h: games) 130: 1, 148: 4, 149: 1, 151: 1, 168: 1, 172: 1.

### Near kick-off `betfair_exchange`, 2021-22

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |
| Usable | 306/306 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2021-22

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2021-09-11T15:25:00Z | 2021-09-11T15:15:00Z | 2021-09-11T16:05:00Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2021-22

Planned 4,638; stored 4,634; covered by a recorded gap 4; missing 0. Distinct stored historical-odds snapshot times, any market: 4,635, × 10 units = 46,350 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

## 2022-23-early

### Games, 2022-23-early

60 FINAL games; 60 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 9 | 9 |

### Bookmakers, 2022-23-early

Share of the 60 games with the book in any snapshot at or before kick-off, and of the 13,579 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.1% | UK retail | `sport888` |
| `betclic` | 100.0% | 98.5% | neither | none |
| `betfair_exchange` | 100.0% | 98.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 76.0% | UK retail | none |
| `boylesports` | 100.0% | 49.5% | UK retail | none |
| `casumo` | 100.0% | 91.1% | neither | none |
| `coral` | 100.0% | 83.1% | UK retail | none |
| `ladbrokes` | 100.0% | 93.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 80.2% | neither | none |
| `livescorebet` | 100.0% | 90.2% | neither | none |
| `marathonbet` | 100.0% | 91.1% | neither | none |
| `matchbook` | 100.0% | 50.6% | exchange | none |
| `mrgreen` | 100.0% | 91.1% | neither | none |
| `paddypower` | 100.0% | 99.1% | UK retail | none |
| `skybet` | 100.0% | 87.2% | UK retail | none |
| `unibet` | 100.0% | 90.2% | neither | none |
| `virginbet` | 100.0% | 90.1% | neither | none |
| `williamhill` | 100.0% | 63.3% | UK retail | none |
| `betvictor` | 78.3% | 73.4% | UK retail | none |

### Leads, 2022-23-early

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 10m | 7,200 | 100.0% | 0 | 0 | 0 | 60/60 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 79,200 | 100.0% | 0 | 0 | 0 | 60/60 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 518,400 | 100.0% | 0 | 0 | 0 | 60/60 | 98.8% |

Games first stored less than 174 h before kick-off: 1, first stored at leads (h: games) 168: 1.

### Near kick-off `betfair_exchange`, 2022-23-early

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 60/60 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |
| Usable | 60/60 | 100.0% | 100.0% | 5.0 | 5.0 | 5.0 | 5.0 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23-early

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23-early

Planned 917; stored 917; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 935, × 10 units = 9,350 units. `1x2` snapshot times matching no planned call (gap returns, probes): 18. Planned calls that serve only games not yet stored at that time (not listed): 0.

