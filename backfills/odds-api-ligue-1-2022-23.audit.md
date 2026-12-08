## 2022-23

### Games, 2022-23

207 FINAL games; 207 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 28.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| AC Ajaccio | Angers | 2022-12-28T18:00:00Z | 138 |
| Auxerre | AS Monaco | 2022-12-28T18:00:00Z | 138 |
| Lorient | Montpellier | 2022-12-28T18:00:00Z | 138 |
| Marseille | Toulouse | 2022-12-28T18:00:00Z | 135 |
| Nice | RC Lens | 2022-12-28T18:00:00Z | 138 |
| Paris Saint Germain | Strasbourg | 2022-12-28T18:00:00Z | 138 |
| Stade de Reims | Rennes | 2022-12-28T18:00:00Z | 138 |
| Troyes | Nantes | 2022-12-28T18:00:00Z | 138 |
| Clermont | AS Monaco | 2023-02-05T16:00:00Z | 2 |
| Marseille | Nice | 2023-02-05T16:00:00Z | 42 |
| Paris Saint Germain | Toulouse | 2023-02-05T16:00:00Z | 42 |
| Rennes | Lille | 2023-02-05T16:00:00Z | 42 |
| AC Ajaccio | Nantes | 2023-02-05T18:00:00Z | 31 |
| Auxerre | Stade de Reims | 2023-02-05T18:00:00Z | 31 |
| Clermont | AS Monaco | 2023-02-05T18:00:00Z | 31 |
| Lorient | Angers | 2023-02-05T18:00:00Z | 31 |
| Paris Saint Germain | Toulouse | 2023-02-05T18:00:00Z | 169 |
| Rennes | Lille | 2023-02-05T18:00:00Z | 169 |
| Strasbourg | Montpellier | 2023-02-05T18:00:00Z | 31 |
| Troyes | Lyon | 2023-02-05T18:00:00Z | 211 |
| AC Ajaccio | Montpellier | 2023-03-12T18:00:00Z | 90 |
| Angers | Toulouse | 2023-03-12T18:00:00Z | 90 |
| Auxerre | Rennes | 2023-03-12T18:00:00Z | 92 |
| Brest | Paris Saint Germain | 2023-03-12T18:00:00Z | 92 |
| Clermont | RC Lens | 2023-03-12T18:00:00Z | 90 |
| Lille | Lyon | 2023-03-12T18:00:00Z | 92 |
| Lorient | Troyes | 2023-03-12T18:00:00Z | 60 |
| Nantes | Nice | 2023-03-12T18:00:00Z | 60 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 9 | 1 |
| h2h | before KO | 21 | 21 |
| none | before KO | 19 | 19 |

### Bookmakers, 2022-23

Share of the 207 games with the book in any snapshot at or before kick-off, and of the 85,774 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 96.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 92.1% | UK retail | none |
| `betway` | 100.0% | 90.9% | UK retail | none |
| `boylesports` | 100.0% | 42.1% | UK retail | none |
| `casumo` | 100.0% | 66.3% | neither | none |
| `coral` | 100.0% | 73.6% | UK retail | none |
| `ladbrokes` | 100.0% | 73.8% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 66.3% | neither | none |
| `livescorebet` | 100.0% | 94.4% | neither | none |
| `mrgreen` | 100.0% | 66.3% | neither | none |
| `paddypower` | 100.0% | 99.3% | UK retail | none |
| `skybet` | 100.0% | 85.0% | UK retail | none |
| `virginbet` | 100.0% | 94.4% | neither | none |
| `williamhill` | 100.0% | 84.0% | UK retail | none |
| `888sport` | 93.7% | 67.5% | UK retail | `sport888` |
| `matchbook` | 89.9% | 49.5% | exchange | none |
| `unibet_uk` | 82.6% | 55.6% | UK retail | none |
| `betfair_sportsbook` | 38.6% | 16.9% | UK retail | `betfair_sb_uk` |
| `marathonbet` | 36.7% | 34.3% | neither | none |
| `betclic` | 31.9% | 27.4% | neither | none |
| `unibet` | 17.4% | 10.7% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 24,840 | 100.0% | 0 | 0 | 0 | 207/207 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 273,240 | 100.0% | 0 | 0 | 0 | 207/207 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,788,480 | 99.6% | 0 | 0 | 7,996 | 201/207 | 99.1% |

Games first stored less than 174 h before kick-off: 3, first stored at leads (h: games) 168: 2, 173: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 207/207 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 207/207 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 4,678; stored 4,678; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 5,034, × 10 units = 50,340 units. `1x2` snapshot times matching no planned call (gap returns, probes): 356. Planned calls that serve only games not yet stored at that time (not listed): 0.

