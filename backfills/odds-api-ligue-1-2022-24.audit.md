## 2022-23

### Fixtures, 2022-23

99 FINAL fixtures; 99 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 3.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Clermont | AC Ajaccio | 2023-04-02T13:00:00Z | 1 |
| AC Ajaccio | Auxerre | 2023-04-09T13:00:00Z | 1 |
| Troyes | Clermont | 2023-04-09T13:00:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 10 | 10 |
| none | before KO | 10 | 8 |

### Bookmakers, 2022-23

Share of the 99 fixtures with the book in any snapshot at or before kick-off, and of the 38,248 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 94.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 59.7% | UK retail | `betfair_sb_uk` |
| `betvictor` | 100.0% | 96.6% | UK retail | none |
| `betway` | 100.0% | 94.4% | UK retail | none |
| `boylesports` | 100.0% | 43.0% | UK retail | none |
| `casumo` | 100.0% | 73.9% | neither | none |
| `coral` | 100.0% | 70.4% | UK retail | none |
| `ladbrokes` | 100.0% | 72.4% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 74.9% | neither | none |
| `livescorebet` | 100.0% | 93.1% | neither | none |
| `mrgreen` | 100.0% | 73.9% | neither | none |
| `paddypower` | 100.0% | 99.9% | UK retail | none |
| `skybet` | 100.0% | 89.2% | UK retail | none |
| `unibet_uk` | 100.0% | 73.9% | UK retail | none |
| `virginbet` | 100.0% | 93.1% | neither | none |
| `williamhill` | 100.0% | 76.4% | UK retail | none |
| `888sport` | 89.9% | 67.6% | UK retail | `sport888` |
| `matchbook` | 89.9% | 51.9% | exchange | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 11,880 | 100.0% | 0 | 0 | 0 | 99/99 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 130,680 | 100.0% | 0 | 0 | 2 | 98/99 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 855,360 | 98.5% | 13,223 | 0 | 0 | 86/99 | 97.3% |

Fixtures first stored less than 174 h before kick-off: 15, first stored at leads (h: fixtures) 126: 4, 162: 9, 168: 1, 172: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 99/99 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 99/99 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2023-05-11T23:42:41Z, 2023-05-12T00:42:46Z).

### Calls, 2022-23

Planned 2,101; stored 2,101; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 2,101, × 10 units = 21,010 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2023-24

### Fixtures, 2023-24

306 FINAL fixtures; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 26.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Clermont | Nantes | 2023-09-17T13:00:00Z | 1 |
| Lyon | Le Havre | 2023-09-17T13:00:00Z | 100 |
| Marseille | Toulouse | 2023-09-17T13:00:00Z | 241 |
| Paris Saint Germain | Nice | 2023-09-17T13:00:00Z | 241 |
| Rennes | Lille | 2023-09-17T13:00:00Z | 241 |
| Le Havre | Clermont | 2023-09-24T13:00:00Z | 1 |
| Montpellier | Clermont | 2023-10-08T13:00:00Z | 579 |
| Montpellier | Clermont | 2023-10-08T13:00:09Z | 22 |
| Brest | Paris Saint Germain | 2023-10-28T18:00:00Z | 121 |
| Clermont | Nice | 2023-10-28T18:00:00Z | 52 |
| Lille | AS Monaco | 2023-10-28T18:00:00Z | 121 |
| Montpellier | Toulouse | 2023-10-28T18:00:00Z | 121 |
| Marseille | Lyon | 2023-10-29T19:45:00Z | 471 |
| Brest | Strasbourg | 2023-11-12T12:00:00Z | 327 |
| AS Monaco | Stade de Reims | 2024-01-14T16:00:00Z | 2 |
| Lille | Lorient | 2024-01-14T16:00:00Z | 2 |
| Rennes | Nice | 2024-01-14T16:00:00Z | 1 |
| Lorient | Lyon | 2024-03-10T18:00:00Z | 2 |
| Nice | Montpellier | 2024-03-10T18:00:00Z | 2 |
| RC Lens | Brest | 2024-03-10T18:00:00Z | 2 |
| Strasbourg | AS Monaco | 2024-03-10T18:00:00Z | 2 |
| Lille | Marseille | 2024-04-07T15:00:00Z | 19 |
| Nantes | Lyon | 2024-04-07T15:00:00Z | 19 |
| Paris Saint Germain | Clermont | 2024-04-07T15:00:00Z | 19 |
| RC Lens | Le Havre | 2024-04-07T15:00:00Z | 19 |
| Metz | Lille | 2024-04-27T15:00:00Z | 27 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 23 | 23 |
| none | after KO | 7 | 5 |
| none | before KO | 12 | 12 |

### Bookmakers, 2023-24

Share of the 306 fixtures with the book in any snapshot at or before kick-off, and of the 125,938 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 98.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 100.0% | 94.1% | UK retail | none |
| `betway` | 100.0% | 94.1% | UK retail | none |
| `boylesports` | 100.0% | 74.4% | UK retail | none |
| `casumo` | 100.0% | 85.5% | neither | none |
| `coral` | 100.0% | 76.9% | UK retail | none |
| `ladbrokes` | 100.0% | 76.9% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 95.0% | neither | none |
| `mrgreen` | 100.0% | 85.5% | neither | none |
| `paddypower` | 100.0% | 99.5% | UK retail | none |
| `skybet` | 100.0% | 84.8% | UK retail | none |
| `unibet_uk` | 100.0% | 85.5% | UK retail | none |
| `virginbet` | 100.0% | 95.0% | neither | none |
| `williamhill` | 100.0% | 89.2% | UK retail | none |
| `leovegas` | 99.3% | 84.3% | neither | none |
| `888sport` | 92.5% | 90.2% | UK retail | `sport888` |
| `matchbook` | 92.5% | 47.8% | exchange | none |
| `grosvenor` | 76.8% | 66.0% | neither | none |
| `betfair_sportsbook` | 21.6% | 13.6% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 99.9% | 0 | 5 | 26 | 304/306 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 0 | 0 | 306/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 99.9% | 3,204 | 45 | 225 | 288/306 | 99.6% |

Fixtures first stored less than 174 h before kick-off: 12, first stored at leads (h: fixtures) 162: 9, 168: 2, 172: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 99.7% | 99.7% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 306/306 | 99.7% | 99.7% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2024-02-25T19:15:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 8,060; stored 8,054; covered by a recorded gap 6; missing 0. Distinct stored snapshot times, any market: 8,054, × 10 units = 80,540 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

