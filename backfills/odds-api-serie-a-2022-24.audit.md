## 2022-23

### Fixtures, 2022-23

110 FINAL fixtures; 110 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 38.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Spezia | Salernitana | 2023-04-02T13:00:00Z | 1 |
| AS Roma | Sampdoria | 2023-04-02T16:00:00Z | 1 |
| Salernitana | Inter Milan | 2023-04-07T15:00:00Z | 1 |
| Fiorentina | Spezia | 2023-04-08T12:30:00Z | 1 |
| Atalanta BC | Bologna | 2023-04-08T14:30:00Z | 9 |
| Sampdoria | Cremonese | 2023-04-08T14:30:00Z | 1 |
| Hellas Verona FC | Sassuolo | 2023-04-08T16:30:00Z | 9 |
| Napoli | Salernitana | 2023-04-29T13:00:00Z | 481 |
| Udinese | Napoli | 2023-05-02T18:45:00Z | 103 |
| AC Milan | Cremonese | 2023-05-03T14:00:00Z | 187 |
| Empoli | Bologna | 2023-05-03T14:00:00Z | 148 |
| Hellas Verona FC | Inter Milan | 2023-05-03T14:00:00Z | 116 |
| Lazio | Sassuolo | 2023-05-03T14:00:00Z | 116 |
| Monza | AS Roma | 2023-05-03T14:00:00Z | 132 |
| Udinese | Napoli | 2023-05-03T14:00:00Z | 160 |
| Udinese | Sampdoria | 2023-05-07T13:00:00Z | 234 |
| AC Milan | Lazio | 2023-05-07T14:00:00Z | 177 |
| AS Roma | Inter Milan | 2023-05-07T14:00:00Z | 177 |
| Cremonese | Spezia | 2023-05-07T14:00:00Z | 114 |
| Lecce | Hellas Verona FC | 2023-05-07T14:00:00Z | 6 |
| Udinese | Sampdoria | 2023-05-07T14:00:00Z | 6 |
| Salernitana | Udinese | 2023-05-26T16:30:00Z | 114 |
| Bologna | Napoli | 2023-05-27T13:00:00Z | 236 |
| Hellas Verona FC | Empoli | 2023-05-27T13:00:00Z | 237 |
| Juventus | AC Milan | 2023-05-27T13:00:00Z | 171 |
| Lazio | Cremonese | 2023-05-27T13:00:00Z | 170 |
| Monza | Lecce | 2023-05-27T13:00:00Z | 170 |
| Salernitana | Udinese | 2023-05-27T13:00:00Z | 29 |
| Sampdoria | Sassuolo | 2023-05-27T13:00:00Z | 171 |
| Bologna | Napoli | 2023-05-27T14:00:00Z | 1 |
| Hellas Verona FC | Empoli | 2023-05-27T14:00:00Z | 1 |
| Inter Milan | Atalanta BC | 2023-05-27T14:00:00Z | 71 |
| Juventus | AC Milan | 2023-05-27T14:00:00Z | 71 |
| Lazio | Cremonese | 2023-05-27T14:00:00Z | 71 |
| Monza | Lecce | 2023-05-27T14:00:00Z | 71 |
| Salernitana | Udinese | 2023-05-27T14:00:00Z | 71 |
| Sampdoria | Sassuolo | 2023-05-27T14:00:00Z | 71 |
| Spezia | Torino | 2023-05-27T14:00:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| none | before KO | 19 | 19 |

### Bookmakers, 2022-23

Share of the 110 fixtures with the book in any snapshot at or before kick-off, and of the 49,659 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 81.4% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 91.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 60.6% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 93.1% | UK retail | none |
| `boylesports` | 100.0% | 38.5% | UK retail | none |
| `casumo` | 100.0% | 79.4% | neither | none |
| `leovegas` | 100.0% | 79.5% | neither | none |
| `livescorebet` | 100.0% | 95.8% | neither | none |
| `matchbook` | 100.0% | 64.8% | exchange | none |
| `mrgreen` | 100.0% | 79.4% | neither | none |
| `paddypower` | 100.0% | 99.1% | UK retail | none |
| `skybet` | 100.0% | 91.2% | UK retail | none |
| `unibet_uk` | 100.0% | 79.4% | UK retail | none |
| `virginbet` | 100.0% | 95.8% | neither | none |
| `williamhill` | 100.0% | 89.3% | UK retail | none |
| `coral` | 90.0% | 79.8% | UK retail | none |
| `ladbrokes` | 90.0% | 79.9% | UK retail | `ladbrokes_uk` |
| `betvictor` | 80.9% | 68.9% | UK retail | none |

### Leads, 2022-23

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 13,200 | 100.0% | 0 | 0 | 0 | 110/110 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 145,200 | 100.0% | 0 | 0 | 2 | 109/110 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 950,400 | 97.1% | 28,010 | 0 | 0 | 95/110 | 96.9% |

Fixtures first stored less than 174 h before kick-off: 19, first stored at leads (h: fixtures) 49: 1, 102: 1, 124: 1, 126: 2, 148: 1, 150: 6, 153: 1, 160: 1, 163: 1, 168: 1, 171: 1, 172: 1, 174: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 110/110 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 110/110 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2023-05-11T23:42:41Z, 2023-05-12T00:42:46Z).

### Calls, 2022-23

Planned 2,966; stored 2,964; covered by a recorded gap 0; missing 2. Distinct stored snapshot times, any market: 2,964, × 10 units = 29,640 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 2.

Missing calls: 2023-05-29T00:40:38Z, 2023-05-29T06:40:38Z

## 2023-24

### Fixtures, 2023-24

380 FINAL fixtures; 379 with a stored `1x2` snapshot at or before kick-off; 1 without.

| Fixture | Kick-off |
|---|---|
| Udinese v AS Roma | 2024-04-25T18:00:00Z |

Listings in stored responses that attached to no event: 85.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Salernitana | Torino | 2023-09-18T16:30:00Z | 1 |
| Salernitana | Frosinone | 2023-09-22T16:30:00Z | 1 |
| Atalanta BC | Juventus | 2023-10-01T18:45:00Z | 13 |
| Empoli | AC Milan | 2024-01-06T17:00:00Z | 195 |
| Napoli | Salernitana | 2024-01-14T14:00:00Z | 263 |
| Atalanta BC | Fiorentina | 2024-03-17T17:00:00Z | 602 |
| Cagliari | Atalanta BC | 2024-04-06T14:00:00Z | 13 |
| Empoli | Torino | 2024-04-06T14:00:00Z | 16 |
| Frosinone | Bologna | 2024-04-06T14:00:00Z | 13 |
| Hellas Verona FC | Genoa | 2024-04-06T14:00:00Z | 13 |
| Juventus | Fiorentina | 2024-04-06T14:00:00Z | 13 |
| Monza | Napoli | 2024-04-06T14:00:00Z | 13 |
| Salernitana | Sassuolo | 2024-04-06T14:00:00Z | 16 |
| Udinese | Inter Milan | 2024-04-06T14:00:00Z | 19 |
| AC Milan | Lecce | 2024-04-07T00:00:00Z | 1 |
| Cagliari | Atalanta BC | 2024-04-07T00:00:00Z | 1 |
| Hellas Verona FC | Genoa | 2024-04-07T00:00:00Z | 1 |
| Juventus | Fiorentina | 2024-04-07T00:00:00Z | 1 |
| Monza | Napoli | 2024-04-07T00:00:00Z | 1 |
| Udinese | Inter Milan | 2024-04-07T00:00:00Z | 1 |
| Udinese | AS Roma | 2024-04-14T16:00:00Z | 633 |
| Udinese | AS Roma | 2024-04-14T16:01:01Z | 16 |
| Inter Milan | Torino | 2024-04-27T13:00:00Z | 114 |
| Atalanta BC | Empoli | 2024-04-27T14:00:00Z | 340 |
| Bologna | Udinese | 2024-04-27T14:00:00Z | 340 |
| Fiorentina | Sassuolo | 2024-04-27T14:00:00Z | 341 |
| Frosinone | Salernitana | 2024-04-27T14:00:00Z | 340 |
| Genoa | Cagliari | 2024-04-27T14:00:00Z | 371 |
| Inter Milan | Torino | 2024-04-27T14:00:00Z | 340 |
| Lazio | Hellas Verona FC | 2024-04-27T14:00:00Z | 340 |
| Napoli | AS Roma | 2024-04-27T14:00:00Z | 254 |
| Atalanta BC | Empoli | 2024-04-27T16:30:00Z | 40 |
| Bologna | Udinese | 2024-04-27T16:30:00Z | 40 |
| Fiorentina | Sassuolo | 2024-04-27T16:30:00Z | 40 |
| Genoa | Cagliari | 2024-04-27T16:30:00Z | 9 |
| Napoli | AS Roma | 2024-04-27T16:30:00Z | 126 |
| AC Milan | Genoa | 2024-05-04T14:00:00Z | 178 |
| AS Roma | Juventus | 2024-05-04T14:00:00Z | 177 |
| Cagliari | Lecce | 2024-05-04T14:00:00Z | 117 |
| Empoli | Frosinone | 2024-05-04T14:00:00Z | 179 |
| Hellas Verona FC | Fiorentina | 2024-05-04T14:00:00Z | 177 |
| Salernitana | Atalanta BC | 2024-05-04T14:00:00Z | 224 |
| Sassuolo | Inter Milan | 2024-05-04T14:00:00Z | 116 |
| Torino | Bologna | 2024-05-04T14:00:00Z | 117 |
| Udinese | Napoli | 2024-05-04T14:00:00Z | 225 |
| AC Milan | Genoa | 2024-05-04T16:30:00Z | 187 |
| AS Roma | Juventus | 2024-05-04T16:30:00Z | 187 |
| Cagliari | Lecce | 2024-05-04T16:30:00Z | 248 |
| Empoli | Frosinone | 2024-05-04T16:30:00Z | 187 |
| Hellas Verona FC | Fiorentina | 2024-05-04T16:30:00Z | 187 |
| Salernitana | Atalanta BC | 2024-05-04T16:30:00Z | 140 |
| Udinese | Napoli | 2024-05-04T16:30:00Z | 139 |
| Atalanta BC | AS Roma | 2024-05-11T14:00:00Z | 45 |
| Fiorentina | Monza | 2024-05-11T14:00:00Z | 302 |
| Lazio | Empoli | 2024-05-11T14:00:00Z | 45 |
| Lecce | Udinese | 2024-05-11T14:00:00Z | 245 |
| AS Roma | Genoa | 2024-05-18T14:00:00Z | 319 |
| Bologna | Juventus | 2024-05-18T14:00:00Z | 319 |
| Fiorentina | Napoli | 2024-05-18T14:00:00Z | 317 |
| Inter Milan | Lazio | 2024-05-18T14:00:00Z | 316 |
| Monza | Frosinone | 2024-05-18T14:00:00Z | 126 |
| Salernitana | Hellas Verona FC | 2024-05-18T14:00:00Z | 320 |
| Sassuolo | Cagliari | 2024-05-18T14:00:00Z | 181 |
| Torino | AC Milan | 2024-05-18T14:00:00Z | 181 |
| Udinese | Empoli | 2024-05-18T14:00:00Z | 126 |
| AC Milan | Salernitana | 2024-05-25T14:00:00Z | 67 |
| Atalanta BC | Torino | 2024-05-25T14:00:00Z | 68 |
| Cagliari | Fiorentina | 2024-05-25T14:00:00Z | 67 |
| Empoli | AS Roma | 2024-05-25T14:00:00Z | 18 |
| Frosinone | Udinese | 2024-05-25T14:00:00Z | 19 |
| Genoa | Bologna | 2024-05-25T14:00:00Z | 68 |
| Hellas Verona FC | Inter Milan | 2024-05-25T14:00:00Z | 18 |
| Lazio | Sassuolo | 2024-05-25T14:00:00Z | 19 |
| Napoli | Lecce | 2024-05-25T14:00:00Z | 19 |
| Atalanta BC | Torino | 2024-05-26T13:00:00Z | 52 |
| Juventus | Monza | 2024-05-26T13:00:00Z | 53 |
| Napoli | Lecce | 2024-05-26T13:00:00Z | 52 |
| AC Milan | Salernitana | 2024-05-26T16:00:00Z | 58 |
| Cagliari | Fiorentina | 2024-05-26T16:00:00Z | 58 |
| Empoli | AS Roma | 2024-05-26T16:00:00Z | 58 |
| Frosinone | Udinese | 2024-05-26T16:00:00Z | 58 |
| Genoa | Bologna | 2024-05-26T16:00:00Z | 58 |
| Hellas Verona FC | Inter Milan | 2024-05-26T16:00:00Z | 58 |
| Juventus | Monza | 2024-05-26T16:00:00Z | 4 |
| Lazio | Sassuolo | 2024-05-26T16:00:00Z | 58 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | before KO | 19 | 19 |
| none | after KO | 3 | 2 |
| none | before KO | 17 | 17 |

### Bookmakers, 2023-24

Share of the 380 fixtures with the book in any snapshot at or before kick-off, and of the 189,694 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 99.7% | 98.8% | UK retail | `sport888` |
| `betfair_exchange` | 99.7% | 92.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betvictor` | 99.7% | 78.4% | UK retail | none |
| `betway` | 99.7% | 97.9% | UK retail | none |
| `boylesports` | 99.7% | 75.0% | UK retail | none |
| `casumo` | 99.7% | 83.2% | neither | none |
| `coral` | 99.7% | 77.6% | UK retail | none |
| `leovegas` | 99.7% | 81.8% | neither | none |
| `livescorebet` | 99.7% | 94.2% | neither | none |
| `matchbook` | 99.7% | 53.9% | exchange | none |
| `mrgreen` | 99.7% | 83.2% | neither | none |
| `paddypower` | 99.7% | 99.5% | UK retail | none |
| `skybet` | 99.7% | 87.8% | UK retail | none |
| `unibet_uk` | 99.7% | 83.2% | UK retail | none |
| `virginbet` | 99.7% | 94.3% | neither | none |
| `williamhill` | 99.7% | 92.7% | UK retail | none |
| `ladbrokes` | 96.6% | 75.5% | UK retail | `ladbrokes_uk` |
| `grosvenor` | 78.7% | 68.7% | neither | none |
| `betfair_sportsbook` | 23.9% | 13.7% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 99.7% | 120 | 5 | 26 | 377/380 | 99.7% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 99.7% | 1,320 | 10 | 50 | 377/380 | 99.7% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 98.5% | 49,486 | 0 | 840 | 358/380 | 98.3% |

Fixtures first stored less than 174 h before kick-off: 28, first stored at leads (h: fixtures) 76: 1, 94: 1, 100: 1, 109: 1, 124: 1, 126: 4, 139: 1, 145: 1, 146: 1, 147: 1, 149: 1, 151: 2, 154: 1, 157: 1, 164: 1, 166: 1, 167: 1, 168: 2, 169: 1, 170: 3, 172: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 379/380 | 99.5% | 99.5% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 379/380 | 99.5% | 99.5% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2024-02-25T19:15:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |
| 2024-05-27T00:40:38Z | 2024-05-26T20:55:37Z | 2024-05-27T06:50:37Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 11,123; stored 11,115; covered by a recorded gap 8; missing 0. Distinct stored snapshot times, any market: 11,116, × 10 units = 111,160 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 2.

