## 2022-23

### Games, 2022-23

94 FINAL games; 94 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 6.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Olympiakos Piraeus | Panathinaikos | 2023-02-13T19:00:00Z | 10 |
| Aris Thessaloniki | PAOK Thessaloniki | 2023-03-18T17:00:00Z | 4 |
| Aris Thessaloniki | AEK Athens | 2023-05-07T17:00:00Z | 54 |
| Olympiakos Piraeus | Panathinaikos | 2023-05-07T17:00:00Z | 81 |
| Volos FC | PAOK Thessaloniki | 2023-05-07T17:00:00Z | 81 |
| Panetolikos Agrinio | OFI Crete | 2023-05-13T17:00:00Z | 49 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 2 | 2 |
| none | before KO | 19 | 11 |

### Bookmakers, 2022-23

Share of the 94 games with the book in any snapshot at or before kick-off, and of the 16,700 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 90.5% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 55.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `boylesports` | 100.0% | 40.7% | UK retail | none |
| `casumo` | 100.0% | 69.6% | neither | none |
| `coral` | 100.0% | 80.8% | UK retail | none |
| `mrgreen` | 100.0% | 69.6% | neither | none |
| `unibet_uk` | 100.0% | 69.6% | UK retail | none |
| `virginbet` | 100.0% | 86.9% | neither | none |
| `williamhill` | 100.0% | 90.6% | UK retail | none |
| `betfair_sportsbook` | 98.9% | 89.6% | UK retail | `betfair_sb_uk` |
| `leovegas` | 98.9% | 67.2% | neither | none |
| `livescorebet` | 98.9% | 83.8% | neither | none |
| `skybet` | 94.7% | 74.1% | UK retail | none |
| `paddypower` | 91.5% | 87.3% | UK retail | none |
| `betway` | 90.4% | 84.0% | UK retail | none |
| `ladbrokes` | 89.4% | 72.4% | UK retail | `ladbrokes_uk` |
| `betvictor` | 67.0% | 45.2% | UK retail | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 11,280 | 100.0% | 0 | 0 | 0 | 94/94 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 124,080 | 99.7% | 416 | 0 | 0 | 93/94 | 97.5% |
| KO−1441m..KO−10080m, max age 360m | 812,160 | 80.0% | 162,176 | 0 | 14 | 37/94 | 27.7% |

Games first stored less than 174 h before kick-off: 71, first stored at leads (h: games) 17: 1, 37: 4, 41: 1, 62: 1, 63: 1, 64: 1, 66: 1, 68: 1, 71: 1, 89: 1, 90: 1, 93: 1, 94: 1, 95: 1, 96: 1, 97: 2, 98: 1, 99: 1, 125: 5, 137: 1, 138: 3, 141: 1, 143: 3, 144: 2, 152: 1, 153: 1, 161: 1, 162: 2, 164: 1, 165: 1, 166: 6, 167: 4, 168: 7, 169: 6, 171: 1, 172: 2, 173: 1.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 94/94 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 94/94 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 2.

| Planned | Returned | Next |
|---|---|---|
| 2023-02-04T17:55:38Z | no snapshot | 2023-02-10T23:55:38Z |
| 2023-03-12T22:55:38Z | 2023-03-12T19:05:38Z | 2023-03-14T11:45:38Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2023-05-11T23:57:33Z).

### Calls, 2022-23

Planned 2,262; stored 2,223; covered by a recorded gap 37; missing 2. Distinct stored historical-odds snapshot times, any market: 2,225, × 10 units = 22,250 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 39.

Missing calls: 2023-02-10T23:55:38Z, 2023-05-06T22:55:38Z

