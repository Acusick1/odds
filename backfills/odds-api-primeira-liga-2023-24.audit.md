## 2023-24

### Games, 2023-24

306 FINAL games; 306 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 21.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Arouca | Casa Pia | 2023-09-16T22:00:00Z | 10 |
| Boavista Porto | Chaves | 2023-09-16T22:00:00Z | 10 |
| CF Estrela | FC Porto | 2023-09-16T22:00:00Z | 10 |
| Gil Vicente | Estoril | 2023-09-16T22:00:00Z | 10 |
| Rio Ave FC | Famalicão | 2023-09-16T22:00:00Z | 10 |
| SC Farense | Braga | 2023-09-16T22:00:00Z | 10 |
| Sporting Lisbon | Moreirense FC | 2023-09-16T22:00:00Z | 10 |
| Vitória SC | Portimonense | 2023-09-16T22:00:00Z | 10 |
| Vizela | Benfica | 2023-09-16T22:00:00Z | 10 |
| Gil Vicente | Vitória SC | 2024-01-28T15:30:00Z | 11 |
| Famalicão | Sporting Lisbon | 2024-02-03T18:00:00Z | 186 |
| Famalicão | Sporting Lisbon | 2024-02-03T19:00:00Z | 14 |
| Portimonense | Braga | 2024-03-30T19:00:00Z | 12 |
| Vizela | Casa Pia | 2024-03-30T19:00:00Z | 20 |
| Arouca | Vitória SC | 2024-05-19T16:00:00Z | 24 |
| CF Estrela | Gil Vicente | 2024-05-19T16:00:00Z | 41 |
| Famalicão | Casa Pia | 2024-05-19T16:00:00Z | 24 |
| Moreirense FC | Estoril | 2024-05-19T16:00:00Z | 24 |
| Rio Ave FC | Benfica | 2024-05-19T16:00:00Z | 24 |
| SC Farense | Portimonense | 2024-05-19T16:00:00Z | 41 |
| Sporting Lisbon | Chaves | 2024-05-19T16:00:00Z | 41 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 7 | 2 |
| h2h | before KO | 5 | 5 |
| none | after KO | 10 | 10 |
| none | before KO | 1 | 1 |

### Bookmakers, 2023-24

Share of the 306 games with the book in any snapshot at or before kick-off, and of the 63,103 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.2% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 89.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `boylesports` | 100.0% | 86.3% | UK retail | none |
| `casumo` | 100.0% | 92.4% | neither | none |
| `coral` | 100.0% | 94.4% | UK retail | none |
| `ladbrokes` | 100.0% | 94.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 89.9% | neither | none |
| `livescorebet` | 100.0% | 89.3% | neither | none |
| `matchbook` | 100.0% | 70.0% | exchange | none |
| `mrgreen` | 100.0% | 92.4% | neither | none |
| `paddypower` | 100.0% | 99.8% | UK retail | none |
| `unibet_uk` | 100.0% | 92.4% | UK retail | none |
| `virginbet` | 100.0% | 89.4% | neither | none |
| `williamhill` | 100.0% | 92.4% | UK retail | none |
| `betway` | 96.4% | 93.8% | UK retail | none |
| `grosvenor` | 76.5% | 69.7% | neither | none |
| `betvictor` | 74.8% | 66.0% | UK retail | none |
| `skybet` | 65.7% | 57.6% | UK retail | none |
| `betfair_sportsbook` | 18.0% | 16.0% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 36,720 | 99.6% | 0 | 25 | 112 | 301/306 | 99.6% |
| KO−121m..KO−1440m, max age 60m | 403,920 | 100.0% | 0 | 75 | 0 | 297/306 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 2,643,840 | 78.3% | 573,045 | 0 | 0 | 71/306 | 71.4% |

Games first stored less than 174 h before kick-off: 245, first stored at leads (h: games) 43: 1, 46: 1, 53: 1, 64: 1, 66: 1, 67: 1, 70: 1, 72: 1, 75: 1, 76: 1, 78: 2, 80: 1, 81: 1, 83: 1, 84: 1, 85: 2, 88: 1, 89: 1, 90: 1, 91: 1, 94: 2, 96: 3, 98: 2, 99: 2, 100: 4, 102: 2, 103: 2, 104: 4, 105: 4, 106: 1, 107: 2, 111: 1, 112: 1, 113: 1, 114: 2, 115: 6, 117: 2, 118: 4, 119: 1, 120: 6, 121: 4, 122: 4, 123: 6, 124: 9, 125: 6, 126: 9, 127: 6, 128: 4, 129: 7, 130: 2, 131: 2, 132: 2, 133: 1, 135: 1, 136: 1, 137: 1, 138: 1, 139: 2, 141: 3, 142: 4, 143: 1, 144: 3, 145: 5, 146: 8, 147: 5, 148: 12, 149: 4, 150: 10, 151: 8, 152: 6, 153: 6, 154: 2, 155: 2, 160: 1, 162: 4, 163: 1, 164: 1, 165: 1, 166: 1, 167: 2, 168: 7, 170: 1, 171: 3, 173: 1, 174: 1.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 306/306 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 306/306 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 13.

| Planned | Returned | Next |
|---|---|---|
| 2023-09-16T20:25:38Z | 2023-09-16T20:20:42Z | 2023-09-16T21:15:41Z |
| 2023-09-24T17:35:38Z | 2023-09-24T17:30:40Z | 2023-09-24T18:20:41Z |
| 2023-09-24T18:40:38Z | 2023-09-24T18:35:40Z | 2023-09-24T18:55:40Z |
| 2023-09-30T20:25:38Z | 2023-09-30T20:15:42Z | 2023-09-30T20:55:40Z |
| 2023-10-08T16:25:38Z | 2023-10-08T16:20:39Z | 2023-10-08T16:35:38Z |
| 2023-12-02T19:50:38Z | 2023-12-02T19:45:39Z | 2023-12-02T20:00:39Z |
| 2023-12-03T21:25:38Z | 2023-12-03T21:20:38Z | 2023-12-03T21:45:38Z |
| 2023-12-05T02:10:38Z | 2023-12-04T22:25:39Z | 2023-12-06T19:25:40Z |
| 2023-12-15T14:10:38Z | 2023-12-15T13:50:39Z | 2023-12-15T14:15:39Z |
| 2023-12-23T21:25:38Z | 2023-12-23T17:40:38Z | 2023-12-25T02:40:38Z |
| 2023-12-31T02:25:38Z | 2023-12-30T22:35:38Z | 2024-01-03T01:30:38Z |
| 2024-01-22T02:25:38Z | 2024-01-21T22:40:38Z | 2024-01-22T13:15:38Z |
| 2024-02-25T19:15:38Z | 2024-02-25T19:10:38Z | 2024-02-25T20:10:39Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2024-02-24T19:17:17Z).

### Calls, 2023-24

Planned 9,614; stored 9,554; covered by a recorded gap 57; missing 3. Distinct stored historical-odds snapshot times, any market: 9,562, × 10 units = 95,620 units. `1x2` snapshot times matching no planned call (gap returns, probes): 7. Planned calls that serve only games not yet stored at that time (not listed): 29.

Missing calls: 2024-05-13T01:25:38Z, 2024-05-13T07:25:38Z, 2024-05-13T13:25:38Z

