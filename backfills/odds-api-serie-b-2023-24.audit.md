## 2023-24

### Games, 2023-24

380 FINAL games; 370 with a stored `1x2` snapshot at or before kick-off; 10 without.

| Game | Kick-off |
|---|---|
| Lecco v US Catanzaro 1929 | 2023-09-03T16:30:00Z |
| Lecco v Brescia | 2023-09-16T12:00:00Z |
| Modena v Lecco | 2023-09-23T12:00:00Z |
| Lecco v Feralpisalò | 2023-09-26T16:15:00Z |
| Cittadella v Lecco | 2023-10-01T14:15:00Z |
| Cosenza v Lecco | 2023-10-07T12:00:00Z |
| Lecco v Ascoli | 2023-10-21T12:00:00Z |
| Pisa v Lecco | 2023-10-24T16:30:00Z |
| Palermo v Lecco | 2023-10-29T15:15:00Z |
| Reggiana v Lecco | 2023-11-05T15:15:00Z |

Listings in stored responses that attached to no event: 26.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Pisa | Lecce | 2023-08-19T12:00:00Z | 38 |
| Cittadella | Reggiana | 2023-08-19T18:45:00Z | 17 |
| Parma | Feralpisalò | 2023-08-19T18:45:00Z | 17 |
| Pisa | Lecce | 2023-08-19T18:45:00Z | 8 |
| Südtirol | Spezia | 2023-08-19T18:45:00Z | 17 |
| Venezia | Como | 2023-08-19T18:45:00Z | 17 |
| Lecce | US Catanzaro 1929 | 2023-09-03T16:30:00Z | 118 |
| Lecce | US Catanzaro 1929 | 2023-09-03T16:33:07Z | 23 |
| Lecce | Brescia | 2023-09-16T12:00:00Z | 112 |
| Lecce | Brescia | 2023-09-16T12:01:54Z | 19 |
| Modena | Lecce | 2023-09-23T12:00:00Z | 324 |
| Modena | Lecce | 2023-09-23T12:05:07Z | 22 |
| Lecce | Feralpisalò | 2023-09-26T16:15:00Z | 214 |
| Lecce | Feralpisalò | 2023-09-26T16:16:56Z | 23 |
| Cittadella | Lecce | 2023-10-01T14:15:00Z | 151 |
| Cittadella | Lecce | 2023-10-01T14:18:13Z | 24 |
| Cosenza | Lecce | 2023-10-07T12:00:00Z | 173 |
| Cosenza | Lecce | 2023-10-07T12:02:49Z | 24 |
| Lecce | Ascoli | 2023-10-21T12:00:00Z | 115 |
| Lecce | Ascoli | 2023-10-21T12:02:05Z | 19 |
| Pisa | Lecce | 2023-10-24T16:30:00Z | 237 |
| Palermo | Lecce | 2023-10-29T15:15:00Z | 309 |
| Reggiana | Lecce | 2023-11-05T15:15:00Z | 137 |
| Lecce | Spezia | 2023-11-08T17:30:00Z | 3 |
| Parma | Ascoli | 2024-01-13T19:45:00Z | 20 |
| Venezia | Sampdoria | 2024-01-13T19:45:00Z | 20 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 12 | 12 |
| none | after KO | 14 | 14 |
| none | before KO | 6 | 6 |

### Bookmakers, 2023-24

Share of the 380 games with the book in any snapshot at or before kick-off, and of the 56,468 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 97.4% | 99.8% | UK retail | `sport888` |
| `betfair_exchange` | 97.4% | 64.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 97.4% | 95.4% | UK retail | none |
| `casumo` | 97.4% | 72.4% | neither | none |
| `coral` | 97.4% | 87.9% | UK retail | none |
| `ladbrokes` | 97.4% | 87.9% | UK retail | `ladbrokes_uk` |
| `leovegas` | 97.4% | 71.4% | neither | none |
| `livescorebet` | 97.4% | 81.3% | neither | none |
| `matchbook` | 97.4% | 61.5% | exchange | none |
| `mrgreen` | 97.4% | 72.4% | neither | none |
| `paddypower` | 97.4% | 99.9% | UK retail | none |
| `unibet_uk` | 97.4% | 72.4% | UK retail | none |
| `virginbet` | 97.4% | 81.3% | neither | none |
| `williamhill` | 97.4% | 90.4% | UK retail | none |
| `skybet` | 87.1% | 76.8% | UK retail | none |
| `betvictor` | 81.6% | 68.1% | UK retail | none |
| `grosvenor` | 76.8% | 56.3% | neither | none |
| `betfair_sportsbook` | 16.1% | 10.1% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 45,600 | 97.4% | 1,200 | 0 | 0 | 370/380 | 97.4% |
| KO−121m..KO−1440m, max age 60m | 501,600 | 97.4% | 13,200 | 0 | 0 | 370/380 | 97.4% |
| KO−1441m..KO−10080m, max age 360m | 3,283,200 | 81.4% | 609,478 | 0 | 0 | 77/380 | 30.2% |

Games first stored less than 174 h before kick-off: 307, first stored at leads (h: games) 32: 1, 68: 2, 69: 1, 71: 1, 73: 3, 76: 2, 78: 2, 79: 1, 80: 2, 87: 6, 88: 1, 89: 7, 92: 4, 95: 7, 96: 1, 97: 9, 98: 1, 100: 2, 103: 1, 104: 4, 106: 1, 108: 1, 110: 1, 111: 2, 114: 2, 115: 2, 117: 1, 118: 8, 120: 12, 125: 1, 126: 4, 128: 1, 130: 1, 134: 1, 136: 12, 138: 8, 141: 2, 143: 3, 144: 11, 145: 7, 146: 8, 148: 2, 149: 5, 150: 5, 151: 2, 154: 8, 156: 5, 158: 1, 160: 6, 161: 1, 162: 22, 163: 26, 164: 7, 165: 21, 166: 6, 167: 20, 168: 15, 169: 1, 170: 1, 171: 2, 172: 4.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 370/380 | 97.4% | 97.4% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 370/380 | 97.4% | 97.4% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2023-24

Planned 6,042; stored 6,042; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 6,042, × 10 units = 60,420 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

