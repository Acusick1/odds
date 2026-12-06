## 2026-27

### Games, 2026-27

107 FINAL games; 107 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 19.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Braga | Gil Vicente | 2026-08-16T19:30:00Z | 287 |
| Moreirense FC | Benfica | 2026-08-22T11:00:00Z | 9 |
| CF Estrela | Braga | 2026-08-26T03:00:00Z | 177 |
| Sporting Lisbon | Nacional | 2026-09-04T19:15:00Z | 58 |
| Casa Pia | Santa Clara | 2026-10-10T14:30:00Z | 68 |
| Nacional | Académico de Viseu | 2026-11-07T15:30:00Z | 242 |
| Nacional | Académico de Viseu | 2026-11-07T15:44:00Z | 1 |
| Nacional | Académico de Viseu | 2026-11-07T16:11:00Z | 5 |
| Nacional | Académico de Viseu | 2026-11-07T16:35:00Z | 3 |
| Estoril | CS Maritimo | 2026-11-08T15:30:00Z | 266 |
| Sporting Lisbon | CS Maritimo | 2026-12-04T20:15:00Z | 207 |
| Nacional | Benfica | 2026-12-05T15:30:00Z | 165 |
| Santa Clara | FC Porto | 2026-12-05T18:00:00Z | 140 |
| Braga | Arouca | 2026-12-05T20:30:00Z | 115 |
| CF Estrela | Gil Vicente | 2026-12-06T15:30:00Z | 96 |
| Rio Ave FC | Casa Pia | 2026-12-06T15:30:00Z | 96 |
| Estoril | Vitória SC | 2026-12-06T18:00:00Z | 71 |
| Famalicão | Académico de Viseu | 2026-12-06T20:30:00Z | 46 |
| Alverca | Moreirense FC | 2026-12-07T20:15:00Z | 30 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 12 | 6 |
| h2h | before KO | 6 | 6 |
| none | after KO | 43 | 12 |
| none | before KO | 1 | 1 |

### Bookmakers, 2026-27

Share of the 107 games with the book in any snapshot at or before kick-off, and of the 24,668 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 83.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 80.0% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 90.2% | UK retail | `betfred_uk` |
| `betway` | 100.0% | 85.1% | UK retail | none |
| `matchbook` | 100.0% | 63.4% | exchange | none |
| `paddypower` | 100.0% | 90.1% | UK retail | none |
| `skybet` | 100.0% | 89.2% | UK retail | none |
| `smarkets` | 100.0% | 92.7% | exchange | none |
| `grosvenor` | 99.1% | 91.3% | neither | none |
| `livescorebet` | 99.1% | 91.3% | neither | none |
| `virginbet` | 99.1% | 91.3% | neither | none |
| `casumo` | 98.1% | 91.2% | neither | none |
| `betano_uk` | 97.2% | 78.4% | neither | none |
| `betvictor` | 97.2% | 78.4% | UK retail | none |
| `888sport` | 96.3% | 87.0% | UK retail | `sport888` |
| `boylesports` | 96.3% | 83.4% | UK retail | none |
| `williamhill` | 96.3% | 87.0% | UK retail | none |
| `coral` | 92.5% | 77.5% | UK retail | none |
| `ladbrokes` | 92.5% | 77.5% | UK retail | `ladbrokes_uk` |
| `unibet_uk` | 88.8% | 75.7% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 12,840 | 100.0% | 0 | 0 | 1 | 106/107 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 141,240 | 99.9% | 101 | 5 | 0 | 105/107 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 924,480 | 92.6% | 68,631 | 0 | 0 | 45/107 | 76.7% |

Games first stored less than 174 h before kick-off: 75, first stored at leads (h: games) 22: 1, 26: 1, 78: 1, 94: 1, 107: 1, 119: 1, 122: 2, 123: 1, 124: 1, 126: 1, 129: 1, 133: 1, 141: 2, 143: 3, 146: 2, 148: 1, 154: 1, 155: 1, 162: 6, 163: 1, 165: 2, 167: 9, 168: 24, 170: 2, 171: 1, 172: 6, 173: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 107/107 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 107/107 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2026-11-27T10:10:38Z | 2026-11-27T10:05:36Z | 2026-11-27T10:13:21Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2026-09-04T18:01:01Z).

### Calls, 2026-27

Planned 3,318; stored 3,317; covered by a recorded gap 1; missing 0. Distinct stored historical-odds snapshot times, any market: 3,319, × 10 units = 33,190 units. `1x2` snapshot times matching no planned call (gap returns, probes): 2. Planned calls that serve only games not yet stored at that time (not listed): 0.

