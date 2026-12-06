## 2026-27

### Games, 2026-27

140 FINAL games; 140 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 19.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Avellino | Arezzo | 2026-08-22T15:00:00Z | 19 |
| Benevento | Modena | 2026-08-22T15:00:00Z | 19 |
| Cesena FC | Sampdoria | 2026-08-22T15:00:00Z | 19 |
| Empoli | Cremonese | 2026-08-22T15:00:00Z | 19 |
| Hellas Verona | Ascoli | 2026-08-22T15:00:00Z | 19 |
| Palermo | Juve Stabia | 2026-08-22T15:00:00Z | 19 |
| Pisa | Padova | 2026-08-22T15:00:00Z | 19 |
| Vicenza | US Catanzaro 1929 | 2026-08-22T15:00:00Z | 19 |
| Avellino | Palermo | 2026-09-13T13:00:00Z | 8 |
| Pisa | Sampdoria | 2026-12-04T19:30:00Z | 230 |
| Cesena FC | Carrarese | 2026-12-05T14:00:00Z | 187 |
| Mantova | Ascoli | 2026-12-05T14:00:00Z | 189 |
| Modena | Arezzo | 2026-12-05T14:00:00Z | 186 |
| Padova | Vicenza | 2026-12-05T16:15:00Z | 163 |
| Juve Stabia | Benevento | 2026-12-05T18:30:00Z | 139 |
| Avellino | Südtirol | 2026-12-06T14:00:00Z | 97 |
| Cremonese | US Catanzaro 1929 | 2026-12-06T14:00:00Z | 97 |
| Hellas Verona | Palermo | 2026-12-06T16:15:00Z | 72 |
| Virtus Entella | Empoli | 2026-12-06T18:30:00Z | 47 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 9 | 6 |
| h2h | before KO | 5 | 4 |
| none | before KO | 2 | 2 |

### Bookmakers, 2026-27

Share of the 140 games with the book in any snapshot at or before kick-off, and of the 29,970 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 77.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 61.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 82.8% | UK retail | `betfred_uk` |
| `betway` | 100.0% | 69.5% | UK retail | none |
| `boylesports` | 100.0% | 72.7% | UK retail | none |
| `casumo` | 100.0% | 97.2% | neither | none |
| `coral` | 100.0% | 82.8% | UK retail | none |
| `grosvenor` | 100.0% | 97.3% | neither | none |
| `ladbrokes` | 100.0% | 83.2% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 97.2% | neither | none |
| `matchbook` | 100.0% | 59.9% | exchange | none |
| `paddypower` | 100.0% | 81.4% | UK retail | none |
| `skybet` | 100.0% | 79.5% | UK retail | none |
| `smarkets` | 100.0% | 84.0% | exchange | none |
| `unibet_uk` | 100.0% | 77.5% | UK retail | none |
| `virginbet` | 100.0% | 97.2% | neither | none |
| `williamhill` | 100.0% | 77.6% | UK retail | none |
| `betano_uk` | 93.6% | 60.7% | neither | none |
| `betvictor` | 93.6% | 60.7% | UK retail | none |
| `betfair_sportsbook` | 91.4% | 54.7% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 16,800 | 100.0% | 0 | 0 | 4 | 136/140 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 184,800 | 100.0% | 0 | 0 | 6 | 138/140 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,209,600 | 91.0% | 97,954 | 0 | 10,450 | 31/140 | 39.2% |

Games first stored less than 174 h before kick-off: 114, first stored at leads (h: games) 54: 1, 79: 3, 87: 1, 96: 1, 99: 1, 102: 2, 116: 1, 119: 2, 120: 4, 123: 1, 125: 1, 135: 1, 136: 2, 138: 2, 140: 1, 142: 1, 143: 1, 144: 4, 150: 1, 162: 5, 163: 2, 164: 11, 165: 1, 167: 10, 168: 51, 171: 1, 173: 2.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 140/140 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 140/140 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2026-08-31T00:55:38Z | 2026-08-30T21:05:38Z | 2026-08-31T08:30:38Z |

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2026-09-04T15:58:05Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z).

### Calls, 2026-27

Planned 2,999; stored 2,994; covered by a recorded gap 2; missing 3. Distinct stored historical-odds snapshot times, any market: 2,999, × 10 units = 29,990 units. `1x2` snapshot times matching no planned call (gap returns, probes): 5. Planned calls that serve only games not yet stored at that time (not listed): 5.

Missing calls: 2026-08-14T18:25:38Z, 2026-08-15T00:25:38Z, 2026-08-15T06:25:38Z

