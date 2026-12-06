## 2026-27

### Games, 2026-27

117 FINAL games; 117 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 3.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Montpellier | Red Star | 2026-10-24T12:00:00Z | 51 |
| Stade de Reims | Sochaux | 2026-10-31T13:00:00Z | 52 |
| Nantes | Grenoble | 2026-11-21T13:00:00Z | 19 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |
| h2h | before KO | 35 | 10 |
| none | before KO | 1 | 1 |

### Bookmakers, 2026-27

Share of the 117 games with the book in any snapshot at or before kick-off, and of the 14,404 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 95.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 70.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 89.9% | UK retail | `betfair_sb_uk` |
| `boylesports` | 100.0% | 86.6% | UK retail | none |
| `casumo` | 100.0% | 81.4% | neither | none |
| `coral` | 100.0% | 83.2% | UK retail | none |
| `grosvenor` | 100.0% | 80.9% | neither | none |
| `ladbrokes` | 100.0% | 81.2% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 80.9% | neither | none |
| `paddypower` | 100.0% | 97.7% | UK retail | none |
| `skybet` | 100.0% | 95.6% | UK retail | none |
| `virginbet` | 100.0% | 80.9% | neither | none |
| `williamhill` | 100.0% | 95.7% | UK retail | none |
| `betano_uk` | 98.3% | 67.0% | neither | none |
| `betvictor` | 98.3% | 67.0% | UK retail | none |
| `betfred` | 97.4% | 97.3% | UK retail | `betfred_uk` |
| `matchbook` | 97.4% | 56.5% | exchange | none |
| `smarkets` | 97.4% | 95.2% | exchange | none |
| `betway` | 92.3% | 65.1% | UK retail | none |
| `unibet_uk` | 84.6% | 71.6% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,040 | 100.0% | 0 | 0 | 0 | 117/117 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 154,440 | 100.0% | 0 | 0 | 21 | 110/117 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,010,880 | 83.4% | 167,560 | 0 | 0 | 32/117 | 49.0% |

Games first stored less than 174 h before kick-off: 106, first stored at leads (h: games) 36: 4, 99: 1, 101: 4, 103: 2, 105: 3, 117: 2, 119: 10, 120: 2, 121: 2, 123: 2, 125: 1, 126: 1, 127: 2, 138: 10, 149: 7, 150: 2, 151: 1, 157: 1, 161: 3, 162: 5, 163: 2, 166: 2, 167: 16, 168: 19, 172: 1, 174: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2026-09-04T15:58:05Z, 2026-09-04T16:02:38Z).

### Calls, 2026-27

Planned 2,021; stored 2,021; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,022, × 10 units = 20,220 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

