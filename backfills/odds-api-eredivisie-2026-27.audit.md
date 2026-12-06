## 2026-27

### Games, 2026-27

126 FINAL games; 126 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| NEC Nijmegen | Excelsior | 2026-08-22T18:00:00Z | 197 |
| FC Utrecht | Go Ahead Eagles | 2026-09-05T16:45:00Z | 191 |
| Heerenveen | SC Telstar | 2026-09-12T19:00:00Z | 56 |
| PSV Eindhoven | Sparta Rotterdam | 2026-09-13T12:30:00Z | 83 |
| SC Telstar | Groningen | 2026-12-04T19:00:00Z | 262 |
| Willem II | Feyenoord | 2026-12-05T15:30:00Z | 258 |
| Sparta Rotterdam | NEC Nijmegen | 2026-12-05T17:45:00Z | 258 |
| AZ Alkmaar | PSV Eindhoven | 2026-12-05T19:00:00Z | 258 |
| Fortuna Sittard | FC Zwolle | 2026-12-05T20:00:00Z | 258 |
| Heerenveen | SC Cambuur | 2026-12-06T11:15:00Z | 255 |
| Ajax | FC Utrecht | 2026-12-06T13:30:00Z | 255 |
| Go Ahead Eagles | FC Twente Enschede | 2026-12-06T13:30:00Z | 255 |
| ADO Den Haag | Excelsior | 2026-12-06T15:45:00Z | 254 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 21 | 11 |
| h2h | before KO | 1007 | 32 |
| none | after KO | 2 | 1 |
| none | before KO | 23 | 6 |

### Bookmakers, 2026-27

Share of the 126 games with the book in any snapshot at or before kick-off, and of the 43,152 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.6% | UK retail | `sport888` |
| `betfred` | 100.0% | 92.2% | UK retail | `betfred_uk` |
| `boylesports` | 100.0% | 87.4% | UK retail | none |
| `coral` | 100.0% | 67.5% | UK retail | none |
| `ladbrokes` | 100.0% | 67.5% | UK retail | `ladbrokes_uk` |
| `williamhill` | 100.0% | 91.5% | UK retail | none |
| `betano_uk` | 99.2% | 56.5% | neither | none |
| `betfair_exchange` | 99.2% | 70.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 99.2% | 58.2% | UK retail | `betfair_sb_uk` |
| `betvictor` | 99.2% | 56.5% | UK retail | none |
| `casumo` | 99.2% | 85.4% | neither | none |
| `grosvenor` | 99.2% | 85.5% | neither | none |
| `livescorebet` | 99.2% | 85.5% | neither | none |
| `matchbook` | 99.2% | 28.2% | exchange | none |
| `paddypower` | 99.2% | 94.7% | UK retail | none |
| `skybet` | 99.2% | 93.4% | UK retail | none |
| `smarkets` | 99.2% | 92.2% | exchange | none |
| `unibet_uk` | 99.2% | 96.0% | UK retail | none |
| `virginbet` | 99.2% | 85.5% | neither | none |
| `betway` | 98.4% | 61.7% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 15,120 | 99.2% | 0 | 0 | 120 | 125/126 | 99.2% |
| KO−121m..KO−1440m, max age 60m | 166,320 | 99.2% | 0 | 0 | 1,326 | 123/126 | 99.2% |
| KO−1441m..KO−10080m, max age 360m | 1,088,640 | 97.9% | 21,872 | 0 | 585 | 108/126 | 91.5% |

Games first stored less than 174 h before kick-off: 26, first stored at leads (h: games) 51: 1, 125: 1, 126: 1, 127: 1, 146: 1, 147: 1, 150: 1, 151: 2, 160: 2, 165: 2, 166: 1, 167: 3, 168: 5, 169: 1, 170: 2, 171: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 125/126 | 99.2% | 99.2% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 125/126 | 99.2% | 99.2% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2026-09-04T15:58:05Z, 2026-09-04T16:02:38Z).

### Calls, 2026-27

Planned 3,610; stored 3,610; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 3,611, × 10 units = 36,110 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

