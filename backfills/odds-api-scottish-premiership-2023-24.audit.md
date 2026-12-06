## 2023-24

### Games, 2023-24

228 FINAL games; 228 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Dundee FC | Hearts | 2023-08-26T14:00:00Z | 4 |
| Dundee FC | Ross County | 2023-10-07T14:00:00Z | 210 |
| Ross County | St Mirren | 2023-10-21T14:00:00Z | 181 |
| St Johnstone | Motherwell | 2023-10-21T14:00:00Z | 181 |
| Aberdeen | Dundee FC | 2023-10-21T17:00:00Z | 181 |
| Livingston | Ross County | 2023-12-02T15:00:00Z | 141 |
| Dundee FC | Aberdeen | 2023-12-23T15:00:00Z | 172 |
| Ross County | Hibernian | 2023-12-23T15:00:00Z | 172 |
| Aberdeen | Motherwell | 2023-12-27T19:45:00Z | 250 |
| Rangers | Ross County | 2023-12-27T19:45:00Z | 227 |
| Dundee FC | St Johnstone | 2024-01-02T15:00:00Z | 161 |
| Dundee FC | Rangers | 2024-03-17T12:00:00Z | 191 |
| Dundee FC | Rangers | 2024-04-10T19:00:00Z | 102 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 4 | 4 |
| none | before KO | 9 | 9 |

### Bookmakers, 2023-24

Share of the 228 games with the book in any snapshot at or before kick-off, and of the 39,702 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.7% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 67.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 87.3% | UK retail | none |
| `boylesports` | 100.0% | 68.5% | UK retail | none |
| `casumo` | 100.0% | 62.4% | neither | none |
| `coral` | 100.0% | 70.7% | UK retail | none |
| `ladbrokes` | 100.0% | 70.7% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 54.7% | neither | none |
| `mrgreen` | 100.0% | 62.4% | neither | none |
| `paddypower` | 100.0% | 100.0% | UK retail | none |
| `skybet` | 100.0% | 78.2% | UK retail | none |
| `unibet_uk` | 100.0% | 62.4% | UK retail | none |
| `virginbet` | 100.0% | 54.6% | neither | none |
| `williamhill` | 100.0% | 77.5% | UK retail | none |
| `matchbook` | 99.1% | 41.1% | exchange | none |
| `leovegas` | 97.4% | 57.7% | neither | none |
| `betvictor` | 83.8% | 57.2% | UK retail | none |
| `grosvenor` | 79.4% | 51.0% | neither | none |
| `betfair_sportsbook` | 16.7% | 13.1% | UK retail | `betfair_sb_uk` |

### Leads, 2023-24

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 27,360 | 100.0% | 0 | 0 | 0 | 228/228 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 300,960 | 100.0% | 0 | 0 | 0 | 228/228 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,969,920 | 92.9% | 140,147 | 0 | 14 | 129/228 | 78.2% |

Games first stored less than 174 h before kick-off: 123, first stored at leads (h: games) 71: 4, 73: 1, 77: 1, 80: 1, 95: 4, 101: 4, 103: 1, 105: 1, 118: 3, 127: 5, 136: 1, 138: 1, 140: 1, 143: 1, 144: 3, 145: 4, 146: 1, 147: 6, 153: 1, 160: 2, 161: 1, 162: 8, 163: 7, 164: 6, 165: 20, 167: 3, 168: 5, 169: 5, 170: 10, 171: 7, 172: 1, 173: 1, 174: 3.

### Near kick-off `betfair_exchange`, 2023-24

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 228/228 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 228/228 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2023-24

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2023-11-22T20:57:41Z).

### Calls, 2023-24

Planned 4,801; stored 4,801; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 4,801, × 10 units = 48,010 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

