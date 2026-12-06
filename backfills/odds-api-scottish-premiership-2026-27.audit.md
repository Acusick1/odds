## 2026-27

### Games, 2026-27

95 FINAL games; 95 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Falkirk F.C. | Hearts | 2026-08-22T14:00:00Z | 24 |
| Hibernian | Kilmarnock | 2026-08-22T14:00:00Z | 24 |
| Motherwell | Aberdeen | 2026-08-22T14:00:00Z | 24 |
| Rangers | St Mirren | 2026-08-22T14:00:00Z | 9 |
| St Johnstone | Celtic | 2026-08-22T14:00:00Z | 24 |
| St Mirren | Motherwell | 2026-08-29T14:00:00Z | 4 |
| Aberdeen | St Johnstone | 2026-10-10T14:00:00Z | 1 |
| Hibernian | Celtic | 2026-10-24T14:00:00Z | 3 |
| Dundee United | Hearts | 2026-10-31T15:00:00Z | 75 |
| Aberdeen | Dundee United | 2026-12-05T15:00:00Z | 125 |
| Celtic | St Johnstone | 2026-12-05T15:00:00Z | 125 |
| Dundee FC | Falkirk F.C. | 2026-12-05T15:00:00Z | 125 |
| Motherwell | Kilmarnock | 2026-12-05T15:00:00Z | 125 |
| St Mirren | Hearts | 2026-12-05T17:30:00Z | 102 |
| Hibernian | Rangers | 2026-12-07T20:00:00Z | 51 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 16 | 4 |
| none | after KO | 14 | 2 |

### Bookmakers, 2026-27

Share of the 95 games with the book in any snapshot at or before kick-off, and of the 14,927 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 89.2% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 74.8% | neither | none |
| `betfair_exchange` | 100.0% | 80.1% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 93.2% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 74.9% | UK retail | none |
| `boylesports` | 100.0% | 88.3% | UK retail | none |
| `casumo` | 100.0% | 94.1% | neither | none |
| `coral` | 100.0% | 91.9% | UK retail | none |
| `grosvenor` | 100.0% | 92.9% | neither | none |
| `ladbrokes` | 100.0% | 92.3% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 95.4% | neither | none |
| `livescorebet` | 100.0% | 92.8% | neither | none |
| `paddypower` | 100.0% | 68.9% | UK retail | none |
| `smarkets` | 100.0% | 93.9% | exchange | none |
| `unibet_uk` | 100.0% | 92.1% | UK retail | none |
| `virginbet` | 100.0% | 92.8% | neither | none |
| `williamhill` | 100.0% | 89.2% | UK retail | none |
| `matchbook` | 98.9% | 47.1% | exchange | none |
| `betway` | 95.8% | 75.1% | UK retail | none |
| `skybet` | 94.7% | 65.7% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 11,400 | 99.9% | 0 | 0 | 13 | 87/95 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 125,400 | 100.0% | 0 | 0 | 9 | 92/95 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 820,800 | 97.1% | 24,002 | 0 | 0 | 58/95 | 74.3% |

Games first stored less than 174 h before kick-off: 54, first stored at leads (h: games) 93: 1, 95: 1, 110: 1, 132: 1, 139: 1, 143: 1, 147: 1, 159: 2, 162: 4, 163: 3, 164: 1, 165: 2, 166: 2, 167: 9, 168: 15, 169: 1, 171: 1, 172: 4, 174: 3.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min, counted and aged only: this season is sealed ([ADR-0021](../docs/adr/0021-sealed-holdout-and-one-shot-gate.md)), so no price-derived statistic is reported. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 95/95 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 3 (2026-09-02T18:02:14Z, 2026-09-04T15:58:05Z, 2026-09-05T12:01:09Z).

### Calls, 2026-27

Planned 2,161; stored 2,161; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,161, × 10 units = 21,610 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

