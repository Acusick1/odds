## 2026-27

### Games, 2026-27

117 FINAL games; 117 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 16.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Galatasaray | Akhisar Belediyespor | 2026-08-14T18:30:00Z | 8 |
| Amed SK | Erzurum BB | 2026-08-16T13:00:00Z | 2 |
| Basaksehir | Kocaelispor | 2026-08-16T13:00:00Z | 2 |
| Besiktas JK | Eyüpspor | 2026-08-16T13:00:00Z | 2 |
| Kocaelispor | Amed SK | 2026-08-24T13:00:00Z | 9 |
| Besiktas JK | Çorum FK | 2026-08-31T13:00:00Z | 32 |
| Çaykur Rizespor | Alanyaspor | 2026-09-06T12:00:00Z | 23 |
| Galatasaray | Çaykur Rizespor | 2026-12-04T17:00:00Z | 228 |
| Torku Konyaspor | Gazişehir Gaziantep | 2026-12-05T10:30:00Z | 211 |
| Amed SK | Alanyaspor | 2026-12-05T13:00:00Z | 186 |
| Basaksehir | Fenerbahce | 2026-12-05T16:00:00Z | 161 |
| Erzurum BB | Kocaelispor | 2026-12-06T10:30:00Z | 120 |
| Besiktas JK | Samsunspor | 2026-12-06T13:00:00Z | 95 |
| Genclerbirligi SK | Eyüpspor | 2026-12-06T13:00:00Z | 95 |
| Trabzonspor | Çorum FK | 2026-12-06T16:00:00Z | 70 |
| Kasimpasa SK | Goztepe | 2026-12-07T17:00:00Z | 51 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 10 | 5 |
| h2h | before KO | 152 | 11 |
| none | after KO | 36 | 10 |

### Bookmakers, 2026-27

Share of the 117 games with the book in any snapshot at or before kick-off, and of the 27,011 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 82.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 82.4% | UK retail | `betfair_sb_uk` |
| `betway` | 100.0% | 86.2% | UK retail | none |
| `paddypower` | 100.0% | 92.8% | UK retail | none |
| `skybet` | 100.0% | 90.6% | UK retail | none |
| `smarkets` | 100.0% | 92.4% | exchange | none |
| `unibet_uk` | 100.0% | 92.8% | UK retail | none |
| `casumo` | 99.1% | 95.1% | neither | none |
| `grosvenor` | 99.1% | 95.0% | neither | none |
| `livescorebet` | 99.1% | 95.0% | neither | none |
| `virginbet` | 99.1% | 94.9% | neither | none |
| `888sport` | 98.3% | 85.9% | UK retail | `sport888` |
| `betfred` | 98.3% | 95.0% | UK retail | `betfred_uk` |
| `coral` | 98.3% | 81.2% | UK retail | none |
| `ladbrokes` | 98.3% | 81.2% | UK retail | `ladbrokes_uk` |
| `boylesports` | 97.4% | 77.8% | UK retail | none |
| `matchbook` | 97.4% | 29.1% | exchange | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 14,040 | 99.9% | 0 | 0 | 8 | 113/117 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 154,440 | 100.0% | 0 | 0 | 0 | 117/117 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,010,880 | 95.4% | 43,963 | 0 | 2,400 | 35/117 | 81.0% |

Games first stored less than 174 h before kick-off: 92, first stored at leads (h: games) 103: 2, 106: 1, 115: 1, 120: 1, 123: 2, 124: 1, 125: 1, 127: 1, 143: 1, 146: 1, 147: 1, 148: 2, 149: 1, 150: 1, 151: 1, 165: 2, 166: 1, 167: 45, 168: 14, 169: 1, 170: 2, 171: 5, 173: 3, 174: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 117/117 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 5 (2026-09-04T15:02:56Z, 2026-09-04T15:58:05Z, 2026-09-04T16:02:38Z, 2026-09-05T12:01:09Z, 2026-09-12T12:01:33Z).

### Calls, 2026-27

Planned 3,380; stored 3,377; covered by a recorded gap 0; missing 3. Distinct stored historical-odds snapshot times, any market: 3,381, × 10 units = 33,810 units. `1x2` snapshot times matching no planned call (gap returns, probes): 4. Planned calls that serve only games not yet stored at that time (not listed): 3.

Missing calls: 2026-08-07T18:25:38Z, 2026-08-08T00:25:38Z, 2026-08-08T06:25:38Z

