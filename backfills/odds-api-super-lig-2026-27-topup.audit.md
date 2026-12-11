## 2026-27-topup

### Games, 2026-27-topup

9 FINAL games; 9 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 17.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Samsunspor | Genclerbirligi SK | 2026-11-28T13:00:00Z | 3 |
| Gazişehir Gaziantep | Amed SK | 2026-11-28T16:00:00Z | 4 |
| Çorum FK | Kocaelispor | 2026-11-29T10:30:00Z | 6 |
| Çorum FK | Kocaelispor | 2026-11-29T10:31:00Z | 1 |
| Eyüpspor | Basaksehir | 2026-11-29T13:00:00Z | 7 |
| Fenerbahce | Erzurum BB | 2026-11-29T16:00:00Z | 8 |
| Goztepe | Trabzonspor | 2026-11-30T16:00:00Z | 12 |
| Besiktas JK | Galatasaray | 2026-11-30T18:00:00Z | 12 |
| Çorum FK | Amed SK | 2026-12-11T17:00:00Z | 228 |
| Erzurum BB | Kasimpasa SK | 2026-12-12T10:30:00Z | 224 |
| Alanyaspor | Samsunspor | 2026-12-12T13:00:00Z | 224 |
| Eyüpspor | Galatasaray | 2026-12-12T16:00:00Z | 193 |
| Kocaelispor | Genclerbirligi SK | 2026-12-13T10:30:00Z | 133 |
| Çaykur Rizespor | Basaksehir | 2026-12-13T13:00:00Z | 102 |
| Goztepe | Torku Konyaspor | 2026-12-13T13:00:00Z | 133 |
| Fenerbahce | Trabzonspor | 2026-12-13T16:00:00Z | 102 |
| Gazişehir Gaziantep | Besiktas JK | 2026-12-14T17:00:00Z | 29 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 3 | 1 |

### Bookmakers, 2026-27-topup

Share of the 9 games with the book in any snapshot at or before kick-off, and of the 1,631 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 98.3% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 96.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 96.7% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 99.3% | UK retail | `betfred_uk` |
| `betway` | 100.0% | 99.3% | UK retail | none |
| `boylesports` | 100.0% | 97.7% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 97.6% | UK retail | none |
| `grosvenor` | 100.0% | 99.9% | neither | none |
| `ladbrokes` | 100.0% | 97.5% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 99.9% | neither | none |
| `matchbook` | 100.0% | 43.8% | exchange | none |
| `paddypower` | 100.0% | 97.0% | UK retail | none |
| `skybet` | 100.0% | 96.9% | UK retail | none |
| `smarkets` | 100.0% | 99.6% | exchange | none |
| `unibet_uk` | 100.0% | 98.9% | UK retail | none |
| `virginbet` | 100.0% | 99.9% | neither | none |
| `williamhill` | 11.1% | 1.7% | UK retail | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,080 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 11,880 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 77,760 | 98.4% | 1,228 | 0 | 0 | 1/9 | 73.0% |

Games first stored less than 174 h before kick-off: 9, first stored at leads (h: games) 162: 1, 164: 3, 167: 2, 168: 3.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 9/9 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 9/9 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 299; stored 298; covered by a recorded gap 0; missing 1. Distinct stored historical-odds snapshot times, any market: 298, × 10 units = 2,980 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2026-11-27T16:55:38Z

