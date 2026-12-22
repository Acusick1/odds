## 2026-27-topup

### Games, 2026-27-topup

9 FINAL games; 9 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 10.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Rodez AF | Stade de Reims | 2026-12-04T19:00:00Z | 10 |
| Montpellier | Nantes | 2026-12-05T13:00:00Z | 11 |
| Boulogne | Rodez AF | 2026-12-11T19:00:00Z | 163 |
| Guingamp | Dijon | 2026-12-11T19:00:00Z | 163 |
| Nancy | Clermont | 2026-12-11T19:00:00Z | 163 |
| Nantes | Annecy FC | 2026-12-11T19:00:00Z | 163 |
| Stade Lavallois | USL Dunkerque | 2026-12-11T19:00:00Z | 163 |
| Pau FC | Saint Etienne | 2026-12-12T13:00:00Z | 79 |
| Red Star | Grenoble | 2026-12-12T13:00:00Z | 117 |
| Metz | Stade de Reims | 2026-12-12T19:00:00Z | 8 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 12 | 1 |

### Bookmakers, 2026-27-topup

Share of the 9 games with the book in any snapshot at or before kick-off, and of the 856 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 96.7% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 97.9% | neither | none |
| `betfair_exchange` | 100.0% | 85.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 95.6% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 96.8% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 97.9% | UK retail | none |
| `betway` | 100.0% | 87.4% | UK retail | none |
| `boylesports` | 100.0% | 93.6% | UK retail | none |
| `casumo` | 100.0% | 99.9% | neither | none |
| `coral` | 100.0% | 88.0% | UK retail | none |
| `grosvenor` | 100.0% | 90.5% | neither | none |
| `ladbrokes` | 100.0% | 88.2% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 90.5% | neither | none |
| `matchbook` | 100.0% | 73.6% | exchange | none |
| `paddypower` | 100.0% | 95.6% | UK retail | none |
| `skybet` | 100.0% | 95.6% | UK retail | none |
| `smarkets` | 100.0% | 98.5% | exchange | none |
| `virginbet` | 100.0% | 90.5% | neither | none |
| `williamhill` | 100.0% | 23.1% | UK retail | none |
| `unibet_uk` | 22.2% | 27.2% | UK retail | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,080 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 11,880 | 100.0% | 0 | 0 | 0 | 9/9 | 98.0% |
| KO−1441m..KO−10080m, max age 360m | 77,760 | 94.9% | 3,956 | 0 | 0 | 8/9 | 45.9% |

Games first stored less than 174 h before kick-off: 6, first stored at leads (h: games) 102: 1, 168: 5.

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

Planned 190; stored 190; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 190, × 10 units = 1,900 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

