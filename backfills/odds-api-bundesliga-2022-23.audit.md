## 2022-23

### Games, 2022-23

166 FINAL games; 166 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 1 | 1 |
| none | before KO | 1 | 1 |

### Bookmakers, 2022-23

Share of the 166 games with the book in any snapshot at or before kick-off, and of the 61,800 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 90.1% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 96.6% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 92.3% | UK retail | none |
| `boylesports` | 100.0% | 43.8% | UK retail | none |
| `casumo` | 100.0% | 82.7% | neither | none |
| `coral` | 100.0% | 79.1% | UK retail | none |
| `leovegas` | 100.0% | 82.7% | neither | none |
| `livescorebet` | 100.0% | 96.3% | neither | none |
| `matchbook` | 100.0% | 54.9% | exchange | none |
| `mrgreen` | 100.0% | 82.7% | neither | none |
| `paddypower` | 100.0% | 95.9% | UK retail | none |
| `skybet` | 100.0% | 88.3% | UK retail | none |
| `virginbet` | 100.0% | 96.3% | neither | none |
| `williamhill` | 100.0% | 84.9% | UK retail | none |
| `ladbrokes` | 99.4% | 81.4% | UK retail | `ladbrokes_uk` |
| `unibet_uk` | 81.9% | 63.2% | UK retail | none |
| `betvictor` | 78.3% | 67.3% | UK retail | none |
| `marathonbet` | 45.2% | 40.9% | neither | none |
| `betfair_sportsbook` | 38.6% | 18.8% | UK retail | `betfair_sb_uk` |
| `betclic` | 34.3% | 26.3% | neither | none |
| `unibet` | 23.5% | 19.5% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 19,920 | 100.0% | 0 | 0 | 0 | 166/166 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 219,120 | 100.0% | 0 | 0 | 0 | 166/166 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,434,240 | 99.9% | 0 | 0 | 1,496 | 165/166 | 99.7% |

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 166/166 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 166/166 | 100.0% | 100.0% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 3,747; stored 3,747; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 4,016, × 10 units = 40,160 units. `1x2` snapshot times matching no planned call (gap returns, probes): 269. Planned calls that serve only games not yet stored at that time (not listed): 0.

