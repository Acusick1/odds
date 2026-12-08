## 2022-23

### Games, 2022-23

205 FINAL games; 205 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 0.

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 8 | 8 |
| none | after KO | 3 | 1 |
| none | before KO | 35 | 35 |

### Bookmakers, 2022-23

Share of the 205 games with the book in any snapshot at or before kick-off, and of the 115,219 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 90.1% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 89.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 91.7% | UK retail | none |
| `boylesports` | 100.0% | 37.5% | UK retail | none |
| `casumo` | 100.0% | 77.5% | neither | none |
| `leovegas` | 100.0% | 77.5% | neither | none |
| `livescorebet` | 100.0% | 97.4% | neither | none |
| `matchbook` | 100.0% | 56.0% | exchange | none |
| `mrgreen` | 100.0% | 77.5% | neither | none |
| `paddypower` | 100.0% | 100.0% | UK retail | none |
| `skybet` | 100.0% | 86.2% | UK retail | none |
| `virginbet` | 100.0% | 97.4% | neither | none |
| `williamhill` | 100.0% | 87.9% | UK retail | none |
| `coral` | 89.8% | 75.7% | UK retail | none |
| `ladbrokes` | 89.8% | 76.1% | UK retail | `ladbrokes_uk` |
| `unibet_uk` | 83.9% | 63.3% | UK retail | none |
| `betvictor` | 80.0% | 65.4% | UK retail | none |
| `marathonbet` | 41.5% | 37.7% | neither | none |
| `betfair_sportsbook` | 34.1% | 16.2% | UK retail | `betfair_sb_uk` |
| `betclic` | 31.7% | 23.5% | neither | none |
| `unibet` | 22.0% | 14.0% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 24,600 | 100.0% | 0 | 0 | 0 | 205/205 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 270,600 | 100.0% | 0 | 0 | 0 | 205/205 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 1,771,200 | 100.0% | 0 | 0 | 0 | 205/205 | 100.0% |

Games first stored less than 174 h before kick-off: 6, first stored at leads (h: games) 168: 2, 170: 2, 172: 2.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 205/205 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 205/205 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2022-23

Planned 5,983; stored 5,983; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 6,369, × 10 units = 63,690 units. `1x2` snapshot times matching no planned call (gap returns, probes): 386. Planned calls that serve only games not yet stored at that time (not listed): 0.

