## 2022-23

### Games, 2022-23

247 FINAL games; 247 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 15.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Estoril | Boavista Porto | 2022-12-29T19:00:00Z | 167 |
| Arouca | Benfica | 2023-02-01T21:15:00Z | 47 |
| Santa Clara | Boavista Porto | 2023-02-05T14:30:00Z | 207 |
| Portimonense | CS Maritimo | 2023-02-18T15:30:00Z | 307 |
| Santa Clara | Vitória SC | 2023-03-05T14:30:00Z | 62 |
| Santa Clara | Gil Vicente | 2023-05-07T13:30:00Z | 90 |
| Santa Clara | Portimonense | 2023-05-21T14:30:00Z | 85 |
| Braga | Pacos de Ferreira | 2023-05-28T14:30:00Z | 25 |
| Chaves | Boavista Porto | 2023-05-28T14:30:00Z | 230 |
| Estoril | CS Maritimo | 2023-05-28T14:30:00Z | 230 |
| FC Porto | Vitória SC | 2023-05-28T14:30:00Z | 33 |
| Gil Vicente | Casa Pia | 2023-05-28T14:30:00Z | 230 |
| Portimonense | Arouca | 2023-05-28T14:30:00Z | 230 |
| Rio Ave FC | Famalicão | 2023-05-28T14:30:00Z | 35 |
| Vizela | Sporting Lisbon | 2023-05-28T14:30:00Z | 230 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 14 | 14 |
| none | after KO | 5 | 5 |
| none | before KO | 8 | 8 |

### Bookmakers, 2022-23

Share of the 247 games with the book in any snapshot at or before kick-off, and of the 69,101 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 91.1% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 71.0% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 84.4% | UK retail | none |
| `boylesports` | 100.0% | 54.2% | UK retail | none |
| `casumo` | 100.0% | 65.5% | neither | none |
| `ladbrokes` | 100.0% | 88.0% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 65.5% | neither | none |
| `livescorebet` | 100.0% | 76.2% | neither | none |
| `matchbook` | 100.0% | 49.4% | exchange | none |
| `mrgreen` | 100.0% | 65.5% | neither | none |
| `paddypower` | 100.0% | 99.5% | UK retail | none |
| `skybet` | 100.0% | 68.9% | UK retail | none |
| `virginbet` | 100.0% | 76.2% | neither | none |
| `williamhill` | 100.0% | 88.8% | UK retail | none |
| `coral` | 99.2% | 84.3% | UK retail | none |
| `unibet_uk` | 91.1% | 59.9% | UK retail | none |
| `betfair_sportsbook` | 59.9% | 51.1% | UK retail | `betfair_sb_uk` |
| `betvictor` | 43.7% | 31.9% | UK retail | none |
| `marathonbet` | 23.5% | 18.2% | neither | none |
| `betclic` | 16.2% | 10.1% | neither | none |
| `unibet` | 12.6% | 5.6% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 29,640 | 100.0% | 0 | 0 | 2 | 246/247 | 99.6% |
| KO−121m..KO−1440m, max age 60m | 326,040 | 99.8% | 491 | 0 | 2 | 245/247 | 99.5% |

Games first stored less than 25 h before kick-off: 5, first stored at leads (h: games) 16: 1, 24: 4.

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 246/247 | 99.6% | 99.6% | 4.3 | 4.4 | 4.4 | 4.4 |
| Usable | 246/247 | 99.6% | 99.6% | 4.3 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 5 (2022-12-30T17:46:30Z, 2022-12-30T18:06:58Z, 2023-05-11T22:12:53Z, 2023-05-11T23:12:42Z, 2023-05-12T00:12:46Z).

### Calls, 2022-23

Planned 7,558; stored 7,558; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 7,738, × 10 units = 77,380 units. `1x2` snapshot times matching no planned call (gap returns, probes): 180. Planned calls that serve only games not yet stored at that time (not listed): 0.

