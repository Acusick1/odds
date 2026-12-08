## 2022-23

### Games, 2022-23

337 FINAL games; 337 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 11.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Rotherham United | Bristol City | 2022-12-10T15:00:00Z | 92 |
| Luton Town | Millwall | 2022-12-18T11:30:00Z | 226 |
| Luton Town | Millwall | 2022-12-18T12:00:00Z | 16 |
| Blackpool | Huddersfield Town | 2023-01-21T15:00:00Z | 208 |
| Coventry City | Huddersfield Town | 2023-01-24T19:45:00Z | 22 |
| Huddersfield Town | Bristol City | 2023-01-28T15:00:00Z | 141 |
| Luton Town | Cardiff City | 2023-01-28T15:00:00Z | 141 |
| Norwich City | Birmingham City | 2023-01-28T15:00:00Z | 141 |
| West Bromwich | Wigan Athletic | 2023-01-28T15:00:00Z | 141 |
| Rotherham United | Cardiff City | 2023-03-18T15:00:00Z | 183 |
| Rotherham United | Cardiff City | 2023-03-18T15:01:48Z | 2 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | before KO | 1 | 1 |
| none | before KO | 16 | 16 |

### Bookmakers, 2022-23

Share of the 337 games with the book in any snapshot at or before kick-off, and of the 91,642 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 92.1% | UK retail | `sport888` |
| `betfair_exchange` | 100.0% | 81.3% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 77.7% | UK retail | none |
| `boylesports` | 100.0% | 49.0% | UK retail | none |
| `casumo` | 100.0% | 86.1% | neither | none |
| `coral` | 100.0% | 66.4% | UK retail | none |
| `ladbrokes` | 100.0% | 70.6% | UK retail | `ladbrokes_uk` |
| `leovegas` | 100.0% | 86.0% | neither | none |
| `mrgreen` | 100.0% | 86.1% | neither | none |
| `paddypower` | 100.0% | 93.1% | UK retail | none |
| `skybet` | 100.0% | 79.9% | UK retail | none |
| `williamhill` | 100.0% | 89.5% | UK retail | none |
| `matchbook` | 99.4% | 40.9% | exchange | none |
| `livescorebet` | 97.3% | 86.0% | neither | none |
| `virginbet` | 96.7% | 85.7% | neither | none |
| `unibet_uk` | 85.2% | 69.8% | UK retail | none |
| `betvictor` | 84.3% | 64.8% | UK retail | none |
| `marathonbet` | 39.2% | 28.9% | neither | none |
| `betfair_sportsbook` | 35.0% | 13.1% | UK retail | `betfair_sb_uk` |
| `betclic` | 26.1% | 22.6% | neither | none |
| `unibet` | 22.0% | 16.3% | neither | none |

### Leads, 2022-23

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 40,440 | 100.0% | 0 | 0 | 8 | 333/337 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 444,840 | 100.0% | 0 | 0 | 0 | 337/337 | 100.0% |
| KO−1441m..KO−5400m, max age 360m | 1,334,520 | 99.1% | 0 | 0 | 12,228 | 324/337 | 99.1% |

### Near kick-off `betfair_exchange`, 2022-23

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 337/337 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |
| Usable | 337/337 | 100.0% | 100.0% | 4.3 | 4.3 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2022-23

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 2 (2022-12-30T17:46:30Z, 2022-12-30T18:06:58Z).

### Calls, 2022-23

Planned 4,186; stored 4,186; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 4,288, × 10 units = 42,880 units. `1x2` snapshot times matching no planned call (gap returns, probes): 102. Planned calls that serve only games not yet stored at that time (not listed): 0.

