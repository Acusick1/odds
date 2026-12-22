## 2026-27-topup

### Games, 2026-27-topup

20 FINAL games; 20 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 21.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Ascoli | Virtus Entella | 2026-11-28T14:00:00Z | 1 |
| Carrarese | Juve Stabia | 2026-11-28T14:00:00Z | 1 |
| Empoli | Hellas Verona | 2026-11-28T14:00:00Z | 1 |
| Vicenza | Cesena FC | 2026-11-28T16:15:00Z | 1 |
| Palermo | Benevento | 2026-11-28T18:30:00Z | 1 |
| Palermo | Benevento | 2026-11-28T18:31:00Z | 1 |
| Modena | Padova | 2026-11-29T14:00:00Z | 5 |
| Südtirol | Mantova | 2026-11-29T14:00:00Z | 5 |
| Sampdoria | Cremonese | 2026-11-29T16:15:00Z | 5 |
| Arezzo | Pisa | 2026-11-29T18:30:00Z | 6 |
| US Catanzaro 1929 | Avellino | 2026-11-30T19:30:00Z | 10 |
| Juve Stabia | Padova | 2026-12-12T14:00:00Z | 324 |
| Mantova | Benevento | 2026-12-12T14:00:00Z | 323 |
| Pisa | Ascoli | 2026-12-12T14:00:00Z | 323 |
| Cesena FC | Palermo | 2026-12-12T16:15:00Z | 298 |
| Sampdoria | Vicenza | 2026-12-12T18:30:00Z | 274 |
| Cremonese | Carrarese | 2026-12-13T14:00:00Z | 232 |
| Südtirol | Hellas Verona | 2026-12-13T14:00:00Z | 231 |
| Virtus Entella | Arezzo | 2026-12-13T14:00:00Z | 232 |
| Avellino | Empoli | 2026-12-13T16:15:00Z | 205 |
| Modena | US Catanzaro 1929 | 2026-12-13T18:30:00Z | 182 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 12 | 4 |
| h2h | before KO | 2 | 2 |
| none | after KO | 1 | 1 |

### Bookmakers, 2026-27-topup

Share of the 20 games with the book in any snapshot at or before kick-off, and of the 5,223 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 88.1% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 75.0% | neither | none |
| `betfair_exchange` | 100.0% | 66.5% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfred` | 100.0% | 89.9% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 75.0% | UK retail | none |
| `betway` | 100.0% | 86.8% | UK retail | none |
| `boylesports` | 100.0% | 61.8% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 89.5% | UK retail | none |
| `grosvenor` | 100.0% | 100.0% | neither | none |
| `ladbrokes` | 100.0% | 89.5% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 100.0% | neither | none |
| `matchbook` | 100.0% | 61.8% | exchange | none |
| `paddypower` | 100.0% | 89.2% | UK retail | none |
| `skybet` | 100.0% | 88.2% | UK retail | none |
| `smarkets` | 100.0% | 96.7% | exchange | none |
| `unibet_uk` | 100.0% | 88.3% | UK retail | none |
| `virginbet` | 100.0% | 100.0% | neither | none |
| `williamhill` | 100.0% | 28.7% | UK retail | none |
| `betfair_sportsbook` | 90.0% | 55.3% | UK retail | `betfair_sb_uk` |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 2,400 | 100.0% | 0 | 0 | 0 | 20/20 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 26,400 | 100.0% | 0 | 0 | 0 | 20/20 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 172,800 | 97.9% | 3,685 | 0 | 0 | 0/20 | 40.3% |

Games first stored less than 174 h before kick-off: 20, first stored at leads (h: games) 162: 1, 163: 7, 165: 3, 166: 1, 167: 4, 168: 4.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 20/20 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 20/20 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 436; stored 435; covered by a recorded gap 0; missing 1. Distinct stored historical-odds snapshot times, any market: 435, × 10 units = 4,350 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2026-11-27T19:25:38Z

