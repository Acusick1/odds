## 2026-27-topup

### Games, 2026-27-topup

9 FINAL games; 9 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 18.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Arouca | Rio Ave FC | 2026-11-28T15:30:00Z | 3 |
| Moreirense FC | Santa Clara | 2026-11-28T15:30:00Z | 3 |
| Académico de Viseu | Alverca | 2026-11-28T18:00:00Z | 3 |
| Académico de Viseu | Alverca | 2026-11-28T18:04:00Z | 1 |
| Vitória SC | CF Estrela | 2026-11-28T20:30:00Z | 4 |
| Gil Vicente | Estoril | 2026-11-29T18:00:00Z | 4 |
| FC Porto | Sporting Lisbon | 2026-11-29T20:30:00Z | 5 |
| Benfica | Famalicão | 2026-11-30T20:15:00Z | 6 |
| Casa Pia | Braga | 2026-11-30T20:15:00Z | 6 |
| Académico de Viseu | Arouca | 2026-12-11T20:15:00Z | 230 |
| Estoril | Santa Clara | 2026-12-12T15:30:00Z | 188 |
| CS Maritimo | Rio Ave FC | 2026-12-12T18:00:00Z | 162 |
| Gil Vicente | Sporting Lisbon | 2026-12-12T20:30:00Z | 137 |
| Casa Pia | Nacional | 2026-12-13T15:30:00Z | 96 |
| Moreirense FC | Famalicão | 2026-12-13T15:30:00Z | 96 |
| Vitória SC | Alverca | 2026-12-13T18:00:00Z | 71 |
| FC Porto | CF Estrela | 2026-12-13T20:30:00Z | 46 |
| Benfica | Braga | 2026-12-14T20:15:00Z | 27 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 1 | 1 |

### Bookmakers, 2026-27-topup

Share of the 9 games with the book in any snapshot at or before kick-off, and of the 1,618 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 98.1% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 98.1% | neither | none |
| `betfair_exchange` | 100.0% | 96.8% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 95.5% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 98.1% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 98.1% | UK retail | none |
| `betway` | 100.0% | 93.6% | UK retail | none |
| `boylesports` | 100.0% | 91.2% | UK retail | none |
| `coral` | 100.0% | 97.0% | UK retail | none |
| `grosvenor` | 100.0% | 99.9% | neither | none |
| `ladbrokes` | 100.0% | 97.0% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 99.9% | neither | none |
| `matchbook` | 100.0% | 88.4% | exchange | none |
| `paddypower` | 100.0% | 96.8% | UK retail | none |
| `skybet` | 100.0% | 96.8% | UK retail | none |
| `smarkets` | 100.0% | 99.2% | exchange | none |
| `virginbet` | 100.0% | 99.9% | neither | none |
| `williamhill` | 100.0% | 8.9% | UK retail | none |
| `casumo` | 88.9% | 95.2% | neither | none |
| `unibet_uk` | 88.9% | 89.2% | UK retail | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 1,080 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 11,880 | 100.0% | 0 | 0 | 0 | 9/9 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 77,760 | 97.2% | 2,143 | 0 | 0 | 1/9 | 73.6% |

Games first stored less than 174 h before kick-off: 8, first stored at leads (h: games) 162: 3, 163: 3, 166: 2.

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

Planned 300; stored 299; covered by a recorded gap 0; missing 1. Distinct stored historical-odds snapshot times, any market: 299, × 10 units = 2,990 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 1.

Missing calls: 2026-11-27T20:10:38Z

