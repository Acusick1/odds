## 2026-27-topup

### Games, 2026-27-topup

6 FINAL games; 6 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 13.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Atromitos Athens | Panathinaikos | 2026-11-29T15:00:00Z | 1 |
| OFI Crete | Levadiakos | 2026-11-29T15:30:00Z | 1 |
| Aris Thessaloniki | Olympiakos Piraeus | 2026-11-29T17:00:00Z | 2 |
| AEK Athens | PAOK Thessaloniki | 2026-11-29T19:00:00Z | 2 |
| Olympiakos Piraeus | AEK Athens | 2026-12-05T18:00:00Z | 24 |
| Kalamata FC | Panetolikos Agrinio | 2026-12-12T15:00:00Z | 144 |
| Iraklis FC | Aris Thessaloniki | 2026-12-12T15:30:00Z | 150 |
| Levadiakos | Asteras Tripolis | 2026-12-12T16:30:00Z | 147 |
| Levadiakos | Asteras Tripolis | 2026-12-12T17:30:00Z | 3 |
| Atromitos Athens | Olympiakos Piraeus | 2026-12-13T15:00:00Z | 73 |
| AEK Athens | Volos FC | 2026-12-13T17:00:00Z | 125 |
| PAOK Thessaloniki | Panathinaikos | 2026-12-13T17:30:00Z | 46 |
| AE Kifisia FC | OFI Crete | 2026-12-14T17:00:00Z | 48 |

### Bookmakers, 2026-27-topup

Share of the 6 games with the book in any snapshot at or before kick-off, and of the 655 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 99.2% | UK retail | `sport888` |
| `betano_uk` | 100.0% | 84.3% | neither | none |
| `betfair_exchange` | 100.0% | 94.7% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betfair_sportsbook` | 100.0% | 95.1% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 98.9% | UK retail | `betfred_uk` |
| `betvictor` | 100.0% | 83.5% | UK retail | none |
| `betway` | 100.0% | 88.9% | UK retail | none |
| `boylesports` | 100.0% | 97.1% | UK retail | none |
| `casumo` | 100.0% | 100.0% | neither | none |
| `coral` | 100.0% | 93.9% | UK retail | none |
| `grosvenor` | 100.0% | 98.9% | neither | none |
| `ladbrokes` | 100.0% | 93.7% | UK retail | `ladbrokes_uk` |
| `livescorebet` | 100.0% | 98.9% | neither | none |
| `paddypower` | 100.0% | 98.6% | UK retail | none |
| `skybet` | 100.0% | 98.5% | UK retail | none |
| `smarkets` | 100.0% | 100.0% | exchange | none |
| `unibet_uk` | 100.0% | 98.9% | UK retail | none |
| `virginbet` | 100.0% | 98.9% | neither | none |
| `williamhill` | 100.0% | 13.6% | UK retail | none |

### Leads, 2026-27-topup

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 720 | 100.0% | 0 | 0 | 0 | 6/6 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 7,920 | 100.0% | 0 | 0 | 0 | 6/6 | 100.0% |
| KO−1441m..KO−10080m, max age 360m | 51,840 | 99.4% | 292 | 0 | 0 | 4/6 | 77.2% |

Games first stored less than 174 h before kick-off: 5, first stored at leads (h: games) 165: 1, 167: 1, 168: 1, 169: 1, 171: 1.

### Near kick-off `betfair_exchange`, 2026-27-topup

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 6/6 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 6/6 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27-topup

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 0.

### Calls, 2026-27-topup

Planned 171; stored 171; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 171, × 10 units = 1,710 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only games not yet stored at that time (not listed): 0.

