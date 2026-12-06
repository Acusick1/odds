## 2026-27

### Games, 2026-27

83 FINAL games; 83 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 23.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| AEK Athens | Aris Thessaloniki | 2026-08-22T17:00:00Z | 72 |
| AEK Athens | Aris Thessaloniki | 2026-08-22T17:02:00Z | 1 |
| Panathinaikos | AE Kifisia FC | 2026-08-23T18:00:00Z | 42 |
| AE Kifisia FC | AEK Athens | 2026-08-29T15:00:00Z | 25 |
| Aris Thessaloniki | OFI Crete | 2026-08-29T15:00:00Z | 1 |
| Asteras Tripolis | Olympiakos Piraeus | 2026-08-29T15:00:00Z | 1 |
| Atromitos Athens | PAOK Thessaloniki | 2026-08-29T15:00:00Z | 1 |
| Levadiakos | Panathinaikos | 2026-08-29T15:00:00Z | 12 |
| Panetolikos Agrinio | Kalamata FC | 2026-08-29T15:00:00Z | 1 |
| Volos FC | Aris Thessaloniki | 2026-08-29T16:29:00Z | 23 |
| Volos FC | Aris Thessaloniki | 2026-08-29T16:30:00Z | 56 |
| Volos FC | Aris Thessaloniki | 2026-08-29T16:32:00Z | 1 |
| Asteras Tripolis | Aris Thessaloniki | 2026-09-07T15:00:00Z | 6 |
| PAOK Thessaloniki | Kalamata FC | 2026-10-10T15:00:00Z | 149 |
| Atromitos Athens | AEK Athens | 2026-10-17T16:30:00Z | 263 |
| Iraklis FC | Panathinaikos | 2026-11-08T18:00:00Z | 168 |
| Olympiakos Piraeus | AEK Athens | 2026-12-05T18:00:00Z | 90 |
| Kalamata FC | Levadiakos | 2026-12-06T13:00:00Z | 139 |
| Asteras Tripolis | AE Kifisia FC | 2026-12-06T14:00:00Z | 127 |
| Panathinaikos | Aris Thessaloniki | 2026-12-06T15:30:00Z | 40 |
| OFI Crete | Iraklis FC | 2026-12-06T16:00:00Z | 114 |
| PAOK Thessaloniki | Volos FC | 2026-12-06T17:30:00Z | 14 |
| Panetolikos Agrinio | Atromitos Athens | 2026-12-07T17:00:00Z | 18 |

Odds API historical snapshots of these games outside `1x2`:

| Market | Stamped | Snapshots | Games |
|---|---|---|---|
| h2h | after KO | 17 | 8 |
| none | after KO | 2 | 1 |
| none | before KO | 163 | 6 |

### Bookmakers, 2026-27

Share of the 83 games with the book in any snapshot at or before kick-off, and of the 22,996 such snapshots.

| Book | Games | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `888sport` | 100.0% | 79.1% | UK retail | `sport888` |
| `betfair_sportsbook` | 100.0% | 66.5% | UK retail | `betfair_sb_uk` |
| `betfred` | 100.0% | 74.4% | UK retail | `betfred_uk` |
| `boylesports` | 100.0% | 82.2% | UK retail | none |
| `paddypower` | 100.0% | 98.6% | UK retail | none |
| `skybet` | 100.0% | 96.7% | UK retail | none |
| `smarkets` | 100.0% | 83.0% | exchange | none |
| `williamhill` | 100.0% | 79.0% | UK retail | none |
| `betfair_exchange` | 98.8% | 55.2% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `coral` | 97.6% | 49.0% | UK retail | none |
| `ladbrokes` | 97.6% | 49.0% | UK retail | `ladbrokes_uk` |
| `betway` | 96.4% | 40.8% | UK retail | none |
| `casumo` | 96.4% | 57.8% | neither | none |
| `grosvenor` | 96.4% | 55.8% | neither | none |
| `livescorebet` | 96.4% | 55.7% | neither | none |
| `unibet_uk` | 96.4% | 60.2% | UK retail | none |
| `virginbet` | 96.4% | 55.7% | neither | none |
| `betano_uk` | 91.6% | 37.0% | neither | none |
| `betvictor` | 91.6% | 37.0% | UK retail | none |

### Leads, 2026-27

Whole-minute decisions per game and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the game's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Games fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 9,960 | 100.0% | 0 | 0 | 0 | 83/83 | 97.6% |
| KO−121m..KO−1440m, max age 60m | 109,560 | 100.0% | 0 | 0 | 0 | 83/83 | 97.6% |
| KO−1441m..KO−10080m, max age 360m | 717,120 | 99.4% | 4,093 | 0 | 26 | 79/83 | 54.3% |

Games first stored less than 174 h before kick-off: 10, first stored at leads (h: games) 100: 1, 168: 4, 170: 1, 171: 1, 172: 1, 173: 1, 174: 1.

### Near kick-off `betfair_exchange`, 2026-27

Per game, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Games with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 81/83 | 97.6% | 97.6% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 81/83 | 97.6% | 97.6% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 games.

### Provider gaps and off-phase snapshots, 2026-27

Recorded gaps: 0.

Stored historical-odds snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2026-09-04T15:58:05Z).

### Calls, 2026-27

Planned 2,227; stored 2,227; covered by a recorded gap 0; missing 0. Distinct stored historical-odds snapshot times, any market: 2,228, × 10 units = 22,280 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only games not yet stored at that time (not listed): 0.

