## 2024-25

### Fixtures, 2024-25

233 FINAL fixtures; 233 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 17.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Panathinaikos | PAS Lamia 1964 | 2024-08-19T18:00:00Z | 3 |
| Athens Kallithea FC | Panathinaikos | 2024-08-31T17:00:00Z | 1 |
| Atromitos Athens | PAOK Thessaloniki | 2024-08-31T17:00:00Z | 1 |
| Levadiakos | AEK Athens | 2024-08-31T17:00:00Z | 1 |
| Volos FC | OFI Crete | 2024-08-31T17:00:00Z | 1 |
| AEK Athens | Volos FC | 2024-09-14T17:00:00Z | 180 |
| OFI Crete | Aris Thessaloniki | 2024-09-14T17:00:00Z | 168 |
| Olympiakos Piraeus | Panetolikos Agrinio | 2024-09-14T17:00:00Z | 164 |
| Panserraikos FC | Levadiakos | 2024-09-14T17:00:00Z | 168 |
| PAOK Thessaloniki | Panathinaikos | 2024-09-14T17:00:00Z | 168 |
| Athens Kallithea FC | Atromitos Athens | 2024-10-27T15:00:00Z | 42 |
| Panathinaikos | Aris Thessaloniki | 2024-10-27T18:30:00Z | 41 |
| Athens Kallithea FC | Olympiakos Piraeus | 2024-12-15T18:30:00Z | 230 |
| Panserraikos FC | Levadiakos | 2025-05-18T17:00:00Z | 9 |
| Levadiakos | Volos FC | 2025-05-22T15:00:00Z | 49 |
| Panetolikos Agrinio | Panserraikos FC | 2025-05-22T15:00:00Z | 46 |
| Athens Kallithea FC | PAS Lamia 1964 | 2025-05-22T17:00:00Z | 98 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| none | after KO | 15 | 10 |
| none | before KO | 653 | 55 |

### Bookmakers, 2024-25

Share of the 233 fixtures with the book in any snapshot at or before kick-off, and of the 74,901 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 35.4% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 83.8% | UK retail | none |
| `boylesports` | 100.0% | 49.5% | UK retail | none |
| `coral` | 100.0% | 44.8% | UK retail | none |
| `ladbrokes` | 100.0% | 44.8% | UK retail | `ladbrokes_uk` |
| `paddypower` | 100.0% | 93.8% | UK retail | none |
| `skybet` | 100.0% | 45.9% | UK retail | none |
| `williamhill` | 100.0% | 43.6% | UK retail | none |
| `casumo` | 99.1% | 46.1% | neither | none |
| `grosvenor` | 99.1% | 46.1% | neither | none |
| `leovegas` | 99.1% | 46.1% | neither | none |
| `unibet_uk` | 99.1% | 46.1% | UK retail | none |
| `betfair_sportsbook` | 91.4% | 45.9% | UK retail | `betfair_sb_uk` |
| `livescorebet` | 87.1% | 41.1% | neither | none |
| `virginbet` | 87.1% | 41.2% | neither | none |
| `smarkets` | 70.0% | 62.2% | exchange | none |
| `betvictor` | 68.2% | 25.3% | UK retail | none |
| `mrgreen` | 29.6% | 11.2% | neither | none |
| `888sport` | 27.0% | 9.7% | UK retail | `sport888` |

### Leads, 2024-25

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 27,960 | 100.0% | 0 | 0 | 1 | 232/233 | 99.9% |
| KO−121m..KO−1440m, max age 60m | 307,560 | 100.0% | 0 | 0 | 0 | 233/233 | 99.9% |
| KO−1441m..KO−10080m, max age 360m | 2,013,120 | 97.7% | 47,214 | 0 | 0 | 209/233 | 28.9% |

Fixtures first stored less than 174 h before kick-off: 33, first stored at leads (h: fixtures) 31: 1, 88: 1, 90: 1, 95: 1, 96: 1, 111: 1, 118: 2, 122: 1, 127: 1, 151: 2, 152: 1, 153: 1, 154: 1, 160: 1, 162: 1, 166: 2, 167: 5, 168: 3, 170: 2, 171: 3, 172: 1.

### Near kick-off `betfair_exchange`, 2024-25

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 233/233 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 233/233 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2024-25

Recorded gaps: 0.

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-02-03T15:56:33Z).

### Calls, 2024-25

Planned 6,565; stored 6,565; covered by a recorded gap 0; missing 0. Distinct stored snapshot times, any market: 6,565, × 10 units = 65,650 units. `1x2` snapshot times matching no planned call (gap returns, probes): 0. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

## 2025-26

### Fixtures, 2025-26

236 FINAL fixtures; 236 with a stored `1x2` snapshot at or before kick-off; 0 without.

Listings in stored responses that attached to no event: 36.

| Home | Away | Listed kick-off | Responses |
|---|---|---|---|
| Levadiakos | AE Kifisia FC | 2025-08-23T15:00:00Z | 50 |
| Panathinaikos | OFI Crete | 2025-08-24T16:45:00Z | 137 |
| AE Kifisia FC | Panathinaikos | 2025-09-13T15:00:00Z | 237 |
| Asteras Tripolis | AEL | 2025-09-13T15:00:00Z | 235 |
| Levadiakos | AEK Athens | 2025-09-13T15:00:00Z | 253 |
| OFI Crete | PAOK Thessaloniki | 2025-09-13T15:00:00Z | 236 |
| AEL | AEK Athens | 2025-09-20T15:00:00Z | 194 |
| Levadiakos | OFI Crete | 2025-09-20T15:00:00Z | 195 |
| Panathinaikos | Olympiakos Piraeus | 2025-09-20T15:00:00Z | 195 |
| PAOK Thessaloniki | Panetolikos Agrinio | 2025-09-20T15:00:00Z | 196 |
| AEK Athens | Volos FC | 2025-09-27T15:00:00Z | 57 |
| Aris Thessaloniki | Panserraikos FC | 2025-09-27T15:00:00Z | 57 |
| Asteras Tripolis | PAOK Thessaloniki | 2025-09-27T15:00:00Z | 57 |
| Atromitos Athens | AEL | 2025-09-27T15:00:00Z | 167 |
| OFI Crete | AE Kifisia FC | 2025-09-27T15:00:00Z | 57 |
| Panetolikos Agrinio | Panathinaikos | 2025-09-27T15:00:00Z | 57 |
| Aris Thessaloniki | AEK Athens | 2026-01-10T16:00:00Z | 124 |
| Levadiakos | Volos FC | 2026-01-10T16:00:00Z | 124 |
| OFI Crete | Asteras Tripolis | 2026-01-10T16:00:00Z | 123 |
| Panathinaikos | Panserraikos FC | 2026-01-10T16:00:00Z | 123 |
| Panetolikos Agrinio | Levadiakos | 2026-01-17T16:00:00Z | 36 |
| Asteras Tripolis | Olympiakos Piraeus | 2026-01-17T16:30:00Z | 310 |
| AE Kifisia FC | PAOK Thessaloniki | 2026-01-25T19:00:00Z | 424 |
| Levadiakos | Olympiakos Piraeus | 2026-02-15T14:00:00Z | 62 |
| Asteras Tripolis | AEL | 2026-04-03T00:00:00Z | 10 |
| Panetolikos Agrinio | Atromitos Athens | 2026-04-03T00:00:00Z | 10 |
| AE Kifisia FC | Panserraikos FC | 2026-04-04T16:00:00Z | 9 |
| Levadiakos | Aris Thessaloniki | 2026-04-04T16:00:00Z | 11 |
| Olympiakos Piraeus | AEK Athens | 2026-04-04T16:00:00Z | 12 |
| PAOK Thessaloniki | Panathinaikos | 2026-04-04T16:00:00Z | 10 |
| Volos FC | OFI Crete | 2026-04-04T16:00:00Z | 11 |
| AEL | Panetolikos Agrinio | 2026-04-07T16:00:00Z | 6 |
| Atromitos Athens | AE Kifisia FC | 2026-04-07T16:00:00Z | 6 |
| Panserraikos FC | Asteras Tripolis | 2026-04-07T16:00:00Z | 6 |
| Panserraikos FC | Panetolikos Agrinio | 2026-05-16T16:00:00Z | 247 |
| Panserraikos FC | Panetolikos Agrinio | 2026-05-16T16:50:00Z | 1 |

Odds API historical snapshots of these fixtures outside `1x2`:

| Market | Stamped | Snapshots | Fixtures |
|---|---|---|---|
| h2h | after KO | 9 | 5 |
| h2h | before KO | 9 | 9 |
| none | after KO | 9 | 7 |
| none | before KO | 35 | 35 |

### Bookmakers, 2025-26

Share of the 236 fixtures with the book in any snapshot at or before kick-off, and of the 69,808 such snapshots.

| Book | Fixtures | Snapshots | Role | Odds API keys aliased to it |
|---|---|---|---|---|
| `betfair_exchange` | 100.0% | 40.9% | exchange | `betfair`, `betfair_ex_eu`, `betfair_ex_uk` |
| `betway` | 100.0% | 87.5% | UK retail | none |
| `paddypower` | 100.0% | 97.5% | UK retail | none |
| `skybet` | 100.0% | 92.2% | UK retail | none |
| `smarkets` | 100.0% | 93.0% | exchange | none |
| `williamhill` | 100.0% | 73.2% | UK retail | none |
| `betfair_sportsbook` | 99.6% | 57.4% | UK retail | `betfair_sb_uk` |
| `coral` | 99.2% | 49.0% | UK retail | none |
| `ladbrokes` | 99.2% | 49.0% | UK retail | `ladbrokes_uk` |
| `boylesports` | 98.7% | 60.9% | UK retail | none |
| `unibet_uk` | 89.4% | 47.7% | UK retail | none |
| `betvictor` | 85.6% | 26.3% | UK retail | none |
| `casumo` | 83.9% | 52.8% | neither | none |
| `grosvenor` | 83.9% | 52.8% | neither | none |
| `leovegas` | 83.9% | 52.8% | neither | none |
| `livescorebet` | 81.8% | 51.9% | neither | none |
| `virginbet` | 81.8% | 51.9% | neither | none |
| `888sport` | 67.8% | 58.7% | UK retail | `sport888` |
| `betfred` | 18.6% | 12.5% | UK retail | `betfred_uk` |

### Leads, 2025-26

Whole-minute decisions per fixture and band, served when a stored snapshot lies in `[t − max age, t]` at its actual time. Unserved decisions are split into those before the fixture's first stored snapshot (not yet listed), those a recorded gap's planned snapshot would have served, and the rest. The last column needs `betfair_exchange` and a UK retail book in the same snapshot.

| Band | Decisions | Served | Unserved: not listed | Unserved: gap | Unserved: other | Fixtures fully served | Served, exchange + retail |
|---|---|---|---|---|---|---|---|
| KO−1m..KO−120m, max age 5m | 28,320 | 100.0% | 0 | 0 | 0 | 236/236 | 100.0% |
| KO−121m..KO−1440m, max age 60m | 311,520 | 99.8% | 356 | 0 | 240 | 235/236 | 98.6% |
| KO−1441m..KO−10080m, max age 360m | 2,039,040 | 96.8% | 54,181 | 588 | 10,133 | 173/236 | 39.2% |

Fixtures first stored less than 174 h before kick-off: 51, first stored at leads (h: fixtures) 18: 1, 71: 1, 95: 1, 97: 1, 114: 2, 119: 1, 126: 1, 127: 2, 128: 1, 131: 1, 135: 1, 145: 1, 149: 1, 152: 1, 153: 1, 160: 1, 162: 3, 163: 1, 164: 2, 166: 2, 167: 8, 168: 11, 170: 2, 171: 2, 172: 2.

### Near kick-off `betfair_exchange`, 2025-26

Per fixture, the latest exchange snapshot at or before kick-off within 120 min; usable means a back price on every outcome with back overround at most 5%. Research inputs, not validated closing labels.

| Price | Fixtures with one | Within 5 min | Within 10 min | p50 age (min) | p75 age (min) | p90 age (min) | p99 age (min) |
|---|---|---|---|---|---|---|---|
| Any exchange quote | 236/236 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |
| Usable | 236/236 | 100.0% | 100.0% | 4.4 | 4.4 | 4.4 | 4.4 |

Latest exchange snapshot missing an outcome's back price: 0 fixtures.

### Provider gaps and off-phase snapshots, 2025-26

Recorded gaps: 1.

| Planned | Returned | Next |
|---|---|---|
| 2025-10-20T17:55:38Z | 2025-10-20T16:31:34Z | 2025-10-20T19:32:57Z |

Stored snapshot times off the grid's phase (outside their nearest grid time's whole minute): 1 (2025-10-20T16:31:34Z).

### Calls, 2025-26

Planned 6,511; stored 6,510; covered by a recorded gap 1; missing 0. Distinct stored snapshot times, any market: 6,511, × 10 units = 65,110 units. `1x2` snapshot times matching no planned call (gap returns, probes): 1. Planned calls that serve only fixtures not yet stored at that time (not listed): 0.

