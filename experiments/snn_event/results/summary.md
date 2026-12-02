# Baseline-SNN og event-SNN på FIR250

PYNQ-Z2, Vivado og Vitis 2026.1, FIR, 250 samples pr. vindue og fem klasser inklusive Idle. Begge worktrees tager udgangspunkt i `66f3348`. Softwareforsøget bruger det gemte split med 70 træningsoptagelser, 15 valideringsoptagelser og 15 testoptagelser.

## Softwaretest efter tuning

Hver model blev gen­trænet i 100 epoker med seeds 43, 44 og 45. Validering valgte hvert checkpoint. Alle seks checkpoints blev derefter evalueret på de samme 75 testvinduer. Procentpoint efter ± er standardafvigelsen mellem de tre seeds. [Testresultater](tuning/final/test_summary.json) · [Validering](tuning/final/validation.csv)

| Indstilling | Baseline-SNN | Event-SNN |
| --- | ---: | ---: |
| Træningsstride | 10 | 10 |
| Encoder-tærskel i enheder af standardafvigelsen pr. akse | 0,35 | 0,35 |
| β | 0,80 | 0,95 |
| Learning rate | 0,002 | 0,001 |
| Augmentation | `mild` | `off` |

| Testmåling | Baseline-SNN | Event-SNN |
| --- | ---: | ---: |
| Fixed-point, seed 43 | 55/75 (73,3 %) | 50/75 (66,7 %) |
| Fixed-point, seed 44 | 51/75 (68,0 %) | 42/75 (56,0 %) |
| Fixed-point, seed 45 | 58/75 (77,3 %) | 47/75 (62,7 %) |
| Fixed-point, gennemsnit ± SD | **72,9 % ± 4,7 procentpoint** | **61,8 % ± 5,4 procentpoint** |
| Flydende komma, gennemsnit | 73,3 % | 61,8 % |
| Gestus i fixed-point, gennemsnit | 66,1 % | 52,2 % |
| Idle i fixed-point | 15/15 ved hvert seed | 15/15 ved hvert seed |

Baseline ligger 11,1 procentpoint højere i det fælles fixed-point-forsøg. Cirkel er den svageste klasse for begge, og den forveksles oftest med trekant. Over de tre kørsler genkender baseline alle 45 stregvinduer, hvor event genkender 27. Event genkender 38 firkantvinduer mod baselinens 30. De 45 svar pr. klasse er tre evalueringer af de samme 15 vinduer.

Dette er et pilotforsøg med split pr. enkeltoptagelse. Flere optagelser kan komme fra samme optagerun på tværs af splits. En måling af generalisering til nye sessioner kræver grupperede splits efter optagerun.

## FPGA-replay med vægtene fra før tuning

Samme 75 FIR-testvinduer, fem inferenser pr. vindue. DFX-indlæsning er målt separat. De samlede resultater har et `replay.json` under hver variant i `hardware/`. Baselinens `pc_replay.json` registrerer DFX-indlæsningen, hvor forsøgets `replay.json` registrerer målingen efter indlæsning.

| Måling på PYNQ-Z2 | Baseline-SNN | Event-SNN |
| --- | ---: | ---: |
| Median, alle | 6,549 ms | 2,022 ms |
| Median, gestus | 6,549 ms | 2,318 ms |
| Median, Idle | 6,549 ms | 0,034 ms |
| p95, alle | 6,549 ms | 4,121 ms |
| Maksimum, alle | 6,549 ms | 4,409 ms |
| DFX-indlæsning | 42,457 ms | 42,457 ms |
| Accuracy på kortet | 51/75 (68,0 %) | 35/75 (46,7 %) |

Event reducerede medianen med en faktor 3,24 på det målte build. De tunede checkpoints har deres egne softwaretal. En FPGA-måling med de nye vægte kræver deres egne HLS-eksporter, Vivado-builds og replay.

## Ressourcer i den routede DFX-region

`Used` og `Available` er læst fra `report_utilization -pblocks pblock_rp` på begge routede designs for `xc7z020clg400-1`. [Baseline Pblock](hardware/baseline/util_rp_snn.rpt) · [Event Pblock](hardware/event/util_rp_snn.rpt) · [Sammenligning som CSV](hardware/pblock_comparison.csv)

| Ressource | Baseline brugt | Event brugt | Tilgængeligt | Ændring |
| --- | ---: | ---: | ---: | ---: |
| LUT | 6.705 | 4.146 | 36.400 | −2.559 (−38,2 %) |
| FF | 6.064 | 5.333 | 72.800 | −731 (−12,1 %) |
| BRAM-tiles | 5,5 | 7,5 | 100 | +2,0 |
| DSP | 8 | 8 | 160 | 0 |

BRAM svarer til 11 og 15 RAMB18-blokke. Den routede event-SNN opnåede **WNS +0,550 ns** og **WHS +0,013 ns** ved 100 MHz. Samleren placerer de lokale timingrapporter ved siden af Pblock-rapporterne.

Baseline er det mest præcise valg på dette testsæt. Event-forsøget dokumenterer en hurtigere inferens på kortet samt et lavere LUT- og FF-forbrug for det målte build.
