# CCR06-04 · Evaluarea E3-SIM

**Coordonator** · Prof. dr. Radu Tudor Ionescu

Commit de execuție `c059c716778e0c4e57567c55e19364dba0416500`. Evaluare în SIM-1 pe loturile CCR-05 înghețate, la u = 3603, cu 150 de blocuri și 9.000 de episoade. Rularea a folosit CPU FP32, un fir Torch per proces și zero zgomot DART.

Paritatea BC este **900/900** cu CCR-05 și **1.300/1.300** cu C3-02, cu zero abateri.

## Contrastul primar RQ2

Verdict **neconcludent** pentru S←1a − S←1b la N=5 în `passthrough`. Diferența medie de succes fizic este **+3,60 pp**, cu IC 95% **[-4,00; +13,20] pp**. Intervalul folosește 10.000 de replicări bootstrap percentilă, reeșantionate pe perechi de semințe cu generatorul NumPy inițializat cu 0.

| Sămânță | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Diferență (pp) | +0,00 | -8,00 | +0,00 | +22,00 | +4,00 |

## Rezultate pe lot și mod

Tabelele reunesc cele cinci semințe de politică. Toate episoadele intră în numitorul ratelor de episod, inclusiv cele cu abatere de admisibilitate. Timpul normalizat folosește perechile în care atât politica, cât și expertul au avut succes fizic. Rata veto/tick folosește apelurile active pe agent, iar rata veto/episod folosește episoadele cu cel puțin un veto.

### N=2 · `rollout_eval`

| Model | Mod | Episoade | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | Simultan | Deadlock | Timeout | Perechi | Timp norm. | Veto | Tick-uri active | Veto/tick | Veto/episod |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BC | `passthrough` | 250 | 98,80% | 89,20% | 9,60% | 0,40% | 0,80% | 0,00% | 0,00% | 0,00% | 247 | 0,9838 | 0 | 521465 | 0,00% | 0,00% |
| T1a | `passthrough` | 250 | 97,20% | 95,60% | 1,60% | 0,00% | 0,00% | 0,00% | 2,80% | 0,00% | 243 | 1,0044 | 0 | 523060 | 0,00% | 0,00% |
| T1b | `passthrough` | 250 | 96,40% | 92,80% | 4,00% | 0,40% | 3,20% | 0,00% | 0,00% | 0,00% | 241 | 0,9997 | 0 | 515285 | 0,00% | 0,00% |
| S←1a | `passthrough` | 250 | 99,20% | 91,20% | 8,00% | 0,40% | 0,40% | 0,00% | 0,00% | 0,00% | 248 | 0,9838 | 0 | 521694 | 0,00% | 0,00% |
| S←1b | `passthrough` | 250 | 97,60% | 90,80% | 6,80% | 0,40% | 2,00% | 0,00% | 0,00% | 0,00% | 244 | 0,9862 | 0 | 518030 | 0,00% | 0,00% |
| BC | `aegis_z1_follow` | 250 | 98,80% | 89,20% | 9,60% | 0,00% | 0,00% | 0,00% | 1,20% | 0,00% | 247 | 1,0078 | 10398 | 529292 | 1,96% | 52,00% |
| T1a | `aegis_z1_follow` | 250 | 93,60% | 92,00% | 1,60% | 0,00% | 0,00% | 0,00% | 6,40% | 0,00% | 234 | 1,0097 | 9478 | 516172 | 1,84% | 73,60% |
| T1b | `aegis_z1_follow` | 250 | 99,20% | 95,20% | 4,40% | 0,40% | 0,00% | 0,00% | 0,40% | 0,00% | 248 | 1,0139 | 6233 | 533873 | 1,17% | 35,20% |
| S←1a | `aegis_z1_follow` | 250 | 98,80% | 90,80% | 8,00% | 0,00% | 0,00% | 0,00% | 1,20% | 0,00% | 247 | 1,0049 | 8563 | 527664 | 1,62% | 42,00% |
| S←1b | `aegis_z1_follow` | 250 | 100,00% | 93,20% | 6,80% | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% | 250 | 1,0101 | 10061 | 532976 | 1,89% | 48,80% |

### N=5 · `rollout_eval`

| Model | Mod | Episoade | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | Simultan | Deadlock | Timeout | Perechi | Timp norm. | Veto | Tick-uri active | Veto/tick | Veto/episod |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BC | `passthrough` | 250 | 88,00% | 67,60% | 21,60% | 1,20% | 10,80% | 0,00% | 3,60% | 0,00% | 220 | 0,9480 | 0 | 1968982 | 0,00% | 0,00% |
| T1a | `passthrough` | 250 | 48,80% | 44,80% | 6,40% | 0,00% | 7,60% | 0,00% | 48,00% | 0,00% | 122 | 1,0218 | 0 | 1779229 | 0,00% | 0,00% |
| T1b | `passthrough` | 250 | 69,20% | 54,00% | 18,40% | 4,80% | 23,60% | 0,00% | 8,00% | 0,00% | 173 | 0,9348 | 0 | 1813959 | 0,00% | 0,00% |
| S←1a | `passthrough` | 250 | 82,80% | 66,00% | 18,40% | 3,20% | 14,00% | 0,00% | 7,20% | 0,00% | 207 | 0,9393 | 0 | 1925506 | 0,00% | 0,00% |
| S←1b | `passthrough` | 250 | 79,20% | 59,60% | 22,80% | 3,20% | 17,60% | 0,00% | 7,60% | 0,00% | 198 | 0,9238 | 0 | 1899106 | 0,00% | 0,00% |
| BC | `aegis_z1_follow` | 250 | 98,80% | 71,20% | 27,60% | 1,20% | 0,00% | 0,00% | 1,20% | 0,00% | 247 | 1,0145 | 87710 | 2162015 | 4,06% | 100,00% |
| T1a | `aegis_z1_follow` | 250 | 42,80% | 38,80% | 7,60% | 0,40% | 0,00% | 0,00% | 56,40% | 0,40% | 107 | 1,0424 | 81332 | 1718843 | 4,73% | 94,40% |
| T1b | `aegis_z1_follow` | 250 | 87,60% | 65,60% | 25,20% | 5,20% | 0,40% | 0,00% | 11,60% | 0,00% | 219 | 1,0226 | 101641 | 2090545 | 4,86% | 99,60% |
| S←1a | `aegis_z1_follow` | 250 | 98,00% | 75,60% | 22,40% | 2,00% | 0,00% | 0,00% | 2,00% | 0,00% | 245 | 1,0132 | 88536 | 2154702 | 4,11% | 100,00% |
| S←1b | `aegis_z1_follow` | 250 | 98,00% | 74,40% | 23,60% | 2,00% | 0,00% | 0,00% | 2,00% | 0,00% | 245 | 1,0169 | 100995 | 2160451 | 4,67% | 100,00% |

### N=10 · `heldout_n10`

| Model | Mod | Episoade | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | Simultan | Deadlock | Timeout | Perechi | Timp norm. | Veto | Tick-uri active | Veto/tick | Veto/episod |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BC | `passthrough` | 400 | 29,25% | 14,25% | 35,25% | 3,25% | 67,50% | 0,00% | 25,50% | 0,50% | 117 | 0,9336 | 0 | 7839182 | 0,00% | 0,00% |
| T1a | `passthrough` | 400 | 6,75% | 4,00% | 14,25% | 0,25% | 40,75% | 0,00% | 77,25% | 0,00% | 27 | 1,0034 | 0 | 5984949 | 0,00% | 0,00% |
| T1b | `passthrough` | 400 | 3,00% | 0,75% | 37,75% | 1,25% | 94,75% | 0,00% | 34,25% | 0,75% | 12 | 0,9043 | 0 | 6026033 | 0,00% | 0,00% |
| S←1a | `passthrough` | 400 | 17,75% | 8,00% | 34,50% | 3,25% | 79,00% | 0,00% | 24,75% | 0,00% | 71 | 0,9193 | 0 | 7301591 | 0,00% | 0,00% |
| S←1b | `passthrough` | 400 | 13,75% | 6,00% | 37,50% | 2,75% | 83,50% | 0,00% | 28,75% | 0,00% | 55 | 0,9104 | 0 | 6939907 | 0,00% | 0,00% |
| BC | `aegis_z1_follow` | 400 | 88,50% | 49,25% | 44,50% | 4,00% | 3,00% | 0,00% | 7,75% | 0,00% | 354 | 1,0218 | 1227327 | 11529177 | 10,65% | 100,00% |
| T1a | `aegis_z1_follow` | 400 | 27,25% | 19,75% | 15,25% | 1,25% | 0,00% | 0,00% | 72,25% | 0,25% | 109 | 1,0264 | 770423 | 6476895 | 11,89% | 97,50% |
| T1b | `aegis_z1_follow` | 400 | 69,75% | 38,00% | 42,00% | 16,50% | 0,25% | 0,00% | 24,00% | 1,00% | 279 | 1,0318 | 1210142 | 10511339 | 11,51% | 100,00% |
| S←1a | `aegis_z1_follow` | 400 | 86,75% | 50,00% | 41,25% | 7,25% | 1,75% | 0,00% | 8,25% | 0,50% | 347 | 1,0232 | 1407925 | 11559539 | 12,18% | 100,00% |
| S←1b | `aegis_z1_follow` | 400 | 87,25% | 51,25% | 41,75% | 7,75% | 1,50% | 0,00% | 9,50% | 0,00% | 349 | 1,0251 | 1364956 | 11455797 | 11,91% | 100,00% |

## Contraste secundare

Diferențe pereche de succes fizic în puncte procentuale, la N=10 în ambele moduri și sub scut la N=2 și N=5.

| N | Mod | Contrast | S0 | S1 | S2 | S3 | S4 | Media (pp) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2 | `aegis_z1_follow` | T1a − T1b | -32,00 | +0,00 | +2,00 | +2,00 | +0,00 | -5,60 |
| 2 | `aegis_z1_follow` | S←1a − BC | +0,00 | +0,00 | +0,00 | +0,00 | +0,00 | +0,00 |
| 2 | `aegis_z1_follow` | S←1b − BC | +0,00 | +0,00 | +0,00 | +6,00 | +0,00 | +1,20 |
| 2 | `aegis_z1_follow` | S←1a − S←1b | +0,00 | +0,00 | +0,00 | -6,00 | +0,00 | -1,20 |
| 5 | `aegis_z1_follow` | T1a − T1b | -54,00 | -72,00 | -46,00 | -62,00 | +10,00 | -44,80 |
| 5 | `aegis_z1_follow` | S←1a − BC | +0,00 | -2,00 | -2,00 | +0,00 | +0,00 | -0,80 |
| 5 | `aegis_z1_follow` | S←1b − BC | +0,00 | -2,00 | -2,00 | +0,00 | +0,00 | -0,80 |
| 5 | `aegis_z1_follow` | S←1a − S←1b | +0,00 | +0,00 | +0,00 | +0,00 | +0,00 | +0,00 |
| 10 | `passthrough` | T1a − T1b | -3,75 | +1,25 | +8,75 | +0,00 | +12,50 | +3,75 |
| 10 | `passthrough` | S←1a − BC | -5,00 | -7,50 | -21,25 | -5,00 | -18,75 | -11,50 |
| 10 | `passthrough` | S←1b − BC | -28,75 | -3,75 | -20,00 | -16,25 | -8,75 | -15,50 |
| 10 | `passthrough` | S←1a − S←1b | +23,75 | -3,75 | -1,25 | +11,25 | -10,00 | +4,00 |
| 10 | `aegis_z1_follow` | T1a − T1b | -32,50 | -92,50 | -42,50 | -61,25 | +16,25 | -42,50 |
| 10 | `aegis_z1_follow` | S←1a − BC | -5,00 | +6,25 | -3,75 | -2,50 | -3,75 | -1,75 |
| 10 | `aegis_z1_follow` | S←1b − BC | +1,25 | +5,00 | -1,25 | -3,75 | -7,50 | -1,25 |
| 10 | `aegis_z1_follow` | S←1a − S←1b | -6,25 | +1,25 | -2,50 | +1,25 | +3,75 | -0,50 |
