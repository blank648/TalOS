# Poarta G-D1 — factorialul CCR-04

Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu.

La N = 5, contrastul primar S11 − S00 este **0,00 pp** (IC 95% bootstrap pereche **[0,00; 0,00] pp**). Brațul selectat pentru S2-05 este **D1 fără mască**.

## Protocol și contrast primar

Factorialul combină dataseturile D0 și D1 cu masca vidă și masca [3] aplicată după normalizarea cu statisticile datasetului propriu. Cele 20 de antrenări `Uniform` folosesc semințele 0–4, câte 1.199 de minibatch-uri în Faza 1 și 3.597 de actualizări per politică (71.940 în total). Fiecare politică la u = 3.597 și expertul au fost evaluați pe același lot `rollout_eval`, cu 50 de scenarii la N = 5 și 50 la N = 2.

| Sămânță | S00, succes | S11, succes | S11 − S00 (pp) |
|---:|---:|---:|---:|
| 0 | 0,0% | 0,0% | 0,00 |
| 1 | 0,0% | 0,0% | 0,00 |
| 2 | 0,0% | 0,0% | 0,00 |
| 3 | 0,0% | 0,0% | 0,00 |
| 4 | 0,0% | 0,0% | 0,00 |

Intervalul folosește percentilele 2,5 și 97,5 din 10.000 de medii ale câte cinci diferențe reeșantionate cu înlocuire (`default_rng(0)`). Este condiționat de lotul comun de scenarii și cuantifică variația între semințele de antrenare.
Toate cele cinci diferențe observate sunt zero, deci și intervalul bootstrap se reduce la zero.

## Rezultate la endpoint

Ratele celulelor sunt medii ale celor cinci semințe, cu 50 de episoade per sămânță și grup. Coliziunile, deadlock-ul și timeout-ul sunt indicatorii de episod returnați de evaluator. Timpul normalizat este raportul față de expert în episoadele cu succes pereche, mediat pe semințele cu valori disponibile. Valorile individuale pe sămânță se află în `summary.json`.

### N = 5

| Celulă | Dataset | Mască | Succes | Coliziuni | Deadlock | Timeout | Timp normalizat |
|---|---|---|---:|---:|---:|---:|---:|
| S00 | D0 | `[]` | 0,0% | 25,6% | 98,8% | 0,4% | neevaluabilă |
| S01 | D0 | `[3]` | 0,0% | 75,2% | 88,4% | 0,4% | neevaluabilă |
| S10 | D1 | `[]` | 0,0% | 63,2% | 98,0% | 0,8% | neevaluabilă |
| S11 | D1 | `[3]` | 0,0% | 100,0% | 60,0% | 0,4% | neevaluabilă |
| Expert | — | — | 100,0% | 0,0% | 0,0% | 0,0% | 1,000 |

| Efect pereche | Succes (pp) | Coliziuni (pp) | Deadlock (pp) | Timeout (pp) | Timp normalizat |
|---|---:|---:|---:|---:|---:|
| `S10−S00` | 0,00 | +37,60 | -0,80 | +0,40 | neevaluabilă |
| `S11−S01` | 0,00 | +24,80 | -28,40 | 0,00 | neevaluabilă |
| `S01−S00` | 0,00 | +49,60 | -10,40 | 0,00 | neevaluabilă |
| `S11−S10` | 0,00 | +36,80 | -38,00 | -0,40 | neevaluabilă |
| `(S11−S10)−(S01−S00)` | 0,00 | -12,80 | -27,60 | -0,40 | neevaluabilă |

### N = 2

| Celulă | Dataset | Mască | Succes | Coliziuni | Deadlock | Timeout | Timp normalizat |
|---|---|---|---:|---:|---:|---:|---:|
| S00 | D0 | `[]` | 0,0% | 11,6% | 95,2% | 0,0% | neevaluabilă |
| S01 | D0 | `[3]` | 3,2% | 74,4% | 48,0% | 0,4% | 1,064 |
| S10 | D1 | `[]` | 1,6% | 46,8% | 77,6% | 1,6% | 1,037 |
| S11 | D1 | `[3]` | 2,8% | 96,0% | 16,0% | 1,2% | 1,029 |
| Expert | — | — | 100,0% | 0,0% | 0,0% | 0,0% | 1,000 |

| Efect pereche | Succes (pp) | Coliziuni (pp) | Deadlock (pp) | Timeout (pp) | Timp normalizat |
|---|---:|---:|---:|---:|---:|
| `S10−S00` | +1,60 | +35,20 | -17,60 | +1,60 | neevaluabilă |
| `S11−S01` | -0,40 | +21,60 | -32,00 | +0,80 | -0,047 |
| `S01−S00` | +3,20 | +62,80 | -47,20 | +0,40 | neevaluabilă |
| `S11−S10` | +1,20 | +49,20 | -61,60 | -0,40 | -0,008 |
| `(S11−S10)−(S01−S00)` | -2,00 | -13,60 | -14,40 | -0,80 | neevaluabilă |

## Diagnostice de mișcare

Prima pornire se măsoară de la `start_delay`. Prima repornire se măsoară după o oprire legitimă la Z1 sau în urma liderului, de la prima oportunitate cu viteza cerută de expert de cel puțin 0,02 m/s. Evenimentul măsurat este prima comandă aplicată pozitivă, `u_app.v > 0`. Fracțiile la ≤ 1 s includ toți eligibilii în numitor, inclusiv agenții blocați până la final. Agregăm numărătorii și numitorii peste cele cinci semințe per celulă. Pentru expert, numărătorii provin dintr-o singură evaluare a lotului.

Vitezele sunt medii în m/s. Fiecare triplet urmează ordinea `v_cmd` / `u_app.v` / `v_act`. La oportunitate intră un eșantion per agent eligibil. Pe fereastra disponibilă, fiecare tick înregistrat de la oportunitate contribuie o dată. Numărul de eșantioane și extremele fiecărei viteze sunt în `summary.json`.

### Prima pornire

| N | Celulă | Ineligibili | Eligibili | ≤ 1 s | Blocați la final | Viteze la oportunitate | Viteze pe fereastră |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | S00 | 0 | 1250 | 2,5% | 1096 | 0,004 / 0,000 / 0,000 | 0,020 / 0,015 / 0,014 |
| 5 | S01 | 0 | 1250 | 54,4% | 134 | 0,007 / 0,003 / 0,000 | 0,078 / 0,076 / 0,074 |
| 5 | S10 | 3 | 1247 | 23,9% | 661 | 0,008 / 0,001 / 0,000 | 0,052 / 0,046 / 0,044 |
| 5 | S11 | 0 | 1250 | 61,8% | 14 | 0,059 / 0,055 / 0,000 | 0,124 / 0,122 / 0,118 |
| 5 | Expert | 0 | 250 | 100,0% | 0 | 0,227 / 0,227 / 0,000 | 0,197 / 0,190 / 0,185 |
| 2 | S00 | 0 | 500 | 0,0% | 461 | 0,004 / 0,000 / 0,000 | 0,012 / 0,008 / 0,007 |
| 2 | S01 | 0 | 500 | 84,4% | 3 | 0,018 / 0,014 / 0,000 | 0,174 / 0,173 / 0,166 |
| 2 | S10 | 1 | 499 | 45,1% | 215 | 0,023 / 0,018 / 0,000 | 0,126 / 0,122 / 0,117 |
| 2 | S11 | 0 | 500 | 88,8% | 0 | 0,148 / 0,146 / 0,000 | 0,238 / 0,236 / 0,225 |
| 2 | Expert | 0 | 100 | 100,0% | 0 | 0,303 / 0,303 / 0,000 | 0,304 / 0,301 / 0,289 |

### Prima repornire

| N | Celulă | Ineligibili | Eligibili | ≤ 1 s | Blocați la final | Viteze la oportunitate | Viteze pe fereastră |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | S00 | 1247 | 3 | 0,0% | 3 | 0,011 / 0,000 / 0,002 | 0,011 / 0,000 / 0,000 |
| 5 | S01 | 1191 | 59 | 88,1% | 0 | 0,056 / 0,051 / 0,031 | 0,107 / 0,105 / 0,100 |
| 5 | S10 | 1243 | 7 | 28,6% | 4 | 0,092 / 0,084 / 0,041 | 0,060 / 0,054 / 0,056 |
| 5 | S11 | 1154 | 96 | 89,6% | 1 | 0,095 / 0,092 / 0,059 | 0,147 / 0,145 / 0,140 |
| 5 | Expert | 50 | 200 | 100,0% | 0 | 0,022 / 0,022 / 0,017 | 0,180 / 0,172 / 0,168 |
| 2 | S00 | 500 | 0 | neevaluabilă | 0 | neevaluabilă | neevaluabilă |
| 2 | S01 | 495 | 5 | 100,0% | 0 | 0,114 / 0,109 / 0,047 | 0,217 / 0,216 / 0,219 |
| 2 | S10 | 500 | 0 | neevaluabilă | 0 | neevaluabilă | neevaluabilă |
| 2 | S11 | 486 | 14 | 100,0% | 0 | 0,141 / 0,139 / 0,053 | 0,258 / 0,257 / 0,239 |
| 2 | Expert | 50 | 50 | 100,0% | 0 | 0,022 / 0,022 / 0,017 | 0,270 / 0,266 / 0,253 |

La N = 5, S10 și S11 au rămas cu 661/1247 și 14/1250 agenți blocați la prima pornire. La prima repornire, numărul a fost 4/7 și 1/96, dintre agenții cu oportunitate. Eligibilitatea pentru repornire depinde de traiectoria fiecărei politici, iar ratele descriu subgrupurile observate.

În același grup, fracția pornirilor în ≤ 1 s este 23,9% pentru S10 și 61,8% pentru S11. Ratele de deadlock sunt 98,0% și 60,0%, iar ratele de coliziune sunt 63,2% și 100,0%, în aceeași ordine. Un episod poate avea atât o coliziune, cât și un deadlock.

## Decizia pentru S2-05

Ambele brațe D1 au rămas sub 5% succes la N = 5.

La N = 5, câștigul mediu pereche S11 − S10 este **0,00 pp** (≤ 5,0 pp după rotunjirea preregistrată la 10 zecimale). Aplicarea regulii G-D1 selectează **D1 fără mască**, `selected_d1_masked_obs_indices = []`. Cele cinci directoare de rulare ale brațului selectat păstrează cele zece checkpoint-uri originale pentru reutilizare în S2-05.
