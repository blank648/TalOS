# Poarta G-E1F — E1-full și generalizarea heldout_n10

Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu.

Pe D1 cu masca vidă, am evaluat 15 politici (3 regimuri × 5 semințe) și expertul pe 100 de scenarii comune `rollout_eval` (50 la N = 2 și 50 la N = 5). Am reutilizat cele cinci rulări `Uniform` din CCR-04, inclusiv metricile de endpoint pentru E1, și am antrenat zece politici noi. Toate regimurile au parcurs aceeași mulțime de minibatch-uri și aceeași Fază 2 pe sămânță, cu 3597 actualizări per politică. Am evaluat toate cele zece checkpoint-uri și frontiera reconstituită în memorie la u = 1199, cu paritate verificată la 360, 719 și 1079 actualizări. Am executat protocolul integral (BI = +22,0 h).

## RQ1 — Efectul ordinii la buget egal

Ratele sunt medii pe cinci semințe. Contrastele sunt diferențe pereche în puncte procentuale cu IC 95% bootstrap percentilă (10.000 de reeșantionări a câte cinci perechi, RNG 0), condiționate de lotul fix. Valorile individuale sunt în [rezultatele E1](summary.json).

| u | Grup | Curriculum | Uniform | Anti | Expert | Curriculum − Uniform (pp, IC 95%) | Curriculum − Anti (pp, IC 95%) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1199 | N = 2 | 0,0% | 0,0% | 0,4% | 100,0% | 0,00 [0,00 … 0,00] | -0,40 [-1,20 … 0,00] |
| 1199 | N = 5 | 0,0% | 0,0% | 0,0% | 100,0% | 0,00 [0,00 … 0,00] | 0,00 [0,00 … 0,00] |
| 1199 | Agregat N ∈ {2, 5} | 0,0% | 0,0% | 0,2% | 100,0% | 0,00 [0,00 … 0,00] | -0,20 [-0,60 … 0,00] |
| 3597 | N = 2 | 1,2% | 1,6% | 2,4% | 100,0% | -0,40 [-2,80 … 2,00] | -1,20 [-3,60 … 0,80] |
| 3597 | N = 5 | 0,0% | 0,0% | 0,0% | 100,0% | 0,00 [0,00 … 0,00] | 0,00 [0,00 … 0,00] |
| 3597 | Agregat N ∈ {2, 5} | 0,6% | 0,8% | 1,2% | 100,0% | -0,20 [-1,40 … 1,00] | -0,60 [-1,80 … 0,40] |

La frontiera Fazei 1, în agregat, diferența față de Uniform este zero la toate cele cinci semințe, iar IC 95% față de Anti include zero.
La endpoint, în agregat, IC 95% față de Uniform include zero, iar IC 95% față de Anti include zero.

## Metrici secundare E1

Fiecare celulă arată, în ordine, procentele de episoade cu coliziune / deadlock / timeout. Categoriile se pot suprapune.

| u | Grup | Curriculum | Uniform | Anti | Expert |
|---:|:---|---:|---:|---:|---:|
| 1199 | N = 2 | 7,2% / 94,8% / 0,0% | 18,0% / 91,6% / 0,0% | 53,6% / 66,8% / 0,8% | 0,0% / 0,0% / 0,0% |
| 1199 | N = 5 | 18,0% / 98,8% / 0,0% | 24,4% / 99,6% / 0,0% | 47,2% / 94,4% / 0,0% | 0,0% / 0,0% / 0,0% |
| 1199 | Agregat N ∈ {2, 5} | 12,6% / 96,8% / 0,0% | 21,2% / 95,6% / 0,0% | 50,4% / 80,6% / 0,4% | 0,0% / 0,0% / 0,0% |
| 3597 | N = 2 | 40,8% / 87,2% / 0,0% | 46,8% / 77,6% / 1,6% | 51,2% / 75,2% / 1,2% | 0,0% / 0,0% / 0,0% |
| 3597 | N = 5 | 48,4% / 99,6% / 0,0% | 63,2% / 98,0% / 0,8% | 22,4% / 100,0% / 0,0% | 0,0% / 0,0% / 0,0% |
| 3597 | Agregat N ∈ {2, 5} | 44,6% / 93,4% / 0,0% | 55,0% / 87,8% / 1,2% | 36,8% / 87,6% / 0,6% | 0,0% / 0,0% / 0,0% |

## E2 — Generalizare la N = 10

Am evaluat la u = 3597 toate cele 15 politici și expertul pe aceleași 80 de scenarii admise din `heldout_n10`. Evaluarea este informativă. Timpul normalizat este raportul față de expert pe episoade reușite de ambii, apoi media pe semințele cu valori definite. Pentru regimuri, numărul de reușite comune însumează perechile politică–expert pe 5 × 80 de episoade.

| Regim | Succes | Coliziuni | Deadlock | Timeout | Timp normalizat | Reușite comune |
|:---|---:|---:|---:|---:|---:|---:|
| Curriculum | 0,00% | 78,50% | 99,00% | 0,00% | neevaluabil | 0 |
| Uniform | 0,00% | 90,25% | 99,50% | 0,00% | neevaluabil | 0 |
| Anti | 0,00% | 88,25% | 99,50% | 0,00% | neevaluabil | 0 |
| Expert | 100,00% | 0,00% | 0,00% | 0,00% | 1,000 | 80 |

**DAgger: PARKED-E1.**

[Figura E1 (PNG)](success_vs_updates.png) · [Figura E1 (PDF)](success_vs_updates.pdf) · [Rezultatele E2 pe semințe](heldout_n10_summary.json)
