# E0 — evaluarea expertului și poarta G-EXP

Pe commitul S1-10, evaluarea și verificarea DoD se rulează din `TalOS/thesis/`.

```sh
uv run python -m experiments.e0_expert.run
uv run python tools/dod.py S1-10
```

Evaluarea se poate lansa și cu `uv run python experiments/e0_expert/run.py`.
Argumentul opțional `--workers` schimbă numărul de procese fără să schimbe semințele.

## Metodă

Expertul nominal rulează prin `run_admitted_episode` din simulator. Fiecare flotă
are 200 de episoade admise în opt blocuri de câte 25. Flotele cu N = 1, 2, 3, 5
folosesc splitul `test`, cu indici de start 0, 25 600, 51 200 și 76 800.
Flota cu N = 10 folosește splitul `heldout_n10`, de la indicele 0.
Blocurile pornesc la distanță de 3 200 de indici, suficient pentru cele 128 de
încercări permise per episod. În bloc, cursorul avansează cu `rejections + 1`
după fiecare episod admis.

Succesul și deadlock-ul sunt proprietăți ale episodului. Un episod se numără la
coliziuni sau timeout dacă cel puțin un agent are starea respectivă. Aceste
fracții au ca numitor cele 200 de episoade admise. Rata de respingere se calculează
ca `total_rejections / (episodes + total_rejections)`, conform AP §A.2.3.

Fișierul de rezultate include commitul de bază al rulării și intervalele efectiv
consumate în fiecare bloc. `first_seed` este prima sămânță încercată, iar
`last_seed` este ultima sămânță admisă. [Rezultatele JSON](../../results/e0_expert/summary.json)

## Rezultate

| N | Episoade admise | Succes | Coliziuni | Timeout | Deadlock | Respinse / încercări | Rată de respingere |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 100% | 0% | 0% | 0% | 0 / 200 | 0% |
| 2 | 200 | 100% | 0% | 0% | 0% | 0 / 200 | 0% |
| 3 | 200 | 100% | 0% | 0% | 0% | 3 / 203 | 1,4778% |
| 5 | 200 | 100% | 0% | 0% | 0% | 22 / 222 | 9,9099% |
| 10 | 200 | 100% | 0% | 0% | 0% | 254 / 454 | 55,9471% |

Pentru N ≤ 5, respingerile rămân sub pragul de 20%, cu maximul de 9,9099%
la N = 5. Flotele cu N = 2, 3 și 5 trec pragurile de succes, coliziuni și timeout.

La N = 10, cele 454 de încercări pentru 200 de scene admise înseamnă 2,27 încercări
per episod admis. Rata de respingere de 55,9471% este o limită a admisibilității
scenelor pentru E1/E2 conform AP §A.2.3. Cele 200 de episoade admise au avut toate
succes. Pentru N = 10, G-EXP cere raportarea cifrelor.
