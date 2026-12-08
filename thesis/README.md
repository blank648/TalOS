# TalOS Core — nucleul ML și simulatorul 2D

Sprintul 1 (`C1`) a închis toate cele cinci porți: `G-OBS`, `G-SIM`, `G-EXP`, `G-DATA` și `G-BC`. Expertul a reușit în toate cele 1.000 de episoade admise pe E0. Pe E1-baseline, toate cele trei regimuri BC au avut 0% succes la final. Verdictul porții `G-BC` este `DAgger: PARKED-E1`. [Raportul de jalon din 5 decembrie](reports/milestone_2026-12-05.md)

Ciclul 2 (`C2`, branch `c2/ccr04-d1`, tag `ubc-2026-12-15`) a închis porțile `G-D1` și `G-E1F`: factorialul `CCR-04` (`2×2` `Uniform`, `D1` cu filtrare `pre-start_delay` × mascare exclusivă `obs56[3]`) a arătat că deblocarea pornirii expune coliziunile fără scut (`25,6% → 100,0%` la `N = 5`), iar `E1-full` (`15` rulări pe `D1` fără mască) și `E2` (`heldout_n10`, `80` scenarii) au confirmat efectul nul RQ1 în BC offline pur cu `DAgger: PARKED-E1`. [Pachetul tehnic UBC (15 dec)](reports/ubc_2026-12-15.md) · [Raportul G-D1](results/ccr04_d1/report.md) · [Raportul G-E1F](results/e1_full/report.md)

Ciclul `C2+` (`CCR-05`, branch `c2plus/ccr05-d2`, integrat pe `main`) a introdus perturbarea DART (`σδ = 0,08 rad` în ferestre de 10 tick-uri) împreună cu masca `[3]` (`D2`): la `N = 5`, `u = 3603`, succesul fizic a urcat la **84,00%** (`Curriculum`), **88,00%** (`Uniform`) și **85,20%** (`Anti`) față de `100,00%` expert, trecând poarta **`G-BC` (`0,88 ≥ 0,80` → `DAgger: CUT`)**; contrastul primar `RQ1` (`+8,40 pp`, IC 95% `[−14,00, +35,20] pp`) rămâne neconcludent pe 5 semințe, iar `admissibility_violation` (`17,60–21,60%` la `N = 5`) și generalizarea pe `heldout_n10` (`21,25–29,25%`, contact dominant robot–robot) motivează `E3` și integrarea `AEGIS`. [Raportul E1-v2 / E2](results/e1_v2/report.md) · [Preregistrarea CCR-05](experiments/e1_curriculum/prereg_ccr05.md)

`ML-1` separă politica `PolicyNet` (`obs56` → viteză și bracaj), estimarea odometriei și scutul de siguranță. Sprintul 1 livrează politica BC cu 15.682 de parametri, odometria nominală în ROS 2 și `safety_shield` verificat în modul `PASSTHROUGH`. Integrarea caută nucleul AEGIS prin `FindAegisCore`. Exportul ONNX `S1-21` a fost tăiat preventiv la treapta #1 din C1. [Arhitectura și planul](ARCHITECTURE_AND_PLAN.md) · [Backlog și porți](BACKLOG_AND_STATUS.md)

- `../workspace/src/talos_core/` conține nucleul unic C++20 pentru geometrie și `obs56`, consumat de bindingul `talos_py/` și de nodul ROS 2 `obs_builder`.
- `sim2d/` conține simulatorul cinematic Ackermann cu o zonă de conflict, arbitrul nominal sincron și expertul Pure Pursuit cu cedare geometrică.
- `ml/` conține generatorul `DATA-1`, planificarea minibatch-urilor `CUR-1`, `PolicyNet`, antrenarea BC și evaluatorul în buclă închisă.
- `experiments/` conține comenzile de evaluare, iar `results/` păstrează rezultatele publicate la jalon.

## Reproducere

Pentru jalon, pornește de la tag-ul `milestone-2026-12-05`. Pe gazdă ai nevoie de `uv`, Python 3.12, CMake și un compilator C++20. Din rădăcina `TalOS/`, pregătește mediul și compilează bindingul Python.

```sh
cd thesis
uv sync --locked
uv pip install --no-build-isolation ./talos_py
```

### Suita Python și C++

Din `TalOS/thesis/`:

```sh
uv run pytest -q
cmake -S ../workspace/src/talos_core -B build/talos_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/talos_core -j
ctest --test-dir build/talos_core --output-on-failure
```

### Suita ROS 2 Humble în Docker

Din `TalOS/thesis/`, cu Docker Compose pornit, construiește și testează workspace-ul. `colcon test` rulează și `src/talos_bringup/test/test_obs_parity.py`, testul e2e pentru observația ROS 2. `smoke.sh` verifică frecvența observațiilor, starea `PASSTHROUGH` și publicarea comenzii aplicate.

```sh
docker compose -f ../docker/docker-compose.yml build talos
docker compose -f ../docker/docker-compose.yml run --rm talos bash -lc '
  colcon build &&
  source install/setup.bash &&
  colcon test &&
  colcon test-result --verbose &&
  bash src/talos_bringup/test/smoke.sh
'
```

### Reproducere rapidă

Din rădăcina `TalOS/`:

```sh
make -C thesis repro-smoke
```

Din `TalOS/thesis/`, comanda echivalentă este `make repro-smoke`. Ținta folosește mediul Python pregătit mai sus și scrie exclusiv sub `thesis/runs/repro_smoke/`. Generează cinci episoade expert `train` în formatul DATA-1, antrenează `Uniform` cu `seed=0` și evaluează ultimul checkpoint pe două scenarii `rollout_eval` cu `N = 2`. Produce `data/episodes.jsonl`, `data/norm.json`, `data/train/shard_000.npz`, `bc/summary.json`, checkpoint-urile și `rollout.json`. Codul 0 confirmă execuția lanțului și prezența artefactelor, indiferent de scorul politicii.

### Experimentele complete E0, D0 și E1-baseline

Din `TalOS/thesis/`, preferabil într-un checkout separat al tag-ului, deoarece aceste comenzi scriu la căile standard ale experimentelor (`results/e0_expert/`, `data/d0/`, `runs/e1_baseline/` și `results/e1_baseline/`).

```sh
uv run python -m experiments.e0_expert.run
uv run python -m ml.dataset.generate --config configs/dataset_d0.yaml
uv run python -m experiments.e1_curriculum.run
uv run python -m experiments.e1_curriculum.plot
```

Generatorul reutilizează un D0 existent dacă trece verificarea față de configurație. E1-baseline poate relua evaluările din `runs/e1_baseline/`. O rulare de la zero a E1-baseline are un buget estimat de 30–120 de minute după pregătirea D0. [Protocolul preînregistrat](experiments/e1_curriculum/prereg.md)

### Experimentele C2: D1, CCR-04 (2×2) și E1-full / E2

Pe branch-ul `c2/ccr04-d1` (tag `ubc-2026-12-15`), din `TalOS/thesis/`, după existența sau generarea lui D0:

```sh
uv run python -m ml.dataset.filter_d1 --config configs/dataset_d1.yaml
uv run python -m experiments.e1_curriculum.run_ccr04
uv run python -m experiments.e1_curriculum.run_e1_full
uv run python -m experiments.e1_curriculum.plot_e1_full
```

Comenzile generează datasetul derivat D1 (`data/d1/`), rulează factorialul 2×2 (`results/ccr04_d1/`), reutilizează cele cinci rulări `Uniform` pentru `E1-full` și evaluează `heldout_n10` (`results/e1_full/`). [Protocolul preînregistrat C2](experiments/e1_curriculum/prereg_ccr04.md) · [Pachetul tehnic UBC](reports/ubc_2026-12-15.md)
