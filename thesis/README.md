# TalOS Core — ML Pipeline and 2D Simulator

This directory contains the 2D Ackermann multi-robot simulator, dataset and curriculum pipeline, `PolicyNet` training/evaluation code, ONNX export, and published experiment results. For full system design and interface contracts, see [`../ARCHITECTURE.md`](../ARCHITECTURE.md).

## Summary of Completed Experiments

- **Expert feasibility (`E0`):** `1,000 / 1,000` admitted episodes succeeded across `N ∈ {1, 2, 3, 5, 10}` (`0` collisions/deadlocks; `55.95%` spawn rejection at `N = 10`). [December 5 milestone report](reports/milestone_2026-12-05.md)
- **Closed-loop BC diagnosis (`D0` → `D1` → `D2`):**
  - Raw demos (`D0`, no mask): `0.0%` physical success at `N = 5` (`98.8%` deadlock from pre-start zero-velocity frames and `u_{v,t-1}` inertia). [`g_bc` report](results/g_bc/report.md)
  - Filtered demos (`D1`, exclusive post-z-score mask `[3]` on `u_{v,t-1}`, keeping `v̂_x` active): launch unblocked (`61.8%` at `N = 5`), exposing `100%` wall collisions (*covariate shift*). [`D1` factorial report](results/ccr04_d1/report.md) · [`E1-full` report](results/e1_full/report.md)
  - DART perturbations (`D2`, `σ_δ = 0.08 rad` over 10-tick windows + mask `[3]`): physical success at `N = 5, u = 3603` reached **84.00%** (`Curriculum`), **88.00%** (`Uniform`), and **85.20%** (`Anti`) vs. `100.00%` expert (`N = 2`: `97.60–98.80%`). `RQ1` (`Curriculum − Uniform` at `u = 1201`): `+8.40 pp`, 95% CI `[−14.00, +35.20] pp` (inconclusive across 5 seeds). [`E1-v2 / E2` report](results/e1_v2/report.md)
- **Observability diagnostic:** `84%` (`89/106`) of admissibility violations at `N = 5` are temporary landmark-visibility losses outside `Z1`; `101/106` still succeed physically without contact. [Report](results/c3_admissibility/report.md)
- **Formal safety shield ablation (`AEGIS-Z1 + Follow`):** without retraining, `N = 5` rises to **`98.80–99.20%`** (`0.00%` robot–robot) and zero-shot `N = 10` rises from `21.25–29.25%` to **`84.75–88.50%`**. [Report](results/c3_shield_sim2d/report.md)
- **Privileged teacher distillation (`E3-SIM`, `9,000` episodes):** `RQ2` (`S←1a − S←1b`, `N = 5` unshielded) is `+3.60 pp` `[−4.00, +13.20]` (inconclusive); the `35×` larger privileged teacher `T1a` (`551k`) suffers symmetric *deadlock* (`48%` `N = 5`, `77.25%` `N = 10`) without an explicit arbiter, validating **`PolicyNet BC + AEGIS-Z1/Follow`**. [Report](results/e3/report.md)
- **Zero-shot topology generalization (`E2-topo`, `6,000` policy episodes):** frozen 4-way checkpoints transferred cleanly to **`3-way`** (`99.20%` shielded `Curriculum`, `0.00%` robot–robot) and degraded on **`5-way`** (`74.00%` `Curriculum`, `82.40%` `Uniform`, `84.40%` `Anti`; `−25.20 pp` gap vs. 4-way), recommending multi-topology retraining (`3-way → 4-way → 5-way`). [Report](results/e2_topo/report.md)

## Directory Layout

- `../workspace/src/talos_core/` — single pure C++20 geometry and `obs56-v1` core, shared by `talos_py/` and ROS 2 `obs_builder`.
- `sim2d/` — kinematic Ackermann simulator (`4-way`, `3-way`, `5-way`), synchronous nominal arbiter, and Pure Pursuit expert with clockwise geometric priority.
- `ml/` — dataset generation (`DATA-1` / DART), curriculum minibatch scheduling (`CUR-1`), `PolicyNet`, teacher/student models, training, and closed-loop rollout evaluation.
- `experiments/` — preregistered experiment protocols and runners.
- `results/` — published summaries, markdown reports, and figures.

## Reproduction

Requires `uv`, Python 3.12, CMake, and a C++20 compiler. From `TalOS/`:

```sh
cd thesis
uv sync --locked
uv pip install --no-build-isolation ./talos_py
```

### Python and C++ Test Suites

From `TalOS/thesis/`:

```sh
uv run pytest -q
cmake -S ../workspace/src/talos_core -B build/talos_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/talos_core -j
ctest --test-dir build/talos_core --output-on-failure
```

### ROS 2 Humble Suite in Docker

From `TalOS/thesis/`, with Docker Compose available:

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

### Fast Smoke Reproduction

From the `TalOS/` root (writes exclusively under `thesis/runs/repro_smoke/`):

```sh
make -C thesis repro-smoke
```

### Full Experiments (`E0`, `D0`, `E1-baseline`, `D1`, `E1-full`)

Run from `TalOS/thesis/` (writes to `results/` and `data/`):

```sh
# Baseline expert, D0 dataset, and initial BC experiment
uv run python -m experiments.e0_expert.run
uv run python -m ml.dataset.generate --config configs/dataset_d0.yaml
uv run python -m experiments.e1_curriculum.run
uv run python -m experiments.e1_curriculum.plot

# Pre-start filtering (D1), 2x2 causal factorial, and E1-full / E2
uv run python -m ml.dataset.filter_d1 --config configs/dataset_d1.yaml
uv run python -m experiments.e1_curriculum.run_ccr04
uv run python -m experiments.e1_curriculum.run_e1_full
uv run python -m experiments.e1_curriculum.plot_e1_full
```

Preregistered protocols: [`prereg.md`](experiments/e1_curriculum/prereg.md) · [`prereg_ccr04.md`](experiments/e1_curriculum/prereg_ccr04.md) · [`prereg_ccr05.md`](experiments/e1_curriculum/prereg_ccr05.md) · [`prereg_ccr06.md`](experiments/e3_distillation/prereg_ccr06.md) · [`prereg_ccr07.md`](experiments/e2_topo/prereg_ccr07.md)
