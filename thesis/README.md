# TalOS Core — ML Pipeline and 2D Simulator

Sprint 1 (`C1`, tag `milestone-2026-12-05`) closed all five gates: `G-OBS`, `G-SIM`, `G-EXP`, `G-DATA`, and `G-BC`. The algorithmic expert succeeded on all 1,000 admitted episodes in `E0`. On `E1-baseline` (`D0`), all three BC regimes achieved `0%` final success (`DAgger: PARKED-E1`). [December 5 milestone report](reports/milestone_2026-12-05.md)

Cycle 2 (`C2`, tag `ubc-2026-12-15`) closed gates `G-D1` and `G-E1F`: the `CCR-04` `2×2` factorial (`D1` `pre-start_delay` filtering × exclusive `obs56[3]` masking) showed that unblocking launch exposes unshielded wall collisions (`25.6% → 100.0%` at `N=5`), while `E1-full` (`15` runs on unmasked `D1`) and `E2` (`heldout_n10`, `80` scenarios) confirmed a null `RQ1` effect in pure offline BC (`DAgger: PARKED-E1`). [UBC technical package (Dec 15)](reports/ubc_2026-12-15.md) · [`G-D1` report](results/ccr04_d1/report.md) · [`G-E1F` report](results/e1_full/report.md)

Cycle `C2+` (`CCR-05`, merged to `main`) introduced DART perturbations (`σδ = 0.08 rad` over 10-tick windows) combined with mask `[3]` (`D2`): at `N=5, u=3603`, physical success rose to **84.00%** (`Curriculum`), **88.00%** (`Uniform`), and **85.20%** (`Anti`) vs. `100.00%` expert, passing **`G-BC` (`0.88 ≥ 0.80` → `DAgger: CUT`)**. The primary `RQ1` contrast (`+8.40 pp`, 95% CI `[−14.00, +35.20] pp`) remains inconclusive over 5 seeds, while `admissibility_violation` (`17.60–21.60%` at `N=5`) and `heldout_n10` generalization (`21.25–29.25%`, dominated by robot–robot contacts) motivated `C3` (`AEGIS` integration and `E3-SIM`). [`E1-v2 / E2` report](results/e1_v2/report.md) · [`CCR-05` preregistration](experiments/e1_curriculum/prereg_ccr05.md)

Cycle `C3` (`C3-01`–`C3-06`, `CCR-06` / `E3-SIM`, and `CCR-07` / `E2-topo`, on `main`) added:
- the [`C3-01`](results/c3_admissibility/report.md) admissibility diagnostic (`84%` temporary landmark-visibility losses outside `Z1`, `101/106` succeed physically);
- the [`C3-02`](results/c3_shield_sim2d/report.md) `AEGIS-Z1 + Follow` ablation (`98.80–99.20%` at `N=5`, `84.75–88.50%` at `N=10`, zero re-training);
- live ROS 2 Humble validation (`ONNX Runtime 1.23.2` at `50 μs` median, `36/36` `colcon` tests, `~50 Hz` `smoke.sh`, closed-loop `N=2` with `306/306` vetoes and `0` collisions);
- [`E3-SIM` (`CCR-06`, `9,000` episodes)](results/e3/report.md): `RQ2` (`S←1a − S←1b`, `N=5` `passthrough`) is `+3.60 pp` `[−4.0; +13.2]` (inconclusive), while the `35×` larger privileged teacher `T1a` (`551k`) suffers symmetric *deadlock* (`48%` `N=5`, `77.25%` `N=10`), validating **`PolicyNet BC + AEGIS-Z1/Follow`**;
- [`E2-topo` (`CCR-07`, `6,000` zero-shot policy episodes + `200` expert episodes)](results/e2_topo/report.md): evaluated all `15` frozen `E1-v2` checkpoints (`u = 3603`, no re-training) on unseen `3-way` T-junction (`90°`, `b = 1.40 m`) and `5-way` star (`72°`, `b = 2.00 m`) topologies. With `AEGIS-Z1 + Follow` at `N = 5`, `3-way` transferred cleanly (**`99.20%`** `Curriculum`, `0.00%` robot–robot), while `5-way` degraded (**`74.00%`** `Curriculum`, **`82.40%`** `Uniform`, **`84.40%`** `Anti`), yielding the binding verdict **`MULTI-TOPOLOGY RE-TRAINING RECOMMENDED`** (`3-way → 4-way → 5-way`). [`CCR-07` preregistration](experiments/e2_topo/prereg_ccr07.md) · [`CCR-07a` amendment](experiments/e2_topo/amendment_ccr07a.md)

`ML-1` decouples `PolicyNet` (`obs56` → speed and steering), odometry estimation, and the safety shield. [Architecture and plan](ARCHITECTURE_AND_PLAN.md) · [Backlog and gates](BACKLOG_AND_STATUS.md)

- `../workspace/src/talos_core/` holds the single C++20 core for geometry and `obs56`, shared by the `talos_py/` binding and the ROS 2 `obs_builder` node.
- `sim2d/` holds the kinematic Ackermann simulator with one conflict zone, the synchronous nominal arbiter, and the Pure Pursuit expert with geometric yielding.
- `ml/` holds the `DATA-1` generator, `CUR-1` minibatch scheduler, `PolicyNet`, BC training, and the closed-loop evaluator.
- `experiments/` holds evaluation entry points, and `results/` stores published milestone outputs.

## Reproduction

On the host you need `uv`, Python 3.12, CMake, and a C++20 compiler. From `TalOS/`, set up the environment and build the Python binding:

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

From `TalOS/thesis/`, with Docker Compose available, build and test the workspace. `colcon test` also runs `src/talos_bringup/test/test_obs_parity.py` (the e2e observation parity test). `smoke.sh` verifies observation rate, shield behavior, and applied command publishing.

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

From the `TalOS/` root:

```sh
make -C thesis repro-smoke
```

From `TalOS/thesis/`, the equivalent command is `make repro-smoke`. It writes exclusively under `thesis/runs/repro_smoke/`: it generates five `train` expert episodes in `DATA-1` format, trains `Uniform` with `seed=0`, and evaluates the final checkpoint on two `rollout_eval` scenarios at `N=2`. Exit code `0` confirms end-to-end execution and artifact presence (`data/episodes.jsonl`, `data/norm.json`, `data/train/shard_000.npz`, `bc/summary.json`, checkpoints, and `rollout.json`).

### Full `E0`, `D0`, and `E1-baseline` Experiments

From `TalOS/thesis/` (preferably in a separate checkout of tag `milestone-2026-12-05`, since these commands write to standard paths `results/e0_expert/`, `data/d0/`, `runs/e1_baseline/`, and `results/e1_baseline/`):

```sh
uv run python -m experiments.e0_expert.run
uv run python -m ml.dataset.generate --config configs/dataset_d0.yaml
uv run python -m experiments.e1_curriculum.run
uv run python -m experiments.e1_curriculum.plot
```

The generator reuses an existing `D0` dataset if it passes config validation. `E1-baseline` can resume evaluations from `runs/e1_baseline/`. Estimated wall-clock time from scratch is 30–120 minutes after `D0` generation. [Preregistered protocol](experiments/e1_curriculum/prereg.md)

### `C2` Experiments: `D1`, `CCR-04` (`2×2`), and `E1-full / E2`

From tag `ubc-2026-12-15`, inside `TalOS/thesis/`, once `D0` exists:

```sh
uv run python -m ml.dataset.filter_d1 --config configs/dataset_d1.yaml
uv run python -m experiments.e1_curriculum.run_ccr04
uv run python -m experiments.e1_curriculum.run_e1_full
uv run python -m experiments.e1_curriculum.plot_e1_full
```

These commands build derived dataset `D1` (`data/d1/`), run the `2×2` factorial (`results/ccr04_d1/`), reuse the five `Uniform` runs for `E1-full`, and evaluate `heldout_n10` (`results/e1_full/`). [Preregistered `C2` protocol](experiments/e1_curriculum/prereg_ccr04.md) · [UBC technical package](reports/ubc_2026-12-15.md)
