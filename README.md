# TalOS — Decentralized Multi-Robot Navigation with Behavior Cloning and Formal Safety Shielding

BSc Thesis: **Adrian Diaconescu** (Faculty of Mathematics and Computer Science, University of Bucharest)  
Supervisor: **Prof. dr. Radu Tudor Ionescu**  
System specification: **[`ARCHITECTURE.md`](ARCHITECTURE.md)**

**TalOS** studies autonomous navigation for Ackermann-steered multi-robot fleets sharing a common conflict zone. The architecture decouples a lightweight learned controller (**`PolicyNet`**, `15,682` parameters, trained with *Behavior Cloning*, DART perturbations, and difficulty-ordered curriculum learning), proprioceptive velocity estimation (**`ResidualOdomNet`**, planned for physical deployment), and a formally verified safety shield (**`AEGIS`**, PlusCal/TLA+ → pure C++20 and synchronous Rust).

---

## Key Results

### 1. Resolving Closed-Loop Behavior Cloning & Safety Shielding (`N = 5`, 5 seeds × 50 scenarios)

Through controlled ablations on the frozen 4-way benchmark (`100.00%` expert baseline), we isolated the causes of closed-loop BC failure (`0%` inertia deadlock → `100%` unshielded wall collisions once launch was unblocked → `88.00%` physical success with DART perturbation injection) and evaluated adding the formally verified **`AEGIS-Z1 + Follow`** shield without retraining:

| Stage | Configuration | Physical Success (`N = 5`) | Main Diagnostic |
|---|---|---:|---|
| Baseline | Raw expert demos (`D0`), no mask | `0.0%` | `98.8%` deadlock (causal inertia from pre-start zero-velocity frames + `u_{v,t-1}`) |
| Causal fix | Filtered demos (`D1`), mask `[3]` (`u_{v,t-1}`) | `0.0%` | Launch unblocked (`61.8%`), exposing `100%` wall collisions (*covariate shift*) |
| **DART + mask** | `D2` (`σ_δ = 0.08 rad`) + mask `[3]` | **`84.00–88.00%`** | Wall collisions reduced to `0.8–1.2%`; remaining failures are **robot–robot** (`10.8–15.2%`) |
| **+ Formal Shield** | **`D2 + [3] + AEGIS-Z1 + Follow`** | **`98.80–99.20%`** | **`0.00%` robot–robot** at `N = 5` (`3.9–4.3%` veto/tick); **`84.75–88.50%`** zero-shot at `N = 10` |
| **Distillation (`E3`)** | `T1a` (`551k`), `S←1a/1b` (`15.7k`), `9,000` ep. | `S←1a 82.80%` / `S←1b 79.20%` (`T1a 48.80%`) | `RQ2` `+3.60 pp` `[−4.0; +13.2]` inconclusive; `T1a` exhibits symmetric *deadlock* (`48%` `N=5`, `77.25%` `N=10`), validating **`PolicyNet BC + AEGIS`** |

- **Curriculum contrast (`RQ1`, 4-way, `u = 1201`):** `Curriculum − Uniform = +8.40 pp`, paired 95% bootstrap CI `[−14.00, +35.20] pp` (inconclusive across 5 seeds; `DART` coverage dominates ordering).
- **Observability diagnostic:** `84%` (`89/106`) of admissibility violations at `N = 5` are temporary early landmark-visibility losses outside `Z1`; `101/106` still succeed physically without contact ([report](thesis/results/c3_admissibility/report.md)).

![E1-v2 Learning Curves](thesis/results/e1_v2/success_vs_updates.png)

### 2. Zero-Shot Generalization Across Unseen Junction Topologies (`6,000` policy episodes)

All 15 frozen 4-way `PolicyNet` checkpoints (`update 3603`, no retraining) were evaluated on a **3-way T-junction (`90°`, `b = 1.40 m`)** and a **5-way star junction (`72°`, `b = 2.00 m`)**, both unshielded and under **`AEGIS-Z1 + Follow`** ([full report](thesis/results/e2_topo/report.md)):

- **3-way (`90°`, `N = 5`, shielded):** **`99.20%`** (`Curriculum` / `Uniform`), **`98.80%`** (`Anti`), **`0.00%` robot–robot contacts** — generalizes zero-shot without retraining.
- **5-way (`72°`, `N = 5`):** drops to `35.20–40.80%` unshielded and **`74.00%` (`Curriculum`) / `82.40%` (`Uniform`) / `84.40%` (`Anti`)** shielded (`36.4–37.3%` veto/tick) — **`−25.20 pp`** gap to 4-way for Curriculum, recommending **multi-topology retraining (`3-way → 4-way → 5-way`)**.

![Physical success across junction topologies](thesis/results/e2_topo/physical_success_by_topology.png)

### 3. Real-Time ROS 2 Humble Stack & Formal Safety Core

- **Single C++20 observation core (`talos_core`):** shared between the Python simulator (`pybind11`) and ROS 2 `obs_builder` with **`2.38 × 10⁻⁷`** end-to-end parity at `~50 Hz`.
- **Embedded inference & shield in Docker ROS 2 Humble:** `policy_node` (`ONNX Runtime 1.23.2`) runs at **`0.050 ms` (`50 µs`)** median latency on `arm64` (**`4.28 × 10⁻⁸`** parity vs. PyTorch); `safety_shield` wraps **`aegis::ReservationManager`** (verified in PlusCal/TLA+ [`663` distinct states], C++20 `ThreadSanitizer`, and Rust `Loom`) with the `Follow` envelope (**`2.22 × 10⁻¹⁶`** parity vs. `expert.py`).
- **End-to-end verification:** **`36/36`** `colcon` tests passing, `smoke.sh` **`PASS` (~50 Hz)**, and live closed-loop `N = 2` test (`1,232` steps / `24.64 s`, `306/306` active vetoes, **`0` collisions**).

---

## Repository Structure

| Path | Description |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Consolidated system design, interface contracts, trade-offs, hardware specs, and roadmap |
| [`thesis/`](thesis/) | 2D Ackermann simulator (`sim2d/`), ML pipeline (`ml/`), experiments (`experiments/`), and results (`results/`) |
| [`workspace/`](workspace/) | ROS 2 Humble workspace (`talos_core`, `talos_msgs`, `obs_builder`, `policy_node`, `odom_estimator`, `safety_shield`, `sim_bridge`, `talos_bringup`) |
| [`iclp/`](iclp/) | Formal **AEGIS** reservation core (`AEGIS.tla` / `TLC`, C++20 `ThreadSanitizer`, synchronous Rust `Loom`) |
| [`docker/`](docker/) | Reproducible ROS 2 Humble container (`Dockerfile`, `docker-compose.yml`) |

### Key Reports

- [Zero-shot topology generalization (`3-way` / `5-way`, `6,000` episodes)](thesis/results/e2_topo/report.md)
- [Privileged teacher distillation (`E3`, `9,000` episodes)](thesis/results/e3/report.md)
- [`AEGIS-Z1 + Follow` closed-loop ablation](thesis/results/c3_shield_sim2d/report.md)
- [Behavior cloning + DART evaluation (`E1-v2` & `N = 10`)](thesis/results/e1_v2/report.md)
- [Observability / admissibility diagnostic](thesis/results/c3_admissibility/report.md)

> **Language & audit integrity note:** All public documentation and experimental reports are provided in English. The four early `C1–C3` preregistrations (`prereg.md`, `prereg_ccr04.md`, `prereg_ccr05.md`, `prereg_ccr06.md`) and `iclp/CONTRACT_E0.md` are intentionally preserved byte-for-byte in their original Romanian text to maintain SHA-256 cryptographic audit integrity (`dod.py` and `iclp` verification manifests).

---

## Quick Reproduction

See [`thesis/README.md`](thesis/README.md) and [`iclp/README.md`](iclp/README.md) for full test and experiment commands.

```sh
# 1. Python environment, simulator, and C++20 observation core
cd thesis && uv sync --locked && uv pip install --no-build-isolation ./talos_py
uv run pytest -q
cmake -S ../workspace/src/talos_core -B build/talos_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/talos_core -j && ctest --test-dir build/talos_core --output-on-failure

# 2. Fast end-to-end training & rollout smoke test
make repro-smoke

# 3. Formal AEGIS verification (PlusCal/TLA+, C++20 TSan, Rust Loom)
cd .. && bash iclp/spec/reproduce-e0.sh && bash iclp/cpp_shield/reproduce-e1.sh && bash iclp/rust_shield/reproduce-e2.sh
```

---

## Ongoing Work

1. **Multi-topology curriculum retraining (`3-way → 4-way → 5-way`):** building a balanced DART demonstration set spanning all three junction geometries to compare topology curriculum against Uniform and Anti-Curriculum at equal update budgets.
2. **Physical deployment & residual odometry (`BlackZon Slyder 4WD` / `NXP FRDM-i.MX95`):** calibrating steering gain and real RPLIDAR A1 extrinsic (`yaw = π`), training `ResidualOdomNet` from Bosch BNO055 IMU + DAC command history (`RQ3`), and running Mixed-Reality closed-loop validation with embedded latency profiling.
