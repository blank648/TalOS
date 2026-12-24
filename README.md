# TalOS — Decentralized Multi-Robot Navigation with Behavior Cloning and Formal Safety Shielding

BSc Thesis: **Adrian Diaconescu** (Faculty of Mathematics and Computer Science, University of Bucharest)  
Supervisor: **Prof. dr. Radu Tudor Ionescu**

**TalOS** investigates autonomous navigation for a fleet of Ackermann-steered robots sharing a single conflict zone, combining *Behavior Cloning* (BC) with scenario-difficulty curriculum learning (`CUR-1`), DART perturbation recovery, and a deterministic ROS 2 safety shield (`AEGIS`). The core design goal is a clean separation between learned control, odometry estimation, and formal safety guarantees in closed loop.

---

## Current Status (`C3` / `E2-topo`, December 2026)

Following causal isolation of the initial closed-loop failure (`0%` success on `D0`), **`D2` (`DART` with $\sigma_\delta = 0.08\text{ rad}$ + mask `[3]` on the previous velocity command, keeping `v̂x` active)** was evaluated in full under preregistered protocol **`CCR-05`** (`15` runs: `3` regimes × `5` seeds) on the frozen benchmark (`50` scenarios at `N=2` + `50` scenarios at `N=5`):

- **Final physical success (`N=5`, `u=3603`):** **84.00%** (`Curriculum`), **88.00%** (`Uniform`), **85.20%** (`Anti`), vs. **100.00%** expert (`N=2`: `97.60–98.80%`).
- **`G-BC` gate (`DAgger: CUT`):** `Uniform / expert` ratio at `N=5, u=3603` is **`0.88 ≥ 0.80`**.
- **Primary `RQ1` contrast (`Curriculum − Uniform`, `N=5, u=1201`):** mean **`+8.40 pp`**, paired 95% bootstrap CI **`[−14.00, +35.20] pp`** (per-seed diffs `+22, −2, +56, −20, −14 pp`) → statistically **inconclusive** across 5 seeds.
- **Observed limitations:**
  - **Observability violations at `N=5` (`admissibility_violation`, `20.8–21.6%` at `u=3603`):** the [C3-01](thesis/results/c3_admissibility/report.md) diagnostic (`500` replayed episodes, identical to `E1-v2`) shows that `84%` (`89/106`) are temporary landmark-visibility losses occurring early (median `14.6%` of horizon) and always outside conflict zone `Z1`; `101/106` episodes still succeed physically without contact. Impact: localization rather than safety (residual odometry relies on the landmark).
  - Under *zero-shot* generalization to `N=10` (`80` `heldout_n10` scenarios), unshielded physical success is **`21.25–29.25%`**, dominated by **robot–robot** contacts (`67.50–73.75%`).

### Experimental Progression (`N=5` on `PolicyNet`)

| Stage | Dataset & Mask | Physical Success (`N=5`) | Main Diagnostic |
|---|---|---:|---|
| `C1` · Baseline | `D0`, `[]` | `0.0%` | `98.8%` deadlock (causal inertia at launch from `pre-start_delay` frames + `obs[3]`) |
| `C2` · `CCR-04` | `D1`, `[3]` | `0.0%` | Launch unblocked (`61.8%`), exposing `100%` wall collisions (*covariate shift*) |
| **`C2+` · `CCR-05`** | **`D2` (`DART 0.08`) + `[3]`** | **`84.00–88.00%`** | Wall collisions reduced to `0.8–1.2%`; remaining failure is **robot–robot** (`10.8–15.2%`) |
| **`C3` · `C3-02`** | **`D2 + [3] + AEGIS-Z1 + Follow`** | **`98.80–99.20%`** | **`0.00%` robot–robot** at `N=5` (`3.9–4.3%` veto/tick); **`84.75–88.50%`** at `N=10` (`10.7–11.6%` veto/tick) |
| **`C3` · `CCR-06` (`E3-SIM`)** | `T1a/1b` (`551k`), `S←1a/1b` (`15.7k`), `D2+[3]` | `S←1a 82.80%` / `S←1b 79.20%` (`T1a 48.80%`) | `RQ2` `+3.60 pp` `[−4.0; +13.2]` inconclusive; `T1a` (`0%` wall) hits symmetric *deadlock* (`48%` `N=5`, `77.25%` `N=10`), validating **`PolicyNet BC + AEGIS`** |
| **`C3` · `CCR-07` (`E2-topo`, zero-shot)** | Frozen `D2 + [3]` (`u=3603`), `AEGIS-Z1 + Follow` | **`3-way 99.20%` / `5-way 74.00–84.40%`** | `3-way` transfers cleanly (`0.00%` robot–robot); `5-way` degrades (`Curr 74.00%`, `Unif 82.40%`, `Anti 84.40%`; `−25.20 pp` vs. `4-way`), yielding binding verdict **`MULTI-TOPOLOGY RE-TRAINING RECOMMENDED`** (`3-way → 4-way → 5-way`) |

![E1-v2 Learning Curves](thesis/results/e1_v2/success_vs_updates.png)

### Live ROS 2 Stack (`C3-03`–`C3-06`, December 2026)

- **Inference & shielding in Docker ROS 2 Humble:** `policy_node` (`ONNX Runtime 1.23.2`, `D2` model) runs at **`0.050 ms` (`50 μs`)** median latency on `arm64` with **`4.28 × 10⁻⁸`** parity vs. PyTorch; `safety_shield` integrates `aegis::ReservationManager` (`iclp/cpp_shield`), `GeometricPriority` (`talos_core`), and the `AEGIS-Z1 + Follow` envelope (**`2.22 × 10⁻¹⁶`** parity vs. `expert.py`).
- **End-to-end validation:** **`36/36`** `colcon` tests passing, `smoke.sh` **`PASS` (~50 Hz)**, and live closed-loop `N=2` validation (`1,232` steps / `24.64 s`, `306/306` active vetoes while `peer` holds `Z1`, **`0` collisions**, clean `Z1` gen-3 release).

**Key Documents:**
- [Full `CCR05-04` report (`E1-v2` and `E2`)](thesis/results/e1_v2/report.md)
- [`C3-02` report (`PolicyNet D2 + AEGIS-Z1/Follow`)](thesis/results/c3_shield_sim2d/report.md)
- [`E3-SIM` report (`CCR-06` · `RQ2`, `9,000` episodes)](thesis/results/e3/report.md)
- [`E2-topo` zero-shot report (`CCR-07`, `6,000` policy episodes)](thesis/results/e2_topo/report.md)
- [Preregistered `CCR-07` protocol](thesis/experiments/e2_topo/prereg_ccr07.md) · [`CCR-07a` feasibility amendment](thesis/experiments/e2_topo/amendment_ccr07a.md)
- [Preregistered `CCR-05` protocol](thesis/experiments/e1_curriculum/prereg_ccr05.md)
- [Preregistered `CCR-06` protocol](thesis/experiments/e3_distillation/prereg_ccr06.md)
- [Milestone & status reports (`thesis/reports/`)](thesis/reports/)

---

## Repository Structure

| Directory | Role |
|---|---|
| [`thesis/`](thesis/) | 2D Ackermann simulator (`sim2d/`), `DATA-1` / `CUR-1` / `PolicyNet` pipeline (`ml/`), experiments `E0`–`E3`, and `DoD` checks |
| [`workspace/`](workspace/) | ROS 2 Humble workspace (`talos_core` C++20, `obs_builder`, `safety_shield`, `policy_node`, `talos_bringup`) |
| [`iclp/`](iclp/) | Formal **AEGIS** safety core (PlusCal/TLA+ specification, C++20 `ThreadSanitizer`, and synchronous Rust `Loom`) |
| [`docker/`](docker/) | Reproducible ROS 2 Humble environment (`Dockerfile`, `docker-compose.yml`) |

---

## Next Steps

1. **`E2-topo` (`CCR-07` — completed) & `CCR-08` (next, on isolated branch `c3/ccr08-d3`):** Zero-shot evaluation of the 15 frozen `E1-v2` policies ([report](thesis/results/e2_topo/report.md)) confirmed clean transfer on **`3-way`** (`99.20%` with `AEGIS-Z1 + Follow`, `0.00%` robot–robot) and sharp degradation on **`5-way`** (`74.00%` `Curriculum`, `82.40%` `Uniform`, `84.40%` `Anti`; `−25.20 pp` gap vs. frozen `4-way`), producing the binding verdict **`MULTI-TOPOLOGY RE-TRAINING RECOMMENDED`** (`3-way → 4-way → 5-way`). Next is **`CCR-08`**: multi-topology dataset `D3` (`3-way + 4-way + 5-way`) and matched-budget curriculum re-training (`3-way → 4-way → 5-way` vs. `Uniform` vs. `Anti`).
2. **`E3-SIM` (`CCR-06` — completed on frozen `D2`):** [report](thesis/results/e3/report.md) (`9,000` episodes) — `RQ2` inconclusive (`+3.60 pp`), and privileged teacher `T1a` (`551k`) exhibits symmetric *deadlock* (`48%` `N=5`, `77.25%` `N=10`), confirming **`PolicyNet BC + AEGIS-Z1/Follow`**. Hardware profiling (`R-STEER`, `NXP FRDM-i.MX95`) follows in Sem. 2.
3. **Admissibility diagnostic (`C3-01` — completed) & `E4` (Sem. 2):** [report](thesis/results/c3_admissibility/report.md) — `84%` (`89/106`) are early landmark-visibility losses outside `Z1`; next is **`E4`** (`ResidualOdomNet` vs. `Ridge`, `IMU-2` `100 Hz`, LiDAR extrinsic `ψ_l = π`, and `steer_gain` calibration).
4. **Physical robot & Mixed Reality (`E5`, Sem. 2):** ROS 2 + `ONNX` + `AEGIS` stack is fully validated in Docker (**`C3-03`–`C3-06`**, `36/36` tests, live closed loop); next is deployment and evaluation on the physical **BlackZon Slyder 4WD / NXP FRDM-i.MX95** platform and Mixed Reality.
