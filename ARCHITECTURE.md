# TalOS — System Architecture

**Author:** Adrian Diaconescu (BSc Computer Science & Information Technology, Faculty of Mathematics and Computer Science, University of Bucharest)  
**Supervisor:** Prof. dr. Radu Tudor Ionescu  
**Repository:** https://github.com/blank648/TalOS

This document specifies the implemented architecture of **TalOS**, a decentralized multi-robot navigation system for Ackermann-steered fleets sharing conflict zones. It consolidates system design, interface contracts, design trade-offs, hardware alignment, and experimental status in a single reference.

---

## 1. Problem Statement and Operational Scenario

Autonomous mobile robots deployed in shared industrial spaces must coordinate through narrow junctions using only local sensing and limited peer-to-peer communication. Centralizing continuous trajectories across all agents creates a single point of failure and scales poorly, while purely learned policies risk collisions or deadlocks under distribution shift.

**Operational scenario (civil, dual-use):** Inside an industrial warehouse or sorting facility conducting a post-incident access check before restarting a production line, a fleet of 5–10 Ackermann-steered robots receives wave-based access tickets to inspect fixed stations. A visit succeeds when the assigned robot reaches its station's terminal line without collision while sharing a common conflict zone with other robots. The design intentionally avoids relying on specialized external infrastructure (such as overhead motion capture during execution) or unverified sensor assumptions.

### Research Questions

| ID | Question | Stage |
|---|---|---|
| **RQ1** | Does data-level curriculum learning over scenario difficulty improve convergence and closed-loop success of an imitation-learned multi-robot policy compared with uniform shuffling and anti-curriculum at an **equal gradient-update budget**? | Completed (`4-way`); ongoing (multi-topology) |
| **RQ2** | How much closed-loop performance of a large privileged teacher (`~551k` parameters, full `360°` scan + all neighbors) is retained after distillation into a lightweight student (`~15.7k` parameters, `56` inputs) targeting embedded execution on NXP i.MX95? | Completed in simulation; hardware profiling planned |
| **RQ3** | How few real-world calibration runs (`K ∈ {5, 10, 20}`) are needed for a residual proprioceptive estimator to correct open-loop velocity error on a robot without wheel encoders, relative to a nominal kinematic model? | Planned (physical robot) |
| **RQ4** *(secondary)* | How much collision reduction and throughput trade-off does a formally verified reservation shield (`AEGIS`) provide over the raw learned policy across traffic densities and unseen junction topologies? | Completed in simulation & Docker ROS 2 |

---

## 2. Modular Architecture (`ML-1`) and Design Trade-offs

TalOS adopts a **modular decoupled architecture (`ML-1`)** with three distinct subsystems connected through explicit physical-state and control interfaces:

```text
  Sensors (2D LiDAR /scan + V2V neighbor states + IMU /imu)
                        │
                        ▼
        ┌───────────────────────────────┐
        │   ResidualOdomNet (Semester 2)    │  Estimates (v̂_x, v̂_y, ω_z) from DAC
        │   [nominal in simulation]     │  command history + Bosch BNO055 IMU
        └───────────────┬───────────────┘
                        │  v̂_x, v̂_y, ω_z
                        ▼
        ┌───────────────────────────────┐
        │   talos_core (pure C++20)     │  Single geometry & obs56-v1 builder
        │   (talos_py  ↔  obs_builder)  │  shared by Python sim and ROS 2
        └───────────────┬───────────────┘
                        │  obs56-v1 (56 floats, mask [3] post-z-score)
                        ▼
        ┌───────────────────────────────┐
        │   PolicyNet (15,682 params)   │  MLP trained via BC + DART + CUR-1
        │   ONNX Runtime (~50 µs, arm64)│  Outputs raw (v_cmd, δ_cmd)
        └───────────────┬───────────────┘
                        │  (v_cmd, δ_cmd)
                        ▼
        ┌───────────────────────────────┐
        │  AEGIS-Z1 + Follow Shield     │  PlusCal/TLA+ verified ReservationManager
        │  (pure C++20, iclp/cpp_shield)│  + longitudinal following envelope
        └───────────────┬───────────────┘
                        │  (v_applied, δ_applied)
                        ▼
             Actuation (Sim / STM32 DAC)
```

### Summary of Architectural Trade-offs

| Design Dimension | Selected Approach | Evaluated Alternatives | Rationale |
|---|---|---|---|
| **Overall structure** | **Modular (`ML-1`)**: `PolicyNet`, `ResidualOdomNet`, and `AEGIS` decoupled via `(v̂_x, v̂_y, ω_z)` | End-to-end monolithic 1D-CNN (`ML-2`) | Isolates learning failures from hardware dynamics; enables independent unit testing and formal safety verification. |
| **Learning paradigm** | **Supervised Imitation Learning (BC + DART)** from an algorithmic expert | Multi-Agent RL (MARL) | Fully supervised regression avoids MARL non-convergence and reward-hacking risks while remaining fast and reproducible on CPU. |
| **Curriculum strategy** | **Data-level curriculum (`CUR-1`)** over bounded episode difficulty `C(e) ∈ [0, 1]` at identical minibatch multiset and update count `U` | Reward shaping or unequal-epoch schedules | Strictly separates curriculum ordering effects from optimization budget (taxonomy of Soviany, Ionescu et al., IJCV 2022). |
| **Covariate shift mitigation** | **Offline DART perturbations** (`σ_δ = 0.08 rad`, clean expert labels) + exclusive post-z-score masking of `u_{v,t-1}` | Interactive DAgger rollouts | Closed-loop BC surpassed the `0.80` expert ratio gate (`0.88` at `N=5`), removing the need for costly DAgger iterations. |
| **Model compression** | **Privileged Teacher (`1a`, `551k`) vs. Non-privileged Teacher (`1b`, `550k`)** distilled into `15.7k` Student | Direct BC only | Control arm `1b` separates capacity compression from observation-space reduction (`360°` scan + all neighbors vs. `obs56`). |
| **Safety assurance** | **Formally verified lease arbiter (`AEGIS-Z1`) + longitudinal `Follow` envelope** | Unshielded learned policy or heuristic braking | Provides machine-checked mutual exclusion (`TLC`, `TSan`, `Loom`) while preventing trailing rear-end collisions on approach lanes. |
| **Velocity ground truth (Semester 2)** | **Onboard LiDAR scan matching** (`rtabmap_odom/icp_odometry` / `rf2o` / `slam_toolbox`) | Overhead camera + AprilTag | Requires no external motion-capture infrastructure during calibration; `ResidualOdomNet` remains necessary at runtime (`50–100 Hz`, `< 1 ms`, immune to dynamic traffic). |

---

## 3. Frozen Interface Contracts

### 3.1 Coordinate Frames and Vehicle Kinematics

Standard ROS 2 REP-103 convention (`+X` forward, `+Y` left, `+Z` up):

```text
map → odom → base_link → { chassis (+L/2), laser (configurable extrinsic ψ_l), imu_link }
```

- **`base_link`** (rear-axle midpoint): kinematic bicycle state, estimated velocity `(v̂_x, v̂_y, ω_z)`, ego frame.
- **`chassis`** (footprint center, `0.259 × 0.223 m`): collision checking (SAT) and neighbor relative positions.
- **Ackermann parameters (aligned to physical hardware):** wheelbase `L = 0.180 m`, max steering `δ_max = 0.4614 rad`, forward speed `v ∈ [0, 0.50] m/s`, zero-speed deadzone `v_eps = 0.02 m/s`, minimum feasible path radius `R_turn ≥ 1.15 m`.

### 3.2 Single Observation Core (`talos_core`, `obs56-v1`)

Implemented once in pure C++20 (`workspace/src/talos_core/`, zero ROS dependencies) and exposed to Python simulations via `pybind11` (`thesis/talos_py/`) and to ROS 2 via `obs_builder`. End-to-end parity between dataset generation and live ROS 2 Humble execution is **`2.38 × 10⁻⁷`** (`≤ 10⁻⁵`) at `~50 Hz`.

| Indices | Count | Signal | Definition |
|---|---:|---|---|
| `0–4` | 5 | Proprioception | `(v̂_x, v̂_y, ω_z, u_{v,t-1}, u_{δ,t-1})` in ego frame |
| `5–7` | 3 | Local goal | `(Δx_goal, Δy_goal, Δθ_goal)` relative to `base_link` |
| `8–43` | 36 | LiDAR sectors | Sector `k` covers `[10k − 5°, 10k + 5°)` in `laser` frame (minimum range, clipped to `r_max`) |
| `44–55` | 12 | Neighbor slots | Up to 3 relevant neighbors (`R_nb = 6.0 m`), each `(Δx, Δy, Δv_x, Δv_y)` in ego frame; zero-padded |

**Causal-inertia mitigation:** `talos_core` and `/talos/obs` always emit raw `obs56-v1`. During training, evaluation, and ONNX wrapping, `PolicyNet` exclusively masks **`obs56[3]` (`u_{v,t-1}`) to `0` after z-score normalization**, while keeping **`obs56[0]` (`v̂_x`) active** so the `ML-1 ↔ ResidualOdomNet` coupling for physical deployment remains intact.

### 3.3 `PolicyNet` and ONNX Deployment

- **Architecture:** compact MLP with **`15,682` trainable parameters**, mapping `obs56-v1` (masked `[3]`) to `(v_cmd, δ_cmd)`.
- **Embedded inference:** exported to ONNX and executed via `ONNX Runtime 1.23.2` in C++ (`workspace/src/policy_node/`), achieving **`0.050 ms` (`50 µs`)** median latency on `arm64` (`p95 = 0.071 ms`) with **`4.28 × 10⁻⁸`** parity against PyTorch.

### 3.4 Formal Safety Core (`AEGIS`, `iclp/`)

`aegis::ReservationManager` (`iclp/cpp_shield/reservation_manager.{hpp,cpp}`) is a dependency-free C++20 module verified alongside an equivalent synchronous Rust implementation (`iclp/rust_shield/`):

- **Model checking (`iclp/spec/AEGIS.tla`):** explicitly separates physical robot position (`pos[a] ∈ {before_line, in_zone, exited}`) from arbiter state (`phase[z] ∈ {FREE, RESERVED, OCCUPIED}`, `holder[z]`, `gen[z]`, `expired[z]`).
- **Lease safety:** expired `RESERVED` grants are reclaimed only before crossing authorization; expired `OCCUPIED` grants retain protection until a generation-matching exit acknowledgment arrives.
- **Verification:** `TLC` reproduces the injected release-on-expiry fault (`ReleaseOnExpiry = TRUE`) at State 8 and passes all safety and weak-fairness liveness properties when corrected (`1,617` generated / **`663` distinct states**, depth 13). C++20 passes Clang `ThreadSanitizer`, and Rust passes exhaustive interleaving checks under `Loom`.
- **ROS 2 integration:** `workspace/src/safety_shield/` wraps `ReservationManager` with clockwise `GeometricPriority` (`talos_core`) and a longitudinal `Follow` envelope (**`2.22 × 10⁻¹⁶`** parity vs. the simulation reference).

### 3.5 Multi-Topology 2D Simulation (`thesis/sim2d/`)

Three junction geometries share the same vehicle dynamics, collision checker, arbiter semantics, and `obs56-v1` representation:
- **4-way intersection (`90°`, `b = 1.40 m`):** primary training and baseline benchmark (`N ∈ {1, 2, 3, 4, 5}` train, `N = 10` held-out).
- **3-way T-junction (`90°`, `b = 1.40 m`):** unseen moderate out-of-distribution geometry (one arm closed by a continuous wall).
- **5-way star junction (`72°`, `b = 2.00 m`):** unseen severe out-of-distribution geometry requiring generalized `K`-arm neighbor pre-selection while preserving `talos_core` unchanged.

Every topology uses an asymmetric physical landmark visible from all approach stop lines (`≥ 2` LiDAR rays) to define clockwise geometric priority without external infrastructure, a shared stop-line distance, and minimum turning radius `R_turn ≥ 1.15 m`.

---

## 4. Physical Platform and ROS 2 Humble Stack

| Component | Verified Specification |
|---|---|
| **Chassis** | BlackZon Slyder 4WD (`L = 0.180 m`, `v_max = 0.50 m/s`, no wheel encoders) |
| **Onboard compute** | NXP FRDM-i.MX95 running ROS 2 Humble inside Docker (`arm64`) |
| **Low-level actuation** | STM32 Nucleo-L476RG DAC (`PA4` steering, `PA5` throttle, `50 Hz`, `0.35 s` watchdog) |
| **IMU** | Bosch BNO055 (`NDOF` mode; firmware target `50–100 Hz` linear accel + gyro + quaternion) |
| **2D LiDAR** | Slamtec RPLIDAR A1 (`/scan`, real static TF `chassis → laser` with `yaw = π`) |

**ROS 2 workspace (`workspace/src/`):** `talos_msgs` · `talos_core` · `obs_builder` · `policy_node` (`ONNX Runtime`) · `odom_estimator` · `safety_shield` (`AEGIS-Z1 + Follow`) · `sim_bridge` · `talos_bringup`. Reproducible container setup lives in [`docker/`](docker/).

---

## 5. Experimental Evaluation Summary

| Experiment | Scope | Headline Result | Status |
|---|---|---|---|
| **E0** (Expert feasibility) | `4-way`, `N ∈ {1,2,3,5,10}` (`1,000` admitted) | `100.00%` success, `0` collisions/deadlocks (`55.95%` spawn rejection at `N=10`) | Complete |
| **E1** (BC diagnosis & `CUR-1`) | `4-way`, `D0 → D1+[3] → D2 (DART 0.08)+[3]`, `5` seeds × `3` regimes | `N=5` physical success: **`0.0% → 0.0%` (launch unblocked) `→ 84.00–88.00%`** (`N=2`: `97.60–98.80%`); `RQ1` (`Curr − Unif` at `u=1201`): `+8.40 pp` `[−14.00, +35.20]` (inconclusive) | Complete |
| **AEGIS ablation (`sim2d` & ROS 2)** | Frozen `D2` policies + `AEGIS-Z1 + Follow` | `N=5`: **`98.80–99.20%`** (`0%` robot–robot, `3.9–4.3%` veto/tick); `N=10` zero-shot: **`84.75–88.50%`**; Docker ROS 2 live `N=2`: `36/36` tests, `~50 Hz`, `306/306` vetoes, `0` collisions | Complete |
| **E3-SIM** (Privileged distillation, RQ2) | `9,000` episodes (`T1a 551k`, `T1b 550k`, `S←1a/1b 15.7k`) | `RQ2` `+3.60 pp` `[−4.00, +13.20]` (inconclusive); `T1a` (`0%` wall) suffers `48%` (`N=5`) / `77.25%` (`N=10`) symmetric deadlock without explicit arbiter, validating **`PolicyNet BC + AEGIS`** | Complete |
| **E2-topo** (Zero-shot topology) | `6,000` episodes, frozen `4-way` policies on `3-way` & `5-way` | Shielded `N=5`: **`3-way 99.20%`** (`0%` robot–robot) vs. **`5-way 74.00%` Curr / `82.40%` Unif / `84.40%` Anti** (`36.4–37.3%` veto/tick) → multi-topology retraining recommended | Complete |
| **E4** (Residual odometry, RQ3) | Physical robot, `K ∈ {5, 10, 20}` runs | `ResidualOdomNet` vs. `Ridge` against LiDAR scan-matching GT (`steer_gain` + `ψ_l = π` calibration) | Planned |
| **E5** (Mixed Reality & hardware) | Physical robot + virtual peers on i.MX95 | Closed-loop `ONNX + ResidualOdomNet + AEGIS-Z1/Follow` with embedded latency profiling (`p50/p99`) | Planned |

Detailed machine-readable outputs and full reports are published under [`thesis/results/`](thesis/results/).

---

## 6. Core References

1. P. Soviany, R. T. Ionescu, P. Rota, N. Sebe, *Curriculum Learning: A Survey*, IJCV, 2022. [arXiv:2101.10382](https://arxiv.org/abs/2101.10382)
2. G. Ghignone et al., *RLPP: A Residual Method for Zero-Shot Real-World Autonomous Racing on Scaled Platforms*, IEEE ICRA, 2025. [arXiv:2501.17311](https://arxiv.org/abs/2501.17311)
3. E. Sebastián, T. Duong, N. Atanasov et al., *LEMURS: Learning Distributed Multi-Robot Interactions*, IEEE ICRA, 2023. [arXiv:2209.09702](https://arxiv.org/abs/2209.09702)
4. D. Chen, B. Zhou, V. Koltun, P. Krähenbühl, *Learning by Cheating*, CoRL, 2019. [arXiv:1912.12294](https://arxiv.org/abs/1912.12294)
5. M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg, *DART: Noise Injection for Robust Imitation Learning*, CoRL, 2017. [arXiv:1703.09327](https://arxiv.org/abs/1703.09327)
