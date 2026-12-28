# TalOS — Milestone Report, December 5, 2026

**Supervisor:** Prof. dr. Radu Tudor Ionescu

Sprint 1 (`C1`) closed all five gates. The expert succeeded on all 1,000 admitted episodes in `E0`. In `E1-baseline`, the *behavior cloning* (BC) policies achieved `0%` success at the end of training. Gate `G-BC` was closed by running and reporting the autonomous rollout evaluation, yielding verdict **`DAgger: PARKED-E1`**.

## Architecture and Gates

The modular `ML-1` architecture separates the policy, odometry estimation, and the safety shield. `talos_core` is the single C++20 core for geometry and `obs56-v1` observation construction, shared by the Python simulator through `talos_py` and by the ROS 2 `obs_builder` node. In Docker, the ROS 2 stack was verified end-to-end across 500 ticks, with a maximum observation discrepancy of `2.38e-7` at approximately `50 Hz`. `FindAegisCore` searches for the AEGIS core; when the header is absent, the stack runs in the `PASSTHROUGH` mode verified in `C1`. [Reference architecture](../../ARCHITECTURE.md) · [ROS 2 parity test](../../workspace/src/talos_bringup/test/test_obs_parity.py)

`PolicyNet` has `15,682` parameters and maps `56` inputs to speed and steering commands. `DATA-1` produces demonstrations from the Pure Pursuit expert with geometric arbitration, applied-command labels, and a difficulty score `C(e)`. `CUR-1` enforces the exact same minibatch multiset and number of gradient updates across every training regime.

| Gate | Status | Verification |
| --- | --- | --- |
| `G-OBS` | Closed · `PASS` | Bit-exact `obs56` replay parity between C++ and Python. |
| `G-SIM` | Closed · `PASS` | Deterministic replay verified via SHA-256 and collision-free four-agent scenario. |
| `G-EXP` | Closed · `PASS` | `E0`, 200 admitted episodes per fleet size. |
| `G-DATA` | Closed · `PASS` | `D0` verified via SHA-256: `327,069` `train` frames, `13.59%` overall rejection, and `std(C) ≥ 0.05` in every third. |
| `G-BC` | Closed · `PASS` | Autonomous BC rollout, comparison against the expert, and failure-mode reporting. |

All Sprint 1 gate checks are verified by `tools/dod.py` and recorded in `thesis/status/dod_log.jsonl`.

## E0 — Nominal Expert (`G-EXP PASS`)

Success, collisions, timeout, and deadlock are reported over admitted episodes. Rejection rate uses all attempted candidates as denominator. [E0 results and seed blocks](../results/e0_expert/summary.json)

| N | Admitted / attempts | Success | Collisions | Timeout | Deadlock | Rejection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200 / 200 | 100% | 0% | 0% | 0% | 0% |
| 2 | 200 / 200 | 100% | 0% | 0% | 0% | 0% |
| 3 | 200 / 203 | 100% | 0% | 0% | 0% | 1.48% |
| 5 | 200 / 222 | 100% | 0% | 0% | 0% | 9.91% |
| 10 | 200 / 454 | 100% | 0% | 0% | 0% | 55.95% |

In total, the expert achieved **1,000/1,000 successes** on admitted episodes, with zero collisions, timeouts, and deadlocks.

## E1-baseline — Success vs. Gradient Updates

The preregistered protocol freezes `D0` and three seed triplets (`0`, `1`, `2`). In Phase 1, `Uniform`, `Curriculum`, and `Anti` differ solely in the order of the `1,276` minibatches. Two shared passes follow in the same order across all regimes, up to `U = 3828`. Each run saves ten checkpoints plus a separate evaluation at the `u = 1276` boundary. Every evaluation uses the same 100 admitted `rollout_eval` episodes (50 at `N = 2`, 50 at `N = 5`). Success requires all agents to finish without collision before timeout. [E1-baseline protocol](../experiments/e1_curriculum/prereg.md)

The figure plots mean and observed `[min, max]` range across three seeds. The expert achieves `100%` success on the E1 lot. At `u = 1276` and `u = 3828`, all three regimes achieve `0% [0%, 0%]` mean success, and paired `Curriculum − Uniform` and `Curriculum − Anti` differences are `0 pp` at both fleet sizes. The comparison is descriptive. [Figure in PDF format](../results/e1_baseline/success_vs_updates.pdf) · [E1 results in JSON format](../results/e1_baseline/summary.json)

![](../results/e1_baseline/success_vs_updates.png)

## G-BC — Verdict and Failure Modes

At `N = 5`, all three final `Uniform` policies achieved `0%` success versus `100%` for the expert on the same 50 episodes. **`BC_success / expert_success = 0.0000`**, below the preregistered `0.80` threshold, yielding **`DAgger: PARKED-E1`**. The `heldout_n10` lot is strictly informational: across 20 admitted episodes, final `Uniform` policies averaged `0%` success, `53.33%` collisions, and `100%` deadlock (an episode can contribute to both failure rates). [G-BC gate report](../results/g_bc/report.md)

Two mechanisms can explain the launch stall. Prior to `start_delay`, the simulator enforces a zero command, and `D0` records these forced stops in `19,941` `train` frames (`6.10%`). Once launch is permitted, the policy can continue predicting rest from estimated speed `v̂_x` and previous applied command `u_{v,t-1}`. In the two final examples below, raw commands remain below the actuator deadzone `v_eps = 0.02 m/s`, so actual speed and previous longitudinal command remain zero. The trajectories confirm the deadzone effect; each input's individual contribution is left to ablation.

At early checkpoint `u = 383`, agents can launch, drift laterally, and strike walls. The trajectory is consistent with *covariate shift*: once the policy leaves the expert's path, it observes off-distribution states with sparse recovery demonstrations.

- [Collision, Uniform@383, `N = 2`, scenario 9000020](../results/g_bc/failure_collision_u0383_n2.gif)
- [Deadlock, Uniform@3828, `N = 2`, scenario 9000000](../results/g_bc/failure_deadlock_u3828_n2.gif)
- [Deadlock, Uniform@3828, `N = 5`, scenario 9000001](../results/g_bc/failure_deadlock_u3828_n5.gif)

## Limitations and Contract Changes

- **Scenario admission.** At `N = 10`, rejection ranged from **55.95% to 60.40%** between `E0` and the `D0` `heldout_n10` lot. Both expert and policy results are conditioned on admission. [E0](../results/e0_expert/summary.json)
- **Simulated domain.** Sprint 1 models a single conflict zone, `K = 1` (`Z1`). `R-STEER` remains open until `steer_gain` is calibrated on hardware; the plan requires regenerating data before `E3` if the calibrated value differs by more than `10%` from the default `1.0`. [System architecture](../../ARCHITECTURE.md)
- **ONNX export.** `S1-21` was preemptively cut at tier #1 of `C1`. Milestone BC results come from Python `PolicyNet` evaluation.
- **Applied CCRs.** `CCR-01` introduced the civil industrial scenario and scheduled `TASK-1` for `C3/C4`. `CCR-02` aligned visibility (`≥ 2` rays) and clearance (`≥ 0.048 m` to the landmark) thresholds with the frozen geometry. `CCR-03` increased neighbor range from `3 m` to `6 m` and added queue-head and immediate-leader filtering on inbound lanes.
- **Proposed `CCR-04` for `C2`.** The `D1` card specifies a `2 × 2` factorial between filtering `pre-start_delay` frames and masking `v̂_x` / `u_{v,t-1}`. Legitimate traffic stops are retained, normalization is recomputed on `train` after filtering, and scenarios, paired seeds, and update budget are fixed. The proposed primary contrast compares final `Uniform` success at `N = 5` between the combined intervention and control. [D1 proposal](../results/g_bc/report.md)

Verification and reproduction commands are documented in the [reproduction guide](../README.md#reproduction).
