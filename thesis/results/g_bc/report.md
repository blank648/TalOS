# Gate G-BC — Autonomous Rollout of the BC Policy

**Supervisor:** Prof. dr. Radu Tudor Ionescu

**DAgger: PARKED-E1**

At `N = 5`, **`BC_success / expert_success = 0.0000`**. None of the three final `Uniform` policies guided the full fleet to goal on any of the 50 episodes, whereas the expert succeeded on all 50. The ratio falls below the preregistered `0.80` threshold for cutting DAgger. [Decision rule](../../experiments/e1_curriculum/prereg.md)

## Success and Termination Modes

Rates are percentages of expert-admitted episodes. Success requires all agents to reach their goals. For BC, each cell shows the mean and observed `[min, max]` range across training seeds `s ∈ {0, 1, 2}`. The expert has a single evaluation per lot. An episode can record both a collision and a deadlock if, after one agent collides, remaining agents stall.

| Lot | Episodes | Policy | Success (%) | Collisions (%) | Deadlock (%) | Timeout (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `N = 2` | 50 | Uniform@3828 | 0 [0, 0] | 8 [0, 24] | 94.67 [84, 100] | 0 [0, 0] |
| `N = 2` | 50 | Expert | 100 | 0 | 0 | 0 |
| `N = 5` | 50 | Uniform@3828 | 0 [0, 0] | 20 [0, 54] | 98 [94, 100] | 0 [0, 0] |
| `N = 5` | 50 | Expert | 100 | 0 | 0 | 0 |
| `heldout_n10` (`N = 10`) | 20 | Uniform@3828 | 0 [0, 0] | 53.33 [30, 85] | 100 [100, 100] | 0 [0, 0] |
| `heldout_n10` (`N = 10`) | 20 | Expert | 100 | 0 | 0 | 0 |

The first two lots come from `E1-baseline`, using even indices for two agents and odd indices for five in `rollout_eval`. Every policy failure remains in the denominator. [E1 results by seed and checkpoint](../e1_baseline/summary.json)

**`N = 10` is strictly informational.** We selected the first 20 admitted scenarios via `select_admitted_scenarios(10, 20, split="heldout_n10", allow_heldout_n10=True)`. On the same lot, `evaluate_policy` summarized the expert reference with `None` and evaluated each `runs/e1_baseline/seed_{0,1,2}/Uniform/checkpoint_003828.pt` with the same split options. In training-seed order, `6`, `9`, and `17` episodes out of 20 included a collision. [Rollout evaluator](../../ml/eval/rollout.py)

### `Uniform` Evolution Across the 100 E1 Episodes

At `s = 0` (the seed shown in the GIFs), the policy has **25% collision episodes** and `91%` deadlock at `u = 383`. At `u = 3828`, it has zero collisions and **100% deadlock**. Success stays zero at both checkpoints. Across all three seeds, collisions drop from `29.67% [10, 54]` to `14% [0, 39]`, while deadlock rises from `88% [80, 93]` to `96.33% [89, 100]`. The disappearance of collisions at `s = 0` coincides with the policy's inability to start moving in the two final examples. [E1 results](../e1_baseline/summary.json)

## Trajectory Evidence

**Forced pre-start stops enter `D0` as demonstrations.** While `tick * dt < start_delay`, the simulator applies `_STOP = (0, 0)` instead of querying the expert, and the generator records `(obs56, u_app)` during this interval. Applying the temporal condition per agent across `D0-train`, we counted `19,941` of `327,069` frames (`6.10%`) prior to permitted launch; all have zero action targets. Thus, examples of resting state mix genuine traffic stops with clock-imposed stops. [Simulator](../../sim2d/sim.py) · [D0 frame encoding](../../ml/dataset/generate.py)

**After permitted launch, commands can remain below the actuator deadzone.** Estimated longitudinal speed `v̂_x` and previous applied command `u_{v,t-1}` reveal whether the vehicle was moving. In demonstrations, those variables can predict the target through persistence, causing a learned policy to reproduce rest even when it should launch. Exploratory diagnostics record `v_cmd ≈ 0.002–0.006 m/s`. In the two trajectories below, the maximum raw commands after each agent's delay are `0.0120` and `0.00795 m/s` — both below `v_eps = 0.02 m/s`, so `u_app.v = 0` at every step. Actual speed and previous longitudinal command remain zero, creating an absorbing fixed point in the observed episodes. The individual contribution of each input remains a hypothesis for ablation. [VEH-1 dynamics](../../sim2d/vehicle.py)

*`N = 2`, scenario seed `9000000`, `Uniform@3828`, `s = 0`.* Both agents remain at their initial poses. After 500 ticks of `0.02 s`, the simulator marks both agents `:DLK`.

![](failure_deadlock_u3828_n2.gif)

*`N = 5`, scenario seed `9000001`, `Uniform@3828`, `s = 0`.* Zone `Z1` is reserved for agent 1 in the final frame, yet it never advances. All five agents end the 10 s window at zero actual speed and state `:DLK`.

![](failure_deadlock_u3828_n5.gif)

**When the policy does launch, lateral errors can cause wall impact.** For `Uniform@383`, `s = 0`, we scanned the admitted two-agent E1 scenarios (even indices) in order. The first with motion and `:COL` at the final step is `9000020`. Both agents enter from the east and reach roughly `0.39 m/s`. Agent 1 (straight route) hits the wall at tick `1053`; agent 0 (right turn) enters the west arm and hits the wall at tick `1452`. The expert completes the same seed with both agents. The drift is consistent with lateral *covariate shift*: once off the expert's path, the policy receives observations with few recovery demonstrations. The nominal arbiter manages `Z1` access, while this autonomous rollout lacks a shield to arrest wall collisions.

![](failure_collision_u0383_n2.gif)

## Decision for `C2` and Proposed `D1` Card

DAgger remains parked for `E1` pending the `D1` pre-start filtering ablation. `D0` results remain the historical reference. [System architecture](../../../ARCHITECTURE.md)

For `C2`, we propose preregistering card **`CCR-04` — launch from rest in `D1`** before regenerating data or training. The hypothesis is that removing forced pre-start stops and reducing dependence on previous speed increase autonomous success at `N = 5`.

1. Build `D1` from the exact same episodes and splits as `D0`. Retain frames with `tick * dt >= start_delay` per agent, preserving legitimate traffic stops. Report removed frame counts per split and recompute normalization on `train`.
2. Run a factorial comparison toggling filtering and masking of `u_{v,t-1}` / `v̂_x` post-normalization during both training and rollout. Use matched seeds, identical architecture, identical update budget, and identical scenarios across all four cells.
3. Freeze before execution the primary contrast between `D1` with masking and the unperturbed control on `Uniform` success at `N = 5` across the five `E1-full` seeds. The two single-intervention cells isolate filtering from masking. Report post-`start_delay` launch rate, deadlock, and collisions so any mobility increase accompanied by collisions is clearly visible.
