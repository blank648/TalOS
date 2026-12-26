# Gate G-D1 — CCR-04 Factorial

**Supervisor:** Prof. dr. Radu Tudor Ionescu.

At `N = 5`, the primary contrast `S11 − S00` is **`0.00 pp`** (paired 95% bootstrap CI **`[0.00, 0.00] pp`**). The arm selected for `S2-05` is **`D1` without mask**.

## Protocol and Primary Contrast

The `2 × 2` factorial crosses datasets `D0` and `D1` with empty mask `[]` and mask `[3]`, applied after z-score normalization using each dataset's own statistics. The 20 `Uniform` training runs use seeds `0–4`, `1,199` Phase-1 minibatches, and `3,597` updates per policy (`71,940` total). Each policy at `u = 3,597` and the expert were evaluated on the identical `rollout_eval` lot (`50` scenarios at `N = 5`, `50` at `N = 2`).

| Seed | S00 success | S11 success | S11 − S00 (pp) |
|---:|---:|---:|---:|
| 0 | 0.0% | 0.0% | 0.00 |
| 1 | 0.0% | 0.0% | 0.00 |
| 2 | 0.0% | 0.0% | 0.00 |
| 3 | 0.0% | 0.0% | 0.00 |
| 4 | 0.0% | 0.0% | 0.00 |

The interval uses the `2.5th` and `97.5th` percentiles of `10,000` means of five differences resampled with replacement (`default_rng(0)`). It conditions on the shared scenario lot and quantifies variation across training seeds. Because all five observed differences are zero, the bootstrap interval collapses to zero.

## Endpoint Results

Cell rates are means over the five seeds (`50` episodes per seed and group). Collisions, deadlock, and timeout are episode-level flags returned by the evaluator. Normalized time is the policy-to-expert ratio on paired successful episodes, averaged across seeds with defined values. Per-seed records are stored in `summary.json`.

### `N = 5`

| Cell | Dataset | Mask | Success | Collisions | Deadlock | Timeout | Normalized time |
|---|---|---|---:|---:|---:|---:|---:|
| S00 | D0 | `[]` | 0.0% | 25.6% | 98.8% | 0.4% | unavailable |
| S01 | D0 | `[3]` | 0.0% | 75.2% | 88.4% | 0.4% | unavailable |
| S10 | D1 | `[]` | 0.0% | 63.2% | 98.0% | 0.8% | unavailable |
| S11 | D1 | `[3]` | 0.0% | 100.0% | 60.0% | 0.4% | unavailable |
| Expert | — | — | 100.0% | 0.0% | 0.0% | 0.0% | 1.000 |

| Paired effect | Success (pp) | Collisions (pp) | Deadlock (pp) | Timeout (pp) | Normalized time |
|---|---:|---:|---:|---:|---:|
| `S10−S00` | 0.00 | +37.60 | -0.80 | +0.40 | unavailable |
| `S11−S01` | 0.00 | +24.80 | -28.40 | 0.00 | unavailable |
| `S01−S00` | 0.00 | +49.60 | -10.40 | 0.00 | unavailable |
| `S11−S10` | 0.00 | +36.80 | -38.00 | -0.40 | unavailable |
| `(S11−S10)−(S01−S00)` | 0.00 | -12.80 | -27.60 | -0.40 | unavailable |

### `N = 2`

| Cell | Dataset | Mask | Success | Collisions | Deadlock | Timeout | Normalized time |
|---|---|---|---:|---:|---:|---:|---:|
| S00 | D0 | `[]` | 0.0% | 11.6% | 95.2% | 0.0% | unavailable |
| S01 | D0 | `[3]` | 3.2% | 74.4% | 48.0% | 0.4% | 1.064 |
| S10 | D1 | `[]` | 1.6% | 46.8% | 77.6% | 1.6% | 1.037 |
| S11 | D1 | `[3]` | 2.8% | 96.0% | 16.0% | 1.2% | 1.029 |
| Expert | — | — | 100.0% | 0.0% | 0.0% | 0.0% | 1.000 |

| Paired effect | Success (pp) | Collisions (pp) | Deadlock (pp) | Timeout (pp) | Normalized time |
|---|---:|---:|---:|---:|---:|
| `S10−S00` | +1.60 | +35.20 | -17.60 | +1.60 | unavailable |
| `S11−S01` | -0.40 | +21.60 | -32.00 | +0.80 | -0.047 |
| `S01−S00` | +3.20 | +62.80 | -47.20 | +0.40 | unavailable |
| `S11−S10` | +1.20 | +49.20 | -61.60 | -0.40 | -0.008 |
| `(S11−S10)−(S01−S00)` | -2.00 | -13.60 | -14.40 | -0.80 | unavailable |

## Motion Diagnostics

First launch is measured from `start_delay`. First restart is measured after a legitimate stop at `Z1` or behind a leader, starting at the first opportunity where the expert requests at least `0.02 m/s`. The measured event is the first positive applied command, `u_app.v > 0`. Fractions within `≤ 1 s` include all eligible agents in the denominator, including those stalled until the end. Numerators and denominators are pooled across the five seeds per cell; expert counts come from one lot evaluation.

Speeds are means in m/s. Each triplet follows the order `v_cmd` / `u_app.v` / `v_act`. At opportunity, one sample enters per eligible agent; over the available window, each recorded tick from opportunity onward contributes once. Sample counts and speed extrema are stored in `summary.json`.

### First Launch

| N | Cell | Ineligible | Eligible | ≤ 1 s | Stalled at end | Speeds at opportunity | Speeds over window |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | S00 | 0 | 1250 | 2.5% | 1096 | 0.004 / 0.000 / 0.000 | 0.020 / 0.015 / 0.014 |
| 5 | S01 | 0 | 1250 | 54.4% | 134 | 0.007 / 0.003 / 0.000 | 0.078 / 0.076 / 0.074 |
| 5 | S10 | 3 | 1247 | 23.9% | 661 | 0.008 / 0.001 / 0.000 | 0.052 / 0.046 / 0.044 |
| 5 | S11 | 0 | 1250 | 61.8% | 14 | 0.059 / 0.055 / 0.000 | 0.124 / 0.122 / 0.118 |
| 5 | Expert | 0 | 250 | 100.0% | 0 | 0.227 / 0.227 / 0.000 | 0.197 / 0.190 / 0.185 |
| 2 | S00 | 0 | 500 | 0.0% | 461 | 0.004 / 0.000 / 0.000 | 0.012 / 0.008 / 0.007 |
| 2 | S01 | 0 | 500 | 84.4% | 3 | 0.018 / 0.014 / 0.000 | 0.174 / 0.173 / 0.166 |
| 2 | S10 | 1 | 499 | 45.1% | 215 | 0.023 / 0.018 / 0.000 | 0.126 / 0.122 / 0.117 |
| 2 | S11 | 0 | 500 | 88.8% | 0 | 0.148 / 0.146 / 0.000 | 0.238 / 0.236 / 0.225 |
| 2 | Expert | 0 | 100 | 100.0% | 0 | 0.303 / 0.303 / 0.000 | 0.304 / 0.301 / 0.289 |

### First Restart

| N | Cell | Ineligible | Eligible | ≤ 1 s | Stalled at end | Speeds at opportunity | Speeds over window |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | S00 | 1247 | 3 | 0.0% | 3 | 0.011 / 0.000 / 0.002 | 0.011 / 0.000 / 0.000 |
| 5 | S01 | 1191 | 59 | 88.1% | 0 | 0.056 / 0.051 / 0.031 | 0.107 / 0.105 / 0.100 |
| 5 | S10 | 1243 | 7 | 28.6% | 4 | 0.092 / 0.084 / 0.041 | 0.060 / 0.054 / 0.056 |
| 5 | S11 | 1154 | 96 | 89.6% | 1 | 0.095 / 0.092 / 0.059 | 0.147 / 0.145 / 0.140 |
| 5 | Expert | 50 | 200 | 100.0% | 0 | 0.022 / 0.022 / 0.017 | 0.180 / 0.172 / 0.168 |
| 2 | S00 | 500 | 0 | unavailable | 0 | unavailable | unavailable |
| 2 | S01 | 495 | 5 | 100.0% | 0 | 0.114 / 0.109 / 0.047 | 0.217 / 0.216 / 0.219 |
| 2 | S10 | 500 | 0 | unavailable | 0 | unavailable | unavailable |
| 2 | S11 | 486 | 14 | 100.0% | 0 | 0.141 / 0.139 / 0.053 | 0.258 / 0.257 / 0.239 |
| 2 | Expert | 50 | 50 | 100.0% | 0 | 0.022 / 0.022 / 0.017 | 0.270 / 0.266 / 0.253 |

At `N = 5`, `S10` and `S11` left `661/1247` and `14/1250` agents stalled at first launch. At first restart, the counts were `4/7` and `1/96` among agents with a restart opportunity. Restart eligibility depends on each policy's trajectory, so rates describe the observed subgroups.

In the same group, launch within `≤ 1 s` is `23.9%` for `S10` and `61.8%` for `S11`. Deadlock rates are `98.0%` and `60.0%`, and collision rates are `63.2%` and `100.0%`, respectively. An episode can experience both a collision and a deadlock.

## Decision for `S2-05`

Both `D1` arms remained below `5%` success at `N = 5`.

At `N = 5`, the mean paired gain `S11 − S10` is **`0.00 pp`** (`≤ 5.0 pp` after the preregistered rounding to 10 decimal places). Applying the `G-D1` rule selects **`D1` without mask**, `selected_d1_masked_obs_indices = []`. The five run directories of the selected arm preserve the ten original checkpoints for reuse in `S2-05`.
