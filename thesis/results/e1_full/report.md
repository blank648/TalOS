# Gate G-E1F — E1-full and `heldout_n10` Generalization

**Supervisor:** Prof. dr. Radu Tudor Ionescu

On `D1` with an empty mask, we evaluated 15 policies (`3` regimes × `5` seeds) and the expert on 100 shared `rollout_eval` scenarios (`50` at `N = 2`, `50` at `N = 5`). We reused the five `Uniform` runs from `CCR-04`, including their endpoint metrics for `E1`, and trained ten new policies. Every regime processed the identical minibatch multiset and identical Phase 2 per seed, with `3,597` updates per policy. We evaluated all ten checkpoints plus the in-memory boundary at `u = 1199`, with parity verified at `360`, `719`, and `1,079` updates. The full preregistered protocol was executed without scope reductions.

## RQ1 — Ordering Effect at Equal Update Budget

Rates are means over five seeds. Contrasts are paired differences in percentage points with 95% percentile bootstrap CIs (`10,000` resamples of five pairs, `RNG 0`), conditioned on the fixed lot. Individual values are in [E1 results](summary.json).

| u | Group | Curriculum | Uniform | Anti | Expert | Curriculum − Uniform (pp, 95% CI) | Curriculum − Anti (pp, 95% CI) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1199 | `N = 2` | 0.0% | 0.0% | 0.4% | 100.0% | 0.00 [0.00 … 0.00] | -0.40 [-1.20 … 0.00] |
| 1199 | `N = 5` | 0.0% | 0.0% | 0.0% | 100.0% | 0.00 [0.00 … 0.00] | 0.00 [0.00 … 0.00] |
| 1199 | Aggregate `N ∈ {2, 5}` | 0.0% | 0.0% | 0.2% | 100.0% | 0.00 [0.00 … 0.00] | -0.20 [-0.60 … 0.00] |
| 3597 | `N = 2` | 1.2% | 1.6% | 2.4% | 100.0% | -0.40 [-2.80 … 2.00] | -1.20 [-3.60 … 0.80] |
| 3597 | `N = 5` | 0.0% | 0.0% | 0.0% | 100.0% | 0.00 [0.00 … 0.00] | 0.00 [0.00 … 0.00] |
| 3597 | Aggregate `N ∈ {2, 5}` | 0.6% | 0.8% | 1.2% | 100.0% | -0.20 [-1.40 … 1.00] | -0.60 [-1.80 … 0.40] |

At the Phase-1 boundary, the aggregate difference versus `Uniform` is zero across all five seeds, and the 95% CI versus `Anti` includes zero. At the endpoint, aggregate 95% CIs versus both `Uniform` and `Anti` include zero.

## E1 Secondary Metrics

Each cell shows collision / deadlock / timeout episode percentages in order. Categories can overlap.

| u | Group | Curriculum | Uniform | Anti | Expert |
|---:|:---|---:|---:|---:|---:|
| 1199 | `N = 2` | 7.2% / 94.8% / 0.0% | 18.0% / 91.6% / 0.0% | 53.6% / 66.8% / 0.8% | 0.0% / 0.0% / 0.0% |
| 1199 | `N = 5` | 18.0% / 98.8% / 0.0% | 24.4% / 99.6% / 0.0% | 47.2% / 94.4% / 0.0% | 0.0% / 0.0% / 0.0% |
| 1199 | Aggregate `N ∈ {2, 5}` | 12.6% / 96.8% / 0.0% | 21.2% / 95.6% / 0.0% | 50.4% / 80.6% / 0.4% | 0.0% / 0.0% / 0.0% |
| 3597 | `N = 2` | 40.8% / 87.2% / 0.0% | 46.8% / 77.6% / 1.6% | 51.2% / 75.2% / 1.2% | 0.0% / 0.0% / 0.0% |
| 3597 | `N = 5` | 48.4% / 99.6% / 0.0% | 63.2% / 98.0% / 0.8% | 22.4% / 100.0% / 0.0% | 0.0% / 0.0% / 0.0% |
| 3597 | Aggregate `N ∈ {2, 5}` | 44.6% / 93.4% / 0.0% | 55.0% / 87.8% / 1.2% | 36.8% / 87.6% / 0.6% | 0.0% / 0.0% / 0.0% |

## E2 — Generalization to `N = 10`

All 15 policies and the expert were evaluated at `u = 3597` on the same 80 admitted `heldout_n10` scenarios. This evaluation is informational. Normalized time is the policy-to-expert ratio on mutually successful episodes, averaged over seeds with defined values; joint successes sum policy–expert pairs across `5 × 80` episodes.

| Regime | Success | Collisions | Deadlock | Timeout | Normalized time | Joint successes |
|:---|---:|---:|---:|---:|---:|---:|
| Curriculum | 0.00% | 78.50% | 99.00% | 0.00% | unavailable | 0 |
| Uniform | 0.00% | 90.25% | 99.50% | 0.00% | unavailable | 0 |
| Anti | 0.00% | 88.25% | 99.50% | 0.00% | unavailable | 0 |
| Expert | 100.00% | 0.00% | 0.00% | 0.00% | 1.000 | 80 |

**DAgger: PARKED-E1.**

[E1 figure (PNG)](success_vs_updates.png) · [E1 figure (PDF)](success_vs_updates.pdf) · [Per-seed E2 results](heldout_n10_summary.json)
