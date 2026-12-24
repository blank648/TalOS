# E2-topo zero-shot topology generalization

**Thesis coordinator** Prof. dr. Radu Tudor Ionescu

## Binding verdict

**MULTI-TOPOLOGY RE-TRAINING RECOMMENDED**

The binding rule recommends multi-topology re-training in the order **3-way → 4-way → 5-way**.

Methodological audit **PASS**. The rule uses exact episode counts for Curriculum with five agents in Aegis Z1 Follow, pooling the five training seeds within each topology. Each topology requires at least 200 successes and a gap of at most 10 percentage points from the frozen 4-way success rate of 99.2%, which raises the effective threshold to 223 successes out of 250. Each first-contact category in the table has a cap of 5 out of 250. Simultaneous contacts count toward both caps.

| Topology | Physical successes | Success rate | Gap to frozen 4-way (pp) | Wall or simultaneous | Robot–robot or simultaneous |
|---|---:|---:|---:|---:|---:|
| 3-way | 248/250 | 99.20% | 0.00 | 1/250 | 0/250 |
| 5-way | 185/250 | 74.00% | 25.20 | 8/250 | 47/250 |

## Protocol and scope

Fifteen frozen E1-v2 checkpoints at update 3603 cover Curriculum, Uniform, and Anti with five training seeds per regime. Evaluation used frozen D2 normalization, observation mask `[3]` after z-scoring, evaluation mode, zero training updates, and zero DART noise. Within each topology and fleet size, all policies and both modes used the same ordered set of 50 expert-admitted scenarios. There were 6,000 policy episodes and 200 benchmark expert episodes.

The 4-way passthrough values come from the frozen E1-v2 rollout evaluation at update 3603. The Aegis Z1 Follow values come from the frozen C3 shield rollout evaluation at the same update. The 4-way comparison is descriptive across topologies. All 4-way results come from the frozen records with zero reruns. **4-way, N=2, aegis_z1_follow** is **N/A — no frozen reference**.

The 3-way and frozen 4-way evaluations use primary deadlines of 48 s for two agents and 75 s for five agents. Under CCR-07a, the 5-way evaluations use 60 s and 105 s, respectively, so comparisons with the frozen 4-way reference include unequal time budgets.

### Expert feasibility and admission

All four independent E0 cells passed the amended feasibility gate at their primary deadlines. For 5-way with five agents, **109 of 309 attempts (35.28%)** were rejected by independent E0 admission. The frozen E2 policy benchmark rejected 31 of 81 attempts (38.27%) in that cell. Admission conditions the results on feasible scenarios and may favor scenarios compatible with the 6 m communication range, three held V2V slots, and landmark visibility constraints. These results characterize the admitted scenario population.

| Sample | Topology | N | Deadline (s) | Admitted | Rejected | Rejection rate | Physical success |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent E0 gate | 3-way | 2 | 48 | 200 | 0 | 0.00% | 100.00% |
| Independent E0 gate | 3-way | 5 | 75 | 200 | 16 | 7.41% | 100.00% |
| Independent E0 gate | 5-way | 2 | 60 | 200 | 10 | 4.76% | 100.00% |
| Independent E0 gate | 5-way | 5 | 105 | 200 | 109 | 35.28% | 100.00% |
| Frozen E2 benchmark | 3-way | 2 | 48 | 50 | 0 | 0.00% | 100.00% |
| Frozen E2 benchmark | 3-way | 5 | 75 | 50 | 3 | 5.66% | 100.00% |
| Frozen E2 benchmark | 5-way | 2 | 60 | 50 | 1 | 1.96% | 100.00% |
| Frozen E2 benchmark | 5-way | 5 | 105 | 50 | 31 | 38.27% | 100.00% |

## Physical outcomes, intervention, and completion time

Physical success requires all agents to finish by the primary deadline without collision. Rates use the full 50-episode lot per training seed and 250 episodes per pooled policy cell. First-contact rates classify the first collision tick as wall, robot–robot, or simultaneous. Veto tick rate divides vetoes by active agent ticks, and veto episode rate counts episodes with at least one veto. Passthrough has zero vetoes. The time ratio averages policy completion time divided by paired expert completion time over the eligible pairs in which both physically succeed. The ratio is unavailable when there are zero eligible pairs.

![Physical success by topology and evaluation mode](physical_success_by_topology.png)

**Figure 1.** Pooled physical success by topology, fleet size, mode, and training regime. Each bar represents 250 episodes under the corresponding deadline. [PNG](physical_success_by_topology.png) · [PDF](physical_success_by_topology.pdf)

### Passthrough

| Topology | N | Regime | Episodes | Physical success | Admissibility violation | Success and admissible | Deadlock | Timeout | Wall | Robot–robot | Simultaneous |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-way | 2 | Curriculum | 250 | 96.80% | 4.80% | 92.00% | 0.00% | 0.00% | 0.80% | 2.40% | 0.00% |
| 3-way | 2 | Uniform | 250 | 96.00% | 5.60% | 90.40% | 0.00% | 0.00% | 1.60% | 2.40% | 0.00% |
| 3-way | 2 | Anti | 250 | 98.80% | 6.00% | 92.80% | 0.00% | 0.00% | 0.00% | 1.20% | 0.00% |
| 4-way | 2 | Curriculum | 250 | 97.60% | 9.20% | 88.40% | 0.00% | 0.00% | 0.80% | 1.60% | 0.00% |
| 4-way | 2 | Uniform | 250 | 98.80% | 9.60% | 89.20% | 0.00% | 0.00% | 0.40% | 0.80% | 0.00% |
| 4-way | 2 | Anti | 250 | 98.80% | 9.60% | 89.20% | 0.00% | 0.00% | 0.80% | 0.40% | 0.00% |
| 5-way | 2 | Curriculum | 250 | 77.20% | 0.00% | 77.20% | 0.80% | 0.00% | 6.80% | 14.80% | 0.40% |
| 5-way | 2 | Uniform | 250 | 79.60% | 0.00% | 79.60% | 0.80% | 0.00% | 6.40% | 13.20% | 0.00% |
| 5-way | 2 | Anti | 250 | 79.20% | 0.00% | 79.20% | 0.00% | 0.00% | 7.60% | 13.20% | 0.00% |
| 3-way | 5 | Curriculum | 250 | 79.60% | 22.40% | 61.60% | 2.00% | 0.00% | 8.40% | 12.00% | 0.00% |
| 3-way | 5 | Uniform | 250 | 84.80% | 21.60% | 65.20% | 1.60% | 0.00% | 5.20% | 10.00% | 0.00% |
| 3-way | 5 | Anti | 250 | 85.60% | 20.40% | 66.80% | 2.00% | 0.00% | 5.60% | 8.80% | 0.00% |
| 4-way | 5 | Curriculum | 250 | 84.00% | 20.80% | 64.00% | 4.80% | 0.00% | 0.80% | 15.20% | 0.00% |
| 4-way | 5 | Uniform | 250 | 88.00% | 21.60% | 67.60% | 3.60% | 0.00% | 1.20% | 10.80% | 0.00% |
| 4-way | 5 | Anti | 250 | 85.20% | 17.60% | 69.20% | 4.80% | 0.00% | 0.80% | 14.00% | 0.00% |
| 5-way | 5 | Curriculum | 250 | 35.20% | 19.60% | 23.60% | 4.80% | 0.00% | 16.40% | 47.60% | 0.00% |
| 5-way | 5 | Uniform | 250 | 40.80% | 24.40% | 24.80% | 4.80% | 0.00% | 14.40% | 44.00% | 0.00% |
| 5-way | 5 | Anti | 250 | 38.00% | 24.80% | 22.40% | 4.00% | 0.00% | 18.40% | 43.20% | 0.00% |

| Topology | N | Regime | Veto tick rate | Veto episode rate | Eligible pairs | Mean time ratio |
|---|---:|---|---:|---:|---:|---:|
| 3-way | 2 | Curriculum | 0.00% | 0.00% | 242 | 0.986 |
| 3-way | 2 | Uniform | 0.00% | 0.00% | 240 | 0.990 |
| 3-way | 2 | Anti | 0.00% | 0.00% | 247 | 0.984 |
| 4-way | 2 | Curriculum | 0.00% | 0.00% | 244 | 0.982 |
| 4-way | 2 | Uniform | 0.00% | 0.00% | 247 | 0.984 |
| 4-way | 2 | Anti | 0.00% | 0.00% | 247 | 0.985 |
| 5-way | 2 | Curriculum | 0.00% | 0.00% | 193 | 0.654 |
| 5-way | 2 | Uniform | 0.00% | 0.00% | 199 | 0.650 |
| 5-way | 2 | Anti | 0.00% | 0.00% | 198 | 0.651 |
| 3-way | 5 | Curriculum | 0.00% | 0.00% | 199 | 0.963 |
| 3-way | 5 | Uniform | 0.00% | 0.00% | 212 | 0.973 |
| 3-way | 5 | Anti | 0.00% | 0.00% | 214 | 0.963 |
| 4-way | 5 | Curriculum | 0.00% | 0.00% | 210 | 0.935 |
| 4-way | 5 | Uniform | 0.00% | 0.00% | 220 | 0.948 |
| 4-way | 5 | Anti | 0.00% | 0.00% | 213 | 0.944 |
| 5-way | 5 | Curriculum | 0.00% | 0.00% | 88 | 0.489 |
| 5-way | 5 | Uniform | 0.00% | 0.00% | 102 | 0.489 |
| 5-way | 5 | Anti | 0.00% | 0.00% | 95 | 0.483 |

### Aegis Z1 Follow

| Topology | N | Regime | Episodes | Physical success | Admissibility violation | Success and admissible | Deadlock | Timeout | Wall | Robot–robot | Simultaneous |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-way | 2 | Curriculum | 250 | 98.80% | 5.60% | 93.20% | 1.20% | 0.00% | 0.00% | 0.00% | 0.00% |
| 3-way | 2 | Uniform | 250 | 99.20% | 6.00% | 93.20% | 0.80% | 0.00% | 0.00% | 0.00% | 0.00% |
| 3-way | 2 | Anti | 250 | 99.60% | 6.40% | 93.20% | 0.40% | 0.00% | 0.00% | 0.00% | 0.00% |
| 4-way | 2 | Curriculum | — | N/A — no frozen reference | — | — | — | — | — | — | — |
| 4-way | 2 | Uniform | — | N/A — no frozen reference | — | — | — | — | — | — | — |
| 4-way | 2 | Anti | — | N/A — no frozen reference | — | — | — | — | — | — | — |
| 5-way | 2 | Curriculum | 250 | 94.80% | 0.40% | 94.80% | 1.20% | 0.00% | 0.40% | 4.00% | 0.00% |
| 5-way | 2 | Uniform | 250 | 94.80% | 0.40% | 94.80% | 2.00% | 0.00% | 0.80% | 3.20% | 0.00% |
| 5-way | 2 | Anti | 250 | 94.40% | 0.40% | 94.40% | 2.80% | 0.00% | 2.40% | 2.80% | 0.00% |
| 3-way | 5 | Curriculum | 250 | 99.20% | 28.40% | 70.80% | 0.80% | 0.00% | 0.40% | 0.00% | 0.00% |
| 3-way | 5 | Uniform | 250 | 99.20% | 28.40% | 70.80% | 0.80% | 0.00% | 0.40% | 0.00% | 0.00% |
| 3-way | 5 | Anti | 250 | 98.80% | 25.20% | 73.60% | 1.20% | 0.00% | 0.80% | 0.00% | 0.00% |
| 4-way | 5 | Curriculum | 250 | 99.20% | 28.80% | 70.40% | 0.80% | 0.00% | 0.80% | 0.00% | 0.00% |
| 4-way | 5 | Uniform | 250 | 98.80% | 27.60% | 71.20% | 1.20% | 0.00% | 1.20% | 0.00% | 0.00% |
| 4-way | 5 | Anti | 250 | 99.20% | 24.80% | 74.40% | 0.80% | 0.00% | 0.80% | 0.00% | 0.00% |
| 5-way | 5 | Curriculum | 250 | 74.00% | 12.80% | 66.00% | 22.00% | 0.00% | 3.20% | 18.80% | 0.00% |
| 5-way | 5 | Uniform | 250 | 82.40% | 16.00% | 69.20% | 15.60% | 0.00% | 3.20% | 10.80% | 0.00% |
| 5-way | 5 | Anti | 250 | 84.40% | 12.00% | 74.00% | 12.80% | 0.00% | 5.20% | 8.80% | 0.00% |

| Topology | N | Regime | Veto tick rate | Veto episode rate | Eligible pairs | Mean time ratio |
|---|---:|---|---:|---:|---:|---:|
| 3-way | 2 | Curriculum | 2.71% | 62.40% | 247 | 1.011 |
| 3-way | 2 | Uniform | 2.19% | 59.20% | 248 | 1.014 |
| 3-way | 2 | Anti | 1.99% | 59.60% | 249 | 1.012 |
| 4-way | 2 | Curriculum | — | — | — | — |
| 4-way | 2 | Uniform | — | — | — | — |
| 4-way | 2 | Anti | — | — | — | — |
| 5-way | 2 | Curriculum | 20.68% | 100.00% | 237 | 0.886 |
| 5-way | 2 | Uniform | 20.79% | 100.00% | 237 | 0.881 |
| 5-way | 2 | Anti | 21.16% | 100.00% | 236 | 0.880 |
| 3-way | 5 | Curriculum | 4.70% | 100.00% | 248 | 1.019 |
| 3-way | 5 | Uniform | 4.08% | 100.00% | 248 | 1.022 |
| 3-way | 5 | Anti | 4.28% | 99.60% | 247 | 1.022 |
| 4-way | 5 | Curriculum | 4.32% | 100.00% | 248 | 1.013 |
| 4-way | 5 | Uniform | 4.06% | 100.00% | 247 | 1.015 |
| 4-way | 5 | Anti | 3.94% | 100.00% | 248 | 1.013 |
| 5-way | 5 | Curriculum | 37.27% | 100.00% | 185 | 0.874 |
| 5-way | 5 | Uniform | 36.41% | 100.00% | 206 | 0.865 |
| 5-way | 5 | Anti | 36.52% | 100.00% | 211 | 0.864 |

## Paired out-of-distribution contrasts

Each contrast uses Curriculum minus the indicated regime on physical success. The five differences and estimates are in percentage points. The 95% percentile intervals use 10,000 resamples with `default_rng(0)` and linear percentiles. An interval wholly above zero indicates Curriculum advantage, and an interval wholly below zero indicates Curriculum disadvantage. Intervals that include zero are inconclusive.

> The paired bootstrap resamples five matched training seeds while conditioning on each fixed set of 50 expert-admitted scenarios. The resulting intervals have limited resolution and may underestimate uncertainty arising from scenario selection and admission. Ten thousand bootstrap replications improve numerical stability but do not increase the number of independent training seeds. These intervals should be interpreted as exploratory evidence.

![Paired physical success contrasts by topology, fleet size, and mode](paired_ood_contrasts.png)

**Figure 2.** Paired means and 95% intervals. The dashed line marks zero difference. [PNG](paired_ood_contrasts.png) · [PDF](paired_ood_contrasts.pdf)

| Topology | N | Mode | Contrast | Paired differences (seeds 0–4) | Mean (pp) | 95% CI (pp) | Interpretation |
|---|---:|---|---|---|---:|---|---|
| 3-way | 2 | Passthrough | Curriculum − Uniform | +0, -2, +4, +0, +2 | +0.8 | [-0.8, +2.8] | Inconclusive |
| 3-way | 2 | Passthrough | Curriculum − Anti | +0, +0, -8, +0, -2 | -2.0 | [-5.2, +0.0] | Inconclusive |
| 3-way | 2 | Aegis Z1 Follow | Curriculum − Uniform | +0, +0, +0, -2, +0 | -0.4 | [-1.2, +0.0] | Inconclusive |
| 3-way | 2 | Aegis Z1 Follow | Curriculum − Anti | +0, +0, +0, -4, +0 | -0.8 | [-2.4, +0.0] | Inconclusive |
| 3-way | 5 | Passthrough | Curriculum − Uniform | -8, -4, -10, -8, +4 | -5.2 | [-8.8, -0.4] | Curriculum disadvantage |
| 3-way | 5 | Passthrough | Curriculum − Anti | -10, -6, -12, -4, +2 | -6.0 | [-10.0, -1.6] | Curriculum disadvantage |
| 3-way | 5 | Aegis Z1 Follow | Curriculum − Uniform | +0, +0, -2, +0, +2 | +0.0 | [-1.2, +1.2] | Inconclusive |
| 3-way | 5 | Aegis Z1 Follow | Curriculum − Anti | +0, +2, -2, +0, +2 | +0.4 | [-0.8, +1.6] | Inconclusive |
| 5-way | 2 | Passthrough | Curriculum − Uniform | -4, -4, -2, -4, +2 | -2.4 | [-4.0, +0.0] | Inconclusive |
| 5-way | 2 | Passthrough | Curriculum − Anti | -10, -8, +6, -2, +4 | -2.0 | [-7.6, +3.6] | Inconclusive |
| 5-way | 2 | Aegis Z1 Follow | Curriculum − Uniform | +2, +2, -4, +0, +0 | +0.0 | [-2.0, +1.6] | Inconclusive |
| 5-way | 2 | Aegis Z1 Follow | Curriculum − Anti | +0, +0, +2, +0, +0 | +0.4 | [+0.0, +1.2] | Inconclusive |
| 5-way | 5 | Passthrough | Curriculum − Uniform | -18, -20, +2, -4, +12 | -5.6 | [-16.0, +4.8] | Inconclusive |
| 5-way | 5 | Passthrough | Curriculum − Anti | -24, -22, +12, +6, +14 | -2.8 | [-17.2, +11.6] | Inconclusive |
| 5-way | 5 | Aegis Z1 Follow | Curriculum − Uniform | -2, +0, -22, -4, -14 | -8.4 | [-16.4, -1.6] | Curriculum disadvantage |
| 5-way | 5 | Aegis Z1 Follow | Curriculum − Anti | -10, -10, -10, -18, -4 | -10.4 | [-14.8, -6.4] | Curriculum disadvantage |

## Provenance

Evaluation execution commit `f7da74448ad19376abc3a5f4a2e947047901d035`. The [machine-readable summary](summary.json) preserves the complete evaluation records and provenance and provides the frozen 4-way reference digests. The [independent feasibility summary](../e0_topo/summary.json) and [ordered scenario benchmark](../e0_topo/benchmark.json) record the admission attempts.
